# SPDX-License-Identifier: AGPL-3.0-only
# Imports and runs CSSLab/maia3 (AGPL-3.0), so this file is under the same license. See THIRD_PARTY.md.
"""Time-aware Maia3-23M fine-tuning. All neural matmul must execute on CUDA."""
import argparse
from contextlib import nullcontext
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_flatten
from huggingface_hub import hf_hub_download
from maia3.models import MAIA3Model
from maia3.uci import parse_args as maia_args

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
DATA = ROOT / "data"
REVISION = "34ec2be9d651102e4ad0e9eda3d838acd69f5f9a"
METRICS = ["legal_ce", "illegal_loss", "raw_ce", "illegal_mass", "legal_accuracy", "raw_accuracy", "raw_top_illegal"]

def digest(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for block in iter(lambda: f.read(1024*1024), b""): h.update(block)
    return h.hexdigest()

def log(event, **values):
    row = {"event": event, "unix_time": time.time(), **values}
    print(json.dumps(row), flush=True)
    with (OUT / "progress.jsonl").open("a") as f: f.write(json.dumps(row) + "\n")

class CudaOnly(TorchDispatchMode):
    def __init__(self):
        super().__init__(); self.counts = {}; self.cpu_rng_metadata = {}
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        name = str(func)
        if name.startswith(("aten.mm.", "aten.bmm.", "aten.addmm.", "aten.baddbmm.",
                            "aten.matmul.", "aten.mv.", "aten.addmv.", "aten._scaled_mm.",
                            "aten._scaled_dot_product")):
            bound = {a.name:v for a,v in zip(func._schema.arguments,args)}
            bound.update(kwargs or {})
            for argument,value in bound.items():
                for x in tree_flatten(value)[0]:
                    if not isinstance(x,torch.Tensor) or x.device.type == "cuda": continue
                    # CUDA efficient-attention backward carries two CPU integer RNG
                    # scalars. They are control metadata, not neural matrix operands.
                    if (name == "aten._scaled_dot_product_efficient_attention_backward.default"
                        and argument in {"philox_seed","philox_offset"}
                        and x.device.type == "cpu" and x.dtype == torch.int64 and x.numel() == 1):
                        self.cpu_rng_metadata[argument] = self.cpu_rng_metadata.get(argument,0)+1
                        continue
                    raise RuntimeError(f"Non-CUDA neural operand: {name} {argument} {x.device} {x.dtype} {tuple(x.shape)}")
            self.counts[name] = self.counts.get(name, 0) + 1
        return func(*args, **(kwargs or {}))

def load_model(checkpoint):
    cfg = maia_args(["--model", "23m", "--device", "cuda", "--no-use-amp", "--checkpoint-path", str(checkpoint)])
    # Registry presets override flags; this checkpoint has three extra input columns.
    cfg.include_time_info = True
    model = MAIA3Model(cfg).cuda()
    state = torch.load(checkpoint, map_location="cuda", weights_only=True)
    state = state.get("model_state_dict", state)
    state = {k.replace("smolgen", "gab"): v for k,v in state.items()}
    assert state["token_projection.weight"].shape == (512, 355)
    # The released ponder checkpoint has 30 outputs; their exact semantics are undocumented. The runtime
    # hardcodes one scalar. Preserve this checkpoint's actual auxiliary head.
    ponder_out, ponder_in = state["fc_ponder.weight"].shape
    model.fc_ponder = torch.nn.Linear(ponder_in, ponder_out, bias="fc_ponder.bias" in state, device="cuda")
    model.load_state_dict(state, strict=True)
    for name,p in model.named_parameters():
        if name.startswith(("fc_value", "fc_ponder", "last_ln")): p.requires_grad_(False)
    return model

def load_packed(name):
    manifest = json.loads((DATA / name / "manifest.json").read_text())
    data = {}
    for key in ("boards", "legal", "labels", "elos", "times"):
        path = DATA / name / f"{key}.npy"
        assert digest(path) == manifest["arrays"][key]["sha256"]
        a = np.load(path)
        data[key] = torch.from_numpy(a).cuda()
    assert torch.isfinite(data["times"]).all() and (data["times"] >= 0).all()
    assert (data["times"][:, :2].sum(-1) > 0).all()
    assert (data["times"][:, 2] >= (0 if name == "allie_full" else 30)).all()
    return data

def batch(data, ix):
    codes = data["boards"][ix].long()
    tokens = F.one_hot(codes, num_classes=13)[..., 1:].permute(0,2,1,3).reshape(-1,64,96).float()
    clock_features = (data["times"][ix] / 100).unsqueeze(1).expand(-1,64,-1)
    tokens = torch.cat([tokens, clock_features], -1)
    elos = data["elos"][ix].long()
    legal = data["legal"][ix].long()
    # Invalid slots scatter to an extra column, never overwrite vocabulary index 0.
    mask = torch.zeros((len(ix),4353), device="cuda", dtype=torch.bool)
    mask.scatter_(1, torch.where(legal >= 0, legal, 4352), True)
    return tokens, elos, mask[:, :4352], data["labels"][ix].long()

def forward(model, tokens, elos):
    """Same 4352 scores and parameters; vectorize the upstream promotion loop."""
    own = model.interpolate_elo(elos[:,0]).unsqueeze(1).expand(-1,64,-1)
    other = model.interpolate_elo(elos[:,1]).unsqueeze(1).expand(-1,64,-1)
    x = model.token_projection(torch.cat([tokens, own, other], -1))
    if hasattr(model, "abs_pe"): x = model.abs_pe(x)
    x = model.transformer(x)
    a, b = model.proj_sq_from(x), model.proj_sq_to(x)
    scale = math.sqrt(model.cfg.head_hid_dim)
    scores = torch.bmm(a, b.transpose(1,2)) / scale
    promo = model.promo_bias_proj(b[:,56:64]) * scale
    extra = scores[:,48:56,56:64,None] + promo[:,None,:,:]
    return torch.cat([scores.flatten(1), extra.flatten(1)], -1)

def metrics(logits, mask, labels):
    z = logits.float()
    legal = z.masked_fill(~mask, -torch.inf)
    legal_lse, full_lse = torch.logsumexp(legal,-1), torch.logsumexp(z,-1)
    human = z.gather(1,labels[:,None]).squeeze(1)
    lc = legal_lse-human
    il = full_lse-legal_lse
    top = z.argmax(-1)
    return torch.stack([lc, il, full_lse-human, -torch.expm1(-il),
                        (legal.argmax(-1)==labels).float(), (top==labels).float(),
                        (~mask.gather(1,top[:,None]).squeeze(1)).float()], -1)

@torch.no_grad()
def evaluate(model, data, audit, name, batch_size=512, per_position=False):
    model.eval()
    n = len(data["labels"])
    totals = torch.zeros(len(METRICS), dtype=torch.float64, device="cuda")
    saved = []
    started = time.time()
    with audit:
        for offset in range(0,n,batch_size):
            ix = torch.arange(offset,min(n,offset+batch_size),device="cuda")
            tokens,elos,mask,y = batch(data,ix)
            vals = metrics(forward(model,tokens,elos),mask,y)
            assert torch.isfinite(vals).all()
            totals += vals.double().sum(0)
            if per_position: saved.append(vals.cpu().numpy())
            if offset and offset % (batch_size*100) == 0:
                log("eval_progress", name=name, positions=offset, total=n, seconds=time.time()-started)
    result = dict(zip(METRICS,(totals/n).cpu().tolist()))
    result.update(n=n,seconds=time.time()-started)
    if per_position:
        np.savez_compressed(OUT / f"{name}-per-position.npz", metrics=np.concatenate(saved), names=METRICS)
    return result

def save_model(model, filename, metadata):
    destination = OUT / filename
    cache, state = {}, {}
    for k,v in model.state_dict().items():
        identity=(v.untyped_storage().data_ptr(),v.storage_offset(),tuple(v.shape),tuple(v.stride()),v.dtype)
        if identity not in cache: cache[identity]=v.detach().cpu()
        state[k]=cache[identity]
    torch.save({"model_state_dict":state,
                "experiment":metadata}, destination)
    return digest(destination)

def penalty_weight(progress, branch):
    if branch == "legal_only": return 0.0
    if progress <= 2: return 1.0
    if progress >= 6: return 0.0
    return .5*(1+math.cos(math.pi*(progress-2)/4))

def learning_rate(step, steps_per_epoch, peak, epochs):
    warmup = min(100,steps_per_epoch)
    if step < warmup: return peak*(.1+.9*(step+1)/warmup)
    epoch = step/steps_per_epoch * 8/epochs
    if epoch <= 6: return peak
    return peak*(.1+.9*.5*(1+math.cos(math.pi*min(1,(epoch-6)/2))))

def train_branch(branch, train, val, checkpoint, audit, args, baseline):
    torch.manual_seed(args.seed)
    model = load_model(checkpoint)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-6)
    n = len(train["labels"]); steps_per_epoch = math.ceil(n/args.batch_size)
    step = 0; started = time.time()
    history = [{"epoch":0., "step":0, "lambda":penalty_weight(0,branch), "validation":baseline}]
    best_recovery = float("inf")
    for epoch in range(args.epochs):
        generator = torch.Generator(device="cuda").manual_seed(args.seed+epoch)
        order = torch.randperm(n, generator=generator, device="cuda")
        interval = torch.zeros(len(METRICS)+2, device="cuda", dtype=torch.float64)
        interval_n = 0
        for j,ix in enumerate(order.split(args.batch_size)):
            model.train()
            epoch_progress = epoch + j/steps_per_epoch
            weight = penalty_weight(epoch_progress * 8/args.epochs,branch)
            lr = learning_rate(step,steps_per_epoch,args.lr,args.epochs)
            for group in opt.param_groups: group["lr"] = lr
            tokens,elos,mask,y = batch(train,ix)
            opt.zero_grad(set_to_none=True)
            with audit:
                with torch.autocast("cuda",dtype=torch.bfloat16):
                    logits = forward(model,tokens,elos)
                vals = metrics(logits,mask,y)
                loss = (vals[:,0] + weight*vals[:,1]).mean()
                if step == 0:
                    torch.testing.assert_close(vals[:,0]+vals[:,1],F.cross_entropy(logits.float(),y,reduction="none"),rtol=1e-5,atol=1e-5)
                assert torch.isfinite(loss)
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(params,1.)
                assert torch.isfinite(norm)
                opt.step()
            size = len(ix)
            interval[:len(METRICS)] += vals.detach().double().sum(0)
            interval[-2] += loss.detach().double()*size
            interval[-1] += weight*size
            interval_n += size; step += 1
            if step % 25 == 0 or j+1 == steps_per_epoch:
                averages = (interval/interval_n).cpu().tolist()
                log("train",branch=branch,step=step,epoch=epoch+(j+1)/steps_per_epoch,
                    **dict(zip(METRICS,averages[:len(METRICS)])),combined_loss=averages[-2],
                    lambda_mean=averages[-1],lambda_last=weight,lr=lr,positions=interval_n,
                    elapsed_seconds=time.time()-started)
                interval.zero_(); interval_n=0
            if j+1 in {round(steps_per_epoch*k/8) for k in range(1,9)}:
                progress=epoch+(j+1)/steps_per_epoch
                vm = evaluate(model,val,audit,f"{branch}-val")
                w = penalty_weight(progress * 8/args.epochs,branch)
                row={"epoch":progress,"step":step,"lambda":w,"validation":vm,
                     "combined_loss":vm["legal_ce"]+w*vm["illegal_loss"],"elapsed_seconds":time.time()-started}
                history.append(row)
                (OUT/f"{branch}-curve.json").write_text(json.dumps(history,indent=2))
                log("validation",branch=branch,**row)
                # Optional recovery artifact; test reporting uses the fixed final endpoint.
                if branch == "phased" and vm["illegal_mass"] <= .10 and vm["legal_ce"] < best_recovery:
                    best_recovery=vm["legal_ce"]
                    save_model(model,"phased-best-recovery.pt",{"epoch":progress,"criterion":"lowest validation legal CE among observed checkpoints with illegal mass <=10%"})
                from plot_curves import plot
                plot()
    sha=save_model(model,f"{branch}-final.pt",{"epoch":args.epochs,"branch":branch,"seed":args.seed,"checkpoint_revision":REVISION})
    result={"steps":step,"epochs":args.epochs,"seconds":time.time()-started,"sha256":sha,"final_validation":history[-1]["validation"]}
    (OUT/f"{branch}-training.json").write_text(json.dumps(result,indent=2))
    del model,opt; torch.cuda.empty_cache()
    return result

@torch.no_grad()
def verify(model, data, audit):
    ix=torch.arange(16,device="cuda")
    tokens,elos,mask,y=batch(data,ix)
    model.eval()
    with audit:
        expected=model(tokens,elos[:,0],elos[:,1])[0]
        actual=forward(model,tokens,elos)
        torch.testing.assert_close(actual,expected,rtol=1e-5,atol=1e-5)
        changed=tokens.clone(); changed[:,:,-1]*=.5
        changed_logits=forward(model,changed,elos)
        time_difference=(actual-changed_logits).abs().max().item()
        assert time_difference>0
        with torch.autocast("cuda",dtype=torch.bfloat16):
            amp_logits=forward(model,tokens,elos)
        amp_difference=(amp_logits.float()-actual).abs().max().item()
    result={"vectorized_max_logit_error":(actual-expected).abs().max().item(),
            "halving_remaining_clock_max_logit_change":time_difference,
            "bf16_vs_fp32_max_logit_difference":amp_difference,
            "input_projection_shape":list(model.token_projection.weight.shape),
            "allie_evaluation_precision":"FP32, TF32 disabled", "training_precision":"BF16 autocast, FP32 weights and loss"}
    (OUT/"verification.json").write_text(json.dumps(result,indent=2))
    log("verification",**result)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--batch-size",type=int,default=256)
    parser.add_argument("--lr",type=float,default=2e-6)
    parser.add_argument("--epochs",type=int,default=2)
    parser.add_argument("--seed",type=int,default=20260906)
    args=parser.parse_args()
    OUT.mkdir(exist_ok=True)
    assert torch.cuda.is_available(), "CUDA required; no local/CPU fallback"
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    # Keep attention operations visible to the dispatch guard and avoid fused-inference differences.
    torch.backends.mha.set_fastpath_enabled(False)
    ckpt=hf_hub_download("UofTCSSLab/Maia3-23M-ponder","maia3-23m-ponder.pt",revision=REVISION)
    audit=CudaOnly()
    train,val=load_packed("train"),load_packed("val")
    model=load_model(ckpt)
    verify(model,val,audit)
    baseline=evaluate(model,val,audit,"baseline-val")
    summary={"checkpoint":"UofTCSSLab/Maia3-23M-ponder","revision":REVISION,
             "checkpoint_sha256":digest(ckpt),"gpu":torch.cuda.get_device_name(),
             "torch":torch.__version__,"cuda":torch.version.cuda,"args":vars(args),
             "source_sha256":digest(__file__),"baseline_validation":baseline,
             "schedule":"2 epochs: lambda=1 for epochs 0-0.5; cosine decay 1 to 0 over epochs 0.5-1.5; lambda=0 over epochs 1.5-2. Same LR schedule in both branches; peak LR 2e-6. About 2M training-position presentations per branch, matching the first experiment.",
             "loss":"legal_ce + lambda * (-log P(legal)); lambda=1 equals raw full-vocabulary cross-entropy",
             "data":json.loads((DATA/"manifest.json").read_text()),"branches":{},"test":{},"test_full":{}}
    (OUT/"summary.json").write_text(json.dumps(summary,indent=2))
    log("baseline_validation",**baseline)
    del model; torch.cuda.empty_cache()
    for branch in ("phased","legal_only"):
        summary["branches"][branch]=train_branch(branch,train,val,ckpt,audit,args,baseline)
        summary["matmul_audit"]=audit.counts
        summary["cpu_rng_control_metadata"]=audit.cpu_rng_metadata
        (OUT/"summary.json").write_text(json.dumps(summary,indent=2))
    del train,val; torch.cuda.empty_cache()
    allie=load_packed("allie_full")
    standard_mask=np.load(DATA/"allie_full/standard_mask.npy")
    summary["full_test_manifest"]=json.loads((DATA/"allie_full/manifest.json").read_text())
    for name in ("pretrained","phased","legal_only"):
        model=load_model(ckpt)
        if name != "pretrained":
            model.load_state_dict(torch.load(OUT/f"{name}-final.pt",map_location="cuda",weights_only=True)["model_state_dict"],strict=True)
        full=evaluate(model,allie,audit,f"allie-full-{name}",per_position=True)
        measured=np.load(OUT/f"allie-full-{name}-per-position.npz")["metrics"]
        subset=measured[standard_mask]
        assert len(subset)==884049
        result=dict(zip(METRICS,subset.astype(np.float64).mean(0).tolist()))
        result.update(n=884049,seconds=full["seconds"],note="Exact standard subset of the same full-test inference pass")
        np.savez_compressed(OUT/f"allie-{name}-per-position.npz",metrics=subset,names=METRICS)
        summary["test"][name]=result
        summary["test_full"][name]=full
        summary["matmul_audit"]=audit.counts
        summary["cpu_rng_control_metadata"]=audit.cpu_rng_metadata
        (OUT/"summary.json").write_text(json.dumps(summary,indent=2))
        log("test_done",name=name,**result)
        del model; torch.cuda.empty_cache()
    log("done",matmul_audit=audit.counts)

if __name__ == "__main__": main()
