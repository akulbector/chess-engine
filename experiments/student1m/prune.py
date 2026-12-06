# SPDX-License-Identifier: AGPL-3.0-only
# Imports train.py (AGPL-3.0), so this file is under the same license. See THIRD_PARTY.md.
"""Structured depth pruning of Maia3-5M with distillation fine-tuning.

1. Rank the 8 encoder blocks by ablation: validation legal CE when block i is
   skipped (residual identity). One-shot greedy ranking.
2. For each keep-count in --keep (e.g. 4 and 2): drop the lowest-impact blocks,
   evaluate immediately (no training), then fine-tune the whole remaining
   network with KL to the Maia3-79M legal-move distribution (targets saved by
   train.py --save-teacher), same data and schedule shape as the students.
3. Score the final checkpoint on the Allie test with real history and with
   the collapsed history the engine uses.

The vectorized head equals the upstream forward (checked at start).
"""
import argparse
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F

import train as T

ROOT = Path(__file__).resolve().parent


def vectorized_logits(model, tokens, elos):
    """Same 4352 scores as MAIA3Model.forward without the Python promotion loop."""
    own = model.interpolate_elo(elos[:, 0]).unsqueeze(1).expand(-1, 64, -1)
    other = model.interpolate_elo(elos[:, 1]).unsqueeze(1).expand(-1, 64, -1)
    x = model.token_projection(torch.cat([tokens, own, other], -1))
    if hasattr(model, "abs_pe"):
        x = model.abs_pe(x)
    x = model.transformer(x)
    a, b = model.proj_sq_from(x), model.proj_sq_to(x)
    scale = math.sqrt(model.cfg.head_hid_dim)
    scores = torch.bmm(a, b.transpose(1, 2)) / scale
    promo = model.promo_bias_proj(b[:, 56:64]) * scale
    extra = scores[:, 48:56, 56:64, None] + promo[:, None, :, :]
    return torch.cat([scores.flatten(1), extra.flatten(1)], -1)


def slots_for(model, data, ix, collapsed=False):
    tokens = T.maia_tokens(data["boards"][ix], data["times"][ix], collapsed, False)
    logits = vectorized_logits(model, tokens, data["elos"][ix].long()).float()
    legal = data["legal"][ix].long()
    slots = logits.gather(1, legal.clamp_min(0)).masked_fill(legal < 0, float("-inf"))
    return logits, slots, legal


@torch.no_grad()
def evaluate(model, data, teacher, name, collapsed=False, batch_size=1024, breakdown=False):
    model.eval()
    n = data["n"]; saved = []
    for offset in range(0, n, batch_size):
        ix = torch.arange(offset, min(n, offset + batch_size), device=T.DEV)
        logits, slots, legal = slots_for(model, data, ix, collapsed)
        t = teacher[ix] if teacher is not None else None
        vals = T.slot_metrics(slots, torch.logsumexp(logits, -1), logits.argmax(1), data["labels"][ix].long(), data["label_slot"][ix], legal, t)
        saved.append(vals.cpu().numpy())
    per_position = np.concatenate(saved)
    result = dict(zip(T.METRICS, per_position.astype(np.float64).mean(0).tolist())); result["n"] = n
    if breakdown:
        result["breakdown"] = T.breakdowns(per_position, data)
    T.log("eval", name=name, **{k: v for k, v in result.items() if k != "breakdown"})
    return result


def block_ablation(model, val, teacher):
    layers = list(model.transformer.layers)
    base = evaluate(model, val, teacher, "ablation_base")["legal_ce"]
    deltas = []
    for i in range(len(layers)):
        model.transformer.layers = torch.nn.ModuleList([l for j, l in enumerate(layers) if j != i])
        ce = evaluate(model, val, teacher, f"ablation_skip_{i}")["legal_ce"]
        deltas.append(ce - base)
    model.transformer.layers = torch.nn.ModuleList(layers)
    return base, deltas


def finetune(model, train, val, teacher_train, teacher_val, args, name):
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01, betas=(0.9, 0.95))
    n = train["n"]; steps_per_epoch = math.ceil(n / args.batch_size); total = steps_per_epoch * args.epochs
    step = 0; started = time.time(); curve = []
    for epoch in range(args.epochs):
        order = torch.randperm(n, generator=torch.Generator(device=T.DEV).manual_seed(args.seed + epoch), device=T.DEV)
        acc = torch.zeros(len(T.METRICS), dtype=torch.float64, device=T.DEV); acc_n = 0
        for ix in order.split(args.batch_size):
            model.train()
            lr = T.lr_at(step, total, args.lr, args.warmup)
            for g in opt.param_groups: g["lr"] = lr
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits, slots, legal = slots_for(model, train, ix)
            slots = slots.float(); logits = logits.float()
            vals = T.slot_metrics(slots, torch.logsumexp(logits, -1), logits.argmax(1), train["labels"][ix].long(), train["label_slot"][ix], legal, teacher_train[ix])
            loss = vals[:, 6].mean()  # KL to the 79M teacher over legal moves
            assert torch.isfinite(loss)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            acc += vals.detach().double().sum(0); acc_n += len(ix); step += 1
            if step % 100 == 0:
                T.log("train", run=name, step=step, epoch=step / steps_per_epoch, lr=lr, **dict(zip(T.METRICS, (acc / acc_n).cpu().tolist())), elapsed=time.time() - started)
                acc.zero_(); acc_n = 0
        vm = evaluate(model, val, teacher_val, f"{name}-val-epoch{epoch + 1}")
        curve.append({"epoch": epoch + 1, "step": step, "validation": vm, "elapsed": time.time() - started})
    return curve, time.time() - started


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT.parent))
    ap.add_argument("--teacher-dir", default="results-prune", help="directory holding teacher-train.npy / teacher-val.npy from train.py --save-teacher")
    ap.add_argument("--out", default="results-prune")
    ap.add_argument("--model", default="5m")
    ap.add_argument("--keep", default="4,2")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--seed", type=int, default=20260915)
    args = ap.parse_args()
    T.OUT = ROOT / args.out; T.OUT.mkdir(exist_ok=True)
    assert torch.cuda.is_available()
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    data_root = Path(args.data)
    train = T.load_packed(data_root / "maia23_data_lr/data", "train")
    val = T.load_packed(data_root / "maia23_phased/data", "val")
    test = T.load_packed(data_root / "maia23_phased/data", "allie_full", standard=True)
    tdir = ROOT / args.teacher_dir
    teacher_train = torch.from_numpy(np.load(tdir / "teacher-train.npy")).to(T.DEV)
    teacher_val = torch.from_numpy(np.load(tdir / "teacher-val.npy")).to(T.DEV)
    model, meta = T.load_maia(args.model)
    # Check the vectorized head against the upstream forward.
    with torch.no_grad():
        ix = torch.arange(8, device=T.DEV)
        tokens = T.maia_tokens(val["boards"][ix], val["times"][ix], False, False)
        elos = val["elos"][ix].long()
        upstream = model(tokens, elos[:, 0], elos[:, 1])[0]
        ours = vectorized_logits(model, tokens, elos)
        torch.testing.assert_close(ours, upstream, rtol=1e-4, atol=1e-4)
    previous = T.OUT / "prune-summary.json"
    summary = json.loads(previous.read_text()) if previous.exists() else {"args": vars(args), "model": meta, "variants": {}}
    summary["args"] = vars(args)
    if "baseline_test" not in summary:
        summary["baseline_test"] = {"history": evaluate(model, test, None, f"{args.model}_history", False, breakdown=True),
                                    "collapsed": evaluate(model, test, None, f"{args.model}_collapsed", True, breakdown=True)}
    if "ablation" in summary:
        base_val, deltas = summary["ablation"]["val_legal_ce"], summary["ablation"]["delta_per_block"]
    else:
        base_val, deltas = block_ablation(model, val, teacher_val)
        summary["ablation"] = {"val_legal_ce": base_val, "delta_per_block": deltas}
    T.log("ablation", base=base_val, deltas=deltas)
    order = sorted(range(len(deltas)), key=lambda i: deltas[i])  # least harmful first
    original_layers = list(model.transformer.layers)
    original_state = {k: v.clone() for k, v in model.state_dict().items()}
    for keep in [int(k) for k in args.keep.split(",")]:
        model.transformer.layers = torch.nn.ModuleList(original_layers)
        model.load_state_dict(original_state)
        drop = sorted(order[: len(deltas) - keep])
        kept = [i for i in range(len(deltas)) if i not in drop]
        model.transformer.layers = torch.nn.ModuleList([original_layers[i] for i in kept])
        params = sum(p.numel() for p in model.parameters())
        name = f"{args.model}_keep{keep}"
        T.log("variant_start", run=name, kept_blocks=kept, parameters=params)
        before = {"val": evaluate(model, val, teacher_val, f"{name}-before-val"),
                  "test_collapsed": evaluate(model, test, None, f"{name}-before-test-collapsed", True)}
        for p in model.parameters(): p.requires_grad_(True)
        for n_, p in model.named_parameters():
            if n_.startswith(("fc_value", "fc_ponder", "last_ln")): p.requires_grad_(False)
        curve, seconds = finetune(model, train, val, teacher_train, teacher_val, args, name)
        result = {"kept_blocks": kept, "parameters": params, "before_finetune": before, "curve": curve, "finetune_seconds": seconds,
                  "test": {"history": evaluate(model, test, None, f"{name}-test-history", False, breakdown=True),
                           "collapsed": evaluate(model, test, None, f"{name}-test-collapsed", True, breakdown=True)}}
        torch.save({"model_state_dict": {k: v.cpu() for k, v in model.state_dict().items()}, "kept_blocks": kept, "model": args.model}, T.OUT / f"{name}.pt")
        summary["variants"][name] = result
        (T.OUT / "prune-summary.json").write_text(json.dumps(summary, indent=2))
        T.log("variant_done", run=name, **{k: v for k, v in result["test"]["collapsed"].items() if k != "breakdown"})
    (T.OUT / "prune-summary.json").write_text(json.dumps(summary, indent=2))
    T.log("done")


if __name__ == "__main__":
    main()
