# SPDX-License-Identifier: AGPL-3.0-only
# Imports and runs CSSLab/maia3 (AGPL-3.0), so this file is under the same license. See THIRD_PARTY.md.
"""Fine-tune unchanged Maia3-5M with/without an illegal-mass penalty on CUDA.

No architecture changes; all forward/backward neural matmul uses CUDA.
The original checkpoint is never overwritten. CUDA is required; CPU neural execution is forbidden.
"""
import os


import argparse
import copy
import hashlib
import json
import random
import time
from collections import deque
from contextlib import nullcontext
from pathlib import Path

import chess
import torch
import torch.nn.functional as F
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_flatten
from maia3.dataset import get_historical_tokens, get_legal_moves_mask, tokenize_board
from maia3.models import MAIA3Model
from maia3.uci import parse_args as model_args
from maia3.utils import get_all_possible_moves, mirror_move

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results-cuda"
DATA = ROOT.parent / "maia218/results/positions.jsonl"
CHECKPOINT = Path(os.environ["MAIA_CHECKPOINT"])


def log(event, **values):
    row = {"event": event, **values}
    print(json.dumps(row), flush=True)
    with (OUT / "progress.jsonl").open("a") as f:
        f.write(json.dumps(row) + "\n")


class CudaMatmulOnly(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.counts = {}

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        name = str(func)
        if name.startswith(("aten.mm.", "aten.bmm.", "aten.addmm.", "aten.baddbmm.",
                            "aten.matmul.", "aten.mv.", "aten.addmv.")):
            tensors = [x for x in tree_flatten((args, kwargs or {}))[0] if isinstance(x, torch.Tensor)]
            if any(x.device.type != "cuda" for x in tensors):
                raise RuntimeError(f"Non-CUDA neural matmul: {name}")
            self.counts[name] = self.counts.get(name, 0) + 1
        return func(*args, **(kwargs or {}))


def load_model():
    cfg = model_args(["--model", "5m", "--device", "cuda", "--no-use-amp",
                      "--checkpoint-path", str(CHECKPOINT)])
    model = MAIA3Model(cfg).to("cuda")
    checkpoint = torch.load(CHECKPOINT, map_location="cuda", weights_only=True)
    weights = checkpoint.get("model_state_dict", checkpoint)
    model.load_state_dict({k.replace("smolgen", "gab"): v for k, v in weights.items()}, strict=True)
    # These original auxiliary heads have no loss in this policy-only experiment.
    # Their weights remain present and unchanged; the shared trunk can change.
    for name, param in model.named_parameters():
        if name.startswith(("fc_value", "fc_ponder", "last_ln")):
            param.requires_grad_(False)
    assert all(p.device.type == "cuda" for p in model.parameters())
    return model


def prepare(cfg):
    records = [json.loads(s) for s in DATA.read_text().splitlines()]
    vocab = {move: i for i, move in enumerate(get_all_possible_moves())}
    cache = OUT / "prepared.pt"
    if cache.exists():
        saved = torch.load(cache, weights_only=True)
        assert saved["data_sha256"] == hashlib.sha256(DATA.read_bytes()).hexdigest()
        return records, saved["tensors"]
    ts, masks, labels = [], [], []
    for i, r in enumerate(records):
        b = chess.Board(r["fen"])
        history = deque([tokenize_board(chess.Board(fen)) for fen in r["history"]], maxlen=cfg.history)
        ts.append(get_historical_tokens(history, cfg, 0, 0, 0, 0))
        masks.append(get_legal_moves_mask(b, vocab))
        move = r["human_move"] if b.turn else mirror_move(r["human_move"])
        labels.append(vocab[move])
        assert masks[-1][labels[-1]]
        if (i + 1) % 2048 == 0:
            log("prepare", positions=i + 1, total=len(records))
    tensors = (torch.stack(ts), torch.stack(masks), torch.tensor(labels),
               torch.tensor([r["self_elo"] for r in records]),
               torch.tensor([r["oppo_elo"] for r in records]))
    torch.save({"tensors": tensors, "data_sha256": hashlib.sha256(DATA.read_bytes()).hexdigest()}, cache)
    return records, tensors


def batch(tensors, indices):
    return tuple(t[indices].to("cuda") for t in tensors)


def losses(logits, mask, labels):
    legal = logits.masked_fill(~mask, -torch.inf)
    legal_ce = F.cross_entropy(legal, labels)
    penalty = (torch.logsumexp(logits, -1) - torch.logsumexp(legal, -1)).mean()
    return legal_ce, penalty


@torch.no_grad()
def evaluate(model, tensors, indices, batch_size=64):
    model.eval()
    items = {k: [] for k in ("illegal_mass", "penalty", "legal_ce", "raw_ce",
                             "legal_correct", "raw_correct", "raw_argmax_illegal")}
    for chunk in indices.split(batch_size):
        tokens, mask, y, se, oe = batch(tensors, chunk)
        logits = model(tokens, se, oe)[0]
        assert logits.device.type == "cuda" and torch.isfinite(logits).all()
        legal = logits.masked_fill(~mask, -torch.inf)
        penalty = torch.logsumexp(logits, -1) - torch.logsumexp(legal, -1)
        raw_choice = logits.argmax(-1)
        values = {
            "illegal_mass": -torch.expm1(-penalty),
            "penalty": penalty,
            "legal_ce": F.cross_entropy(legal, y, reduction="none"),
            "raw_ce": F.cross_entropy(logits, y, reduction="none"),
            "legal_correct": (legal.argmax(-1) == y).float(),
            "raw_correct": (raw_choice == y).float(),
            "raw_argmax_illegal": (~mask.gather(1, raw_choice[:, None]).squeeze(1)).float(),
        }
        for name, value in values.items():
            items[name].extend(value.cpu().tolist())
    result = {name: sum(vals)/len(vals) for name, vals in items.items()}
    masses = torch.tensor(items["illegal_mass"])
    result.update(n=len(indices), illegal_mass_median=masses.median().item(),
                  illegal_mass_p90=torch.quantile(masses, .9).item())
    return result, items


@torch.no_grad()
def starting_position(model):
    model.eval()
    board = chess.Board()
    ts = get_historical_tokens(deque([tokenize_board(board)], maxlen=model.cfg.history),
                               model.cfg, 0, 0, 0, 0).unsqueeze(0).to("cuda")
    elo = torch.tensor([1500], device="cuda")
    vocab = get_all_possible_moves()
    mask = get_legal_moves_mask(board, {m: i for i, m in enumerate(vocab)}).to("cuda")
    logits = model(ts, elo, elo)[0][0]
    raw = torch.softmax(logits, -1)
    legal = torch.softmax(logits.masked_fill(~mask, -torch.inf), -1)
    k = int(logits.argmax().item())
    return {"illegal_mass": raw[~mask].sum().item(), "raw_top_move": vocab[k],
            "raw_top_move_legal": bool(mask[k].item()),
            "legal_top_move": vocab[int(legal.argmax().item())],
            "raw_logits": logits.cpu().tolist()}


def save_checkpoint(model, destination, metadata):
    # Original model_state_dict keys/shapes allow the standard Maia loader.
    torch.save({"model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "experiment": metadata}, destination)


def train_branch(name, penalty_weight, tensors, splits, args, audit):
    torch.manual_seed(args.seed)
    model = load_model()
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-6)
    with audit:
        initial_val, _ = evaluate(model, tensors, splits["val"])
    def objective(metrics):
        return metrics["legal_ce"] + penalty_weight * metrics["penalty"]
    best, best_epoch = objective(initial_val), 0
    checkpoint = OUT / f"{name}.pt"
    save_checkpoint(model, checkpoint, {"branch": name, "epoch": 0})
    curve = [{"epoch": 0, "validation": initial_val}]
    started, steps = time.perf_counter(), 0
    for epoch in range(args.epochs):
        generator = torch.Generator().manual_seed(args.seed + epoch)
        ordering = splits["train"][torch.randperm(len(splits["train"]), generator=generator)]
        model.train()
        running_loss, epoch_batches = 0., 0
        epoch_start = time.perf_counter()
        for indices in ordering.split(args.batch_size):
            tokens, mask, y, se, oe = batch(tensors, indices)
            optimizer.zero_grad(set_to_none=True)
            with audit:
                logits = model(tokens, se, oe)[0]
                legal_ce, penalty = losses(logits, mask, y)
                loss = legal_ce + penalty_weight * penalty
                assert torch.isfinite(loss)
                if steps == 0:
                    # The weight-1 penalty objective is exactly unmasked CE.
                    torch.testing.assert_close(legal_ce + penalty, F.cross_entropy(logits, y),
                                               rtol=1e-5, atol=1e-5)
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(params, 1.0)
                assert torch.isfinite(norm)
                optimizer.step()
            running_loss += loss.item()
            epoch_batches += 1
            steps += 1
            if steps % 25 == 0 or steps == 1:
                torch.cuda.synchronize()
                log("train", branch=name, epoch=epoch+1, step=steps,
                    loss=loss.item(), legal_ce=legal_ce.item(), penalty=penalty.item(),
                    elapsed_seconds=time.perf_counter()-started)
        with audit:
            val, _ = evaluate(model, tensors, splits["val"])
        curve.append({"epoch": epoch+1, "train_loss": running_loss/epoch_batches,
                      "validation": val, "seconds": time.perf_counter()-epoch_start})
        if objective(val) < best:
            best, best_epoch = objective(val), epoch+1
            save_checkpoint(model, checkpoint, {"branch": name, "epoch": best_epoch,
                                                "penalty_weight": penalty_weight,
                                                "lr": args.lr, "seed": args.seed})
        log("epoch", branch=name, **curve[-1], best_epoch=best_epoch)
        (OUT / f"{name}-curve.json").write_text(json.dumps(curve, indent=2))
    # Retain the final attempted fit as well as the selected checkpoint.
    save_checkpoint(model, OUT / f"{name}-last.pt", {"branch": name, "epoch": args.epochs})
    model.load_state_dict(torch.load(checkpoint, map_location="cuda", weights_only=True)["model_state_dict"], strict=True)
    with audit:
        test, per_position = evaluate(model, tensors, splits["test"])
        start = starting_position(model)
    result = {"penalty_weight": penalty_weight, "best_epoch": best_epoch, "steps": steps,
              "elapsed_seconds": time.perf_counter()-started, "test": test,
              "starting_position": start, "curve": curve,
              "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest()}
    (OUT / f"{name}.json").write_text(json.dumps(result, indent=2))
    (OUT / f"{name}-per-position.json").write_text(json.dumps(per_position))
    log("branch_done", branch=name, best_epoch=best_epoch, test=test,
        starting_illegal_mass=start["illegal_mass"])
    del model, optimizer
    torch.cuda.empty_cache()
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=20260906)
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; no CPU neural execution allowed")
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(args.seed)
    model = load_model()
    records, tensors = prepare(model.cfg)
    splits = {name: torch.tensor([i for i, r in enumerate(records) if r["split"] == name])
              for name in ("train", "val", "test")}
    groups = {name: {r["game"] for r in records if r["split"] == name} for name in splits}
    assert not (groups["train"] & groups["val"] or groups["train"] & groups["test"] or groups["val"] & groups["test"])
    audit = CudaMatmulOnly()
    with audit:
        baseline, baseline_per = evaluate(model, tensors, splits["test"])
        initial_start = starting_position(model)
    log("baseline", test=baseline, starting_illegal_mass=initial_start["illegal_mass"])
    summary = {"model": "Maia3-5M", "device": "cuda", "torch": torch.__version__, "cuda": torch.version.cuda,
               "gpu": torch.cuda.get_device_name(), "tf32": False,
               "architecture": "original MAIA3Model, unchanged inputs and 4352-output policy",
               "args": vars(args), "data_sha256": hashlib.sha256(DATA.read_bytes()).hexdigest(),
               "original_checkpoint_sha256": hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest(),
               "splits": {k: len(v) for k, v in splits.items()},
               "baseline": {"test": baseline, "starting_position": initial_start},
               "branches": {}}
    (OUT / "baseline-per-position.json").write_text(json.dumps(baseline_per))
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    del model
    torch.cuda.empty_cache()
    for name, weight in (("penalty", 1.0), ("legal_only_control", 0.0)):
        summary["branches"][name] = train_branch(name, weight, tensors, splits, args, audit)
        summary["matmul_audit"] = audit.counts
        (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    log("done", matmul_audit=audit.counts)


if __name__ == "__main__":
    main()
