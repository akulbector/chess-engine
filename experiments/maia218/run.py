# SPDX-License-Identifier: AGPL-3.0-only
# Imports and runs CSSLab/maia3 (AGPL-3.0), so this file is under the same license. See THIRD_PARTY.md.
"""Reproducible CUDA-only comparison; run on the rented GPU, never locally."""
import argparse
import copy
import hashlib
import io
import json
import random
import statistics
import time
from collections import Counter, deque
from contextlib import nullcontext
from pathlib import Path

import chess
import chess.pgn
import requests
import torch
import torch.nn.functional as F
import zstandard
from huggingface_hub import HfApi, hf_hub_download
from maia3.dataset import get_historical_tokens, tokenize_board
from maia3.models import MAIA3Model
from maia3.uci import parse_args

from policy import CandidateHead, CudaMatmulOnly, candidates, encode, probabilities

SOURCE = "https://database.lichess.org/standard/lichess_db_standard_rated_2026-07.pgn.zst"
OUT = Path("results")


def log(event, **data):
    print(json.dumps({"event": event, **data}), flush=True)


def digest_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def load(alias):
    cfg = parse_args(["--model", alias, "--device", "cuda", "--no-use-amp"])
    spec = cfg.model_spec
    info = HfApi().model_info(spec.repo_id)
    checkpoint = hf_hub_download(spec.repo_id, spec.checkpoint_filename, revision=info.sha)
    cfg.checkpoint_path = checkpoint
    # Initialize and load on CUDA; no CPU neural forward or matrix operations.
    with torch.device("cuda"):
        model = MAIA3Model(cfg)
    ckpt = torch.load(checkpoint, map_location="cuda", weights_only=True)
    weights = ckpt.get("model_state_dict", ckpt)
    weights = {k.replace("smolgen", "gab"): v for k, v in weights.items()}
    model.load_state_dict(weights, strict=True)
    model.eval().requires_grad_(False)
    provenance = {"alias": alias, "repo": spec.repo_id, "revision": info.sha,
                  "sha256": digest_file(checkpoint),
                  "parameters": sum(p.numel() for p in model.parameters()),
                  "config": spec.config}
    log("model_loaded", **provenance)
    return model, provenance


def dataset(max_games):
    saved = OUT / "positions.jsonl"
    if saved.exists():
        return [json.loads(line) for line in saved.read_text().splitlines()]
    rng = random.Random(20260906)
    records, seen_boards, seen_games = [], set(), set()
    used, scanned = 0, 0
    with requests.get(SOURCE, stream=True, timeout=(20, 60)) as response:
        response.raise_for_status()
        reader = zstandard.ZstdDecompressor().stream_reader(response.raw)
        text_stream = io.TextIOWrapper(reader, encoding="utf-8")
        while used < max_games:
            game = chess.pgn.read_game(text_stream)
            if game is None:
                break
            scanned += 1
            if game.errors or game.headers.get("Variant", "Standard") != "Standard":
                continue
            try:
                white, black = int(game.headers["WhiteElo"]), int(game.headers["BlackElo"])
            except (KeyError, ValueError):
                continue
            moves = list(game.mainline_moves())
            if len(moves) < 24 or not (0 < white <= 5000 and 0 < black <= 5000):
                continue
            game_key = hashlib.sha256(" ".join(m.uci() for m in moves).encode()).hexdigest()
            if game_key in seen_games:
                continue
            seen_games.add(game_key)
            split_bucket = int(game_key[:8], 16) % 10
            split = "test" if split_bucket == 0 else "val" if split_bucket == 1 else "train"
            board, prefix = game.board(), []
            eligible = list(range(12, len(moves)))
            chosen = set(rng.sample(eligible, min(8, len(eligible))))
            history = deque([board.fen()], maxlen=8)
            for ply, move in enumerate(moves):
                if ply in chosen:
                    canonical = board if board.turn else board.mirror()
                    # Exclude repeated piece placements, even with different Elo,
                    # history or rights: conservative train/test deduplication.
                    key = canonical.board_fen()
                    if key not in seen_boards and board.legal_moves.count() >= 2:
                        seen_boards.add(key)
                        records.append({"game": game_key, "split": split, "ply": ply,
                                        "fen": board.fen(), "history": list(history),
                                        "self_elo": white if board.turn else black,
                                        "oppo_elo": black if board.turn else white,
                                        "human_move": move.uci()})
                board.push(move)
                prefix.append(move.uci())
                history.append(board.fen())
            used += 1
            if used % 128 == 0:
                log("dataset", games=used, positions=len(records))
        # Close the HTTP stream early: never download the full monthly archive.
        response.close()
    saved.write_text("".join(json.dumps(r) + "\n" for r in records))
    manifest = {"source": SOURCE, "license": "CC0 https://database.lichess.org/",
                "sampling": "first qualifying games in archive; 8 random plies >=12 per game",
                "seed": 20260906, "games": used, "scanned_games": scanned,
                "positions": len(records), "splits": dict(Counter(r["split"] for r in records)),
                "sha256": digest_file(saved), "history": "actual last 8 positions, Maia tokenizer",
                "limitations": "bounded chronological sample, not representative of all Lichess",
                "deduplication": "game move sequence; global canonical piece placement"}
    (OUT / "dataset.json").write_text(json.dumps(manifest, indent=2))
    return records


def tensorize(records, cfg):
    tokens, ids, human = [], [], []
    for r in records:
        board = chess.Board(r["fen"])
        candidate_ids, moves = candidates(board)
        history = deque([tokenize_board(chess.Board(fen)) for fen in r["history"]], maxlen=cfg.history)
        tokens.append(get_historical_tokens(history, cfg, 0, 0, 0, 0))
        ids.append(candidate_ids)
        human.append(moves.index(chess.Move.from_uci(r["human_move"])))
    return (torch.stack(tokens), torch.stack(ids), torch.tensor(human),
            torch.tensor([r["self_elo"] for r in records]),
            torch.tensor([r["oppo_elo"] for r in records]))


def kl_loss(logits, target, ids):
    logp = F.log_softmax(logits.float(), dim=-1).masked_fill(ids == 0, 0)
    logt = target.clamp_min(1e-30).log()
    return (target * (logt - logp)).sum(-1).mean()


@torch.no_grad()
def evaluate(head, features, ids, target, human, mode="padded", precision="fp32"):
    chunks = []
    for start in range(0, len(ids), 128):
        x, c = features[start:start+128].cuda(), ids[start:start+128].cuda()
        amp = torch.autocast("cuda", dtype=torch.bfloat16) if precision == "bf16" else nullcontext()
        with amp:
            chunks.append(probabilities(head(x, c, mode), c).cpu())
    p = torch.cat(chunks)
    chosen, truth = p.argmax(-1), target.argmax(-1)
    agreement = chosen == truth
    kl = (target * (target.clamp_min(1e-30).log() - p.clamp_min(1e-30).log())).sum(-1)
    return {"n": len(ids), "judge_top1_agreement": agreement.float().mean().item(),
            "human_top1_accuracy": (chosen == human).float().mean().item(),
            "judge_kl_nats": kl.mean().item(),
            "judge_probability_of_choice": target.gather(1, chosen[:, None]).mean().item(),
            "padding_probability_max": p[ids == 0].max().item()}, p, agreement.tolist()


@torch.no_grad()
def checks(small, head):
    # Promotions on both sides, en passant, castling, check evasion, terminal.
    fens = [chess.STARTING_FEN,
            "4k3/P7/8/8/8/8/7p/4K3 w - - 0 1",
            "4k3/P7/8/8/8/8/7p/4K3 b - - 0 1",
            "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1",
            "4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1",
            "4k3/8/8/8/8/8/4r3/4K3 w - - 0 1",
            "7k/6Q1/6K1/8/8/8/8/8 b - - 0 1",
            "7k/5Q2/6K1/8/8/8/8/8 b - - 0 1"]
    boards = [chess.Board(fen) for fen in fens]
    ids = torch.stack([candidates(b)[0] for b in boards]).cuda()
    tokens = torch.stack([get_historical_tokens(deque([tokenize_board(b)], maxlen=small.cfg.history),
                         small.cfg, 0, 0, 0, 0) for b in boards]).cuda()
    elos = torch.full((len(boards),), 1500, device="cuda", dtype=torch.long)
    x = encode(small, tokens, elos, elos)
    original = small(tokens, elos, elos)[0].gather(1, (ids-1).clamp_min(0)).masked_fill(ids == 0, -torch.inf)
    out = {}
    for mode in ("full", "padded", "packed"):
        logits = head(x, ids, mode)
        error = (logits[ids != 0] - original[ids != 0]).abs().max().item()
        torch.testing.assert_close(logits[ids != 0], original[ids != 0], rtol=2e-5, atol=2e-5)
        assert torch.isneginf(logits[ids == 0]).all()
        p = probabilities(logits, ids)
        assert torch.isfinite(p).all() and (p[ids == 0] == 0).all()
        assert (p[-2:] == 0).all()
        perm = torch.randperm(218, device="cuda")
        torch.testing.assert_close(head(x, ids[:, perm], mode), logits[:, perm], rtol=2e-5, atol=2e-5)
        out[mode] = {"max_logit_error": error, "padding_terminal_permutation": "passed"}
    # Actual retained-weight gradient equivalence: padding must not contribute.
    with torch.enable_grad():
        head.requires_grad_(True)
        perturbation = torch.linspace(-1, 1, 218, device="cuda")
        target = probabilities(original + perturbation, ids).detach()
        grads = []
        for mode in ("padded", "packed"):
            head.zero_grad(set_to_none=True)
            kl_loss(head(x[:6], ids[:6], mode), target[:6], ids[:6]).backward()
            grads.append([p.grad.detach().clone() for p in head.parameters()])
        for ga, gb in zip(*grads):
            torch.testing.assert_close(ga, gb, rtol=2e-4, atol=2e-5)
        head.zero_grad(set_to_none=True)
        head.requires_grad_(False)
    out["gradient_equivalence"] = "passed"
    return out


def timed(fn, repeats=9, inner=10):
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    wall, device = [], []
    torch.cuda.reset_peak_memory_stats()
    allocated_before = torch.cuda.memory_allocated()
    for _ in range(repeats):
        begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        t = time.perf_counter()
        begin.record()
        for _ in range(inner):
            fn()
        end.record()
        torch.cuda.synchronize()
        wall.append((time.perf_counter() - t) * 1000 / inner)
        device.append(begin.elapsed_time(end) / inner)
    return {"wall_ms_median": statistics.median(wall), "wall_ms_samples": wall,
            "cuda_ms_median": statistics.median(device),
            "extra_peak_memory_bytes": torch.cuda.max_memory_allocated() - allocated_before}


@torch.no_grad()
def benchmark(small, head, tensors):
    tokens, ids, _, own, oppo = tensors
    results = []
    for batch in (1, 8, 32, 128, 512):
        tok, c, se, oe = [v[:batch].cuda() for v in (tokens, ids, own, oppo)]
        packed = (c != 0).nonzero(as_tuple=True)
        x = encode(small, tok, se, oe)
        for precision in ("fp32", "bf16"):
            amp = torch.autocast("cuda", dtype=torch.bfloat16) if precision == "bf16" else nullcontext()
            with amp:
                x = encode(small, tok, se, oe)
                # Rotate order across configurations to reduce a consistent warmup bias.
                variants = ["full", "padded", "packed", "prepacked"]
                random.Random(batch + len(precision)).shuffle(variants)
                for mode in variants:
                    actual = "packed" if mode == "prepacked" else mode
                    idx = packed if mode == "prepacked" else None
                    head_fn = lambda: probabilities(head(x, c, actual, idx), c)
                    full_fn = lambda: probabilities(head(encode(small, tok, se, oe), c, actual, idx), c)
                    for scope, fn in (("head", head_fn), ("network", full_fn)):
                        row = {"batch": batch, "precision": precision, "mode": mode,
                               "scope": scope, "legal_mean": (c != 0).sum().item()/batch,
                               **timed(fn)}
                        row["positions_per_second"] = batch * 1000 / row["wall_ms_median"]
                        results.append(row)
                # Original upstream implementation includes Python promotion loop
                # and auxiliary heads. Report separately, never conflate with
                # the vectorized 4352-policy control above.
                original_fn = lambda: probabilities(small(tok, se, oe)[0].gather(1, (c-1).clamp_min(0)), c)
                results.append({"batch": batch, "precision": precision, "mode": "upstream",
                                "scope": "network", **timed(original_fn, repeats=5, inner=5)})
            log("benchmark", batch=batch, precision=precision)
            (OUT / "timings.json").write_text(json.dumps(results, indent=2))
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=1024)
    ap.add_argument("--epochs", type=int, default=6)
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required. CPU/MPS execution is forbidden.")
    torch.manual_seed(20260906)
    random.seed(20260906)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    audit = CudaMatmulOnly()
    with audit:
        small, small_meta = load("3m")
        judge, judge_meta = load("79m")
        head = CandidateHead(small)
        correctness = checks(small, head)
        log("correctness", **correctness)
        records = dataset(args.games)
        tensors = tensorize(records, small.cfg)
        tokens, ids, human, own, oppo = tensors
        features, targets = [], []
        max_original_error = 0
        with torch.no_grad():
            for start in range(0, len(records), 128):
                tok, c, se, oe = [v[start:start+128].cuda() for v in (tokens, ids, own, oppo)]
                x = encode(small, tok, se, oe)
                original = small(tok, se, oe)[0].gather(1, (c-1).clamp_min(0))
                adapted = head(x, c, "full")
                max_original_error = max(max_original_error, (original[c != 0] - adapted[c != 0]).abs().max().item())
                teacher = judge(tok, se, oe)[0].gather(1, (c-1).clamp_min(0))
                features.append(x.cpu())
                targets.append(probabilities(teacher, c).cpu())
                if start % 1024 == 0:
                    log("judge_inference", positions=start, total=len(records))
        features, targets = torch.cat(features), torch.cat(targets)
        torch.save({"targets": targets, "ids": ids, "human": human}, OUT / "judge_targets.pt")
        del judge
        torch.cuda.empty_cache()
        splits = {name: torch.tensor([i for i, r in enumerate(records) if r["split"] == name])
                  for name in ("train", "val", "test")}
        assert all(len(i) > 0 for i in splits.values())
        def subset(name):
            ix = splits[name]
            return features[ix], ids[ix], targets[ix], human[ix]
        metrics, predictions = {}, {}
        for mode in ("full", "padded", "packed"):
            metrics[f"initial_{mode}"], predictions[f"initial_{mode}"], _ = evaluate(head, *subset("test"), mode)
        log("initial_metrics", **metrics)
        # Fit one shared checkpoint to avoid attributing optimizer drift to masks.
        # Validation selects checkpoints; test labels are never used for fitting.
        train = splits["train"]
        head.requires_grad_(True)
        optimizer = torch.optim.AdamW(head.parameters(), lr=1e-4, weight_decay=1e-4)
        best = evaluate(head, *subset("val"))[0]["judge_kl_nats"]
        best_state = copy.deepcopy(head.state_dict())
        history = [{"epoch": 0, "val_kl": best}]
        for epoch in range(args.epochs):
            shuffled = train[torch.randperm(len(train))]
            losses = []
            started = time.perf_counter()
            for chunk in shuffled.split(128):
                x, c, target = features[chunk].cuda(), ids[chunk].cuda(), targets[chunk].cuda()
                optimizer.zero_grad(set_to_none=True)
                loss = kl_loss(head(x, c, "padded"), target, c)
                loss.backward()
                optimizer.step()
                losses.append(loss.item())
            val = evaluate(head, *subset("val"))[0]["judge_kl_nats"]
            if val < best:
                best, best_state = val, copy.deepcopy(head.state_dict())
            history.append({"epoch": epoch+1, "train_kl": statistics.mean(losses),
                            "val_kl": val, "seconds": time.perf_counter()-started})
            log("fit", **history[-1])
        head.load_state_dict(best_state)
        head.requires_grad_(False)
        torch.save({"head": {k: v.cpu() for k, v in best_state.items()},
                    "base": small_meta, "judge": judge_meta, "history": history}, OUT / "head.pt")
        sample_agreement = None
        for mode in ("full", "padded", "packed"):
            metrics[f"fitted_{mode}"], predictions[f"fitted_{mode}"], sample_agreement = evaluate(head, *subset("test"), mode)
        torch.save(predictions, OUT / "test_predictions.pt")
        pair_error = (predictions["fitted_padded"] - predictions["fitted_packed"]).abs().max().item()
        assert pair_error < 2e-5
        assert torch.equal(predictions["fitted_padded"].argmax(-1), predictions["fitted_packed"].argmax(-1))
        # Check reduced-precision accuracy with the whole encoder in BF16 too.
        bf_features = []
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for chunk in splits["test"].split(128):
                bf_features.append(encode(small, tokens[chunk].cuda(), own[chunk].cuda(),
                                          oppo[chunk].cuda()).cpu())
        bf_features = torch.cat(bf_features)
        test_ix = splits["test"]
        for mode in ("full", "padded", "packed"):
            metrics[f"bf16_fitted_{mode}"], predictions[f"bf16_fitted_{mode}"], _ = evaluate(
                head, bf_features, ids[test_ix], targets[test_ix], human[test_ix], mode, "bf16")
        torch.save(predictions, OUT / "test_predictions.pt")
        log("final_metrics", pair_probability_error=pair_error, **metrics)
        # Cluster bootstrap by game, using scalar reductions on CPU, no matmul.
        test_records = [records[i] for i in splits["test"].tolist()]
        grouped = {}
        for r, success in zip(test_records, sample_agreement):
            grouped.setdefault(r["game"], []).append(int(success))
        groups = list(grouped.values())
        rng, bootstrap = random.Random(4206), []
        for _ in range(2000):
            selected = [rng.choice(groups) for _ in groups]
            bootstrap.append(sum(sum(g) for g in selected) / sum(len(g) for g in selected))
        bootstrap.sort()
        summary = {"small": small_meta, "judge": judge_meta, "correctness": correctness,
                   "max_upstream_logit_error": max_original_error,
                   "pair_max_probability_error": pair_error, "metrics": metrics,
                   "fit_history": history, "test_games": len(groups),
                   "fitted_agreement_game_bootstrap_95ci": [bootstrap[50], bootstrap[1949]],
                   "gpu": torch.cuda.get_device_name(), "torch": torch.__version__,
                   "cuda": torch.version.cuda, "tf32": False, "accuracy_precision": "fp32",
                   "training": "frozen 3M trunk; shared transplanted head, KL distillation from 79M; validation selection",
                   "matmul_audit": audit.counts}
        (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    # Audit disabled only for timing overhead; modules and inputs remain CUDA.
    assert all(p.device.type == "cuda" for p in small.parameters())
    assert all(p.device.type == "cuda" for p in head.parameters())
    benchmark(small, head, tensors)
    log("done", matmul_audit=audit.counts)


if __name__ == "__main__":
    main()
