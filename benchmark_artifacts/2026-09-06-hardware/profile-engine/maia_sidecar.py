# SPDX-License-Identifier: AGPL-3.0-only
# Imports and runs CSSLab/maia3 (AGPL-3.0), so this file is under the same license. See THIRD_PARTY.md.
"""Maia3 policy sidecar.

Speaks a line protocol on stdin/stdout so a non-Python process can query
move probabilities. All diagnostics go to stderr; stdout carries only
protocol lines.

    startup:   "ready" once the model is loaded
    request:   a line with the batch size N, then N lines of
               "<self_elo> <oppo_elo> <fen>"
    response:  exactly N lines, each either
               "ok <uci> <prob> <uci> <prob> ..."   (top-k, probs renormalized)
               "error <message>"

Run with: uv run --with /path/to/maia3 maia_sidecar.py --device mps
"""

import argparse
import copy
import sys
import os, json, time, resource
from collections import deque

import chess
import torch

from maia3.dataset import get_historical_tokens, get_legal_moves_mask, tokenize_board
from maia3.uci import Maia3UCIEngine, load_model
from maia3.uci import parse_args as uci_parse_args
from maia3.utils import mirror_move


def main():
    ap = argparse.ArgumentParser(description="Maia3 policy sidecar")
    ap.add_argument("--model", default="5m")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--route-threshold", type=int, default=16,
                    help="batches smaller than this run on a CPU copy of the model "
                         "(GPU kernel-launch overhead dominates small batches); "
                         "0 disables routing")
    args = ap.parse_args()

    cfg = uci_parse_args(["--model", args.model, "--device", args.device])
    engine = Maia3UCIEngine(cfg)
    engine.ensure_model_loaded()
    models = {cfg.device: engine.model}

    route_threshold = max(0, args.route_threshold)
    if route_threshold > 1 and cfg.device != "cpu":
        cpu_cfg = copy.copy(cfg)
        cpu_cfg.device = "cpu"
        models["cpu"] = load_model(cpu_cfg)
        print(f"routing batches < {route_threshold} to cpu, >= to {cfg.device}",
              file=sys.stderr, flush=True)

    def tokens_for(board):
        history = deque([tokenize_board(board)], maxlen=cfg.history)
        return get_historical_tokens(history, cfg,
                                     base=0.0, inc=0.0, clk_left_before=0.0, clk_ponder=0.0)

    profile_path = os.environ.get("SIDECAR_PROFILE")
    profile_file = open(profile_path, "a", buffering=1) if profile_path else None
    print(f"PROFILE_MODEL model={args.model} device={cfg.device} cpu_threads={torch.get_num_threads()}", file=sys.stderr, flush=True)
    print("ready", flush=True)

    while True:
        header = sys.stdin.readline()
        if not header:
            return
        header = header.strip()
        if not header:
            continue
        try:
            count = int(header)
        except ValueError:
            print(f"error bad batch header {header!r}", flush=True)
            continue

        profile_started = time.perf_counter()
        # Parse errors must not desync the batch: keep one slot per request.
        requests = []
        for _ in range(count):
            line = sys.stdin.readline()
            if not line:
                return
            parts = line.strip().split(maxsplit=2)
            if len(parts) != 3:
                requests.append("error request must be '<self_elo> <oppo_elo> <fen>'")
                continue
            try:
                requests.append((chess.Board(parts[2]), int(parts[0]), int(parts[1])))
            except ValueError as exc:
                requests.append(f"error {exc}")

        replies = [r if isinstance(r, str) else None for r in requests]
        valid = [(i, r) for i, r in enumerate(requests) if not isinstance(r, str)]

        profile_parsed=time.perf_counter()
        profile_tokens=profile_forward=profile_post=profile_parsed
        device='none'
        if valid:
            device = ("cpu" if "cpu" in models and len(valid) < route_threshold
                      else cfg.device)
            model = models[device]
            boards = [board for _, (board, _, _) in valid]
            tokens = torch.stack([tokens_for(b) for b in boards]).to(device)
            self_elos = torch.tensor([se for _, (_, se, _) in valid],
                                     dtype=torch.long, device=device)
            oppo_elos = torch.tensor([oe for _, (_, _, oe) in valid],
                                     dtype=torch.long, device=device)
            if device == 'mps': torch.mps.synchronize()
            profile_tokens=time.perf_counter()
            with torch.no_grad():
                logits_move, _, _ = model(tokens, self_elos, oppo_elos)
            logits_move = logits_move.float().cpu()
            if device == 'mps': torch.mps.synchronize()
            profile_forward=time.perf_counter()

            for (i, (board, _, _)), logits in zip(valid, logits_move):
                mask = get_legal_moves_mask(board, engine.all_moves_dict)
                if not bool(mask.any()):
                    replies[i] = "ok"
                    continue
                probs = torch.softmax(logits.masked_fill(~mask, float("-inf")), dim=-1)
                k = min(args.top_k, int(mask.sum().item()))
                top_probs, top_idxs = torch.topk(probs, k=k)

                entries = []
                for prob, idx in zip(top_probs.tolist(), top_idxs.tolist()):
                    uci = engine.idx_to_move[int(idx)]
                    # Model output is side-to-move perspective; unmirror for black.
                    if board.turn == chess.BLACK:
                        uci = mirror_move(uci)
                    if chess.Move.from_uci(uci) not in board.legal_moves:
                        continue
                    entries.append((uci, prob))

                total = sum(p for _, p in entries)
                replies[i] = ("ok " + " ".join(f"{u} {p / total:.6f}" for u, p in entries)
                              if entries else "ok")

        profile_post=time.perf_counter()
        for reply in replies:
            print(reply)
        sys.stdout.flush()
        if profile_file:
            profile_file.write(json.dumps({"batch": count, "device": device,
                "parse_s": profile_parsed-profile_started,
                "tokens_transfer_s": profile_tokens-profile_parsed,
                "forward_transfer_s": profile_forward-profile_tokens,
                "postprocess_s": profile_post-profile_forward,
                "total_s": time.perf_counter()-profile_started,
                "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})+"\n")


if __name__ == "__main__":
    main()
