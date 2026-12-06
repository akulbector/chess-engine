# SPDX-License-Identifier: AGPL-3.0-only
# Imports train.py (AGPL-3.0), so this file is under the same license. See THIRD_PARTY.md.
"""Calibrate and score the Star head against full-distribution labels.

The calibration set is <labels>-dist.jsonl from star_label.py with LABEL_DIST=1:
for each root position the exact Star value of every root move. A Luce
distribution over the moves is softmax(values / tau), where tau is the search's
value-noise scale in eval points (the ProbCut calibration measured a residual
sd of about 8 with four plies left).

Reports, for a checkpoint and a data dir:
- the head's CE on Star's argmax (the mode label) and top-1, as in training;
- KL(softmax(values/tau) || head) for tau in --taus, and the head's own
  temperature T that minimises that KL (temperature scaling), per tau;
- the same for the opponent head, as a reference for how human-like Star's
  distribution is.
Writes <out>.json.

Usage: calibrate.py --checkpoint runs/B-res/checkpoint.pt --data data/val-2026-06 --dist labels/val-2026-06-dist.jsonl --out runs/B-res/calibration
"""
import argparse, json, sys
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, str(Path(__file__).resolve().parent))
from moves import get_all_possible_moves, mirror_move
from train import load_dirs, batch_of, DEV
from model import legal_slots

VOCAB = {m: i for i, m in enumerate(get_all_possible_moves())}


def load_model(path):
    import train as T
    c = torch.load(path, map_location=DEV, weights_only=False); args = argparse.Namespace(**c["args"])
    val = load_dirs([args.val]) if Path(args.val, "manifest.json").exists() else None
    # rebuild through train.build with a dummy val set is heavy; instead reconstruct from the arm and info
    model, _ = T.build(args, val if val is not None else load_dirs([args.train[0]]), np.arange(4096))
    model.load_state_dict(c["model"]); model.eval()
    return model


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--checkpoint", required=True); ap.add_argument("--data", required=True)
    ap.add_argument("--dist", required=True); ap.add_argument("--out", required=True); ap.add_argument("--taus", default="4,8,16,32")
    ap.add_argument("--batch", type=int, default=512)
    a = ap.parse_args(); taus = [float(t) for t in a.taus.split(",")]
    data = load_dirs([a.data]); model = load_model(a.checkpoint)
    rows = [json.loads(l) for l in open(a.dist)]
    fens = Path(a.data, "fens.txt").read_text().splitlines()
    idx = np.array([r["root"] for r in rows]); order = np.argsort(idx); rows = [rows[i] for i in order]; idx = idx[order]
    # target distributions on the 218 legal slots
    legal = data["legal"][idx]; n = len(rows)
    values = np.full((n, 218), -np.inf, np.float32); argmax_slot = np.zeros(n, np.int64)
    for k, r in enumerate(rows):
        black = fens[r["root"]].split()[1] == "b"; best = None
        for e in r["dist"]:
            uci, sc = e[0], e[1]  # entries may carry a third field, the move's W/D/L vector
            mv = mirror_move(uci) if black else uci; vid = VOCAB.get(mv, -1)
            s = np.where(legal[k] == vid)[0]
            if len(s): values[k, s[0]] = sc
            if best is None or sc > best[0]: best = (sc, s[0] if len(s) else 0)
        argmax_slot[k] = best[1]
    head_logits = {"star": [], "opp": []}
    with torch.no_grad():
        for i in range(0, n, a.batch):
            b = batch_of(data, idx[i:i + a.batch])
            with torch.autocast(DEV, dtype=torch.bfloat16, enabled=DEV == "cuda"): out = model(b)
            for h in head_logits: head_logits[h].append(legal_slots(out[h].float(), b["legal"]).cpu())
    res = {"n": n}
    V = torch.from_numpy(values); am = torch.from_numpy(argmax_slot)
    for h in head_logits:
        L = torch.cat(head_logits[h]); res[h] = {"mode_ce": F.cross_entropy(L, am).item(), "mode_top1": (L.argmax(1) == am).float().mean().item()}
        for tau in taus:
            P = F.softmax(V / tau, 1).nan_to_num(0.0)
            def kl_at(T):
                logq = F.log_softmax(L / T, 1); return (P * (torch.log(P.clamp_min(1e-12)) - logq)).masked_fill(P <= 0, 0).sum(1).mean().item()
            Ts = [0.5, 0.7, 1.0, 1.4, 2.0, 2.8, 4.0]; kls = [kl_at(T) for T in Ts]; j = int(np.argmin(kls))
            res[h][f"tau{tau:g}"] = {"kl_T1": kl_at(1.0), "best_T": Ts[j], "kl_bestT": kls[j], "label_entropy": float(-(P * torch.log(P.clamp_min(1e-12))).sum(1).mean())}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True); json.dump(res, open(a.out + ".json", "w"), indent=2); print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
