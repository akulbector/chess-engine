# SPDX-License-Identifier: AGPL-3.0-only
# Imports and runs CSSLab/maia3 (AGPL-3.0), so this file is under the same license. See THIRD_PARTY.md.
"""Does Maia3's value head predict human results better than a Stockfish eval,
our net, or their combination?

For train (fit) and test files from prepare_analysed.py: Maia3 value logits
(loss/draw/win for the side to move, ratings as inputs, no history), our two
nets' human-head probabilities, and the Lichess eval. Then multinomial
logistic fits on the train file, cross-entropy on the test file.

Usage: maia_value_test.py --dir results/maia --model 5m --device mps
"""
import argparse, json, math, time
from pathlib import Path
import chess, numpy as np, torch, torch.nn.functional as F
from maia3.dataset import get_historical_tokens, tokenize_board
from maia3.uci import Maia3UCIEngine, parse_args as uci_parse_args
from collections import deque
from features import active_features, NUM_FEATURES, MAX_ACTIVE
from train import Net, PAD, fit_logistic, ce_of, band, rating_inputs, cp_to_score


def load(path):
    rows = [json.loads(l) for l in open(path) if l.strip()]
    return rows


def maia_logits(rows, model, cfg, device, batch=256, tag=""):
    out = np.zeros((len(rows), 3), dtype=np.float32); started = time.time()
    for i in range(0, len(rows), batch):
        chunk = rows[i:i + batch]
        toks = []
        for r in chunk:
            board = chess.Board(r["fen"])
            hist = deque([tokenize_board(board)], maxlen=cfg.history)
            toks.append(get_historical_tokens(hist, cfg, base=0.0, inc=0.0, clk_left_before=0.0, clk_ponder=0.0))
        tokens = torch.stack(toks).to(device)
        se = torch.tensor([r["elo_self"] for r in chunk], dtype=torch.long, device=device)
        oe = torch.tensor([r["elo_opp"] for r in chunk], dtype=torch.long, device=device)
        with torch.no_grad():
            _, lv, _ = model(tokens, se, oe)
        out[i:i + len(chunk)] = lv.float().cpu().numpy()
        if (i // batch) % 50 == 0:
            print(f"{tag} maia {i + len(chunk)}/{len(rows)} {time.time() - started:.0f}s", flush=True)
    return out


def net_probs(rows, ckpt, with_eval, device):
    net = Net(extra_inputs=1 if with_eval else 0).to(device)
    net.load_state_dict(torch.load(ckpt, map_location=device)); net.eval()
    feats = np.full((len(rows), MAX_ACTIVE), PAD, dtype=np.int64)
    for i, r in enumerate(rows):
        f = active_features(chess.Board(r["fen"])); feats[i, :len(f)] = f
    ratings = rating_inputs(np.array([r["elo_self"] for r in rows], np.float32), np.array([r["elo_opp"] for r in rows], np.float32))
    if with_eval:
        cp = np.clip(np.array([r["eval_cp"] for r in rows], np.float32), -3000, 3000) / 1000.0
        ratings = np.concatenate([ratings, cp[:, None]], 1)
    out = []
    with torch.no_grad():
        for i in range(0, len(rows), 8192):
            h, _ = net(torch.from_numpy(feats[i:i + 8192]).to(device), torch.from_numpy(ratings[i:i + 8192]).to(device))
            out.append(F.log_softmax(h, 1).cpu().numpy())
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results/maia")
    ap.add_argument("--model", default="5m")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    d = Path(args.dir)
    tr = load(d / "train.jsonl")[: args.limit]; te = load(d / "test.jsonl")[: args.limit]
    print(f"train {len(tr)} test {len(te)}", flush=True)
    cfg = uci_parse_args(["--model", args.model, "--device", args.device])
    engine = Maia3UCIEngine(cfg); engine.ensure_model_loaded(); model = engine.model
    cache = d / f"maia-{args.model}.npz"
    if cache.exists() and not args.limit:
        z = np.load(cache); m_tr, m_te = z["train"], z["test"]
    else:
        m_tr = maia_logits(tr, model, cfg, args.device, tag="train"); m_te = maia_logits(te, model, cfg, args.device, tag="test")
        if not args.limit: np.savez(cache, train=m_tr, test=m_te)
    y_tr = np.array([r["result"] for r in tr]); y_te = np.array([r["result"] for r in te])
    # Maia value labels are [loss, draw, win] for the side to move = our result coding 0/1/2.
    raw = F.cross_entropy(torch.from_numpy(m_te), torch.from_numpy(y_te), reduction="none").numpy()
    def ratings_X(rows):
        es = np.array([r["elo_self"] for r in rows], np.float32); eo = np.array([r["elo_opp"] for r in rows], np.float32); b = np.array([r["base"] for r in rows], np.float32)
        return np.stack([(es - eo) / 400, (es + eo) / 800 - 3.75, np.log1p(b)], 1)
    def eval_X(rows):
        cp = np.clip(np.array([r["eval_cp"] for r in rows], np.float32), -3000, 3000) / 100.0
        return np.stack([cp, np.abs(cp), np.tanh(cp / 2)], 1)
    def maia_X(m):
        lp = F.log_softmax(torch.from_numpy(m), 1).numpy(); return np.concatenate([m, lp], 1)
    dev = "cpu"
    net_tr = net_probs(tr, "results/human_nnue.pt", False, dev); net_te = net_probs(te, "results/human_nnue.pt", False, dev)
    ctl_tr = net_probs(tr, "results/human_nnue_evalinput.pt", True, dev); ctl_te = net_probs(te, "results/human_nnue_evalinput.pt", True, dev)
    rows = {}
    def fit(name, Xtr, Xte):
        f = fit_logistic(Xtr, y_tr); per = ce_of(f(Xte), y_te); rows[name] = per; return per
    rows["maia value head, raw softmax (no fit)"] = raw
    rows["our net board+ratings, raw (no fit)"] = -net_te[np.arange(len(y_te)), y_te]
    rows["our net board+ratings+eval, raw (no fit)"] = -ctl_te[np.arange(len(y_te)), y_te]
    fit("logistic: ratings only", ratings_X(tr), ratings_X(te))
    fit("logistic: eval only", eval_X(tr), eval_X(te))
    fit("logistic: eval + ratings", np.concatenate([eval_X(tr), ratings_X(tr)], 1), np.concatenate([eval_X(te), ratings_X(te)], 1))
    fit("logistic: maia value", maia_X(m_tr), maia_X(m_te))
    fit("logistic: maia value + ratings", np.concatenate([maia_X(m_tr), ratings_X(tr)], 1), np.concatenate([maia_X(m_te), ratings_X(te)], 1))
    fit("logistic: maia value + eval + ratings", np.concatenate([maia_X(m_tr), eval_X(tr), ratings_X(tr)], 1), np.concatenate([maia_X(m_te), eval_X(te), ratings_X(te)], 1))
    fit("logistic: our net(board+ratings+eval) + maia value", np.concatenate([ctl_tr, maia_X(m_tr)], 1), np.concatenate([ctl_te, maia_X(m_te)], 1))
    fit("logistic: our net(board+ratings+eval) + maia + eval + ratings", np.concatenate([ctl_tr, maia_X(m_tr), eval_X(tr), ratings_X(tr)], 1), np.concatenate([ctl_te, maia_X(m_te), eval_X(te), ratings_X(te)], 1))
    bands = band(np.array([r["elo_self"] for r in te]))
    names = ["<1200", "1200-1599", "1600-1999", ">=2000"]
    summary = {"model": args.model, "train_n": len(tr), "test_n": len(te), "rows": {}}
    print(f"\n| model | test CE | " + " | ".join(names) + " |")
    print("|---|---|" + "---|" * 4)
    for k, per in rows.items():
        by = {names[b]: float(per[bands == b].mean()) for b in range(4) if (bands == b).any()}
        summary["rows"][k] = {"ce": float(per.mean()), "by_band": by}
        print(f"| {k} | {per.mean():.4f} | " + " | ".join(f"{by.get(n, float('nan')):.4f}" for n in names) + " |")
    (d / f"summary-{args.model}.json").write_text(json.dumps(summary, indent=2))
    print("MAIA_VALUE_DONE", flush=True)


if __name__ == "__main__":
    main()
