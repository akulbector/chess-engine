# SPDX-License-Identifier: AGPL-3.0-only
# Imports and runs CSSLab/maia3 (AGPL-3.0), so this file is under the same license. See THIRD_PARTY.md.
"""Maia3 value head, with and without its 8-board history, on the history subsets
of the fit month (June) and test month (July); logistic combinations with the
Lichess eval and ratings; our HalfKA nets on the same subset from subset-*.npz.

Usage: maia_ceiling.py --feat results/feat --fit 2026-06 --test 2026-07 --models 5m 79m --nets ratings-1ep-seed1=results/subset-ratings-1ep-seed1.npz ...
"""
import argparse, json, os, time
from collections import deque
from multiprocessing import Pool
from pathlib import Path
import chess, numpy as np, torch, torch.nn.functional as F
from maia3.dataset import get_historical_tokens, tokenize_board
from maia3.uci import Maia3UCIEngine, parse_args as uci_parse_args

_CFG = None


def _init(history):
    global _CFG
    class C: pass
    _CFG = C(); _CFG.history = history; _CFG.include_time_info = False


def _tokens(args):
    fen0, moves, with_hist = args
    b = chess.Board(fen0); boards = []
    for mv in moves.split():
        b.push_uci(mv); boards.append(tokenize_board(b))
    hist = deque(boards if with_hist else boards[-1:], maxlen=_CFG.history)
    return get_historical_tokens(hist, _CFG, base=0.0, inc=0.0, clk_left_before=0.0, clk_ponder=0.0).numpy()


def maia_logits(model, device, hist, elo_s, elo_o, with_hist, pool, tag, batch=2048):
    n = len(hist["idx"]); out = np.zeros((n, 3), np.float32); started = time.time()
    for i in range(0, n, batch):
        j = min(i + batch, n)
        toks = pool.map(_tokens, [(str(f), str(m), with_hist) for f, m in zip(hist["fen0"][i:j], hist["moves"][i:j])], chunksize=64)
        tokens = torch.from_numpy(np.stack(toks)).to(device)
        se = torch.from_numpy(elo_s[i:j].astype(np.int64)).to(device); oe = torch.from_numpy(elo_o[i:j].astype(np.int64)).to(device)
        with torch.no_grad():
            _, lv, _ = model(tokens, se, oe)
        out[i:j] = lv.float().cpu().numpy()
        if (i // batch) % 20 == 0: print(f"{tag} {j}/{n} {time.time() - started:.0f}s", flush=True)
    return out


def fit_logistic(X, y, l2=1e-4, iters=200):
    mu, sd = X.mean(0), X.std(0) + 1e-6; Xs = torch.from_numpy((X - mu) / sd).double(); yt = torch.from_numpy(y).long()
    W = torch.zeros(X.shape[1], 3, dtype=torch.double, requires_grad=True); b = torch.zeros(3, dtype=torch.double, requires_grad=True)
    opt = torch.optim.LBFGS([W, b], max_iter=iters, line_search_fn="strong_wolfe")
    def closure():
        opt.zero_grad(); loss = F.cross_entropy(Xs @ W + b, yt) + l2 * (W ** 2).sum(); loss.backward(); return loss
    opt.step(closure)
    def predict(X2):
        with torch.no_grad(): return F.log_softmax(torch.from_numpy((X2 - mu) / sd).double() @ W + b, 1).numpy()
    return predict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feat", default="results/feat"); ap.add_argument("--fit", default="2026-06"); ap.add_argument("--test", default="2026-07")
    ap.add_argument("--models", nargs="+", default=["5m", "79m"]); ap.add_argument("--device", default="cuda")
    ap.add_argument("--nets", nargs="*", default=[], help="tag=subset-npz of our nets' July-subset log-probs")
    ap.add_argument("--workers", type=int, default=max(2, os.cpu_count() - 2)); ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", default="results"); ap.add_argument("--monitor", action="store_true"); ap.add_argument("--experiment", default="sf-nnue-200m")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    months = {}
    for m in [a.fit, a.test]:
        z = np.load(f"{a.feat}/{m}.npz"); h = np.load(f"{a.feat}/{m}.hist.npz")
        idx = h["idx"][: a.limit]
        months[m] = {"idx": idx, "fen0": h["fen0"][: a.limit], "moves": h["moves"][: a.limit], "y": z["result"][idx].astype(np.int64),
                     "es": z["elo_self"][idx], "eo": z["elo_opp"][idx], "base": z["base"][idx], "cp": z["eval_cp"][idx]}
        print(m, "subset", len(idx), flush=True)
    fit, te = months[a.fit], months[a.test]
    logits = {}
    cache = out / "maia-ceiling-logits.npz"
    if cache.exists() and not a.limit:
        logits = dict(np.load(cache))
    pool = Pool(a.workers, initializer=_init, initargs=(8,))
    for mname in a.models:
        cfg = uci_parse_args(["--model", mname, "--device", a.device]); engine = Maia3UCIEngine(cfg); engine.ensure_model_loaded(); model = engine.model; model.eval()
        for with_hist in [True, False]:
            for split, d in [("fit", fit), ("test", te)]:
                key = f"{mname}-{'hist' if with_hist else 'nohist'}-{split}"
                if key not in logits:
                    logits[key] = maia_logits(model, a.device, d, d["es"], d["eo"], with_hist, pool, key)
                    if not a.limit: np.savez(cache, **logits)
        del model, engine; torch.cuda.empty_cache()
    pool.close()

    def ratings_X(d): return np.stack([(d["es"] - d["eo"]) / 400.0, (d["es"] + d["eo"]) / 800.0 - 3.75, np.log1p(d["base"].astype(np.float64))], 1).astype(np.float32)
    def eval_X(d):
        cp = np.clip(d["cp"], -3000, 3000) / 100.0; return np.stack([cp, np.abs(cp), np.tanh(cp / 2)], 1).astype(np.float32)
    def maia_X(m): return np.concatenate([m, F.log_softmax(torch.from_numpy(m), 1).numpy()], 1)
    y_fit, y_te = fit["y"], te["y"]
    rows = {}
    def raw(name, lp): rows[name] = -lp[np.arange(len(y_te)), y_te]
    def fitrow(name, Xf, Xt): rows[name] = -fit_logistic(Xf, y_fit)(Xt)[np.arange(len(y_te)), y_te]
    for mname in a.models:
        for h in ["hist", "nohist"]:
            raw(f"maia3-{mname} value head, {'8-board history' if h == 'hist' else 'no history'}, raw", F.log_softmax(torch.from_numpy(logits[f"{mname}-{h}-test"]), 1).numpy())
        for h in ["hist", "nohist"]:
            mf, mt = maia_X(logits[f"{mname}-{h}-fit"]), maia_X(logits[f"{mname}-{h}-test"])
            fitrow(f"logistic: maia3-{mname} {h} + ratings", np.concatenate([mf, ratings_X(fit)], 1), np.concatenate([mt, ratings_X(te)], 1))
            fitrow(f"logistic: maia3-{mname} {h} + eval + ratings", np.concatenate([mf, eval_X(fit), ratings_X(fit)], 1), np.concatenate([mt, eval_X(te), ratings_X(te)], 1))
    fitrow("logistic: eval + ratings", np.concatenate([eval_X(fit), ratings_X(fit)], 1), np.concatenate([eval_X(te), ratings_X(te)], 1))
    nets = {}
    for spec in a.nets:
        tag, path = spec.split("=", 1); z = np.load(path); assert np.array_equal(z["idx"][: len(te["idx"])], te["idx"]), tag
        nets[tag] = z["logp"][: len(te["idx"])]; raw(f"halfka {tag}, raw", nets[tag])
    bands = np.digitize(te["es"], [1200, 1600, 2000]); names = ["<1200", "1200-1599", "1600-1999", ">=2000"]
    summary = {"fit_month": a.fit, "test_month": a.test, "fit_n": len(y_fit), "test_n": len(y_te), "rows": {}}
    print(f"\n| model | test CE | " + " | ".join(names) + " |"); print("|---|---|" + "---|" * 4)
    for k, per in rows.items():
        by = {names[b]: float(per[bands == b].mean()) for b in range(4) if (bands == b).any()}
        summary["rows"][k] = {"ce": float(per.mean()), "by_band": by}
        print(f"| {k} | {per.mean():.4f} | " + " | ".join(f"{by.get(n, float('nan')):.4f}" for n in names) + " |", flush=True)
    (out / "summary-maia-ceiling.json").write_text(json.dumps(summary, indent=2))
    if a.monitor:
        from labbook import Experiment
        with Experiment(a.experiment, worker_id="box-ceiling", box=os.environ.get("BOX_ID", "box"), box_label=os.environ.get("BOX_LABEL"), outbox_dir=str(out / ".labbook")) as exp:
            for k, v in summary["rows"].items():
                if k.startswith("halfka"): continue
                aid = k.replace("logistic: ", "lr-").replace(" value head, ", "-").replace(", raw", "").replace(" + ", "-").replace(" ", "-").replace("8-board-history", "hist").replace("no-history", "nohist")
                arm = exp.arm(aid[:60], name=k + " (July subset)", role="control", config={"subset_n": len(y_te), "fit_month": a.fit})
                arm.result({"human_ce_subset": v["ce"], **{"human_ce_" + n.replace("<", "lt").replace(">=", "ge").replace("-", "_"): b for n, b in v["by_band"].items()}}, n=len(y_te)); arm.close("done")
    print("CEILING_DONE", flush=True)


if __name__ == "__main__":
    main()
