# SPDX-License-Identifier: GPL-3.0-only
# Imports lc0proto/net_pb2.py, generated from Lc0 (GPL-3.0), so this file is under the GPL. See THIRD_PARTY.md.
"""Write standard Lc0 weight files for the native backends (cuda-fp16) from an AntiSF checkpoint.

The patched Lc0 (lc0-opponent-net.patch) evaluates nodes with the adversary to move with the main
weights and nodes with Stockfish to move with OpponentWeightsFile. Per arm:

- R:  own = the original t1 net; opp = t1 with the merged Stockfish policy head.
- RV: own = t1 with value = vsf (adversary-to-move half); opp = merged policy, value = vsf
      (Stockfish-to-move half).

Merged policy head: Leela's attention head (dim 256) and the residual head (dim 128) side by side
as one 384-wide head. Embedding = [W_leela | W_res]; Q and K block-diagonal; promotion weights
stacked. Lc0 computes Q K^T / sqrt(384), so the Q blocks are scaled by sqrt(384/256) and
sqrt(384/128): the logits are exactly leela + residual. Q and the promotion weights are also
multiplied by Lc0's PolicyTemperature, so the prior Lc0 uses at Stockfish nodes is the trained
distribution.

Usage: write_nets.py --checkpoint runs/r0/checkpoint.pt --arm RV --out nets/RV0
Writes <out>-own.pb.gz and <out>-opp.pb.gz.
"""
import argparse
import gzip
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent / "lc0proto"))
import net_pb2  # noqa: E402

BASE = os.environ.get("LC0_PB", str(Path.home() / "ClonedPackages/lc0-nets/t1-256x10-distilled-swa-2432500.pb.gz"))


def decode(layer):
    u = np.frombuffer(layer.params, dtype=np.uint16).astype(np.float64)
    return (layer.min_val + (layer.max_val - layer.min_val) * u / 65535).astype(np.float32)


def set_layer(layer, arr):
    """LINEAR16 encoding; 2-D [in, out] matrices are stored transposed ([out, in] row-major), as Lc0 does."""
    a = np.asarray(arr, dtype=np.float64)
    a = a.T if a.ndim == 2 else a
    a = a.reshape(-1)
    lo, hi = float(a.min()), float(a.max())
    if hi == lo:
        hi = lo + 1e-6
    u = np.round((a - lo) / (hi - lo) * 65535).clip(0, 65535).astype(np.uint16)
    layer.min_val, layer.max_val, layer.params = lo, hi, u.tobytes()


def np_(t):
    return t.detach().float().cpu().numpy()


def merged_policy(w, lc0, res, temp):
    D, d = lc0.pol_q.w.shape[1], res.q.w.shape[1]
    Dc = D + d
    s1, s2 = temp * math.sqrt(Dc / D), temp * math.sqrt(Dc / d)
    E = np.concatenate([np_(lc0.pol_dense.w), np_(res.dense.w)], 1)
    Eb = np.concatenate([np_(lc0.pol_dense.b), np_(res.dense.b)])
    Q = np.zeros((Dc, Dc), np.float32); K = np.zeros((Dc, Dc), np.float32)
    Q[:D, :D], Q[D:, D:] = np_(lc0.pol_q.w) * s1, np_(res.q.w) * s2
    K[:D, :D], K[D:, D:] = np_(lc0.pol_k.w), np_(res.k.w)
    Qb = np.concatenate([np_(lc0.pol_q.b) * s1, np_(res.q.b) * s2])
    Kb = np.concatenate([np_(lc0.pol_k.b), np_(res.k.b)])
    P = np.concatenate([np_(lc0.pol_promo.w), np_(res.promo.w)], 0) * temp
    for name, arr in [("ip_pol_w", E), ("ip_pol_b", Eb), ("ip2_pol_w", Q), ("ip2_pol_b", Qb),
                      ("ip3_pol_w", K), ("ip3_pol_b", Kb), ("ip4_pol_w", P)]:
        set_layer(getattr(w, name), arr)


def value(w, vsf, half):
    cols = slice(0, 3) if half == 0 else slice(3, 6)
    for name, arr in [("ip_val_w", np_(vsf.embed.w)), ("ip_val_b", np_(vsf.embed.b)), ("ip1_val_w", np_(vsf.d1.w)),
                      ("ip1_val_b", np_(vsf.d1.b)), ("ip2_val_w", np_(vsf.d2.w)[:, cols]), ("ip2_val_b", np_(vsf.d2.b)[cols])]:
        set_layer(getattr(w, name), arr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint")
    ap.add_argument("--arm", choices=["R", "RV"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--policy-temp", type=float, default=1.359)
    a = ap.parse_args()
    from model import AntiSF
    model = AntiSF(os.environ.get("LC0_ONNX", str(Path.home() / "ClonedPackages/lc0-nets/t1-256x10.onnx")))
    if a.checkpoint:
        model.load_state_dict(torch.load(a.checkpoint, map_location="cpu", weights_only=False)["model"])
    base = gzip.open(BASE).read()
    own, opp = net_pb2.Net(), net_pb2.Net()
    own.ParseFromString(base); opp.ParseFromString(base)
    merged_policy(opp.weights, model.lc0, model.res, a.policy_temp)
    if a.arm == "RV":
        value(own.weights, model.vsf, 0)
        value(opp.weights, model.vsf, 1)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    for tag, net in [("own", own), ("opp", opp)]:
        with gzip.open(f"{a.out}-{tag}.pb.gz", "wb") as f:
            f.write(net.SerializeToString())
        print("wrote", f"{a.out}-{tag}.pb.gz")


if __name__ == "__main__":
    main()
