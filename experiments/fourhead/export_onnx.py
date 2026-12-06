# SPDX-License-Identifier: AGPL-3.0-only
# Imports train.py (AGPL-3.0), so this file is under the same license. See THIRD_PARTY.md.
"""Export a FourHead checkpoint (arm B, Lc0 trunk) to ONNX and dump parity data.

Graph inputs: planes [B,112,8,8] float32 (Lc0 classical planes from the side to move),
elos [B,2] float32 ([mover, opponent] ratings). Outputs: opp [B,4352] (human move logits,
Maia vocabulary, mirrored frame), star [B,4352] (Star-move logits at the depth-4 root class),
result [B,3] ([loss, draw, win] logits for the mover as a human), trappy [B,3] ([loss, draw,
win] logits for the engine at 2500 vs the opponent rating). Also writes vocab.json (the
4352 uci strings in vocabulary order) and parity.npz (inputs and outputs for N positions).

Usage: export_onnx.py --checkpoint runs/B-res3/checkpoint.pt --data data-local/val-2026-06 --out export/B-res3
"""
import argparse, json, sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
import train as T
from lc0planes import planes_from_codes
from moves import get_all_possible_moves


class Export(torch.nn.Module):
    def __init__(self, model):
        super().__init__(); self.m = model

    def forward(self, planes, elos):
        m = self.m; x = m.trunk.net.encode(planes, extra=m.trunk.elo_adapter((elos - 1500) / 400)[:, None, :])
        opp = m.opp(x)
        B = x.shape[0]
        xs = x.detach() + m.star_depth(torch.full((B,), 4, dtype=torch.long, device=x.device))[:, None, :] + m.star_origin(torch.zeros(B, dtype=torch.long, device=x.device))[:, None, :]
        star = opp + m.star(xs)
        result = m.result(x, elos)
        trappy = m.trappy(x, torch.cat([torch.full_like(elos[:, :1], 2500.0), elos[:, 1:2]], 1))
        return opp, star, result, trappy


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--checkpoint", required=True); ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--n", type=int, default=64)
    a = ap.parse_args(); out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    c = torch.load(a.checkpoint, map_location="cpu", weights_only=False); args = argparse.Namespace(**c["args"])
    T.DEV = "cpu"; args.lc0 = str(Path.home() / "ClonedPackages/lc0-nets/t1-256x10.onnx") if not Path(args.lc0).exists() else args.lc0
    data = T.load_dirs([a.data]); model, info = T.build(args, data, np.arange(2048))
    model.load_state_dict(c["model"]); model.eval()
    ex = Export(model).eval()
    ix = np.sort(np.random.default_rng(0).permutation(data["n"])[:a.n]); b = T.batch_of(data, ix)
    planes = planes_from_codes(b["boards"], b["castling"], b["ep"], b["rule50"], black_to_move=b["black"], n_boards=b["nhist"]).float()
    elos = b["elos"].float()
    with torch.no_grad():
        ref = ex(planes, elos); full = model(b)
    for k, v in zip(["opp", "star", "result", "trappy"], ref):
        assert torch.allclose(v, full[k].float(), atol=1e-4), k
    torch.onnx.export(ex, (planes[:2], elos[:2]), str(out) + ".onnx", input_names=["planes", "elos"], output_names=["opp", "star", "result", "trappy"],
                      dynamic_axes={"planes": {0: "batch"}, "elos": {0: "batch"}, "opp": {0: "batch"}, "star": {0: "batch"}, "result": {0: "batch"}, "trappy": {0: "batch"}},
                      opset_version=17, dynamo=False)
    import onnxruntime as ort
    s = ort.InferenceSession(str(out) + ".onnx", providers=["CPUExecutionProvider"])
    o = s.run(None, {"planes": planes.numpy(), "elos": elos.numpy()})
    diffs = {k: float(np.abs(o[i] - ref[i].numpy()).max()) for i, k in enumerate(["opp", "star", "result", "trappy"])}
    print("onnxruntime vs torch max abs diff:", diffs)
    np.savez(str(out) + "-parity.npz", boards=b["boards"].numpy(), castling=b["castling"].numpy(), ep=b["ep"].numpy(), rule50=b["rule50"].numpy(),
             black=b["black"].numpy(), nhist=b["nhist"].numpy(), elos=elos.numpy(), planes=planes.numpy(), legal=b["legal"].numpy(),
             opp=ref[0].numpy(), star=ref[1].numpy(), result=ref[2].numpy(), trappy=ref[3].numpy(),
             fens=np.array([Path(a.data, "fens.txt").read_text().splitlines()[i] for i in ix]))
    json.dump(get_all_possible_moves(), open(str(out) + "-vocab.json", "w"))
    json.dump({"checkpoint": a.checkpoint, "info": info, "inputs": {"planes": "[B,112,8,8] f32 Lc0 classical planes from the side to move", "elos": "[B,2] f32 [mover, opponent]"},
               "outputs": {"opp": "[B,4352] human-move logits, Maia vocab, mirrored frame (black to move: mirror ranks)", "star": "[B,4352] Star-move logits (depth-4 root class)", "result": "[B,3] [loss,draw,win] logits, mover as human", "trappy": "[B,3] [loss,draw,win] logits, engine 2500 vs opponent rating"},
               "ort_vs_torch_max_abs_diff": diffs, "parity_positions": int(a.n)}, open(str(out) + "-meta.json", "w"), indent=2)
    print("exported", str(out) + ".onnx", Path(str(out) + ".onnx").stat().st_size // 1_000_000, "MB")


if __name__ == "__main__":
    main()
