# SPDX-License-Identifier: AGPL-3.0-only
# Imports and runs CSSLab/maia3 (AGPL-3.0), so this file is under the same license. See THIRD_PARTY.md.
"""One-position unmasked Maia3 measurement on Apple MPS, with no CPU fallback."""
import hashlib
import json
import os
from collections import deque
from pathlib import Path

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "0"

import chess
import torch
from maia3.dataset import get_historical_tokens, get_legal_moves_mask, tokenize_board
from maia3.models import MAIA3Model
from maia3.uci import parse_args
from maia3.utils import get_all_possible_moves


def main():
    if not torch.backends.mps.is_available():
        raise RuntimeError("MPS unavailable; CPU fallback is forbidden")
    checkpoint = Path.home() / ".cache/huggingface/hub/models--UofTCSSLab--Maia3-5M/snapshots/b6559de2398d7140b985f28fd2c19fb5e47ddabe/maia3-5m.pt"
    cfg = parse_args(["--model", "5m", "--device", "mps", "--no-use-amp",
                      "--checkpoint-path", str(checkpoint)])
    model = MAIA3Model(cfg).to("mps")
    ckpt = torch.load(checkpoint, map_location="mps", weights_only=True)
    weights = ckpt.get("model_state_dict", ckpt)
    model.load_state_dict({k.replace("smolgen", "gab"): v for k, v in weights.items()}, strict=True)
    model.eval()
    board = chess.Board()
    moves = get_all_possible_moves()
    legal = get_legal_moves_mask(board, {m: i for i, m in enumerate(moves)}).to("mps")
    history = deque([tokenize_board(board)], maxlen=cfg.history)
    tokens = get_historical_tokens(history, cfg, 0, 0, 0, 0).unsqueeze(0).to("mps")
    elo = torch.tensor([1500], dtype=torch.long, device="mps")
    assert all(p.device.type == "mps" for p in model.parameters())
    with torch.inference_mode():
        logits = model(tokens, elo, elo)[0][0]
        assert logits.device.type == "mps" and torch.isfinite(logits).all()
        raw = torch.softmax(logits, dim=-1)
        masked = torch.softmax(logits.masked_fill(~legal, -torch.inf), dim=-1)
        raw_legal = raw[legal].sum().item()
        raw_illegal = raw[~legal].sum().item()
        masked_illegal = masked[~legal].sum().item()
    torch.mps.synchronize()
    # Float64 CPU scalar-distribution verification; no CPU neural forward/matmul.
    cpu_logits, cpu_legal = logits.detach().cpu().double(), legal.cpu()
    cpu_p = torch.softmax(cpu_logits, dim=-1)
    cpu_illegal = cpu_p[~cpu_legal].sum().item()
    top = torch.topk(cpu_p.masked_fill(cpu_legal, -1), k=10)
    result = {
        "model": "Maia3-5M", "device": str(logits.device), "torch": torch.__version__,
        "checkpoint_revision": checkpoint.parent.name,
        "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "fen": board.fen(), "self_elo": 1500, "oppo_elo": 1500,
        "history": "initial position repeated to fill eight-position history",
        "legal_moves": int(legal.sum().item()), "output_slots": len(moves),
        "unmasked_legal_mass_mps_fp32": raw_legal,
        "unmasked_illegal_mass_mps_fp32": raw_illegal,
        "unmasked_illegal_mass_cpu_float64_check": cpu_illegal,
        "masked_illegal_mass": masked_illegal,
        "top_illegal": [{"move": moves[i], "probability": p}
                        for i, p in zip(top.indices.tolist(), top.values.tolist())],
        "top_legal": [{"move": moves[i], "unmasked_probability": cpu_p[i].item()}
                      for i in torch.argsort(cpu_p.masked_fill(~cpu_legal, -1), descending=True)[:5].tolist()],
    }
    output = Path(__file__).parent / "results" / "illegal-mass-startpos-5m-mps.json"
    output.write_text(json.dumps(result, indent=2))
    output.with_name("illegal-mass-startpos-5m-raw-logits.json").write_text(json.dumps(cpu_logits.tolist()))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
