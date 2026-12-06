# SPDX-License-Identifier: AGPL-3.0-only
# Adapted from CSSLab/maia3 (AGPL-3.0), so this file is under the same license. See THIRD_PARTY.md.
"""Maia3 candidate heads, preserving pretrained scoring and GPU-only matmul.

Move IDs are Maia vocabulary indices + 1; ID zero is padding. Inputs are
trusted legal candidates produced by python-chess, in side-to-move coordinates.
No neural-network operation determines legality. The slot limit is checked,
never silently truncated. Code adapts CSSLab/maia3's AGPL-3.0 model formula.
"""
import copy
import math
from functools import lru_cache

import chess
import torch
from torch import nn
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_flatten
from maia3.utils import get_all_possible_moves, mirror_move

SLOTS = 218


class CudaMatmulOnly(TorchDispatchMode):
    """Fail on any observed CPU matrix multiplication, including backward."""
    def __init__(self):
        super().__init__()
        self.counts = {}

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        name = str(func)
        matrix_ops = ("aten.mm.", "aten.bmm.", "aten.addmm.", "aten.baddbmm.",
                      "aten.matmul.", "aten.mv.", "aten.addmv.", "aten._scaled_mm.")
        if name.startswith(matrix_ops):
            tensors = [x for x in tree_flatten((args, kwargs or {}))[0]
                       if isinstance(x, torch.Tensor)]
            if any(x.device.type != "cuda" for x in tensors):
                raise RuntimeError(f"Non-CUDA matrix operation: {name}")
            self.counts[name] = self.counts.get(name, 0) + 1
        return func(*args, **(kwargs or {}))


@lru_cache(maxsize=1)
def vocabulary():
    return {m: i + 1 for i, m in enumerate(get_all_possible_moves())}


def candidates(board):
    vocab = vocabulary()
    moves = list(board.legal_moves)
    if len(moves) > SLOTS:
        raise ValueError(f"{len(moves)} legal moves exceeds {SLOTS}; refusing truncation")
    ids = [vocab[m.uci() if board.turn else mirror_move(m.uci())] for m in moves]
    return torch.tensor(ids + [0] * (SLOTS - len(ids)), dtype=torch.long), moves


def encode(model, tokens, self_elos, oppo_elos):
    """Exact pretrained trunk, without executing the old 4352-way head."""
    dims = 12 * model.cfg.history + (3 if model.cfg.include_time_info else 0)
    tokens = tokens[:, :, :dims]
    own = model.interpolate_elo(self_elos).unsqueeze(1).expand(-1, 64, -1)
    other = model.interpolate_elo(oppo_elos).unsqueeze(1).expand(-1, 64, -1)
    x = model.token_projection(torch.cat([tokens, own, other], dim=-1))
    if hasattr(model, "abs_pe"):
        x = model.abs_pe(x)
    return model.transformer(x)


def probabilities(logits, ids):
    valid = ids != 0
    logits = logits.masked_fill(~valid, -torch.inf)
    # Terminal rows have no categorical distribution: explicitly return zeros.
    safe = torch.where(valid.any(-1, keepdim=True), logits, torch.zeros_like(logits))
    return torch.softmax(safe.float(), -1).masked_fill(~valid, 0)


class CandidateHead(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.from_proj = copy.deepcopy(model.proj_sq_from)
        self.to_proj = copy.deepcopy(model.proj_sq_to)
        self.promo_proj = copy.deepcopy(model.promo_bias_proj)
        self.scale = math.sqrt(model.cfg.head_hid_dim)
        decoded = [[0, 0, 0, 0]]
        for uci in get_all_possible_moves():
            # The base vocabulary includes geometrically impossible pairs.
            decoded.append([chess.parse_square(uci[:2]), chess.parse_square(uci[2:4]),
                            "qrbn".index(uci[4]) if len(uci) == 5 else 0,
                            int(len(uci) == 5)])
        self.register_buffer("decoded", torch.tensor(decoded, dtype=torch.long,
                                                     device=model.proj_sq_from.weight.device))

    def forward(self, x, ids, mode="padded", packed_indices=None):
        # Project the 64 squares once, sharing work across candidate moves.
        a, b = self.from_proj(x), self.to_proj(x)
        # Promotion adjustments need only the eight destination squares.
        promo = self.promo_proj(b[:, 56:64]) * self.scale
        if mode == "full":
            base = torch.bmm(a, b.transpose(1, 2)) / self.scale
            extra = base[:, 48:56, 56:64, None] + promo[:, None, :, :]
            full = torch.cat([base.flatten(1), extra.flatten(1)], -1)
            return full.gather(1, (ids - 1).clamp_min(0)).masked_fill(ids == 0, -torch.inf)
        if mode == "padded":
            src, dst, piece, is_promo = self.decoded[ids].unbind(-1)
            rows = torch.arange(x.shape[0], device=x.device)[:, None]
            scores = (a[rows, src] * b[rows, dst]).sum(-1) / self.scale
            scores = scores + promo[rows, dst % 8, piece] * is_promo
            return scores.masked_fill(ids == 0, -torch.inf)
        if mode != "packed":
            raise ValueError(mode)
        # Dynamic path includes GPU nonzero/gather overhead. The optional
        # prepacked path receives indices from the legal-move input pipeline.
        rows, slots = (ids != 0).nonzero(as_tuple=True) if packed_indices is None else packed_indices
        src, dst, piece, is_promo = self.decoded[ids[rows, slots]].unbind(-1)
        scores = (a[rows, src] * b[rows, dst]).sum(-1) / self.scale
        scores = scores + promo[rows, dst % 8, piece] * is_promo
        out = scores.new_full(ids.shape, -torch.inf)
        return out.index_put((rows, slots), scores)
