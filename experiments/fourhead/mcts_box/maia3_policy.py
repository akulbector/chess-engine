# SPDX-License-Identifier: AGPL-3.0-only
# Imports CSSLab/maia3 (AGPL-3.0), so this file is under the same license. See THIRD_PARTY.md.
"""Maia3 as an in-process move sampler: the full policy over legal moves for a game history.

The match scripts import this module only when a game needs a Maia opponent.
Each directory that needs it has an identical copy of this file.
"""


class Maia:
    """Maia3 in process; returns the full policy over legal moves for the current history."""
    def __init__(self, model, device):
        import torch
        from maia3 import uci as mu
        self.torch, self.mu = torch, mu
        cfg = mu.parse_args(["--model", model, "--device", device, "--use-uci-history"])
        self.eng = mu.Maia3UCIEngine(cfg); self.eng.ensure_model_loaded(); self.device = device

    def policy(self, moves_uci, elo):
        torch, mu, eng = self.torch, self.mu, self.eng
        eng.cmd_position("position startpos moves " + " ".join(moves_uci) if moves_uci else "position startpos")
        mask = mu.get_legal_moves_mask(eng.board, eng.all_moves_dict)
        tokens = eng._tokens_from_history(eng.history).unsqueeze(0).to(self.device)
        elos = torch.tensor([elo], dtype=torch.long, device=self.device)
        with torch.no_grad(), mu.autocast("cuda", enabled=eng.cfg.use_amp and self.device.startswith("cuda")):
            logits, _, _ = eng.model(tokens, elos, elos)
        logits = logits[0].float().masked_fill(~mask.to(self.device), float("-inf"))
        probs = torch.softmax(logits, dim=-1).double().cpu()
        idxs = torch.nonzero(mask.cpu()).flatten().tolist()
        row = [(eng._move_from_index(i), probs[i].item()) for i in idxs]
        return [(m, p) for m, p in row if m is not None]
