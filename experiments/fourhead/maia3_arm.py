# SPDX-License-Identifier: AGPL-3.0-only
# Imports and builds on CSSLab/maia3 (AGPL-3.0), so this file is under the same license. See THIRD_PARTY.md.
"""Maia3 trunks for the four-head model: arm A (pretrained Maia3 pruned to the most
important blocks) and arm D (a fresh Maia3-shaped transformer).

train.py imports this module only when arm A or D is requested.
"""
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F

from model import FourHead, PolicyHead, legal_slots, maia_tokens


class MaiaTrunk(nn.Module):
    """Maia3 token projection + elo embeddings + the first `keep` encoder blocks."""

    def __init__(self, maia, keep):
        super().__init__()
        self.cfg = maia.cfg
        self.elo_low, self.elo_high = maia.elo_embedding_low, maia.elo_embedding_high
        self.token_projection = maia.token_projection
        self.gab_shared_weight = maia.gab_shared_weight
        self.blocks = nn.ModuleList(maia.transformer.layers[i] for i in keep)
        self.norm = maia.transformer.norm
        self.dim = maia.cfg.dim_vit
        self.abs_pe = getattr(maia, "abs_pe", None)

    def elo(self, e):
        upper = 5000; e = torch.clamp(e.float(), 0, upper); wl = e / upper; wh = 1 - wl
        z = torch.zeros_like(e, dtype=torch.long)
        return wl[:, None] * self.elo_low(z) + wh[:, None] * self.elo_high(z)

    def forward(self, batch):
        tokens = maia_tokens(batch["boards"])
        es, eo = self.elo(batch["elos"][:, 0]), self.elo(batch["elos"][:, 1])
        x = self.token_projection(torch.cat([tokens, es[:, None].expand(-1, 64, -1), eo[:, None].expand(-1, 64, -1)], -1))
        if self.abs_pe is not None: x = self.abs_pe(x)
        for blk in self.blocks: x = blk(x)
        return self.norm(x)


def load_maia(alias, device):
    from huggingface_hub import hf_hub_download
    from maia3.models import MAIA3Model
    from maia3.uci import parse_args
    from maia3.model_registry import resolve_model_spec
    spec = resolve_model_spec(alias)
    checkpoint = hf_hub_download(spec.repo_id, spec.checkpoint_filename)
    cfg = parse_args(["--model", alias, "--device", device, "--no-use-amp", "--checkpoint-path", checkpoint])
    state = torch.load(checkpoint, map_location=device, weights_only=True); state = state.get("model_state_dict", state)
    state = {k.replace("smolgen", "gab"): v for k, v in state.items()}
    with torch.device(device): model = MAIA3Model(cfg)
    model.load_state_dict(state, strict=True)
    return model


def fresh_maia(alias, blocks, device):
    from maia3.models import MAIA3Model
    from maia3.uci import parse_args
    cfg = parse_args(["--model", alias, "--device", device, "--no-use-amp"])
    cfg.num_blocks = blocks
    with torch.device(device): model = MAIA3Model(cfg)
    return model


def build_arm(a, val_data, val_ix, batch_of, dev, info):
    """Build the FourHead model for arm A or D; adds the arm's entries to `info`."""
    if a.arm == "A":
        maia = load_maia(a.maia, dev); maia.eval()
        blocks = maia.transformer.layers
        # ablation ranking with Maia3's own policy head on validation positions
        def run(b, skip):
            layers = [l for i, l in enumerate(blocks) if i != skip]
            tokens = maia_tokens(b["boards"]); es, eo = maia.interpolate_elo(b["elos"][:, 0].long()), maia.interpolate_elo(b["elos"][:, 1].long())
            x = maia.token_projection(torch.cat([tokens, es[:, None].expand(-1, 64, -1), eo[:, None].expand(-1, 64, -1)], -1))
            for l in layers: x = l(x)
            x = maia.transformer.norm(x)
            head = PolicyHead(maia.cfg.dim_vit, maia.cfg.head_hid_dim, init_from=maia).to(dev)
            return F.cross_entropy(legal_slots(head(x), b["legal"]), b["label_slot"].long()).item()
        batches = [batch_of(val_data, np.sort(val_ix[i:i + 512])) for i in range(0, min(len(val_ix), 4096), 512)]
        with torch.no_grad():
            base = np.mean([run(b, None) for b in batches]); inc = [np.mean([run(b, i) for b in batches]) - base for i in range(len(blocks))]
        order = sorted(range(len(blocks)), key=lambda i: -inc[i]); keep = sorted(order[:a.keep])
        info.update({"ablation_base_ce": float(base), "ablation_increase": [float(x) for x in inc], "kept_blocks": keep})
        return FourHead(MaiaTrunk(maia, keep), maia.cfg.head_hid_dim, maia=maia, star_residual=a.star_residual)
    if a.arm == "D":
        maia = fresh_maia(a.maia, a.keep, dev)
        info["kept_blocks"] = list(range(a.keep))
        return FourHead(MaiaTrunk(maia, list(range(a.keep))), maia.cfg.head_hid_dim, maia=None, star_residual=a.star_residual)
    raise ValueError(f"maia3_arm builds arms A and D, not {a.arm}")
