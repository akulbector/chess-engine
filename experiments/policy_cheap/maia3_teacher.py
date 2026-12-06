# SPDX-License-Identifier: AGPL-3.0-only
# Imports CSSLab/maia3 (AGPL-3.0), so this file is under the same license. See THIRD_PARTY.md.
"""Load a pretrained Maia3 checkpoint from Hugging Face as the reference/teacher model.

The training scripts import this module only when they load a Maia3 model.
Each experiment directory that needs it has an identical copy of this file.
"""
import torch


def load_maia3(alias, repo, filename, revision, device):
    """Return (model in eval mode with gradients off, local checkpoint path)."""
    from huggingface_hub import hf_hub_download
    from maia3.models import MAIA3Model
    from maia3.uci import parse_args
    checkpoint = hf_hub_download(repo, filename, revision=revision)
    cfg = parse_args(["--model", "23m" if alias.startswith("23m") else alias, "--device", device, "--no-use-amp", "--checkpoint-path", checkpoint])
    state = torch.load(checkpoint, map_location=device, weights_only=True)
    state = state.get("model_state_dict", state)
    state = {k.replace("smolgen", "gab"): v for k, v in state.items()}
    if alias == "23m-ponder":
        cfg.include_time_info = True
    with torch.device(device):
        model = MAIA3Model(cfg)
    if alias == "23m-ponder":
        out_dim, in_dim = state["fc_ponder.weight"].shape
        model.fc_ponder = torch.nn.Linear(in_dim, out_dim, bias="fc_ponder.bias" in state, device=device)
    model.load_state_dict(state, strict=True)
    model.eval().requires_grad_(False)
    return model, checkpoint
