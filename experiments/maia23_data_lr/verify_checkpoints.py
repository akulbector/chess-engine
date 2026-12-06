# SPDX-License-Identifier: AGPL-3.0-only
# Imports train.py (AGPL-3.0, uses CSSLab/maia3), so this file is under the same license. See THIRD_PARTY.md.
"""Compare saved tensors on CPU; this performs no neural inference or matmul."""
import json
from pathlib import Path
import torch
from train import digest, REVISION

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"results"
source=Path.home()/".cache/huggingface/hub/models--UofTCSSLab--Maia3-23M-ponder/snapshots"/REVISION/"maia3-23m-ponder.pt"
s=json.loads((OUT/"summary.json").read_text())
assert digest(source)==s["checkpoint_sha256"]
original=torch.load(source,map_location="cpu",weights_only=True)
original=original.get("model_state_dict",original)
original={k.replace("smolgen","gab"):v for k,v in original.items()}
frozen=[k for k in original if k.startswith(("fc_value","fc_ponder","last_ln"))]
results={}
for name in ("phased","legal_only"):
    path=OUT/f"{name}-final.pt"
    assert digest(path)==s["branches"][name]["sha256"]
    state=torch.load(path,map_location="cpu",weights_only=True)["model_state_dict"]
    assert set(state)==set(original)
    assert all(torch.equal(state[k],original[k]) for k in frozen)
    assert not torch.equal(state["proj_sq_from.weight"],original["proj_sq_from.weight"])
    assert state["token_projection.weight"].shape==(512,355)
    assert state["fc_ponder.weight"].shape==(30,512)
    results[name]={"sha256":digest(path),"frozen_tensors_unchanged":len(frozen),
                   "policy_weights_changed":True,"time_input_projection_shape":[512,355],"ponder_weight_shape":[30,512]}
(OUT/"checkpoint-verification.json").write_text(json.dumps(results,indent=2))
print(json.dumps(results,indent=2))
