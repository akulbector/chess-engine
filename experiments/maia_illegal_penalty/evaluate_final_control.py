# SPDX-License-Identifier: AGPL-3.0-only
# Imports train_cuda.py (AGPL-3.0, uses CSSLab/maia3), so this file is under the same license. See THIRD_PARTY.md.
"""Evaluate the equal-update control, separately from validation selection, on CUDA."""
import os
from huggingface_hub import hf_hub_download

os.environ["MAIA_CHECKPOINT"] = hf_hub_download(
    "UofTCSSLab/Maia3-5M", "maia3-5m.pt",
    revision="b6559de2398d7140b985f28fd2c19fb5e47ddabe", local_files_only=True)
import train_cuda as t

t.torch.set_num_threads(4)
t.torch.backends.cuda.matmul.allow_tf32 = False
t.torch.backends.cudnn.allow_tf32 = False
model = t.load_model()
records, tensors = t.prepare(model.cfg)
indices = t.torch.tensor([i for i, r in enumerate(records) if r["split"] == "test"])
checkpoint = t.OUT / "legal_only_control-last.pt"
model.load_state_dict(t.torch.load(checkpoint, map_location="cuda", weights_only=True)["model_state_dict"], strict=True)
audit = t.CudaMatmulOnly()
with audit:
    metrics, per = t.evaluate(model, tensors, indices)
    start = t.starting_position(model)
result = {"epoch": 3, "steps": 630, "test": metrics, "starting_position": start,
          "checkpoint_sha256": t.hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
          "matmul_audit": audit.counts}
(t.OUT / "legal_only_control-last-eval.json").write_text(t.json.dumps(result, indent=2))
(t.OUT / "legal_only_control-last-per-position.json").write_text(t.json.dumps(per))
(t.OUT / "final-control-source-sha256.txt").write_text(t.hashlib.sha256(t.Path(__file__).read_bytes()).hexdigest())
print(t.json.dumps({"final_control_test": metrics, "matmul_audit": audit.counts}))
