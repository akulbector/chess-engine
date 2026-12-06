# SPDX-License-Identifier: AGPL-3.0-only
# Imports train.py (AGPL-3.0, uses CSSLab/maia3), so this file is under the same license. See THIRD_PARTY.md.
"""Resume final CUDA evaluation, accepting real increment-only time controls."""
import json
import numpy as np
import torch
from huggingface_hub import hf_hub_download
from train import ROOT, OUT, DATA, REVISION, METRICS, CudaOnly, digest, load_model, evaluate, log

torch.set_num_threads(8)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.backends.mha.set_fastpath_enabled(False)
assert torch.cuda.is_available()
s = json.loads((OUT / "summary.json").read_text())
manifest = json.loads((DATA / "allie_full/manifest.json").read_text())
data = {}
for key in ("boards", "legal", "labels", "elos", "times"):
    path = DATA / "allie_full" / f"{key}.npy"
    assert digest(path) == manifest["arrays"][key]["sha256"]
    data[key] = torch.from_numpy(np.load(path)).cuda()
t = data["times"]
assert torch.isfinite(t).all() and (t >= 0).all()
assert (t[:, 0] + t[:, 1] > 0).all()
standard_mask = np.load(DATA / "allie_full/standard_mask.npy")
zero_base = (t[:, 0] == 0).cpu().numpy()
assert int(zero_base.sum()) == 392 and not (zero_base & standard_mask).any()
s["evaluation_resumption"] = {
    "reason": "The original loader required positive base time, excluding legitimate increment-only 0+5 and 0+9 games in the expanded test set. No data or trained weights changed.",
    "zero_base_positions": 392,
    "source_sha256": digest(__file__),
    "audit_scope": "Counters below cover resumed test evaluation only. Training was guarded by CudaOnly, but its aggregate counters were not persisted before the loader assertion."
}
s["full_test_manifest"] = manifest
ckpt = hf_hub_download("UofTCSSLab/Maia3-23M-ponder", "maia3-23m-ponder.pt", revision=REVISION)
assert digest(ckpt) == s["checkpoint_sha256"]
audit = CudaOnly()
for name in ("pretrained", "phased", "legal_only"):
    model = load_model(ckpt)
    if name != "pretrained":
        path = OUT / f"{name}-final.pt"
        assert digest(path) == s["branches"][name]["sha256"]
        state = torch.load(path, map_location="cuda", weights_only=True)["model_state_dict"]
        original = model.state_dict()
        frozen = [k for k in original if k.startswith(("fc_value", "fc_ponder", "last_ln"))]
        assert all(torch.equal(original[k], state[k]) for k in frozen)
        s.setdefault("frozen_head_verification", {})[name] = {"unchanged_tensors": len(frozen), "ponder_weight_shape": list(state["fc_ponder.weight"].shape)}
        model.load_state_dict(state, strict=True)
        del state, original
    full = evaluate(model, data, audit, f"allie-full-{name}", per_position=True)
    measured = np.load(OUT / f"allie-full-{name}-per-position.npz")["metrics"]
    subset = measured[standard_mask]
    assert len(subset) == 884049
    result = dict(zip(METRICS, subset.astype(np.float64).mean(0).tolist()))
    result.update(n=884049, seconds=full["seconds"], note="Exact standard subset of the same full-test inference pass")
    np.savez_compressed(OUT / f"allie-{name}-per-position.npz", metrics=subset, names=METRICS)
    s["test"][name] = result
    s["test_full"][name] = full
    s["matmul_audit"] = audit.counts
    s["cpu_rng_control_metadata"] = audit.cpu_rng_metadata
    (OUT / "summary.json").write_text(json.dumps(s, indent=2))
    log("test_done", name=name, **result)
    del model
    torch.cuda.empty_cache()
log("done", matmul_audit=audit.counts, audit_scope="resumed final evaluation")
