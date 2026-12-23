"""Check that the MLX vision tower's gathered position embeddings match one_hot @ table.

Builds the runner vision encoder from the real checkpoint, exports it with both
position-embedding forms (before any eager forward), then compares the position
embeddings and the encoder output bit-for-bit and lists the aten ops that differ.

    python tools/check_gemma4_omni_mlx_pos_gather.py
"""

import importlib
import sys
import types
from collections import Counter
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "exporter_models" / "gemma4_omni" / "mlx"))
import export as mlx_export  # noqa: E402

mlx_export._load_gemma4_pkg()
v3 = importlib.import_module("gemma4_omni_pkg.export_gemma4_omni_mlx_v3")


def one_hot_position_embeddings(self, pixel_position_ids, padding_positions):
    table = self._pet_int8.float() * self._pet_scale
    clamped = pixel_position_ids.clamp(min=0)
    one_hot = torch.nn.functional.one_hot(clamped, num_classes=table.shape[1])
    one_hot = one_hot.permute(0, 2, 1, 3).float()
    pos_emb = (one_hot @ table).sum(dim=1)
    return torch.where(padding_positions.unsqueeze(-1), 0.0, pos_emb)


def ops(ep):
    return Counter(str(n.target) for n in ep.graph.nodes if n.op == "call_function")


ckpt = mlx_export._resolve_checkpoint(None)
model, ep_new = v3._build_vision_runner_ep(ckpt, mlx_export.GROUP_SIZE)
pe = model.inner.patch_embedder
gather_fn = pe._position_embeddings

example = torch.zeros(1, 3, v3.VIS_H, v3.VIS_W)
pe._position_embeddings = types.MethodType(one_hot_position_embeddings, pe)
with torch.no_grad():
    ep_old = torch.export.export(model, (example,), strict=True)
c_new, c_old = ops(ep_new), ops(ep_old)
print("ops only in one_hot graph:", dict(c_old - c_new))
print("ops only in gather graph:", dict(c_new - c_old))

torch.manual_seed(0)
image = torch.randint(0, 256, (1, 3, v3.VIS_H, v3.VIS_W)).float()
with torch.no_grad():
    old_pe = pe._position_embeddings(model.pos_ids, model.padding)
    out_old = model(image)
    pe._position_embeddings = gather_fn
    new_pe = pe._position_embeddings(model.pos_ids, model.padding)
    out_new = model(image)
pe_ok, out_ok = torch.equal(new_pe, old_pe), torch.equal(out_new, out_old)
print("pos_emb", tuple(new_pe.shape), "bit-identical:", pe_ok)
print("encoder out", tuple(out_new.shape), "bit-identical:", out_ok,
      "max abs diff", (out_new - out_old).abs().max().item())
print("CHECK_OK" if pe_ok and out_ok else "CHECK_FAIL")
sys.exit(0 if pe_ok and out_ok else 1)
