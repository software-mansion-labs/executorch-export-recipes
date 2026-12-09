"""Regenerate every {backend}/config.json from one table.

Every backend shares encode/decode (MLX: decode_k); only the source-length bound
and the variants differ. Vulkan and QNN were tried and dropped (NOTES.md).
Run: python exporter_models/versormt_eu10/_gen_configs.py
"""

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCHEMA = "https://huggingface.co/software-mansion/react-native-executorch-spec/resolve/main/config.schema.json"
VOCAB, N_LAYERS, N_HEADS, HEAD_DIM = 100000, 3, 8, 64

# backend -> (source length bound, [(file suffix, precision, quantized, extra)])
BACKENDS = {
    # No fp32: int8 is within 0.07 chrF of it (NOTES.md).
    "xnnpack": (512, [
        ("int8", "int8", True, {"quantize": "8da8w-pc"}),
    ]),
    # No bf16: int8 is within 0.07 chrF of it, smaller and faster (NOTES.md).
    "mlx": (512, [
        ("int8", "int8", True, {"quantize": "8w"}),
    ]),
}


MLX_K, MAX_TARGET = 8, 512  # mlx/_fast.py


def methods(src: int, backend: str) -> dict:
    kv = [{"shape": [N_HEADS, src, HEAD_DIM], "dtype": "float32"}] * (2 * N_LAYERS)
    ids = {"shape": [1, src], "dtype": "int64"}
    step = [{"shape": [1, 1], "dtype": "int64"}, {"shape": [1], "dtype": "int64"}, ids]
    if backend == "mlx":  # K greedy tokens per call; history [1, T] after the mask
        decode = {"decode_k": {"inputs": step + [{"shape": [1, MAX_TARGET], "dtype": "int64"}] + kv,
                               "outputs": [{"shape": [1, MLX_K], "dtype": "int64"}]}}
    else:
        decode = {"decode": {"inputs": step + kv, "outputs": [{"shape": [1, 1, VOCAB], "dtype": "float32"}]}}
    return {"encode": {"inputs": [ids, ids, {"shape": [2], "dtype": "int64"}], "outputs": kv}, **decode}


for backend, (src, variants) in BACKENDS.items():
    cfg = {
        "$schema": SCHEMA, "model": "versormt_eu10", "family": "versormt",
        "capabilities": ["translation"], "backend": backend, "license": "software-mansion-ai-license",
        "tokenizer": "../tokenizer.json",
        "variants": [
            {"file": f"versormt_eu10_{backend}_{suffix}.pte", "precision": p, "quantized": q, **extra,
             # One default per quantized / non-quantized group: the first listed.
             "default": all(q2 != q for _, _, q2, _ in variants[:i]), "methods": methods(src, backend)}
            for i, (suffix, p, q, extra) in enumerate(variants)
        ],
    }
    out = HERE / backend / "config.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(cfg, indent=2) + "\n")
