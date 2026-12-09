"""versorMT-EU10 on MLX (Apple GPU).

The graph is MLX-specific (``mlx/_fast.py``): fused layers, and ``decode_k``
in place of ``decode``, producing K=8 greedy tokens per call. Compute is bf16
except the precision-critical modules (embedding, ``src_proj``, head projection
and output table, see ``_versor.py``), which stay fp32. The quantized variant
takes the decoder's Linears (but the expert routers) and the head residual to 8-bit per-channel
weights; the encoder stays bf16, as int8 encode is ~2x slower on iPhone GPUs
(compute-bound at T=S) for 13 MB saved (NOTES.md).

The source length stays dynamic (1..512), as on XNNPACK.

Needs ExecuTorch 1.6 (the software-mansion-labs fork's
``@ms/separate-backends-1.6.0``, which keeps upstream's MLX op order): an MLX
.pte only loads in a runtime with the same op union order.
"""

import importlib.util
import sys
from pathlib import Path

import torch

_HERE = Path(__file__).resolve().parent
_MODEL_DIR = _HERE.parent

MAX_SOURCE_LEN = 512
MAX_TARGET_LEN = 512


def _load(name: str, folder: Path = _MODEL_DIR):
    key = f"versormt_eu10_mlx{name}"
    spec = importlib.util.spec_from_file_location(key, folder / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[key] = mod
    spec.loader.exec_module(mod)
    return mod


def _require_et16_mlx_order():
    """Upstream (and ET 1.6) order puts StackNode at union value 112; the 1.4.1
    fork put CumMaxNode there, shifting every later op by one."""
    from executorch.backends.mlx.serialization._generated_serializers import MLX_OP_TYPE_NAMES

    if MLX_OP_TYPE_NAMES.get(112) != "StackNode":
        raise RuntimeError(
            f"MLX op union value 112 is {MLX_OP_TYPE_NAMES.get(112)!r}, expected 'StackNode': "
            "this env is not ExecuTorch 1.6, and its .pte would not load in RNE's 1.6 runtime."
        )


def export(config: dict, out_dir: str) -> str:
    from executorch.backends.mlx import MLXPartitioner
    from executorch.backends.mlx.passes import get_default_passes
    from executorch.exir import EdgeCompileConfig, to_edge_transform_and_lower
    from executorch.exir.capture._config import ExecutorchBackendConfig

    _require_et16_mlx_order()
    versor = _load("_versor")
    fast = _load("_fast", _HERE)
    versor._DecoderLayer.cache_ops = "mlx"
    variant = config["variant"]
    folder = versor.download()
    model, cfg = versor.load(folder, MAX_TARGET_LEN, MAX_SOURCE_LEN)
    # Factor the output table in fp32, before the cast. Its mean and top
    # directions stay fp32; the residual is int8 (int8 variant) or bf16.
    versor.factor_head(model)
    model = model.to(torch.bfloat16)
    model.compute_dtype = torch.bfloat16
    versor.to_precise_fp32(model)
    if not variant["quantized"]:
        model.lm_head.residual.to(torch.bfloat16)
    fast.fuse(model)
    if variant["quantized"]:
        from executorch.extension.llm.export.quantize import _make_linear_config
        from torchao.quantization.quant_api import quantize_

        assert variant.get("quantize") == "8w", variant.get("quantize")
        quantize_(
            model,
            _make_linear_config("8w", 0, None),
            filter_fn=lambda mod, fqn: isinstance(mod, torch.nn.Linear)
            and not fqn.startswith("encoder.")
            and not fqn.endswith(".router")
            and versor.quantizable(fqn),
        )

    methods, schema = fast.export_methods(versor, model, MAX_SOURCE_LEN)
    methods = {name: ep.run_decompositions({}) for name, ep in methods.items()}

    program = to_edge_transform_and_lower(
        methods,
        partitioner={name: [MLXPartitioner()] for name in methods},
        transform_passes=get_default_passes(),
        compile_config=EdgeCompileConfig(_check_ir_validity=False, _skip_dim_order=True),
        constant_methods={"get_model_schema": versor.schema_json(schema)},
    ).to_executorch(config=ExecutorchBackendConfig(extract_delegate_segments=True))

    out_path = Path(out_dir) / variant["file"]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(program.buffer)
    _load("_tokenizer").write(f"{folder}/model/tokenizer.model", out_path.parent / "tokenizer.json")
    return str(out_path)
