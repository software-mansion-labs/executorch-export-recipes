"""versorMT-EU10 on XNNPACK: encode and decode both on the CPU delegate.

The source length is dynamic (1..512), so a short sentence costs only its own
tokens. The decoder's self-attention KV cache is written with ``index_put``
on mutable buffers, which XNNPACK does not take; those small writes run on
portable kernels between delegated blocks, made in place by the reinplace pass.

The int8 variant takes every Linear to 8da8w with per-channel weights except
the precision-critical ones (``src_proj`` and the head projection, see
``_versor.py``) and the expert routers, which stay fp32 so quantization noise
cannot flip which expert a token goes to. The output table is factored
(``FactoredHead``): its mean and top 8 directions stay fp32 and only the
residual is int8, which cuts a decode step from 1.5 to 1.0 ms on a Galaxy S26
Ultra at the same chrF. The embedding table is stored in fp16 (int8 costs
~14 chrF).
"""

import importlib.util
import sys
from pathlib import Path

import torch

_HERE = Path(__file__).resolve().parent
_MODEL_DIR = _HERE.parent

MAX_SOURCE_LEN = 512
MAX_TARGET_LEN = 512


def _load(name: str):
    key = f"versormt_eu10_xnnpack{name}"
    spec = importlib.util.spec_from_file_location(key, _MODEL_DIR / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[key] = mod
    spec.loader.exec_module(mod)
    return mod


def quantize(model, versor, variant: dict):
    from torchao.quantization.granularity import PerAxis
    from torchao.quantization.quant_api import Int8DynamicActivationIntxWeightConfig, quantize_

    assert variant.get("quantize") == "8da8w-pc", variant.get("quantize")
    versor.factor_head(model)
    quantize_(
        model,
        Int8DynamicActivationIntxWeightConfig(weight_dtype=torch.int8, weight_granularity=PerAxis(0)),
        filter_fn=lambda mod, fqn: isinstance(mod, torch.nn.Linear) and versor.quantizable(fqn),
    )
    # The lookup runs on portable kernels and casts to fp32; fp16 storage
    # halves the 100k x 128 table at no measurable cost (int8 costs ~14 chrF).
    model.embed.half()
    return model


def export(config: dict, out_dir: str) -> str:
    from executorch.backends.transforms.addmm_mm_to_linear import AddmmToLinearTransform
    from executorch.backends.xnnpack.partition.xnnpack_partitioner import XnnpackPartitioner
    from executorch.exir import EdgeCompileConfig, ExecutorchBackendConfig, to_edge_transform_and_lower

    versor = _load("_versor")
    versor._LayerNorm.decomposed = True
    variant = config["variant"]
    folder = versor.download()
    model, cfg = versor.load(folder, MAX_TARGET_LEN, MAX_SOURCE_LEN)
    if variant["quantized"]:
        model = quantize(model, versor, variant)

    methods, schema = versor.export_methods(model, cfg, MAX_SOURCE_LEN, static=False)
    program = to_edge_transform_and_lower(
        methods,
        partitioner=[XnnpackPartitioner()],
        compile_config=EdgeCompileConfig(_core_aten_ops_exception_list=[torch.ops.aten.linear.default]),
        transform_passes=[AddmmToLinearTransform()],
        constant_methods={"get_model_schema": versor.schema_json(schema)},
    ).to_executorch(ExecutorchBackendConfig(run_reinplace_pass=True))

    out_path = Path(out_dir) / variant["file"]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(program.buffer)
    _load("_tokenizer").write(f"{folder}/model/tokenizer.model", out_path.parent / "tokenizer.json")
    return str(out_path)
