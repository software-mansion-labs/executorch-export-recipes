import json
import sys
from pathlib import Path

import torch
from torch.nn import functional as F


def export(config: dict, out_dir: str) -> None:
    import coremltools as ct
    from executorch.backends.apple.coreml.compiler import CoreMLBackend
    from executorch.backends.apple.coreml.compiler.coreml_preprocess import MULTIMETHOD_WEIGHT_SHARING_STRATEGY
    from executorch.backends.apple.coreml.partition import CoreMLPartitioner
    from executorch.exir import to_edge_transform_and_lower
    from exporter import registry
    from exporter.pipeline import export_variant
    from exporter.schema import load_and_validate_schema

    model_dir = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(model_dir))
    try:
        from _model import Embed, capture, write_program
    finally:
        sys.path.pop(0)

    variant = config["variant"]
    components = variant["components"]
    def partitioner(precision):
        specs = CoreMLBackend.generate_compile_specs(
            minimum_deployment_target=ct.target.iOS18,
            compute_precision=precision,
            compute_unit=ct.ComputeUnit.CPU_AND_GPU,
            op_linear_quantizer_config={"mode": "linear_symmetric", "dtype": "int8", "granularity": "per_channel"},
        )
        specs.append(CoreMLBackend.generate_multimethod_weight_sharing_strategy_compile_spec(
            MULTIMETHOD_WEIGHT_SHARING_STRATEGY.DISABLED
        ))
        return [CoreMLPartitioner(compile_specs=specs)]

    class CoreMLBackbone(Embed):
        def mask(self, valid, like):
            # Keep the additive mask representable when Core ML lowers to FP16.
            return torch.where(valid, 0.0, -10000.0).to(like.dtype)

        def pool(self, hidden, attention_mask):
            keep = attention_mask.unsqueeze(-1).ne(0)
            pooled = torch.where(keep, hidden, 0.0).sum(dim=1) / keep.sum(dim=1).clamp(min=1)
            return F.normalize(pooled, dim=-1)

    schema = json.loads(load_and_validate_schema(model_dir / "schema.json"))
    for dim, spec in zip(schema["forward"]["inputs"], variant["methods"]["forward"]["inputs"]):
        dim["shape"][1]["range"]["max"] = spec["shape"][1]

    edge = to_edge_transform_and_lower(
        dict(capture(variant, backbone_encoder=CoreMLBackbone)),
        partitioner=partitioner(ct.precision.FLOAT16),
        constant_methods={"get_model_schema": json.dumps(schema)},
    )
    write_program(edge.to_executorch(), Path(out_dir) / components["encoders"])

    cpu_spec = registry.load("embeddinggemma_2", backend="xnnpack")
    cpu_variant = cpu_spec.default_variant()
    cpu_variant.file = components["backbone"]
    export_variant(
        cpu_spec, cpu_variant, export_script=str(model_dir / "xnnpack" / "export.py"),
        output_dir=out_dir,
    )
