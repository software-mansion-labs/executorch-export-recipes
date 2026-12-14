import sys
from pathlib import Path


def export(config: dict, out_dir: str) -> None:
    from executorch.backends.mlx import MLXPartitioner
    from executorch.backends.mlx.llm.quantization import quantize_model_
    from executorch.backends.mlx.passes import get_default_passes
    from executorch.backends.xnnpack.partition.xnnpack_partitioner import XnnpackPartitioner
    from executorch.exir import EdgeCompileConfig, to_edge_transform_and_lower
    from exporter.backends import require_mlx_runtime_fork
    from exporter.schema import load_and_validate_schema

    require_mlx_runtime_fork()
    model_dir = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(model_dir))
    try:
        from _coreml import int8_partitioner
        from _model import capture, write_program
        from _quant import quantize_8da4w
    finally:
        sys.path.pop(0)

    variant = config["variant"]
    coreml_vision = variant["precision"] == "int8_coreml_vision"

    def prepare(method, wrapper):
        if method == "encode_vision":
            if not coreml_vision:
                quantize_8da4w(method, wrapper)
            return
        quantize_model_(
            wrapper, qlinear_config="8w", qlinear_group_size=64,
            qembedding_config="8w" if method == "forward" else None,
            qembedding_group_size=64,
        )

    edge = to_edge_transform_and_lower(
        dict(capture(variant, prepare=prepare)),
        partitioner={
            "forward": [MLXPartitioner()],
            "encode_audio": [MLXPartitioner()],
            "encode_vision": [int8_partitioner() if coreml_vision else XnnpackPartitioner()],
            "preprocess_vision": [],
            "preprocess_audio": [MLXPartitioner()],
        },
        transform_passes={"forward": get_default_passes(), "encode_audio": get_default_passes()},
        compile_config=EdgeCompileConfig(_check_ir_validity=False, _skip_dim_order=True),
        constant_methods={"get_model_schema": load_and_validate_schema(model_dir / "schema.json")},
    )
    write_program(edge.to_executorch(), Path(out_dir) / variant["file"])
