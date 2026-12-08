import importlib.util
import sys
from pathlib import Path


def export(config: dict, out_dir: str) -> None:
    from executorch.backends.mlx import MLXPartitioner
    from executorch.backends.mlx.passes import get_default_passes
    from executorch.backends.xnnpack.partition.xnnpack_partitioner import XnnpackPartitioner
    from executorch.exir import EdgeCompileConfig, to_edge_transform_and_lower
    from exporter.backends import require_mlx_runtime_fork
    from exporter.schema import load_and_validate_schema

    require_mlx_runtime_fork()
    model_dir = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("_embeddinggemma_2_mlx_model", model_dir / "_model.py")
    model = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = model
    spec.loader.exec_module(model)
    variant = config["variant"]

    programs = dict(model.capture(variant))
    # The MLX vision candidate diverges on real images and video frames.
    # Retain the verified vision method and delegate the backbone and audio to MLX.
    edge = to_edge_transform_and_lower(
        programs,
        partitioner={
            "forward": [MLXPartitioner()],
            "encode_audio": [MLXPartitioner()],
            "encode_vision": [XnnpackPartitioner()],
        },
        transform_passes={"forward": get_default_passes(), "encode_audio": get_default_passes()},
        compile_config=EdgeCompileConfig(_check_ir_validity=False, _skip_dim_order=True),
        constant_methods={"get_model_schema": load_and_validate_schema(model_dir / "schema.json")},
    )
    model.write_program(edge.to_executorch(), Path(out_dir) / variant["file"])
