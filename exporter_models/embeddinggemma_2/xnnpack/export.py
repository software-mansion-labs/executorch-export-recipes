import importlib.util
import sys
from pathlib import Path


def export(config: dict, out_dir: str) -> None:
    from executorch.backends.xnnpack.partition.xnnpack_partitioner import XnnpackPartitioner
    from executorch.exir import to_edge_transform_and_lower

    spec = importlib.util.spec_from_file_location(
        "_embeddinggemma_2_model", Path(__file__).resolve().parents[1] / "_model.py"
    )
    model = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = model
    spec.loader.exec_module(model)
    variant = config["variant"]

    programs = dict(model.capture(variant))
    edge = to_edge_transform_and_lower(programs, partitioner=[XnnpackPartitioner(extended_ops=True)])
    program = edge.to_executorch()
    with (Path(out_dir) / variant["file"]).open("wb") as file:
        program.write_to_file(file)
