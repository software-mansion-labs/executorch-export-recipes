import importlib.util
import sys
from pathlib import Path


def export(config: dict, out_dir: str) -> None:
    from executorch.backends.xnnpack.partition.xnnpack_partitioner import XnnpackPartitioner
    from executorch.exir import to_edge_transform_and_lower
    from exporter.schema import load_and_validate_schema

    model_dir = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("_embeddinggemma_2_model", model_dir / "_model.py")
    model = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = model
    spec.loader.exec_module(model)
    variant = config["variant"]

    programs = dict(model.capture(variant))
    print("Lowering XNNPACK", flush=True)
    edge = to_edge_transform_and_lower(
        programs, partitioner=[XnnpackPartitioner()],
        constant_methods={"get_model_schema": load_and_validate_schema(model_dir / "schema.json")},
    )
    for name in programs:
        graph = edge.exported_program(name).graph
        delegate_calls = sum(str(node.target) == "executorch_call_delegate" for node in graph.nodes)
        print(f"{name}: {delegate_calls} XNNPACK delegate calls", flush=True)
    model.write_program(edge.to_executorch(), Path(out_dir) / variant["file"])
