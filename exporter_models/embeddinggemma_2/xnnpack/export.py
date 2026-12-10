import sys
from pathlib import Path


def export(config: dict, out_dir: str) -> None:
    from executorch.backends.xnnpack.partition.xnnpack_partitioner import XnnpackPartitioner
    from executorch.exir import to_edge_transform_and_lower
    from exporter.schema import load_and_validate_schema

    model_dir = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(model_dir))
    try:
        from _model import capture, write_program
        from _quant import quantize_8da4w
    finally:
        sys.path.pop(0)
    variant = config["variant"]
    if variant["precision"] != "8da4w" or not variant["quantized"]:
        raise ValueError("EmbeddingGemma 2 XNNPACK requires the 8da4w variant")

    schema = load_and_validate_schema(model_dir / "schema.json")

    def lower_and_write(programs, filename):
        print("Lowering XNNPACK", flush=True)
        edge = to_edge_transform_and_lower(
            programs, partitioner=[XnnpackPartitioner()],
            constant_methods={"get_model_schema": schema} if "forward" in programs else None,
        )
        for name in programs:
            graph = edge.exported_program(name).graph
            delegate_calls = sum(str(node.target) == "executorch_call_delegate" for node in graph.nodes)
            print(f"{name}: {delegate_calls} XNNPACK delegate calls", flush=True)
        write_program(edge.to_executorch(), Path(out_dir) / filename)

    components = variant.get("components")
    if components is None:
        lower_and_write(dict(capture(variant, prepare=quantize_8da4w)), variant["file"])
    else:
        if components.keys() != variant["methods"].keys() or len(set(components.values())) != len(components):
            raise ValueError("Split export requires a distinct component file per method")
        for name, program in capture(variant, prepare=quantize_8da4w):
            lower_and_write({name: program}, components[name])
