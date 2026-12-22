"""Export D1 Omni with FP16 vision on Qualcomm HTP and 8da8w on XNNPACK."""

import sys
from pathlib import Path

_HEXAGON_SOC = {
    "v69": "SM8450",
    "v73": "SM8550",
    "v75": "SM8650",
    "v79": "SM8750",
    "v81": "SM8850",
}


def _soc_for(filename: str) -> str:
    version = Path(filename).stem.rsplit("_", 1)[-1]
    if version not in _HEXAGON_SOC:
        raise ValueError(f"Unknown Hexagon version in {filename!r}")
    return _HEXAGON_SOC[version]


def export(config: dict, out_dir: str) -> str:
    model_dir = str(Path(__file__).resolve().parent.parent)
    if model_dir not in sys.path:
        sys.path.insert(0, model_dir)

    from d1_omni import ROOT, trace_methods, write_program
    from executorch.backends.qualcomm.partition.qnn_partitioner import QnnPartitioner
    from executorch.backends.qualcomm.serialization.qc_schema import QcomChipset
    from executorch.backends.qualcomm.utils.utils import (
        QnnManagerContext,
        generate_htp_compiler_spec,
        generate_qnn_executorch_compiler_spec,
        get_qnn_context_binary_alignment,
        get_qnn_pass_manager_cls,
        qnn_edge_config,
    )
    from executorch.backends.xnnpack.partition.xnnpack_partitioner import (
        XnnpackPartitioner,
    )
    from executorch.exir import ExecutorchBackendConfig, to_edge_transform_and_lower
    from executorch.exir.passes import MemoryPlanningPass

    from exporter.schema import load_and_validate_schema

    variant = config["variant"]
    soc = _soc_for(variant["file"])
    specs = generate_qnn_executorch_compiler_spec(
        soc_model=getattr(QcomChipset, soc),
        backend_options=generate_htp_compiler_spec(use_fp16=True),
    )

    schema = load_and_validate_schema(ROOT / "schema.json")
    methods = trace_methods(variant["precision"], "qnn")
    vision = methods["encode_vision"]
    manager = get_qnn_pass_manager_cls()()
    methods["encode_vision"] = manager.transform_for_export_pipeline(vision)

    with QnnManagerContext({"encode_vision": specs}):
        edge = to_edge_transform_and_lower(
            methods,
            transform_passes={
                "encode_vision": manager.get_to_edge_transform_passes(
                    vision, compiler_specs=specs
                ),
                "encode_audio": [],
                "forward": [],
            },
            partitioner={
                "encode_vision": [QnnPartitioner(specs)],
                "encode_audio": [XnnpackPartitioner()],
                "forward": [XnnpackPartitioner()],
            },
            compile_config=qnn_edge_config(),
            constant_methods={"get_model_schema": schema},
        )

    program = edge.to_executorch(
        config=ExecutorchBackendConfig(
            memory_planning_pass=MemoryPlanningPass(
                alloc_graph_input=True, alloc_graph_output=True
            ),
            segment_alignment=get_qnn_context_binary_alignment(),
        )
    )
    return write_program(program, config, out_dir)
