"""Cohere Transcribe 2.0 nano with `encode` on Qualcomm QNN (HTP), one .pte per Hexagon version.

Same methods, contract and constants as the XNNPACK file. `encode` is `TimedStaticEncode`: the mel front-end and the
masks run at the real length on XNNPACK, the encoder, the projector and the hoisted cross-attention K/V on the HTP
at a fixed 35 s window (padded and masked, so the real frames match the dynamic encoder), the padded tail is sliced
off, and the alignment heads run on XNNPACK at the real length, on the encoder blocks the HTP graph also returns.
`decode` is the XNNPACK one: a single-token step is latency-bound (Whisper: 13 ms on the HTP against 5.3 ms on
XNNPACK).
"""
import copy
import importlib.util
import logging
import os
import sys
from pathlib import Path

import torch

_MODEL_DIR = Path(__file__).resolve().parent.parent

# v69 (Snapdragon 8 Gen 1) is left out: its HTP has no 16-bit x 16-bit MatMul, which a16 attention needs.
_HEXAGON_SOC = {
    "v73": "SM8550",  # Snapdragon 8 Gen 2
    "v75": "SM8650",  # Snapdragon 8 Gen 3
    "v79": "SM8750",  # Snapdragon 8 Elite
    "v81": "SM8850",  # Snapdragon 8 Elite Gen 5
}


def _load(path: Path, name: str):
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    return sys.modules[name]


# precision -> (QuantDtype name, LPBQ block size for linear weights or None). fp16 is not quantized.
_QUANT = {
    "a16w8": ("use_16a8w", None),
    "a16w4": ("use_16a4w", None),
    "a16w4_block": ("use_16a4w_block", 64),
    "a8w8": ("use_8a8w", None),
    "a8w4": ("use_8a4w", None),
    "fp16a8w": ("use_fp16a8w", None),
}

# FLEURS configs for the 14 languages of the model's test clips. Calibration uses the validation split, the test
# clips come from the test split.
_FLEURS = ["ar_eg", "de_de", "el_gr", "en_us", "es_419", "fr_fr", "it_it", "ja_jp", "ko_kr", "nl_nl", "pl_pl",
           "pt_br", "vi_vn", "cmn_hans_cn"]


def calibration_audio(sr: int, max_samples: int, per_lang: int = 2) -> list:
    """`per_lang` FLEURS validation clips per language, spread over the length range (16 kHz mono f32)."""
    import io

    import pyarrow.parquet as pq
    import soundfile as sf
    from huggingface_hub import hf_hub_download

    out = []
    for lang in _FLEURS:
        path = hf_hub_download("google/fleurs", f"{lang}/validation/0000.parquet", repo_type="dataset",
                               revision="refs/convert/parquet")
        rows = pq.read_table(path, columns=["audio", "num_samples"]).to_pylist()
        rows = sorted((r for r in rows if r["num_samples"] <= max_samples), key=lambda r: r["num_samples"])
        for q in range(per_lang):
            r = rows[(len(rows) - 1) * (2 * q + 1) // (2 * per_lang)]
            a, rate = sf.read(io.BytesIO(r["audio"]["bytes"]), dtype="float32")
            assert rate == sr and a.ndim == 1, (lang, rate, a.shape)
            out.append(torch.from_numpy(a))
    return out


def _quantize_core(ct, model, st, soc: str, precision: str, example: torch.Tensor):
    """PT2E-quantize `st.core` (the static encoder, with the blocks the alignment heads read) for the HTP, calibrated
    on FLEURS. The front-end and the heads stay float."""
    from executorch.backends.qualcomm.export_utils import make_quantizer
    from executorch.backends.qualcomm.quantizer.quantizer import QuantDtype
    from torchao.quantization.pt2e.observer import MinMaxObserver
    from torchao.quantization.pt2e.quantize_pt2e import convert_pt2e, prepare_pt2e

    dtype, block = _QUANT[precision]
    core = ct._Core(st, ct.AlignHeads(model).taps).eval()
    x, stage = st.front(example)
    ep = torch.export.export(core, (x, *stage), strict=False)
    quantizer = make_quantizer(quant_dtype=getattr(QuantDtype, dtype), soc_model=soc, per_channel_linear=True,
                               act_observer=MinMaxObserver)
    if block:
        # HTP fails to compile a block-quantized FullyConnected that widens (out > in features), so the linears
        # go to Conv2d, as in Qualcomm's own LLM flow. The block map then names the converted convs.
        quantizer.set_convert_linear_to_conv2d(True)
        # The model's own convs keep their per-channel weights.
        own = {n.name for n in ep.graph.nodes}
        converted = quantizer.transform_for_annotation(copy.deepcopy(ep.module()))
        convs = [n.name for n in converted.graph.nodes
                 if n.target == torch.ops.aten.conv2d.default and n.name not in own]
        linears = sum(n.target == torch.ops.aten.linear.default for n in ep.graph.nodes)
        assert len(convs) == linears, f"{len(convs)} converted convs for {linears} linears"
        quantizer.set_block_size_map({name: (1, block, 1, 1) for name in convs})
    prepared = prepare_pt2e(ep.module(), quantizer)
    calib = calibration_audio(ct.SR, ct.SR * ct.MAX_SECONDS)
    for i, a in enumerate(calib):
        a = a[: a.shape[0] // ct.BLOCK * ct.BLOCK]
        x, stage = st.front(a)
        prepared(x, *stage)
        logging.info("calibrated %d/%d", i + 1, len(calib))
    return ct.TimedStaticEncode(model, st, convert_pt2e(prepared))  # a converted GraphModule refuses .eval()


def _soc_for(file_name: str) -> str:
    version = Path(file_name).stem.rsplit("_", 1)[-1]
    if version not in _HEXAGON_SOC:
        raise ValueError(f"variant file '{file_name}' must end in a Hexagon version {sorted(_HEXAGON_SOC)}")
    return _HEXAGON_SOC[version]


def export(config: dict, out_dir: str) -> str:
    if "QNN_SDK_ROOT" not in os.environ:
        raise RuntimeError("QNN_SDK_ROOT is not set: the QNN AOT compiler needs the Qualcomm AI Engine Direct SDK")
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
    from executorch.backends.xnnpack.partition.xnnpack_partitioner import XnnpackPartitioner
    from executorch.exir import ExecutorchBackendConfig, to_edge_transform_and_lower
    from executorch.exir.passes import MemoryPlanningPass
    from executorch.exir.passes.sym_shape_eval_pass import ConstraintBasedSymShapeEvalPass
    from torch.export import Dim
    from torch.export import export as texport

    ct = _load(_MODEL_DIR / "_cohere_transcribe.py", "cohere_transcribe_qnn_model")
    xnn = _load(_MODEL_DIR / "xnnpack" / "export.py", "cohere_transcribe_qnn_xnn")
    variant = config["variant"]
    soc = _soc_for(variant["file"])
    proc, model = ct.load()
    # The CTC head stays fp32 (46 MB): QNN's passes over `encode` cannot take its dynamic 8-bit quantization.
    ct.quantize(model, variant["quantize"], encoder="fp16", ctc_head=False)
    enc, dec = ct.Encode(model, proc).eval(), ct.Decode(model).eval()
    st = ct.StaticEncode(enc).eval()
    block, s_max = ct.BLOCK, ct.SR * ct.MAX_SECONDS // ct.BLOCK
    blocks = Dim("blocks", min=2, max=s_max)
    precision = variant["precision"]
    if precision != "fp16" and precision not in _QUANT:
        raise ValueError(f"unknown QNN precision '{precision}' (have fp16, {', '.join(_QUANT)})")
    with torch.no_grad():
        audio = torch.randn(block * 25)
        timed = (_quantize_core(ct, model, st, soc, precision, audio) if precision != "fp16"
                 else ct.TimedStaticEncode(model, st).eval())
        ep_enc = texport(timed, (audio,), dynamic_shapes=({0: block * blocks},), strict=False)
        kv = enc(audio)
        ep_dec = texport(dec, (torch.tensor([[7]]), torch.tensor([0]), kv),
                         dynamic_shapes=(None, None, {2: Dim("S", min=2, max=s_max)}), strict=False)
        ctc_vocab = timed(audio)[1].shape[1]
    consts = xnn.constants(ct, model, variant, kv, ctc_vocab)

    specs = generate_qnn_executorch_compiler_spec(
        soc_model=getattr(QcomChipset, soc), backend_options=generate_htp_compiler_spec(use_fp16=precision == "fp16"))
    pm = get_qnn_pass_manager_cls()()
    encode = pm.transform_for_export_pipeline(ep_enc)
    with QnnManagerContext({"encode": specs}):
        edge = to_edge_transform_and_lower(
            {"encode": encode, "decode": ep_dec},
            transform_passes={"encode": pm.get_to_edge_transform_passes(ep_enc, compiler_specs=specs), "decode": []},
            partitioner={"encode": [QnnPartitioner(specs), XnnpackPartitioner()], "decode": [XnnpackPartitioner()]},
            compile_config=qnn_edge_config(),
            constant_methods=consts)
    program = edge.to_executorch(ExecutorchBackendConfig(
        memory_planning_pass=MemoryPlanningPass(alloc_graph_input=False),
        # plan for the dynamic dims' upper bounds, not the 2 s example
        sym_shape_eval_pass=ConstraintBasedSymShapeEvalPass(),
        segment_alignment=get_qnn_context_binary_alignment()))
    out_path = Path(out_dir) / variant["file"]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(program.buffer)
    logging.info("wrote %s for %s", out_path, soc)
    return str(out_path)
