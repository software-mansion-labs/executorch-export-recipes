"""Cohere Transcribe 2.0 nano with `encode` on MLX (Apple GPU), `decode` on XNNPACK.

Same contract and constants as the XNNPACK file. MLX takes dynamic shapes, so `encode` is the plain `TimedEncode`: the
mel front-end in fp32, then the encoder, the projector and the hoisted cross-attention K/V in fp16 with 4-bit (group 32)
linears, the CTC head in fp16 with 8-bit weights, the boundary head in fp32, every output fp32. `decode` is the
XNNPACK one.
"""
import importlib.util
import sys
from pathlib import Path

import torch
from torch import nn

_MODEL_DIR = Path(__file__).resolve().parent.parent


def _load(path: Path, name: str):
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    return sys.modules[name]


def export(config: dict, out_dir: str) -> str:
    from executorch.backends.mlx.partitioner import MLXPartitioner
    from executorch.backends.mlx.passes import get_default_passes
    from executorch.backends.xnnpack.partition.xnnpack_partitioner import XnnpackPartitioner
    from executorch.exir import EdgeCompileConfig, ExecutorchBackendConfig, to_edge_transform_and_lower
    from executorch.exir.passes import MemoryPlanningPass
    from executorch.exir.passes.sym_shape_eval_pass import ConstraintBasedSymShapeEvalPass
    from executorch.extension.llm.export.quantize import quantize_model_
    from torch.export import Dim
    from torch.export import export as texport

    ct = _load(_MODEL_DIR / "_cohere_transcribe.py", "cohere_transcribe_mlx_model")
    xnn = _load(_MODEL_DIR / "xnnpack" / "export.py", "cohere_transcribe_mlx_xnn")
    variant = config["variant"]
    proc, model = ct.load()
    # MLX has no dynamic activation quantization: the CTC head gets 8-bit weights below instead.
    ct.quantize(model, variant["quantize"], encoder="fp16", ctc_head=False)
    enc, dec = ct.Encode(model, proc).eval(), ct.Decode(model).eval()
    block, s_max = ct.BLOCK, ct.SR * ct.MAX_SECONDS // ct.BLOCK
    with torch.no_grad():
        audio = torch.randn(block * 25)
        kv = enc(audio)                                                     # fp32 reference shapes
    dtype = torch.float16
    encode_side = [model.model.encoder, model.model.multi_modal_projector] + [
        l.encoder_attn for l in model.model.decoder.layers]
    for m in encode_side:
        attn_only = isinstance(m, type(model.model.decoder.layers[0].encoder_attn))
        if attn_only:
            for name in ("k_proj", "v_proj", "k_norm"):
                getattr(m, name).to(dtype)
                if name != "k_norm" and variant["precision"] == "4w":
                    quantize_model_(nn.Sequential(getattr(m, name)), qlinear_config="4w", qlinear_group_size=32)
        else:
            m.to(dtype)
            if variant["precision"] == "4w":
                quantize_model_(m, qlinear_config="4w", qlinear_group_size=32)
    ctc_head = model.alignment_head.word_timestamp_head.to(dtype)
    quantize_model_(ctc_head, qlinear_config="8w")
    timed = ct.TimedEncode(model, enc, dtype, ctc_dtype=dtype).eval()
    blocks = Dim("blocks", min=2, max=s_max)
    with torch.no_grad():
        ep_enc = texport(timed, (audio,), dynamic_shapes=({0: block * blocks},), strict=False)
        ep_dec = texport(dec, (torch.tensor([[7]]), torch.tensor([0]), kv),
                         dynamic_shapes=(None, None, {2: Dim("S", min=2, max=s_max)}), strict=False)
        ctc_vocab = timed(audio)[1].shape[1]
    consts = xnn.constants(ct, model, variant, kv, ctc_vocab)
    edge = to_edge_transform_and_lower(
        {"encode": ep_enc, "decode": ep_dec},
        partitioner={"encode": [MLXPartitioner(), XnnpackPartitioner()], "decode": [XnnpackPartitioner()]},
        transform_passes={"encode": get_default_passes(), "decode": []},
        compile_config=EdgeCompileConfig(_check_ir_validity=False),
        constant_methods=consts)
    program = edge.to_executorch(ExecutorchBackendConfig(
        extract_delegate_segments=True,
        memory_planning_pass=MemoryPlanningPass(alloc_graph_input=False),
        sym_shape_eval_pass=ConstraintBasedSymShapeEvalPass()))
    out_path = Path(out_dir) / variant["file"]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(program.buffer)
    return str(out_path)
