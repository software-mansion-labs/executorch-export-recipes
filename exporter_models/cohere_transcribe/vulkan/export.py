"""Cohere Transcribe 2.0 nano with `encode` on the Vulkan backend.

Same methods and constants as the XNNPACK file (the task reads either). The encoder, the projector, the hoisted
cross-attention K/V and the alignment heads go to the GPU; the mel front-end stays on XNNPACK in fp32 (its power
spectrum overflows fp16), and `decode` is the XNNPACK one.

The variant's precision picks the encoder's weights (decode keeps the XNNPACK recipe either way):
  "8da4w"  the XNNPACK file's quantization (linears 8da4w g32, symmetric): ET-VK's linear_dq8ca_q4gsw.
  "fp16"   float linears, fp16 on the GPU.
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


class MelFrontEnd(nn.Module):
    """`Encode.features` as its own module, so the Vulkan partitioner can leave it out by class name."""

    def __init__(self, enc):
        super().__init__()
        self.enc = [enc]  # not a submodule: its weights belong to VkEncode

    def forward(self, audio):
        return self.enc[0].features(audio)


def export(config: dict, out_dir: str) -> str:
    from executorch.backends.vulkan.partitioner.vulkan_partitioner import VulkanPartitioner
    from executorch.backends.xnnpack.partition.xnnpack_partitioner import XnnpackPartitioner
    from executorch.exir import EdgeCompileConfig, ExecutorchBackendConfig, to_edge_transform_and_lower
    from executorch.exir.passes import MemoryPlanningPass
    from executorch.exir.passes.sym_shape_eval_pass import ConstraintBasedSymShapeEvalPass
    from torch.export import Dim
    from torch.export import export as texport

    ct = _load(_MODEL_DIR / "_cohere_transcribe.py", "cohere_transcribe_vulkan_model")
    xnn = _load(_MODEL_DIR / "xnnpack" / "export.py", "cohere_transcribe_vulkan_xnn")
    variant = config["variant"]
    proc, model = ct.load()
    ct.quantize(model, variant["quantize"], encoder="fp16" if variant["precision"] == "fp16" else "8da4w")
    enc, dec = ct.Encode(model, proc).eval(), ct.Decode(model).eval()
    vk_enc = ct.TimedEncode(model, enc, mel=MelFrontEnd(enc)).eval()
    block, s_max = ct.BLOCK, ct.SR * ct.MAX_SECONDS // ct.BLOCK
    blocks = Dim("blocks", min=2, max=s_max)
    with torch.no_grad():
        audio = torch.randn(block * 25)
        ep_enc = texport(vk_enc, (audio,), dynamic_shapes=({0: block * blocks},), strict=False)
        kv, ctc, _ = vk_enc(audio)
        ep_dec = texport(dec, (torch.tensor([[7]]), torch.tensor([0]), kv),
                         dynamic_shapes=(None, None, {2: Dim("S", min=2, max=s_max)}), strict=False)

    consts = xnn.constants(ct, model, variant, kv, ctc.shape[1])
    vulkan = VulkanPartitioner(compile_options={"require_dynamic_shapes": True, "force_fp16": True},
                               nn_module_blocklist={"MelFrontEnd"})
    edge = to_edge_transform_and_lower(
        {"encode": ep_enc, "decode": ep_dec},
        partitioner={"encode": [vulkan, XnnpackPartitioner()], "decode": [XnnpackPartitioner()]},
        compile_config=EdgeCompileConfig(_check_ir_validity=False),
        constant_methods=consts)
    program = edge.to_executorch(ExecutorchBackendConfig(
        memory_planning_pass=MemoryPlanningPass(alloc_graph_input=False),
        sym_shape_eval_pass=ConstraintBasedSymShapeEvalPass()))
    out_path = Path(out_dir) / variant["file"]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(program.buffer)
    return str(out_path)
