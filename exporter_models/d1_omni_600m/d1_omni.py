"""Export the multimodal decision pipeline for LiquidAI/d1-omni-600M."""

import hashlib
import importlib.util
import json
import os
import shutil
from pathlib import Path

import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from safetensors import safe_open
from torch import nn

from exporter.schema import load_and_validate_schema

ROOT = Path(__file__).resolve().parent
REPO = "LiquidAI/d1-omni-600M"
REVISION = "02b55d7076f15129e59ab3f94783f32c4b088674"


def source(name: str) -> Path:
    if directory := os.getenv("D1_CHECKPOINT"):
        return Path(directory) / name

    return Path(hf_hub_download(REPO, name, revision=REVISION))


SOURCE_HASHES = {
    "encoder": "5f2e20319ee42a7367febf06c7653d7b3f9b28ef99a64cb9ec7739563dcfcffe",
    "vision": "43ad71029f82e20fd26b97574627773d47639d7a3742c8b04fe5bf55f41c4c28",
    "audio": "c5ff09d52d6a079e79d0505c89dbd0582ba2bc9abf2b26595d8d5b1d0c347bdf",
}
MEDIA_SLOTS = 375
SAMPLES_PER_SLOT = 1280
FRAME_HOP = 160
MAX_SEQUENCE = 512 + MEDIA_SLOTS
HIDDEN_SIZE = 1024


def load_source(name):
    """Check each pinned upstream implementation before importing it."""
    path = source(name + ".py")
    if hashlib.sha256(path.read_bytes()).hexdigest() != SOURCE_HASHES[name]:
        raise ValueError(f"Unexpected D1 {name} revision")
    spec = importlib.util.spec_from_file_location(f"d1_{name}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Decision(nn.Module):
    """Replace prefix placeholders with embeddings before scoring text markers."""

    def __init__(self, cfg):
        super().__init__()
        encoder = load_source("encoder")
        self.encoder = encoder.Trunk(cfg["text_config"])
        self.head = encoder.DecisionHead(HIDDEN_SIZE, cfg["head_layers"])

    def forward(self, ids, valid, positions, active, question_type, media, prefix):
        tokens = self.encoder.embed_tokens(ids).float()
        index = torch.arange(ids.shape[1], device=ids.device)
        is_text = index[None, :] >= prefix[:, None]
        features = media.index_select(1, index.clamp(max=MEDIA_SLOTS - 1))
        h = torch.where(is_text[:, :, None], tokens, features)
        hidden = self.encoder(h, valid.bool(), prefix)
        return self.head(
            hidden, valid.bool() & is_text, positions, active.bool(), question_type
        )


class Image(nn.Module):
    """Project one normalized CHW image to the backbone's media slots."""

    def __init__(self, cfg, *, qnn=False):
        super().__init__()
        self.qnn = qnn
        vision = load_source("vision")
        self.vision = vision.Vision(
            cfg["vision_config"], cfg["projector_hidden_size"], HIDDEN_SIZE
        )

    def forward(self, pixels):
        # One 256x256 RGB crop matches the native 16x16 position grid.
        x = pixels.permute(0, 2, 3, 1)
        if self.qnn:
            # HTP rejects rank-six views. Fold each 16-pixel RGB row into 48 values.
            x = x.reshape(16, 16, 16, 48).permute(0, 2, 1, 3)
        else:
            x = x.reshape(1, 16, 16, 16, 16, 3).permute(0, 1, 3, 2, 4, 5)
        x = x.reshape(1, 256, 768)
        tower = self.vision.tower
        h = (
            tower.embeddings.patch_embedding(x)
            + tower.embeddings.position_embedding.weight[None]
        )
        for layer in tower.encoder.layers:
            h = layer(h, None)
        h = tower.post_layernorm(h)
        features = self.vision.projector(h.reshape(1, 16, 16, 768))
        return F.pad(features, (0, 0, 0, MEDIA_SLOTS - features.shape[1]))


def vision_attention(layer, hidden_states, attention_mask=None, **kwargs):
    """Fixed 256-patch crops have no padding or masked attention scores."""
    batch, patches, width = hidden_states.shape
    shape = (batch, patches, layer.num_heads, layer.head_dim)
    query = layer.q_proj(hidden_states).view(shape).transpose(1, 2)
    key = layer.k_proj(hidden_states).view(shape).transpose(1, 2)
    value = layer.v_proj(hidden_states).view(shape).transpose(1, 2)

    weights = (query @ key.transpose(-1, -2)).softmax(-1)
    output = (weights @ value).transpose(1, 2).reshape(batch, patches, width)
    return layer.out_proj(output), None


@torch.no_grad()
def prepare_vulkan_attention(image):
    # EXPORT PATCH: decomposed SDPA emits an unserializable -Infinity and
    # scalar multiplies that split every layer across GPU and CPU.
    for layer in image.vision.tower.encoder.layers:
        attention = layer.self_attn
        attention.q_proj.weight.mul_(attention.scale)
        attention.q_proj.bias.mul_(attention.scale)
        attention.forward = vision_attention.__get__(attention)


def relative_attention(layer, x, pos_emb, mask):
    """Gather relative logits directly so the export can vary the sequence length."""
    batch, length, _ = x.shape
    shape = (batch, length, layer.h, layer.d_k)
    query = layer.linear_q(x).view(shape)
    key = layer.linear_k(x).view(shape).transpose(1, 2)
    value = layer.linear_v(x).view(shape).transpose(1, 2)
    positions = (
        layer.linear_pos(pos_emb).view(1, -1, layer.h, layer.d_k).transpose(1, 2)
    )

    content = (query + layer.pos_bias_u).transpose(1, 2) @ key.transpose(-2, -1)
    relative = (query + layer.pos_bias_v).transpose(1, 2) @ positions.transpose(-2, -1)
    idx = torch.arange(length)
    offsets = length - 1 - idx[:, None] + idx[None, :]
    shifted = relative.gather(-1, offsets.expand_as(content))

    scores = (content + shifted) / (layer.d_k**0.5)
    scores = scores.masked_fill(mask[:, None], -10000.0)
    weights = scores.softmax(-1).masked_fill(mask[:, None], 0.0)
    return layer.linear_out(
        (weights @ value).transpose(1, 2).reshape(batch, length, -1)
    )


class Speech(nn.Module):
    """Compute log-mel features and pad FastConformer output for the shared prefix."""

    def __init__(self, cfg):
        super().__init__()
        audio = load_source("audio")
        self.audio = audio.Audio(cfg["audio_config"], HIDDEN_SIZE)
        audio.RelPositionAttention.forward = relative_attention

        # Express a 512-point real FFT as a convolution for XNNPACK.
        window = F.pad(torch.hann_window(400, periodic=False), (56, 56))
        basis = torch.fft.rfft(torch.eye(512)).T * window
        self.register_buffer(
            "kernel", torch.cat((basis.real, basis.imag))[:, None, :].contiguous()
        )
        self.register_buffer("bank", torch.from_numpy(audio.slaney_filterbank())[None])

        positions = self.audio.encoder.pos_emb(MEDIA_SLOTS, "cpu")
        self.register_buffer("positions", positions, persistent=False)

    def forward(self, blocks, sample_count):
        wave = blocks.flatten(1)
        frames = sample_count // FRAME_HOP

        # Do not let the pre-emphasis filter turn the first padded sample into a spike.
        x = torch.cat([wave[:, :1], wave[:, 1:] - 0.97 * wave[:, :-1]], 1)
        x = x.masked_fill(
            torch.arange(wave.shape[1])[None] >= sample_count[:, None], 0.0
        )
        real, imag = F.conv1d(
            x[:, None], self.kernel, stride=FRAME_HOP, padding=256
        ).chunk(2, dim=1)
        power = real.square() + imag.square()
        mel = torch.log(self.bank @ power[:, :, :-1] + 2**-24)

        # Only the original samples contribute to per-channel statistics.
        invalid = torch.arange(mel.shape[-1])[None, None] >= frames[:, None, None]
        count = frames.float()[:, None, None]
        mean = mel.masked_fill(invalid, 0.0).sum(-1, keepdim=True) / count
        centered = (mel - mean).masked_fill(invalid, 0.0)
        std = torch.sqrt(centered.square().sum(-1, keepdim=True) / (count - 1))
        norm = centered / (std + 1e-5)

        encoder = self.audio.encoder
        hidden, lengths = encoder.pre_encode(norm.transpose(1, 2), frames)
        t = hidden.shape[1]
        valid = torch.arange(t)[None] < lengths[:, None]
        mask = ~(valid[:, None, :] & valid[:, :, None])
        positions = self.positions[:, MEDIA_SLOTS - t : MEDIA_SLOTS + t - 1]
        for layer in encoder.layers:
            hidden = layer(hidden, positions, mask, ~valid)

        features = self.audio.residual(self.audio.adapter(hidden))
        padding = features.new_zeros(1, MEDIA_SLOTS, HIDDEN_SIZE)
        return torch.cat([features, padding], dim=1)[:, :MEDIA_SLOTS]


def cached_rope(layer, length, x):
    return layer.cos_table[:, :, :length], layer.sin_table[:, :, :length]


def score_markers(layer, h, pad, marker_pos, marker_mask, qtype):
    h = h + layer.type_emb(qtype)[:, None, :]
    for block in layer.head.layers:
        h = block(h, src_key_padding_mask=~pad)

    # A single request can select the marker rows without a batch gather.
    features = h.index_select(1, marker_pos[0])
    return layer.scorer(features).squeeze(-1).float().masked_fill(~marker_mask, -1e4)


def prepare_mlx(decision):
    # EXPORT PATCH: avoid CPU boundaries for aten.pow.Scalar and aten.gather.
    encoder = decision.encoder
    cos, sin = encoder.rope(MAX_SEQUENCE, torch.empty(0))
    encoder.register_buffer("cos_table", cos)
    encoder.register_buffer("sin_table", sin)
    encoder.rope = cached_rope.__get__(encoder)
    decision.head.forward = score_markers.__get__(decision.head)


def trace_methods(precision, backend):
    """Trace three entry points into a single mandatory multimodal program."""
    fastpath = torch.backends.mha.get_fastpath_enabled()
    try:
        torch.backends.mha.set_fastpath_enabled(False)
        return _trace_methods(precision, backend)
    finally:
        torch.backends.mha.set_fastpath_enabled(fastpath)


def _trace_methods(precision, backend):
    cfg = json.loads(source("config.json").read_text())
    with torch.device("meta"):
        decision = Decision(cfg)

    image = Image(cfg, qnn=backend == "qnn")
    speech = Speech(cfg)
    with safe_open(source("model.safetensors"), framework="pt") as weights:
        for model in (decision, image, speech):
            state = model.state_dict()
            for name in state:
                if name in ("kernel", "bank"):
                    continue
                key = name.replace("tower.", "tower.vision_model.")
                state[name] = weights.get_tensor(key)
            model.load_state_dict(state, assign=True)
            model.eval().float()

    if precision == "8da8w_fp16_embedding":
        # Cast only the selected tokens back to FP32, keeping the 65k-row table in FP16.
        decision.encoder.embed_tokens.half()
        precision = "8da8w"

    if backend == "vulkan":
        prepare_vulkan_attention(image)

    if precision != "fp32":
        from executorch.extension.llm.export.quantize import quantize_model_

        if backend == "mlx":
            prepare_mlx(decision)
            quantize_model_(
                decision.encoder,
                qlinear_config="8w",
                qlinear_group_size=64,
                qembedding_config="8w",
                qembedding_group_size=64,
            )
            quantize_model_(speech.audio, qlinear_config="8da8w")
        else:
            for module in (decision.encoder, speech.audio):
                quantize_model_(module, qlinear_config=precision)

    ids = torch.arange(96).unsqueeze(0)
    positions = torch.arange(32).unsqueeze(0) + 64
    inputs = (
        ids,
        (ids >= 0).byte(),
        positions,
        (positions < 67).byte(),
        torch.zeros(1, dtype=torch.long),
        torch.zeros(1, MEDIA_SLOTS, HIDDEN_SIZE),
        torch.tensor([64]),
    )
    length = torch.export.Dim("tokens", min=2, max=MAX_SEQUENCE)
    shapes = ({1: length}, {1: length}, {}, {}, {}, {}, {})
    pixels = torch.zeros(1, 3, 256, 256)
    # With the QNN toolchain a 25-slot trace caps the audio allocation at 40
    # slots. A 24-second example preserves the full 375-slot dynamic range.
    slots = 300 if backend == "qnn" else 25
    blocks = torch.zeros(1, slots, SAMPLES_PER_SLOT)
    audio_length = torch.export.Dim("audio_slots", min=7, max=MEDIA_SLOTS)

    return {
        "forward": torch.export.export(
            decision, inputs, dynamic_shapes=shapes, strict=True
        ),
        "encode_vision": torch.export.export(image, (pixels,), strict=True),
        "encode_audio": torch.export.export(
            speech,
            (blocks, torch.tensor([slots * SAMPLES_PER_SLOT])),
            dynamic_shapes=({1: audio_length}, {}),
            strict=True,
        ),
    }


def vision_partitioner(backend):
    if backend in ("coreml", "mlx"):
        import coremltools as ct
        from executorch.backends.apple.coreml.compiler import CoreMLBackend
        from executorch.backends.apple.coreml.partition import CoreMLPartitioner

        specs = CoreMLBackend.generate_compile_specs(
            minimum_deployment_target=ct.target.iOS18,
            compute_precision=ct.precision.FLOAT16,
        )
        return CoreMLPartitioner(compile_specs=specs)

    if backend == "vulkan":
        from executorch.backends.vulkan.partitioner.vulkan_partitioner import (
            VulkanPartitioner,
        )

        return VulkanPartitioner(
            compile_options={
                "force_fp16": True,
                "texture_limits": (2048, 2048, 2048),
            }
        )

    raise ValueError(f"Unknown vision backend: {backend}")


def build(backend: str, config: dict, out_dir: str) -> str:
    from executorch.backends.xnnpack.partition.xnnpack_partitioner import (
        XnnpackPartitioner,
    )
    from executorch.exir import EdgeCompileConfig, to_edge_transform_and_lower

    schema = load_and_validate_schema(ROOT / "schema.json")

    methods = trace_methods(config["variant"]["precision"], backend)

    partitions = {name: [XnnpackPartitioner()] for name in methods}
    if backend != "xnnpack":
        partitions["encode_vision"] = [vision_partitioner(backend)]

    passes = {}
    if backend == "mlx":
        from executorch.backends.mlx import MLXPartitioner
        from executorch.backends.mlx.passes import get_default_passes

        from exporter.backends import require_mlx_runtime_fork

        require_mlx_runtime_fork()
        partitions["forward"] = [MLXPartitioner()]
        passes["forward"] = get_default_passes()

    program = to_edge_transform_and_lower(
        methods,
        partitioner=partitions,
        transform_passes=passes,
        compile_config=EdgeCompileConfig(
            _check_ir_validity=False, _skip_dim_order=backend == "mlx"
        ),
        constant_methods={"get_model_schema": schema},
    ).to_executorch()

    return write_program(program, config, out_dir)


def write_program(program, config: dict, out_dir: str) -> str:
    out = Path(out_dir) / config["variant"]["file"]
    out.parent.mkdir(parents=True, exist_ok=True)

    with out.open("wb") as file:
        program.write_to_file(file)

    shutil.copyfile(source("tokenizer.json"), out.parent / "tokenizer.json")
    return str(out)
