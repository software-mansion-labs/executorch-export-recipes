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

ROOT = Path(__file__).resolve().parents[1]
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
MEDIA_SLOTS = 64
AUDIO_SLOTS = 25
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
        tokens = self.encoder.embed_tokens(ids)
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

    def __init__(self, cfg):
        super().__init__()
        vision = load_source("vision")
        self.vision = vision.Vision(
            cfg["vision_config"], cfg["projector_hidden_size"], HIDDEN_SIZE
        )

    def forward(self, pixels):
        # One 256x256 RGB crop matches the native 16x16 position grid.
        x = pixels.permute(0, 2, 3, 1)
        x = (
            x.reshape(1, 16, 16, 16, 16, 3)
            .permute(0, 1, 3, 2, 4, 5)
            .reshape(1, 256, 768)
        )
        tower = self.vision.tower
        h = (
            tower.embeddings.patch_embedding(x)
            + tower.embeddings.position_embedding.weight[None]
        )
        for layer in tower.encoder.layers:
            h = layer(h, None)
        h = tower.post_layernorm(h)
        return self.vision.projector(h.reshape(1, 16, 16, 768))


class Speech(nn.Module):
    """Compute log-mel features and pad FastConformer output for the shared prefix."""

    def __init__(self, cfg):
        super().__init__()
        audio = load_source("audio")
        self.audio = audio.Audio(cfg["audio_config"], HIDDEN_SIZE)

        # Express a 512-point real FFT as a convolution for XNNPACK.
        window = F.pad(torch.hann_window(400, periodic=False), (56, 56))
        basis = torch.fft.rfft(torch.eye(512)).T * window
        self.register_buffer(
            "kernel", torch.cat((basis.real, basis.imag))[:, None, :].contiguous()
        )
        self.register_buffer("bank", torch.from_numpy(audio.slaney_filterbank())[None])

    def forward(self, wave):
        x = torch.cat([wave[:, :1], wave[:, 1:] - 0.97 * wave[:, :-1]], 1)
        real, imag = F.conv1d(x[:, None], self.kernel, stride=160, padding=256).chunk(
            2, dim=1
        )
        power = real.square() + imag.square()

        # The centered transform yields 201 frames. D1 normalizes the first
        # 200, then pads one frame before running the audio encoder.
        mel = torch.log(self.bank @ power[:, :, :200] + 2**-24)
        centered = mel - mel.mean(-1, keepdim=True)
        std = torch.sqrt(centered.square().sum(-1, keepdim=True) / 199)
        norm = F.pad(centered / (std + 1e-5), (0, 1))
        hidden, _ = self.audio.encoder(norm, torch.tensor([200]))
        embeddings = self.audio.residual(self.audio.adapter(hidden[:, :AUDIO_SLOTS]))
        return F.pad(embeddings, (0, 0, 0, MEDIA_SLOTS - AUDIO_SLOTS))


def trace_methods(quantized):
    """Trace three entry points into a single mandatory multimodal program."""
    cfg = json.loads(source("config.json").read_text())
    with torch.device("meta"):
        decision = Decision(cfg)

    image = Image(cfg)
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

    if quantized:
        from executorch.extension.llm.export.quantize import quantize_model_

        # Keep vision in FP32. Quantizing the projector and tower changed color decisions.
        for module in (decision.encoder, speech.audio):
            quantize_model_(module, qlinear_config="8da4w", qlinear_group_size=32)

    ids = torch.arange(96).unsqueeze(0)
    positions = torch.arange(32).unsqueeze(0) + MEDIA_SLOTS
    inputs = (
        ids,
        (ids >= 0).byte(),
        positions,
        (positions < MEDIA_SLOTS + 3).byte(),
        torch.zeros(1, dtype=torch.long),
        torch.zeros(1, MEDIA_SLOTS, HIDDEN_SIZE),
        torch.tensor([MEDIA_SLOTS]),
    )
    length = torch.export.Dim("tokens", min=2, max=512)
    shapes = ({1: length}, {1: length}, {}, {}, {}, {}, {})
    pixels = torch.zeros(1, 3, 256, 256)
    wave = torch.zeros(1, 32000)

    return {
        "forward": torch.export.export(
            decision, inputs, dynamic_shapes=shapes, strict=True
        ),
        "encode_vision": torch.export.export(image, (pixels,), strict=True),
        "encode_audio": torch.export.export(speech, (wave,), strict=True),
    }


def export(config: dict, out_dir: str) -> str:
    from executorch.backends.xnnpack.partition.xnnpack_partitioner import (
        XnnpackPartitioner,
    )
    from executorch.exir import EdgeCompileConfig, to_edge_transform_and_lower

    schema = load_and_validate_schema(ROOT / "schema.json")

    fastpath = torch.backends.mha.get_fastpath_enabled()
    try:
        torch.backends.mha.set_fastpath_enabled(False)
        methods = trace_methods(config["variant"]["quantized"])
    finally:
        torch.backends.mha.set_fastpath_enabled(fastpath)

    program = to_edge_transform_and_lower(
        methods,
        partitioner=[XnnpackPartitioner()],
        compile_config=EdgeCompileConfig(_check_ir_validity=False),
        constant_methods={"get_model_schema": schema},
    ).to_executorch()

    out = Path(out_dir) / config["variant"]["file"]
    out.parent.mkdir(parents=True, exist_ok=True)

    with out.open("wb") as file:
        program.write_to_file(file)

    shutil.copyfile(source("tokenizer.json"), out.parent / "tokenizer.json")
    return str(out)
