"""Export only the text trunk and decision head of LiquidAI/d1-omni-600M."""

import hashlib
import importlib.util
import json
import os
import shutil
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from safetensors import safe_open

from exporter.schema import load_and_validate_schema

ROOT = Path(__file__).resolve().parents[1]
REPO = "LiquidAI/d1-omni-600M"
REVISION = "02b55d7076f15129e59ab3f94783f32c4b088674"


def source(name: str) -> Path:
    if directory := os.getenv("D1_CHECKPOINT"):
        return Path(directory) / name

    return Path(hf_hub_download(REPO, name, revision=REVISION))


class TextDecision(torch.nn.Module):
    def __init__(self, encoder, cfg):
        super().__init__()
        self.encoder = encoder.Trunk(cfg["text_config"])
        self.head = encoder.DecisionHead(
            cfg["text_config"]["hidden_size"], cfg["head_layers"]
        )

    def forward(self, ids, valid, positions, active, question_type):
        # Text has no audio or vision prefix. The portable schema uses byte masks.
        pad = valid.bool()
        prefix = torch.zeros_like(question_type)

        tokens = self.encoder.embed_tokens(ids)
        hidden = self.encoder(tokens, pad, prefix)

        return self.head(hidden, pad, positions, active.bool(), question_type)


def load_model() -> TextDecision:
    # Only import the reviewed, pinned text implementation. No vision/audio dependencies.
    path = source("encoder.py")
    if (
        hashlib.sha256(path.read_bytes()).hexdigest()
        != "5f2e20319ee42a7367febf06c7653d7b3f9b28ef99a64cb9ec7739563dcfcffe"
    ):
        raise ValueError("Unexpected D1 encoder revision")

    spec = importlib.util.spec_from_file_location("d1_encoder", path)
    encoder = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(encoder)

    # Allocate only the tensors required by the text path.
    with torch.device("meta"):
        model = TextDecision(encoder, json.loads(source("config.json").read_text()))

    with safe_open(source("model.safetensors"), framework="pt") as weights:
        state = {key: weights.get_tensor(key) for key in model.state_dict()}
        model.load_state_dict(state, assign=True)

    return model.eval().float()


def export(config: dict, out_dir: str) -> str:
    from executorch.backends.xnnpack.partition.xnnpack_partitioner import (
        XnnpackPartitioner,
    )
    from executorch.exir import EdgeCompileConfig, to_edge_transform_and_lower

    schema = load_and_validate_schema(ROOT / "schema.json")
    model = load_model()

    if config["variant"]["quantized"]:
        from executorch.extension.llm.export.quantize import quantize_model_

        # Preserve the decision head in FP32.
        quantize_model_(model.encoder, qlinear_config="8da4w", qlinear_group_size=32)

    ids = torch.arange(64).unsqueeze(0)
    positions = torch.arange(32).unsqueeze(0)
    inputs = (
        ids,
        (ids >= 0).byte(),
        positions,
        (positions < 3).byte(),
        torch.zeros(1, dtype=torch.long),
    )
    length = torch.export.Dim("tokens", min=2, max=512)

    # Trace the decomposed attention path, restoring the caller's setting afterwards.
    fastpath = torch.backends.mha.get_fastpath_enabled()
    try:
        torch.backends.mha.set_fastpath_enabled(False)
        ep = torch.export.export(
            model,
            inputs,
            dynamic_shapes=({1: length}, {1: length}, {}, {}, {}),
            strict=True,
        )
    finally:
        torch.backends.mha.set_fastpath_enabled(fastpath)

    program = to_edge_transform_and_lower(
        {"forward": ep},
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
