import contextlib
import importlib.util
import sys
from pathlib import Path

import torch

from exporter.schema import load_and_validate_schema

_HERE = Path(__file__).resolve().parent
_MODEL_DIR = _HERE.parent


def _load_custom_whisper():
    pkg_init = _MODEL_DIR / "_custom_whisper" / "__init__.py"
    spec = importlib.util.spec_from_file_location(
        "whisper_xnnpack_custom_whisper", pkg_init,
        submodule_search_locations=[str(_MODEL_DIR / "_custom_whisper")],
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules["whisper_xnnpack_custom_whisper"] = mod
    spec.loader.exec_module(mod)
    return mod


@contextlib.contextmanager
def _set_default_tensor_type(dtype: torch.dtype):
    torch.set_default_dtype(dtype)
    try:
        yield
    finally:
        torch.set_default_dtype(torch.float)


_DEFAULT_SCHEME = "8da4w-g64"


def _parse_quantize(spec: str | None) -> dict:
    if not spec:
        return {"enc": _DEFAULT_SCHEME, "dec": _DEFAULT_SCHEME}
    if ":" not in spec:
        return {"enc": spec, "dec": spec}
    recipe = {"enc": "none", "dec": "none"}
    for item in spec.split(","):
        part, scheme = item.strip().split(":")
        if part not in recipe:
            raise ValueError(f"unknown quantize part '{part}' in '{spec}' (use enc/dec)")
        recipe[part] = scheme
    return recipe


def _body_linear(module, fqn: str) -> bool:
    return isinstance(module, torch.nn.Linear) and fqn != "projection"


def _quant_config(scheme: str):
    if scheme == "none":
        return None
    from torchao.quantization import MappingType
    from torchao.quantization.granularity import PerAxis, PerGroup
    from torchao.quantization.quant_api import Int8DynamicActivationIntxWeightConfig

    act_w, _, gran = scheme.partition("-")
    dtypes = {"8da4w": torch.int4, "8da8w": torch.int8}
    if act_w not in dtypes:
        raise ValueError(f"unknown quantize scheme '{scheme}'")
    if gran == "pc":
        granularity = PerAxis(0)
    elif gran.startswith("g") and gran[1:].isdigit():
        granularity = PerGroup(int(gran[1:]))
    else:
        raise ValueError(f"unknown granularity in quantize scheme '{scheme}'")
    return Int8DynamicActivationIntxWeightConfig(
        weight_dtype=dtypes[act_w],
        weight_granularity=granularity,
        weight_mapping_type=MappingType.SYMMETRIC,
    )


def export(config: dict, out_dir: str) -> str:
    from executorch.backends.xnnpack.partition.xnnpack_partitioner import XnnpackPartitioner
    from executorch.backends.transforms.addmm_mm_to_linear import AddmmToLinearTransform
    from executorch.exir import to_edge_transform_and_lower, EdgeCompileConfig
    from torch.export import Dim
    from transformers import AutoProcessor

    cw = _load_custom_whisper()
    preprocessor_mod = importlib.import_module("whisper_xnnpack_custom_whisper.preprocessor")
    ProcessorTorchModule = preprocessor_mod.ProcessorTorchModule

    class WhisperPositionalEmbedding(torch.nn.Module):
        def __init__(self, pretrained_weight: torch.Tensor):
            super().__init__()
            self.weight = torch.nn.Parameter(pretrained_weight.clone().detach())

        def forward(self, input_ids, past_key_values_length=0, position_ids=None):
            if position_ids is None:
                return self.weight[
                    past_key_values_length : past_key_values_length + input_ids.shape[1]
                ]
            else:
                return self.weight[position_ids]

    class EncoderWrapper(torch.nn.Module):
        def __init__(self, preprocessor, encoder):
            super().__init__()
            self._preprocessor = preprocessor
            self._encoder = encoder

        def forward(self, waveform: torch.Tensor) -> torch.Tensor:
            log_mel = self._preprocessor(waveform)
            return self._encoder(log_mel.unsqueeze(0))

    class DecoderWrapper(torch.nn.Module):
        """``TextDecoder.forward`` with the tied logit head as its own Linear.

        Whisper reads logits off the token-embedding table. Exported as a matmul
        against that table, the table lands in the file twice in fp32: once for
        the lookup and once inside the XNNPACK delegate. Untying them lets each
        copy be quantized on its own terms.
        """

        def __init__(self, decoder):
            super().__init__()
            self.decoder = decoder
            weight = decoder.token_embedding.weight.detach()
            self.projection = torch.nn.Linear(weight.shape[1], weight.shape[0], bias=False)
            with torch.no_grad():
                self.projection.weight.copy_(weight)

        def forward(self, tokens: torch.LongTensor, positions: torch.LongTensor, encodings: torch.FloatTensor):
            decoder = self.decoder
            x = decoder.token_embedding(tokens) + decoder.positional_embedding[positions]
            x = x.to(encodings.dtype)
            for block in decoder.blocks:
                x = block(x, positions, xa=encodings, mask=decoder.mask)
            return self.projection(decoder.ln(x)).float()

    size = config.get("size") or "tiny"
    torch_dtype = torch.float32

    with _set_default_tensor_type(torch_dtype):
        model = cw.load_model(size)
        model.eval()

        encoder = model.encoder
        encoder.disable_sdpa()

        decoder = model.decoder
        if hasattr(decoder, "embed_positions"):
            decoder.embed_positions = WhisperPositionalEmbedding(
                decoder.embed_positions.weight
            )

        hf_preprocessor = AutoProcessor.from_pretrained(f"openai/whisper-{size}")
        preprocessor = ProcessorTorchModule(hf_preprocessor)
        preprocessor.eval()

        encoder_wrapper = EncoderWrapper(preprocessor, encoder)
        decoder_wrapper = DecoderWrapper(decoder)

        if config["variant"]["quantized"]:
            from torchao.quantization import quantize_

            # `quantize` picks a scheme per half: "enc:<s>,dec:<s>", or one <s> for
            # both. <s> = "none" | "8da4w-g<N>" | "8da8w-pc" | "8da8w-g<N>".
            # Unset keeps the original recipe: 8da4w, PerGroup(64), both halves.
            recipe = _parse_quantize(config["variant"].get("quantize"))
            for part, module in (("enc", encoder_wrapper), ("dec", decoder_wrapper)):
                qcfg = _quant_config(recipe[part])
                if qcfg is not None:
                    quantize_(module, qcfg, filter_fn=_body_linear)

            # The logit head is quantized only on request: it decides every token.
            qcfg = _quant_config(config["variant"].get("projection_quantize", "none"))
            if qcfg is not None:
                quantize_(decoder_wrapper.projection, qcfg)

        # The token-embedding lookup reads one row per step. Weight-only int8
        # (quantized_decomposed::embedding_byte, a portable kernel in the RNE
        # runtime) takes it from 4 to 1 byte per weight.
        embedding_quantize = config["variant"].get("embedding_quantize")
        if embedding_quantize:
            from executorch.examples.models.llama.source_transformation.quantize import (
                EmbeddingQuantHandler,
            )

            bits = {"int8": 8, "int4": 4}[embedding_quantize]
            decoder_wrapper = EmbeddingQuantHandler(
                decoder_wrapper,
                bitwidth=bits,
                group_size=None,
                packed=bits == 4,
                precision=torch_dtype,
            ).quantized_model()

    SAMPLE_RATE = 16000
    encode_inputs = (torch.randn(16 * SAMPLE_RATE, dtype=torch_dtype),)
    T_audio = Dim("T_audio", min=201, max=30 * SAMPLE_RATE)
    encode_dynamic_shapes = ({0: T_audio},)

    exported_encode = torch.export.export(
        encoder_wrapper, encode_inputs, dynamic_shapes=encode_dynamic_shapes
    )

    n_audio_state = model.dims.n_audio_state
    decode_inputs = (
        torch.randint(1, 100, size=(1, 1)),
        torch.tensor([0], dtype=torch.long),
        torch.randn(1, 1500, n_audio_state, dtype=torch_dtype),
    )

    exported_decode = torch.export.export(decoder_wrapper, decode_inputs)

    n_vocab = model.dims.n_vocab
    schema_json = load_and_validate_schema(
        _MODEL_DIR / "schema.json",
        replacements={"n_audio_state": str(n_audio_state), "n_vocab": str(n_vocab)},
    )

    methods = {
        "encode": exported_encode,
        "decode": exported_decode,
    }

    executorch_program = to_edge_transform_and_lower(
        methods,
        partitioner=[XnnpackPartitioner()],
        compile_config=EdgeCompileConfig(
            _core_aten_ops_exception_list=[torch.ops.aten.linear.default],
        ),
        transform_passes=[AddmmToLinearTransform()],
        constant_methods={"get_model_schema": schema_json},
    ).to_executorch()

    out_path = Path(out_dir) / config["variant"]["file"]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(executorch_program.buffer)
    return str(out_path)
