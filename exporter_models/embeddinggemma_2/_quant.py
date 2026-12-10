"""Dynamic INT8 activations with grouped four-bit linear weights."""

import torch
from torch import nn


class ScaledEmbedding(nn.Module):
    def __init__(self, embedding, scale):
        super().__init__()
        self.embedding = embedding
        self.register_buffer("scale", scale)

    def forward(self, ids):
        return self.embedding(ids) * self.scale


def quantize_8da4w(method, wrapper):
    from executorch.examples.models.llama.source_transformation.quantize import EmbeddingQuantHandler
    from torchao.quantization import Int8DynamicActivationIntxWeightConfig, quantize_
    from torchao.quantization.granularity import PerGroup

    quantize_(wrapper, Int8DynamicActivationIntxWeightConfig(
        weight_dtype=torch.int4, weight_granularity=PerGroup(32),
    ))
    if method == "forward":
        scale = wrapper.language.embed_tokens.embed_scale.clone()
        EmbeddingQuantHandler(wrapper, bitwidth=8, group_size=None, precision=torch.float32).quantized_model()
        wrapper.language.embed_tokens = ScaledEmbedding(wrapper.language.embed_tokens, scale)
