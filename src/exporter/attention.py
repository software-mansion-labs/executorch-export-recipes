"""Export-time rewrites for `nn.MultiheadAttention`."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class _FpLinear(nn.Linear):
    """A Linear that `type(mod) is nn.Linear` quantization filters skip, like MHA's out_proj."""


def _additive(mask: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    if mask.dtype != torch.bool:
        return mask.to(dtype)
    return torch.zeros(mask.shape, dtype=dtype).masked_fill(mask, float("-inf"))


class SplitInProjAttention(nn.Module):
    """`nn.MultiheadAttention` (batch_first, eval) with q/k/v as separate static Linears.

    MHA slices its packed in_proj_weight at runtime, so on ET 1.6 the q/k/v matmuls are not
    rewritten to linear and run as portable addmm (RF-DETR XNNPACK: 2.2x slower). Same math.
    """

    def __init__(self, mha: nn.MultiheadAttention):
        super().__init__()
        assert mha.batch_first and mha._qkv_same_embed_dim, "only packed, batch_first MHA"
        assert mha.bias_k is None and not mha.add_zero_attn
        e = mha.embed_dim
        self.num_heads = mha.num_heads
        w, b = mha.in_proj_weight.detach(), mha.in_proj_bias
        projs = []
        for i in range(3):
            lin = _FpLinear(e, e, bias=b is not None)
            lin.weight = nn.Parameter(w[i * e : (i + 1) * e].clone())
            if b is not None:
                lin.bias = nn.Parameter(b.detach()[i * e : (i + 1) * e].clone())
            projs.append(lin)
        self.q_proj, self.k_proj, self.v_proj = projs
        self.out_proj = mha.out_proj

    def forward(self, query, key, value, key_padding_mask=None, need_weights=True, attn_mask=None,
                average_attn_weights=True, is_causal=False):
        if need_weights or is_causal:
            raise NotImplementedError("SplitInProjAttention: need_weights/is_causal")
        n, l, e = query.shape
        s, h = key.shape[1], self.num_heads
        q = self.q_proj(query).view(n, l, h, e // h).transpose(1, 2)
        k = self.k_proj(key).view(n, s, h, e // h).transpose(1, 2)
        v = self.v_proj(value).view(n, s, h, e // h).transpose(1, 2)
        mask = None
        if attn_mask is not None:
            mask = _additive(attn_mask, q.dtype)
            if mask.dim() == 3:
                mask = mask.view(n, h, l, s)
        if key_padding_mask is not None:
            kpm = _additive(key_padding_mask, q.dtype).view(n, 1, 1, s)
            mask = kpm if mask is None else mask + kpm
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return self.out_proj(out.transpose(1, 2).reshape(n, l, e)), None


def split_mha_in_proj(model: nn.Module) -> int:
    """Swap every `nn.MultiheadAttention` in `model` for `SplitInProjAttention`; returns the count."""
    swapped = 0
    for parent in list(model.modules()):
        for name, child in list(parent.named_children()):
            if type(child) is nn.MultiheadAttention:
                setattr(parent, name, SplitInProjAttention(child))
                swapped += 1
    return swapped
