"""MLX graph for versorMT-EU10: fused layers and a K-token ``decode_k``.

Same weights as ``_versor.Versor``, regrouped so the delegate runs far fewer
kernels, and decoding produces K tokens per call so the phone's CPU and GPU
stop taking turns (one sync per token keeps both clocked down; NOTES.md).

- Decoder layer: one qkv matmul, ``mlx::rope``, ``mlx::kv_cache_update`` +
  ``mlx::custom_sdpa``; cross-attention through aten sdpa; the MoE as router
  matmul + argmax + a gate row lookup + one w13 and one w2 matmul (shared FFN
  and every expert concatenated, the unchosen experts zeroed by the gate).
- Encoder layer: one qkv matmul + aten sdpa (RoPE stays explicit: the source
  positions start at 0, but ``mlx::rope`` wants a traced offset).
- ``decode_k``: K greedy steps unrolled, argmax and the 3-gram ban in-graph.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

K = 8


def _linear(w, b=None):
    lin = nn.Linear(w.shape[1], w.shape[0], bias=b is not None).to(w.dtype)
    lin.weight.data = w.clone()
    if b is not None:
        lin.bias.data = b.clone()
    return lin.requires_grad_(False)


def _fused_qkv(sa, d, h):
    """q/k rows regrouped per head as [a_h; b_h] (the two RoPE halves), then v."""
    half = d // h // 2

    def per_head(a, b):
        return torch.cat([a.reshape(h, half, *a.shape[1:]), b.reshape(h, half, *b.shape[1:])], 1).reshape(
            d, *a.shape[1:]
        )

    w = torch.cat([per_head(sa.q_a.weight, sa.q_b.weight), per_head(sa.k_a.weight, sa.k_b.weight), sa.v_proj.weight])
    b = torch.cat([per_head(sa.q_a.bias, sa.q_b.bias), per_head(sa.k_a.bias, sa.k_b.bias), sa.v_proj.bias])
    return _linear(w, b)


class FastEncoderLayer(nn.Module):
    def __init__(self, layer, d, h):
        super().__init__()
        self.d, self.h, self.dh, self.scale = d, h, d // h, layer.self_attn.scale
        self.qkv = _fused_qkv(layer.self_attn, d, h)
        self.out_proj, self.norm_sa = layer.self_attn.out_proj, layer.norm_sa
        self.ff, self.norm_ff = layer.ff, layer.norm_ff

    def forward(self, x, cos, sin, bias):
        h, dh, d = self.h, self.dh, self.d
        t = self.qkv(x).view(-1, 3, h, dh).permute(1, 2, 0, 3)  # [3, H, T, Dh]
        half = dh // 2
        a, b = t[:2, ..., :half], t[:2, ..., half:]
        qk = torch.cat([a * cos - b * sin, a * sin + b * cos], dim=-1)
        o = F.scaled_dot_product_attention(qk[0:1], qk[1:2], t[2:3], attn_mask=bias.unsqueeze(0), scale=self.scale)
        x = self.norm_sa(x + self.out_proj(o[0].transpose(0, 1).reshape(1, -1, d)))
        return self.norm_ff(x + self.ff(x))


class FastDecoderLayer(nn.Module):
    def __init__(self, layer, d, h):
        super().__init__()
        self.d, self.h, self.dh, self.scale = d, h, d // h, layer.self_attn.scale
        self.qkv = _fused_qkv(layer.self_attn, d, h)
        self.out_proj = layer.self_attn.out_proj
        self.norm_sa, self.norm_ca, self.norm_ff = layer.norm_sa, layer.norm_ca, layer.norm_ff
        self.cross_attn = layer.cross_attn  # encode() reads its k_proj / v_proj / split
        self.register_buffer("k_cache", layer.k_cache, persistent=False)
        self.register_buffer("v_cache", layer.v_cache, persistent=False)

        moe = layer.ff
        ffs = [moe.shared, *moe.experts]
        widths = [f.w1.weight.shape[0] for f in ffs]
        self.hidden = sum(widths)
        self.router = _linear(torch.cat([r.weight for r in moe.router]))
        self.w13 = _linear(torch.cat([f.w1.weight for f in ffs] + [f.w3.weight for f in ffs]))
        self.w2 = _linear(torch.cat([f.w2.weight for f in ffs], 1))
        # Row e: ones over the shared FFN and expert e, zeros elsewhere.
        gate = torch.zeros(len(moe.experts), self.hidden, dtype=moe.shared.w1.weight.dtype)
        gate[:, : widths[0]] = 1
        off = widths[0]
        for e, w in enumerate(widths[1:]):
            gate[e, off : off + w] = 1
            off += w
        self.register_buffer("gate_rows", gate)

    def forward(self, x, start_pos, cross_k, cross_v, cross_bias):
        h, dh, d = self.h, self.dh, self.d
        qkv = self.qkv(x).view(3, 1, h, 1, dh)
        q = torch.ops.mlx.rope(qkv[0], dh, start_pos, False, 10000.0, 1.0, None)
        k = torch.ops.mlx.rope(qkv[1], dh, start_pos, False, 10000.0, 1.0, None)
        torch.ops.mlx.kv_cache_update(self.k_cache, k, start_pos)
        torch.ops.mlx.kv_cache_update(self.v_cache, qkv[2], start_pos)
        o = torch.ops.mlx.custom_sdpa(q, self.k_cache, self.v_cache, start_pos=start_pos, is_causal=True, scale=self.scale)
        x = self.norm_sa(x + self.out_proj(o.reshape(1, 1, d)))

        c = self.cross_attn
        q = c.q_proj(x).view(1, h, 1, dh)
        q = q * (c.qcap * torch.rsqrt((q * q).sum(-1, keepdim=True).clamp_min(1e-12))).clamp(max=1.0)
        o = F.scaled_dot_product_attention(q, cross_k, cross_v, attn_mask=cross_bias, scale=self.scale)
        x = self.norm_ca(x + c.out_proj(o.reshape(1, 1, d)))

        gate = torch.index_select(self.gate_rows, 0, self.router(x).argmax(-1).view(1))
        a, b = self.w13(x).split(self.hidden, dim=-1)
        return self.norm_ff(x + self.w2(F.silu(a) * b * gate))


class DecodeK(nn.Module):
    """``decode_k(token, position, mask, history, *cross_kv) -> tokens [1, K]``.

    K greedy steps in one call: each step's argmax feeds the next, and a token
    that would repeat a 3-gram of the row is never chosen. ``history`` [1, T]
    holds the row so far: ``history[p]`` is the token fed at position ``p``,
    filled up to and including ``position``. Steps after ``</s>`` still run;
    the caller drops them.
    """

    def __init__(self, model, bos: int, k: int = K):
        super().__init__()
        self.model, self.bos, self.k = model, bos, k
        t = model.max_target_len
        self.register_buffer("cols", torch.arange(t - 2).view(1, -1), persistent=False)
        self.register_buffer("slots", torch.arange(t).view(1, -1), persistent=False)

    def step_logits(self, tok, start_pos, cross, cross_bias):
        m = self.model
        x = m.src_proj(m.embed(tok).float()) + (tok == self.bos).unsqueeze(-1).float() * m.bos.float()
        x = x.to(m.compute_dtype)
        for i, layer in enumerate(m.decoder):
            x = layer(x, start_pos, cross[2 * i], cross[2 * i + 1], cross_bias)
        return m.lm_head(m.head_proj(x.to(m.head_proj.weight.dtype)).float()).view(1, -1)

    def forward(self, input_ids, cache_position, attention_mask, history, *cross_kv):
        m = self.model
        cross = [t.to(m.compute_dtype).unsqueeze(0) for t in cross_kv]
        cross_bias = m._padding_bias(attention_mask).unsqueeze(0)  # [1, 1, 1, S]
        start = cache_position[0].item()
        torch._check(start >= 0)
        torch._check(start + self.k <= m.max_target_len)
        tok, hist = input_ids, history
        prev = torch.index_select(history, 1, (cache_position - 1).clamp(min=0))
        out = []
        for j in range(self.k):
            pos = cache_position + j
            if j > 0:
                hist = torch.where(self.slots == pos, tok, hist)
            logits = self.step_logits(tok, start + j, cross, cross_bias)
            match = (hist[:, :-2] == prev) & (hist[:, 1:-1] == tok) & (self.cols <= pos - 2)
            ban = torch.zeros_like(logits).scatter_add(1, hist[:, 2:], match.to(logits.dtype))
            nxt = (logits - ban * 1e9).argmax(-1, keepdim=True)
            out.append(nxt)
            prev, tok = tok, nxt
        return torch.cat(out, 1)


def fuse(model):
    """Swap every layer for its fused form, in place. Call before quantizing."""
    from executorch.backends.mlx import custom_ops  # noqa: F401  (registers mlx::*)

    d, h = model.d, model.heads
    model.encoder = nn.ModuleList(FastEncoderLayer(layer, d, h) for layer in model.encoder)
    model.decoder = nn.ModuleList(FastDecoderLayer(layer, d, h) for layer in model.decoder)
    return model


def export_methods(versor, model, max_source_len: int):
    """``torch.export`` ``encode`` and ``decode_k``; returns ``(methods, schema)``."""
    from torch.export import Dim

    src = Dim("src_len", min=1, max=max_source_len)
    # Distinct tensors: torch.export aliases inputs passed as the same object.
    ids, mask = torch.ones(1, 16, dtype=torch.long), torch.ones(1, 16, dtype=torch.long)
    langs = torch.tensor([2, 7])
    with torch.no_grad():
        cross = versor.EncodeMethod(model)(ids, mask, langs)
    encode = torch.export.export(
        versor.EncodeMethod(model), (ids, mask, langs), dynamic_shapes=({1: src}, {1: src}, None), strict=False
    )
    hist = torch.zeros(1, model.max_target_len, dtype=torch.long)
    hist[0, 0] = versor.BOS
    decode_k = torch.export.export(
        DecodeK(model, versor.BOS),
        (torch.tensor([[versor.BOS]]), torch.tensor([0]), mask, hist, *cross),
        dynamic_shapes=(None, None, {1: src}, None, tuple({1: src} for _ in cross)),
        strict=False,
    )
    return {"encode": encode, "decode_k": decode_k}, schema(versor, model, max_source_len)


def schema(versor, model, max_source_len: int) -> dict:
    """``encode`` as on every backend; ``decode`` becomes ``decode_k`` with the
    history input at index 3 and K int64 tokens out."""
    s = versor.schema(model, {"vocab_size": 0}, max_source_len, static=False)
    dec = s.pop("decode")
    const = lambda v: {"kind": "constant", "value": v}  # noqa: E731
    dec["inputs"].insert(3, {"kind": "Tensor", "dtype": "int64", "shape": [const(1), const(model.max_target_len)]})
    dec["outputs"] = [{"kind": "Tensor", "dtype": "int64", "shape": [const(1), const(K)]}]
    for c in dec["runtimeConstraints"]:
        for ref in c["dims"]:
            if ref["paramSide"] == "input" and ref["tensorIdx"] >= 3:
                ref["tensorIdx"] += 1
    s["decode_k"] = dec
    return s
