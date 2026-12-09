"""versorMT-EU10 as two export-friendly methods.

The reference is ``software-mansion/versorMT-EU10`` (HF) plus the PyTorch
inference code in GitHub ``software-mansion-labs/versorMT-EU10``
(``versormt/{layers,translator}.py``). One model translates between any two
of 10 languages; the languages are not tokens but select per-language
matrices.

``encode(input_ids, attention_mask, languages) -> (k_0, v_0, ..., k_L-1, v_L-1)``
runs the encoder for ``languages = [source, target]`` (indices into
``LANGUAGES``) and projects its output through every decoder layer's
cross-attention key and value weights, so the decoder never recomputes them.
The reference folds the target language's hidden rotation ``R_y`` into those
weights once per language (``Translator.prepare``); here the encoder output is
rotated instead (``(h R_y) W^T``), which is the same product and keeps one
weight per layer rather than one per layer and language.

``decode(input_ids, cache_position, attention_mask, k_0, v_0, ...) -> logits``
runs one decoder step and does not depend on the languages. Self-attention
keeps its K/V in per-layer buffers of ``max_target_len`` rows, written at
``cache_position`` and read whole under a causal mask, so stale rows from an
earlier sentence are masked out and the cache never needs a reset.

``attention_mask`` (1 = token, 0 = padding) lets a backend with a static source
length pad the input; with a dynamic length it is all ones.

Precision: the logits are large (the head projection's output has norm ~400
against embeddings of norm ~5), so the output table needs fp16-level precision
or better, and the embedding -> ``src_proj`` input path is as sensitive: int8
on any of them (embedding table, ``src_proj``, ``lm_head``), or bf16 on the
output table, costs 5-20 chrF. Those run in fp32 whatever ``compute_dtype``
the rest of the graph uses (``to_precise_fp32``).

Differences from the reference, all value-preserving up to rounding:
- masks are additive ``-1e4`` instead of boolean (finite in fp16);
- the decoder's mixture of experts always runs every expert and keeps the
  router's argmax with a one-hot weight (the reference's GPU/export branch);
- the stacked ``in_proj``/``w13``/router weights are split into separate
  Linears, and RoPE's two halves come from separate q/k Linears, so XNNPACK
  never has to slice a dynamic-shaped tensor;
- the output projection pins ``<unk>`` to ``-1e4`` (the reference bans it at
  every step), so a plain argmax never writes it.
"""

import json
import math

import torch
import torch.nn.functional as F
from torch import nn

SOURCE_REPO = "software-mansion/versorMT-EU10"
UNK, BOS, EOS = 0, 1, 2

# Additive mask value: zeroes a softmax term next to logits of order 10 and
# stays finite in fp16.
_MASK = -1.0e4


def load_config(folder) -> dict:
    with open(f"{folder}/config.json") as f:
        return json.load(f)


def download() -> str:
    """The source repo's folder."""
    from huggingface_hub import snapshot_download

    return snapshot_download(SOURCE_REPO)


class _LayerNorm(nn.LayerNorm):
    """``nn.LayerNorm`` that can lower as primitives XNNPACK delegates.

    XNNPACK has no layer_norm and its ``mean`` reduces only the two innermost
    dims of a 4D tensor, so with ``decomposed`` set the normalization runs over
    ``x.unsqueeze(-1)``. Backends with a native layer norm leave it unset.
    """

    decomposed = False

    def forward(self, x):
        if not self.decomposed:
            return super().forward(x)
        x4 = x.unsqueeze(-1)
        centered = x4 - x4.mean(dim=(-2, -1), keepdim=True)
        var = (centered * centered).mean(dim=(-2, -1), keepdim=True)
        normed = (centered * torch.rsqrt(var + self.eps)).reshape(1, -1, x.shape[-1])
        return normed * self.weight + self.bias


def _rope(t, cos, sin):
    """Rotary embedding of ``t [H, T, Dh]``: the first half of each head's dims
    is rotated against the second half; ``cos``/``sin`` are ``[T, Dh / 2]``."""
    half = t.shape[-1] // 2
    a, b = t[..., :half], t[..., half:]
    return torch.cat([a * cos - b * sin, a * sin + b * cos], dim=-1)


class _Attention(nn.Module):
    """Multi-head attention over rank-3 ``[H, T, Dh]`` tensors.

    The reference stacks q, k and v in one ``in_proj``; here each is its own
    Linear (split at load time), and the self-attention q and k are further
    split into the two halves RoPE rotates against each other, so no output
    is ever chunked or sliced: XNNPACK refuses slices of dynamic-shaped
    tensors, and each one would split the delegate.
    """

    def __init__(self, d: int, heads: int, rope: bool):
        super().__init__()
        self.d, self.heads, self.head_dim = d, heads, d // heads
        self.scale = self.head_dim**-0.5
        if rope:
            half = d // 2
            self.q_a, self.q_b = nn.Linear(d, half), nn.Linear(d, half)
            self.k_a, self.k_b = nn.Linear(d, half), nn.Linear(d, half)
        else:
            self.q_proj, self.k_proj = nn.Linear(d, d), nn.Linear(d, d)
        self.v_proj = nn.Linear(d, d)
        self.out_proj = nn.Linear(d, d)

    # Reshapes spell the sequence length as -1: XNNPACK takes one inferred dim
    # but no symbolic ones, so a dynamic-length view would split the delegate.
    def split(self, x):
        """``[1, T, H * n]`` -> ``[H, T, n]``."""
        return x.view(-1, self.heads, x.shape[-1] // self.heads).transpose(0, 1)

    def rope_qkv(self, x, cos, sin):
        """RoPE-rotated q and k and plain v; ``cos``/``sin`` are ``[T, Dh / 2]``."""

        def rotate(a, b):
            a, b = self.split(a), self.split(b)
            return torch.cat([a * cos - b * sin, a * sin + b * cos], dim=-1)

        return rotate(self.q_a(x), self.q_b(x)), rotate(self.k_a(x), self.k_b(x)), self.split(self.v_proj(x))

    def attend(self, q, k, v, bias):
        """Rank-3 attention; returns ``[1, Tq, d]``."""
        scores = torch.bmm(q * self.scale, k.transpose(1, 2)) + bias
        out = torch.bmm(torch.softmax(scores, dim=-1), v)
        return self.out_proj(out.transpose(0, 1).contiguous().view(1, -1, self.d))


class _CrossAttention(_Attention):
    """Cross-attention: no positions, and each head's query scaled down to norm
    ``qcap`` when it is longer (the reference's ``Attention.q``)."""

    def __init__(self, d: int, heads: int, qcap: float):
        super().__init__(d, heads, rope=False)
        self.qcap = qcap

    def capped_q(self, x):
        q = self.split(self.q_proj(x))
        # |q|^2 as a mean over a trailing unit dim: XNNPACK reduces only the two
        # innermost dims of a 4D tensor, and has no sum.
        q4 = q.unsqueeze(-1)
        sq = (q4 * q4).mean(dim=(-2, -1), keepdim=True) * self.head_dim  # [H, T, 1, 1]
        scale = (self.qcap * torch.rsqrt(sq.clamp_min(1e-12))).clamp(max=1.0)
        return (q4 * scale).view(self.heads, -1, self.head_dim)


class _SwiGLU(nn.Module):
    """w2(silu(w1 x) * w3 x); the reference's stacked w13 is split at load time."""

    def __init__(self, d: int, hidden: int):
        super().__init__()
        self.w1 = nn.Linear(d, hidden, bias=False)
        self.w3 = nn.Linear(d, hidden, bias=False)
        self.w2 = nn.Linear(hidden, d, bias=False)

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


# Scale of the router's one-hot: a gap to the top logit of 1 / _ONE_HOT or
# more gives weight exactly 0. Overflow to inf in fp16 still clamps to 1.
_ONE_HOT = 1.0e4


class _MoE(nn.Module):
    """A shared SwiGLU plus the router's argmax expert, weight 1.

    Every expert runs (fixed shapes; decode is one token, so the extra experts
    cost little) and a one-hot weight keeps the chosen one. The one-hot is
    ``1 - clamp((top - r_e) * _ONE_HOT, 0, 1)`` with ``top`` an elementwise
    maximum over per-expert router outputs: XNNPACK has no argmax, amax or
    comparisons, and slicing the router's output would split the delegate.
    """

    def __init__(self, d: int, shared: int, expert: int, experts: int):
        super().__init__()
        self.shared = _SwiGLU(d, shared)
        self.experts = nn.ModuleList(_SwiGLU(d, expert) for _ in range(experts))
        # One single-output Linear per expert (the reference's router rows).
        self.router = nn.ModuleList(nn.Linear(d, 1, bias=False) for _ in range(experts))

    def forward(self, x):
        r = [route(x) for route in self.router]
        top = r[0]
        for r_e in r[1:]:
            top = torch.maximum(top, r_e)
        out = self.shared(x)
        for r_e, ff in zip(r, self.experts):
            out = out + (1.0 - ((top - r_e) * _ONE_HOT).clamp(0.0, 1.0)) * ff(x)
        return out


class _EncoderLayer(nn.Module):
    def __init__(self, d, heads, ff):
        super().__init__()
        self.self_attn, self.norm_sa = _Attention(d, heads, rope=True), _LayerNorm(d)
        self.ff, self.norm_ff = _SwiGLU(d, ff), _LayerNorm(d)

    def forward(self, x, cos, sin, bias):
        a = self.self_attn
        x = self.norm_sa(x + a.attend(*a.rope_qkv(x, cos, sin), bias))
        return self.norm_ff(x + self.ff(x))


class _DecoderLayer(nn.Module):
    # "index_put" keeps the self-attention cache in plain buffers written with
    # index_put (portable on XNNPACK). "mlx" uses the MLX delegate's
    # mlx::kv_cache_update + mlx::custom_sdpa (RoPE stays outside, applied to
    # the new k before the write). Set before building.
    cache_ops = "index_put"

    def __init__(self, d, heads, moe: dict, qcap: float, max_target_len: int):
        super().__init__()
        self.self_attn, self.norm_sa = _Attention(d, heads, rope=True), _LayerNorm(d)
        self.cross_attn, self.norm_ca = _CrossAttention(d, heads, qcap), _LayerNorm(d)
        self.ff = _MoE(d, moe["shared"], moe["expert"], moe["experts"])
        self.norm_ff = _LayerNorm(d)
        shape = (heads, max_target_len, d // heads)
        if self.cache_ops == "mlx":
            shape = (1,) + shape  # BHSD, as the MLX cache ops expect
        self.register_buffer("k_cache", torch.zeros(shape), persistent=False)
        self.register_buffer("v_cache", torch.zeros(shape), persistent=False)

    def self_attend(self, x, cache_position, cos, sin, causal_bias):
        a = self.self_attn
        q, k, v = a.rope_qkv(x, cos, sin)
        if self.cache_ops == "mlx":
            from executorch.backends.mlx import custom_ops  # noqa: F401  (registers mlx::*)

            start_pos = cache_position[0].item()
            torch._check(start_pos >= 0)
            torch._check(start_pos < self.k_cache.shape[2])
            torch.ops.mlx.kv_cache_update(self.k_cache, k.unsqueeze(0), start_pos)
            torch.ops.mlx.kv_cache_update(self.v_cache, v.unsqueeze(0), start_pos)
            out = torch.ops.mlx.custom_sdpa(
                q.unsqueeze(0), self.k_cache, self.v_cache, start_pos=start_pos, is_causal=True, scale=a.scale
            )
            return a.out_proj(out[0].transpose(0, 1).contiguous().view(1, -1, a.d))
        # index_put with a leading null index: portable has no index_copy.
        self.k_cache[:, cache_position] = k
        self.v_cache[:, cache_position] = v
        return a.attend(q, self.k_cache, self.v_cache, causal_bias)

    def forward(self, x, cache_position, cos, sin, causal_bias, cross_k, cross_v, cross_bias):
        x = self.norm_sa(x + self.self_attend(x, cache_position, cos, sin, causal_bias))
        c = self.cross_attn
        x = self.norm_ca(x + c.attend(c.capped_q(x), cross_k, cross_v, cross_bias))
        return self.norm_ff(x + self.ff(x))


class Versor(nn.Module):
    def __init__(self, cfg: dict, max_target_len: int, max_source_len: int):
        super().__init__()
        n, v, e, d, h = len(cfg["languages"]), cfg["vocab_size"], cfg["embedding_dim"], cfg["d_model"], cfg["heads"]
        self.languages, self.loops = cfg["languages"], cfg["encoder_loops"]
        self.d, self.heads, self.n_layers = d, h, cfg["decoder_layers"]
        self.max_target_len = max_target_len
        # The dtype the graph computes in; the methods' I/O stays fp32.
        self.compute_dtype = torch.float32

        self.embed = nn.Embedding(v, e)
        self.register_buffer("maps", torch.zeros(n, e, e))
        self.src_proj = nn.Linear(e, d)
        self.register_buffer("bos", torch.zeros(d))
        self.encoder = nn.ModuleList(_EncoderLayer(d, h, cfg["encoder_ff"]) for _ in range(cfg["encoder_layers"]))
        self.register_buffer("hidden_rotations", torch.zeros(n, d, d))
        self.decoder = nn.ModuleList(
            _DecoderLayer(d, h, cfg["decoder_moe"], cfg["cross_attention_query_cap"], max_target_len)
            for _ in range(self.n_layers)
        )
        self.head_proj = nn.Linear(d, e)
        # The output table (embeddings with the empty rows replaced) as its own
        # Linear, so it can be quantized apart from the input lookup.
        self.lm_head = nn.Linear(e, v)

        dh = d // h
        rope_len = max(max_source_len, max_target_len)
        freq = 1.0 / 10000 ** (torch.arange(0, dh, 2, dtype=torch.float32) / dh)
        ang = torch.arange(rope_len, dtype=torch.float32)[:, None] * freq
        self.register_buffer("rope_cos", ang.cos(), persistent=False)
        self.register_buffer("rope_sin", ang.sin(), persistent=False)
        causal = torch.full((max_target_len, max_target_len), _MASK).triu_(1)
        self.register_buffer("causal_bias", causal, persistent=False)

    def _padding_bias(self, attention_mask):
        """``[1, S]`` int mask -> ``[1, 1, S]`` additive bias, broadcast over heads."""
        return ((1 - attention_mask.to(self.compute_dtype)) * _MASK).unsqueeze(0)

    def encode(self, input_ids, attention_mask, languages):
        src_len = input_ids.shape[1]
        # W_xy = Q_x Q_y^T. bmm, not mm/matmul: XNNPACK takes a batched matmul
        # of two runtime tensors, and a portable mm here costs milliseconds.
        q_x = torch.index_select(self.maps, 0, languages[:1]).float()  # [1, e, e]
        q_y = torch.index_select(self.maps, 0, languages[1:]).float()
        w = torch.bmm(q_x, q_y.transpose(1, 2))
        emb = self.embed(input_ids).float() * attention_mask.unsqueeze(-1).float()
        x = self.src_proj(torch.bmm(emb, w)).to(self.compute_dtype)
        cos, sin = self.rope_cos[:src_len], self.rope_sin[:src_len]
        bias = self._padding_bias(attention_mask)
        for _ in range(self.loops):
            for layer in self.encoder:
                x = layer(x, cos, sin, bias)

        r = torch.index_select(self.hidden_rotations, 0, languages[1:]).to(x.dtype)  # R_y [1, d, d]
        x = torch.bmm(x, r)
        # contiguous(): split() is a transposed view, and torch.export records
        # an output with that layout as dim order (1, 0, 2).
        cross = []
        for layer in self.decoder:
            c = layer.cross_attn
            cross += [c.split(c.k_proj(x)).contiguous(), c.split(c.v_proj(x)).contiguous()]
        return tuple(cross)

    def decode(self, input_ids, cache_position, attention_mask, cross_kv):
        x = self.src_proj(self.embed(input_ids).float()) + (input_ids == BOS).unsqueeze(-1).float() * self.bos.float()
        x = x.to(self.compute_dtype)
        cos, sin = self.rope_cos[cache_position], self.rope_sin[cache_position]
        causal_bias = self.causal_bias[cache_position]
        cross_bias = self._padding_bias(attention_mask)
        for i, layer in enumerate(self.decoder):
            x = layer(x, cache_position, cos, sin, causal_bias, cross_kv[2 * i], cross_kv[2 * i + 1], cross_bias)
        return self.lm_head(self.head_proj(x.to(self.head_proj.weight.dtype)).float())


# Modules whose precision the translations depend on (see the module docstring).
PRECISE = ("embed", "src_proj", "head_proj", "lm_head")


class FactoredHead(nn.Module):
    """The output table split so that most of it quantizes safely.

    Every row of the table is ~15x more shared mean than its own signal (row
    norm 5.2, mean norm 5.2, row minus mean 0.35), and the rest still has a few
    dominant directions (singular values 122, 47, 17, ... against a median of
    1.2). Int8 of the raw table drowns the per-token signal (top-1 agreement
    with fp32 64-70%). Here ``W = 1 mu^T + U_r S_r V_r^T + residual``: the mean
    and the top ``rank`` directions stay fp32 (``low_in``/``low_out``, a
    ``(rank + 1)``-wide bottleneck) and only ``residual`` is quantized. With
    rank 8, int8 residual agrees with the fp32 top-1 on 99.8% of decode steps,
    and the table reads 12.8 MB int8 + 3.6 MB fp32 per step instead of 51 MB.
    """

    def __init__(self, table: torch.Tensor, bias: torch.Tensor, rank: int):
        super().__init__()
        v, e = table.shape
        mu = table.mean(0)
        u, s, vt = torch.linalg.svd(table - mu, full_matrices=False)
        low = (u[:, :rank] * s[:rank]) @ vt[:rank]
        self.low_in = nn.Linear(e, rank + 1, bias=False)
        self.low_out = nn.Linear(rank + 1, v)
        self.residual = nn.Linear(e, v, bias=False)
        with torch.no_grad():
            self.low_in.weight.copy_(torch.cat([mu[None], vt[:rank]]))
            self.low_out.weight.copy_(torch.cat([torch.ones(v, 1), u[:, :rank] * s[:rank]], dim=1))
            self.low_out.bias.copy_(bias)
            self.residual.weight.copy_(table - mu - low)

    def forward(self, h):
        # The residual may be stored in a lower precision than h (MLX bf16).
        r = self.residual(h.to(self.residual.weight.dtype)).to(h.dtype)
        return r + self.low_out(self.low_in(h))


def factor_head(model: "Versor", rank: int = 8) -> "Versor":
    """Replace the output table with its ``FactoredHead`` (exact in fp32)."""
    model.lm_head = FactoredHead(model.lm_head.weight.detach(), model.lm_head.bias.detach(), rank)
    return model


def quantizable(fqn: str) -> bool:
    """Linears a quantized variant may quantize: none of ``PRECISE`` except a
    factored head's residual, and no expert router (noise there could flip
    which expert a token goes to)."""
    if ".router." in fqn:
        return False
    if fqn == "lm_head.residual":
        return True
    return not any(fqn == p or fqn.startswith(p + ".") for p in PRECISE)


def to_precise_fp32(model: "Versor") -> "Versor":
    """After ``model.to(low precision)``: the precision-critical modules and the
    language matrices back to fp32."""
    for name in PRECISE:
        getattr(model, name).float()
    model.maps = model.maps.float()
    model.bos = model.bos.float()
    model.hidden_rotations = model.hidden_rotations.float()
    return model


class EncodeMethod(nn.Module):
    def __init__(self, model: Versor):
        super().__init__()
        self.model = model

    def forward(self, input_ids, attention_mask, languages):
        return tuple(t.float() for t in self.model.encode(input_ids, attention_mask, languages))


class DecodeMethod(nn.Module):
    def __init__(self, model: Versor):
        super().__init__()
        self.model = model

    def forward(self, input_ids, cache_position, attention_mask, cross_kv):
        cross_kv = tuple(t.to(self.model.compute_dtype) for t in cross_kv)
        return self.model.decode(input_ids, cache_position, attention_mask, cross_kv).float()


def load(folder: str, max_target_len: int, max_source_len: int):
    """Build ``Versor`` from the source repo folder. Returns ``(model, cfg)``."""
    from safetensors.torch import load_file

    cfg = load_config(folder)
    sd = load_file(f"{folder}/model/safetensors/fp32/model.safetensors")
    d = cfg["d_model"]
    model = Versor(cfg, max_target_len, max_source_len).eval().requires_grad_(False)

    head_empty = sd.pop("head_empty")
    assert head_empty.tolist() == cfg["empty_rows"], head_empty
    out_table = sd["embeddings"].index_copy(0, head_empty, sd.pop("head_extra"))
    new = {
        "embed.weight": sd.pop("embeddings"),
        "maps": sd.pop("maps"),
        "bos": sd.pop("bos"),
        "hidden_rotations": sd.pop("hidden_rotations"),
        "lm_head.weight": out_table,
        "lm_head.bias": sd.pop("head_bias").clone(),
    }
    h, half = cfg["heads"], d // cfg["heads"] // 2

    def head_halves(w):
        """Rows of a q or k projection -> (first, second) RoPE half of every head."""
        w = w.reshape(h, 2, half, *w.shape[1:])
        return w[:, 0].reshape(h * half, *w.shape[3:]), w[:, 1].reshape(h * half, *w.shape[3:])

    for k in list(sd):
        w = sd.pop(k)
        prefix, leaf = k.rsplit(".", 1)
        if ".self_attn.in_proj" in k:
            base = prefix.replace(".in_proj", "")
            q, kk, v = w[:d], w[d : 2 * d], w[2 * d :]
            new[f"{base}.q_a.{leaf}"], new[f"{base}.q_b.{leaf}"] = head_halves(q)
            new[f"{base}.k_a.{leaf}"], new[f"{base}.k_b.{leaf}"] = head_halves(kk)
            new[f"{base}.v_proj.{leaf}"] = v
        elif ".cross_attn.in_proj" in k:
            base = prefix.replace(".in_proj", "")
            new[f"{base}.q_proj.{leaf}"], new[f"{base}.k_proj.{leaf}"], new[f"{base}.v_proj.{leaf}"] = w.chunk(3)
        elif k.endswith(".w13.weight"):
            base = k[: -len(".w13.weight")]
            new[f"{base}.w1.weight"], new[f"{base}.w3.weight"] = w.chunk(2)
        elif k.endswith(".router.weight"):
            for e, row in enumerate(w):
                new[f"{prefix}.{e}.weight"] = row[None].clone()
        else:
            new[k] = w
    missing, unexpected = model.load_state_dict(new, strict=False)
    assert not unexpected and all(
        k.endswith(("k_cache", "v_cache", "causal_bias", "rope_cos", "rope_sin")) for k in missing
    ), (missing, unexpected)
    with torch.no_grad():
        model.lm_head.bias[UNK] = _MASK
    return model, cfg


def export_methods(model: Versor, cfg: dict, max_source_len: int, static: bool):
    """``torch.export`` both methods.

    ``static`` fixes the source length at ``max_source_len`` (the caller pads
    and masks); otherwise it is dynamic over ``1..max_source_len``.
    Returns ``({"encode": ep, "decode": ep}, schema_dict)``.
    """
    from torch.export import Dim

    example = max_source_len if static else min(16, max_source_len)
    ids = torch.ones(1, example, dtype=torch.long)
    mask = torch.ones(1, example, dtype=torch.long)
    langs = torch.tensor([2, 7])
    with torch.no_grad():
        cross_kv = EncodeMethod(model)(ids, mask, langs)
    if static:
        enc_dyn = dec_dyn = None
    else:
        src = Dim("src_len", min=1, max=max_source_len)
        enc_dyn = {"input_ids": {1: src}, "attention_mask": {1: src}, "languages": None}
        dec_dyn = {"input_ids": None, "cache_position": None, "attention_mask": {1: src},
                   "cross_kv": tuple({1: src} for _ in cross_kv)}

    encode = torch.export.export(EncodeMethod(model), (ids, mask, langs), dynamic_shapes=enc_dyn, strict=False)
    decode = torch.export.export(
        DecodeMethod(model),
        (torch.tensor([[BOS]]), torch.tensor([0]), mask, cross_kv),
        dynamic_shapes=dec_dyn,
        strict=False,
    )
    return {"encode": encode, "decode": decode}, schema(model, cfg, max_source_len, static)


def schema(model: Versor, cfg: dict, max_source_len: int, static: bool) -> dict:
    """The ``get_model_schema`` contract for these two methods."""

    def tensor(dtype, *dims):
        return {"kind": "Tensor", "dtype": dtype, "shape": [
            d if isinstance(d, dict) else {"kind": "constant", "value": d} for d in dims]}

    def same(*refs):
        return {"kind": "equality", "dims": [{"paramSide": s, "tensorIdx": i, "dimIdx": d} for s, i, d in refs]}

    src = {"kind": "range", "range": {"min": max_source_len if static else 1, "max": max_source_len, "step": 1}}
    n_kv = 2 * model.n_layers
    kv = tensor("float32", model.heads, src, model.d // model.heads)
    return {
        "encode": {
            "inputs": [tensor("int64", 1, src), tensor("int64", 1, src), tensor("int64", 2)],
            "outputs": [kv] * n_kv,
            "runtimeConstraints": [same(("input", 0, 1), ("input", 1, 1))]
            + [same(("input", 0, 1), ("output", i, 1)) for i in range(n_kv)],
        },
        "decode": {
            "inputs": [tensor("int64", 1, 1), tensor("int64", 1), tensor("int64", 1, src)] + [kv] * n_kv,
            "outputs": [tensor("float32", 1, 1, cfg["vocab_size"])],
            "runtimeConstraints": [same(("input", 2, 1), ("input", 3 + i, 1)) for i in range(n_kv)],
        },
    }


def schema_json(schema_dict: dict) -> str:
    """Validate against the repo's model.schema.json and serialize."""
    import tempfile

    from exporter.schema import load_and_validate_schema

    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump(schema_dict, f)
    return load_and_validate_schema(f.name)


@torch.no_grad()
def greedy(model: Versor, encode, decode, ids: list[int], x: int, y: int, max_len: int, no_repeat: int = 3):
    """Greedy decoding through ``encode``/``decode`` callables with the method
    signatures (eager modules or loaded programs): the reference's banned
    repeated n-grams, ``<unk>`` already pinned in the logits."""
    src = torch.tensor([ids])
    mask = torch.ones_like(src)
    cross = encode(src, mask, torch.tensor([x, y]))
    row = [BOS]
    for pos in range(max_len):
        logits = decode(torch.tensor([[row[-1]]]), torch.tensor([pos]), mask, *cross)[0, 0].clone()
        if no_repeat and len(row) >= no_repeat:
            p, m = row[len(row) - no_repeat + 1 :], no_repeat - 1
            for i in range(len(row) - no_repeat + 1):
                if row[i : i + m] == p:
                    logits[row[i + m]] = float("-inf")
        t = int(logits.argmax())
        if t == EOS:
            break
        row.append(t)
    return row[1:]
