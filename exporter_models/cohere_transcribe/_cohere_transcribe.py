"""Cohere Transcribe 2.0 nano as three ExecuTorch methods for react-native-executorch's Cohere Transcribe task.

  encode(audio f32[T]) -> cross_kv f32[2L, H, S, D]
      16 kHz mono samples in. The mel front-end runs in the graph (pre-emphasis, centred STFT as a conv1d with a DFT
      kernel since ExecuTorch has no stft, Slaney mel, log, per-feature normalisation), then the FastConformer encoder,
      the projector and every decoder layer's cross-attention keys (k_norm applied) and values, computed ONCE per clip:
      recomputing them per token would cost ~3.7 GFLOP a step at 35 s.
  decode(token i64[1, 1], pos i64[1], cross_kv) -> logits f32[1, V]
      One decoder step; the self-attention KV cache (MAX_TOKENS slots, prompt included) lives in the program and is
      masked by position, so a new clip just starts again at pos 0.
  align(audio f32[T]) -> (ctc_log_probs f32[S, 14965], boundary f32[8 S, 2])
      Word timing, run only when asked: the mel front-end and the encoder up to block 18 again (ExecuTorch stores
      their weights once for both methods), then the word timestamp (CTC) head on block 8 and the word boundary head
      on block 18. The outputs are what transformers' `align_word_timestamps` reads, already log-softmaxed and
      log-sigmoided. The CTC head is 8-bit (11.5 MB), the boundary head fp32.

The prompt (fed one token per decode step, the last one yields the first word) is the processor's decoder_input_ids:
  ▁ <|startofcontext|> <|startoftranscript|> <|pnc|> <|clean|> <|fr|>     greedy until <|endoftext|>.

Deliberately skipped: the processor's 1e-5 dither (seeded noise) and the > 35 s split (the task cuts windows itself).
Source: https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano (Apache-2.0), modelled by transformers'
`cohere_asr_v2`.
"""
import torch
import torch.nn.functional as F
from torch import nn

MODEL = "CohereLabs/cohere-transcribe-2.0-nano"
MAX_TOKENS = 256              # prompt + transcript per window (FluidInference's CoreML export uses the same 256)
MAX_SECONDS = 35              # the processor's max_audio_clip_s
SR, N_FFT, WIN, HOP, PREEMPH = 16000, 512, 400, 160, 0.97
LOG_GUARD, EPS = 2.0 ** -24, 1e-5   # feature_extraction_cohere_asr.py
# encode takes a whole number of 80 ms blocks (8 mel frames): the encoder's three stride-2 convolutions then divide
# exactly (S = blocks), which torch.export needs to prove its shapes. The task TRIMS the last < 80 ms: on 50 FLEURS/Common Voice
# clips trimming and zero-padding both kept 47/50 transcripts token-identical to HF, padding added a new Korean error.
BLOCK = HOP * 8


def load():
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
    proc = AutoProcessor.from_pretrained(MODEL)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(MODEL, dtype=torch.float32).eval()
    return proc, model


class Encode(nn.Module):
    def __init__(self, model, proc):
        super().__init__()
        m = model.model
        self.encoder, self.projector, self.layers = m.encoder, m.multi_modal_projector, m.decoder.layers
        fe = proc.feature_extractor
        assert (fe.n_fft, fe.win_length, fe.hop_length, fe.sampling_rate) == (N_FFT, WIN, HOP, SR)
        # torch.stft centres a win_length window inside n_fft: the DFT kernel carries the window, zero-padded likewise.
        window = F.pad(torch.hann_window(WIN, periodic=False, dtype=torch.float64), ((N_FFT - WIN) // 2,) * 2)
        n = torch.arange(N_FFT, dtype=torch.float64)
        k = torch.arange(N_FFT // 2 + 1, dtype=torch.float64)[:, None]
        ang = 2 * torch.pi * k * n / N_FFT
        kernel = torch.cat([torch.cos(ang), -torch.sin(ang)]) * window       # [2 * 257, 512]
        self.register_buffer("dft", kernel.float()[:, None, :])
        self.register_buffer("mel", fe.mel_filters.float().clone())  # [128, 257]

    def features(self, audio):
        x = torch.cat([audio[:1], audio[1:] - PREEMPH * audio[:-1]])
        x = F.pad(x[None, None], (N_FFT // 2, N_FFT // 2))                  # stft(center=True, pad_mode="constant")
        spec = F.conv1d(x, self.dft, stride=HOP)[0]                         # [514, frames], frames = 1 + T // HOP
        bins = N_FFT // 2 + 1
        power = spec[:bins] ** 2 + spec[bins:] ** 2
        logmel = torch.log(self.mel @ power + LOG_GUARD).T                  # [frames, 128]
        # The extractor counts T // HOP valid frames and masks the one past them: drop it instead.
        logmel = logmel[: audio.shape[0] // HOP]
        mean = logmel.mean(0, keepdim=True)
        std = torch.sqrt(((logmel - mean) ** 2).sum(0, keepdim=True) / (logmel.shape[0] - 1))
        return ((logmel - mean) / (std + EPS))[None]                        # [1, frames, 128]

    def forward(self, audio):
        h = self.projector(self.encoder(self.features(audio)).last_hidden_state)   # [1, S, 1024]
        kv = []
        for layer in self.layers:
            a = layer.encoder_attn
            k = a.k_norm(a.k_proj(h).view(1, h.shape[1], -1, a.head_dim)).transpose(1, 2)[0]
            v = a.v_proj(h).view(1, h.shape[1], -1, a.head_dim).transpose(1, 2)[0]
            kv += [k, v]
        return torch.stack(kv)                                              # [2L, H, S, D]


class Align(nn.Module):
    """Word timing: the mel features and the encoder up to the alignment head's deepest block, then its two heads.
    Returns the word timestamp (CTC) head's log-probabilities per encoder frame [S, V] (80 ms) and the word boundary
    head's log-sigmoid start/end scores per spectrogram frame [T, 2] (10 ms), as the processor's aligner reads them."""

    def __init__(self, model, enc):
        super().__init__()
        self.enc, self.head = enc, model.alignment_head
        cfg = self.head.config
        self.ctc_layer, self.boundary_layer = cfg.word_timestamp_layer, cfg.word_boundary_layer

    def forward(self, audio):
        e = self.enc.encoder
        feats = self.enc.features(audio)                                    # [1, T, 128]
        h = e.subsampler(feats, None)
        pe = e.rotary_emb(h, torch.arange(h.shape[1])[None])
        states = {}
        for i, layer in enumerate(e.layers[: self.boundary_layer + 1]):    # the blocks past it don't matter here
            h = layer(h, attention_mask=None, conv_mask=None, position_embeddings=pe)
            states[i] = h
        ctc = self.head.word_timestamp_head[str(self.ctc_layer)](states[self.ctc_layer])
        projected = self.head.projector(states[self.boundary_layer], feats)
        boundary = self.head.word_boundary_head(projected)
        return ctc[0].log_softmax(-1), F.logsigmoid(boundary[0])


class Decode(nn.Module):
    def __init__(self, model):
        super().__init__()
        d = model.model.decoder
        self.embed, self.layers, self.norm, self.rotary, self.head = d.embed_tokens, d.layers, d.norm, d.rotary_emb, model.proj_out
        a = self.layers[0].self_attn
        self.kv_heads, self.head_dim = a.k_proj.out_features // a.head_dim, a.head_dim
        for i in range(len(self.layers)):
            self.register_buffer(f"k{i}", torch.zeros(1, self.kv_heads, MAX_TOKENS, self.head_dim))
            self.register_buffer(f"v{i}", torch.zeros(1, self.kv_heads, MAX_TOKENS, self.head_dim))

    def forward(self, token, pos, cross_kv):
        from transformers.models.cohere_asr_v2.modeling_cohere_asr_v2 import (
            apply_rotary_pos_emb,
        )
        h = self.embed(token)                                               # [1, 1, 1024]
        cos, sin = self.rotary(h, pos[None])
        seen = (torch.arange(MAX_TOKENS) <= pos).view(1, 1, 1, MAX_TOKENS)  # slots written so far, this one included
        for i, layer in enumerate(self.layers):
            a = layer.self_attn
            x = layer.input_layernorm(h)
            q = a.q_norm(a.q_proj(x).view(1, 1, -1, a.head_dim)).transpose(1, 2)
            k = a.k_norm(a.k_proj(x).view(1, 1, -1, a.head_dim)).transpose(1, 2)
            v = a.v_proj(x).view(1, 1, -1, a.head_dim).transpose(1, 2)
            q, k = apply_rotary_pos_emb(q, k, cos, sin)
            kc, vc = getattr(self, f"k{i}"), getattr(self, f"v{i}")
            kc[:, :, pos] = k
            vc[:, :, pos] = v
            o = F.scaled_dot_product_attention(q, kc, vc, attn_mask=seen, scale=a.scaling, enable_gqa=True)
            h = h + a.o_proj(o.transpose(1, 2).reshape(1, 1, -1))
            c = layer.encoder_attn
            x = layer.post_attention_layernorm(h)
            q = c.q_norm(c.q_proj(x).view(1, 1, -1, c.head_dim)).transpose(1, 2)
            o = F.scaled_dot_product_attention(q, cross_kv[2 * i][None], cross_kv[2 * i + 1][None], scale=c.scaling)
            h = h + c.o_proj(o.transpose(1, 2).reshape(1, 1, -1))
            h = h + layer.mlp(layer.final_layernorm(h))
        return self.head(self.norm(h))[:, 0]                                # [1, V]


class Pointwise(nn.Module):
    """A kernel-1 Conv1d as the Linear it is ([B, C, T] in and out), so the linear quantizer reaches it: the conformer's
    pointwise convolutions are 43 M parameters, 171 MB left at fp32 otherwise."""
    def __init__(self, conv: nn.Conv1d):
        super().__init__()
        assert conv.kernel_size == (1,) and conv.groups == 1 and conv.stride == (1,) and conv.padding == (0,)
        self.linear = nn.Linear(conv.in_channels, conv.out_channels, bias=conv.bias is not None)
        self.linear.weight = nn.Parameter(conv.weight.detach()[:, :, 0].clone())
        if conv.bias is not None:
            self.linear.bias = nn.Parameter(conv.bias.detach().clone())

    def forward(self, x):
        return self.linear(x.transpose(1, 2)).transpose(1, 2)


def quantize(model, quant):
    """Every linear of the encoder and decoder (and the head) at 8-bit dynamic activations with int8 per-channel
    (8da8w) or int4 group-32 (8da4w) weights: XNNPACK's kernels for both. A "-all" variant also turns the pointwise
    convolutions into linears first (exact) and stores the embedding at 4-bit group 32 (the LLM's embedding format,
    so react-native-executorch's runtime has the kernel): ~460 -> ~260 MB at 8da4w."""
    if quant == "fp32":
        return
    from torchao.quantization import Int8DynamicActivationIntxWeightConfig, quantize_
    from torchao.quantization.granularity import PerAxis, PerGroup
    # Mixed precision: these stay at 8-bit, the rest at 4-bit. Chosen by a per-module sensitivity scan (teacher-forced
    # KL against fp32, each group quantized alone, on FLEURS and Common Voice calibration clips): the head, the
    # projector and the decoder carry most of 4-bit's damage; the encoder's is spread thin.
    mixes = {"mixa": ["proj_out", "model.multi_modal_projector", "model.decoder.layers"]}
    mixes["mixb"] = mixes["mixa"] + [f"model.encoder.layers.{i}" for i in (15, 16, 17, 18)]
    keep8 = mixes.get(quant.split("-")[0])
    base, _, extra = ("8da4w", "", "all") if keep8 else quant.partition("-")
    bits, gran = {"8da8w": (torch.int8, PerAxis(0)), "8da4w": (torch.int4, PerGroup(32))}[base]
    model.proj_out.weight = nn.Parameter(model.proj_out.weight.detach().clone())   # untie the head from the embedding
    if extra == "all":
        swapped = 0
        for module in list(model.model.encoder.modules()):
            for name, child in list(module.named_children()):
                if isinstance(child, nn.Conv1d) and child.kernel_size == (1,) and child.groups == 1:
                    setattr(module, name, Pointwise(child)); swapped += 1
        print(f"pointwise convolutions as linears: {swapped}", flush=True)
        # ExecuTorch's own embedding quantizer, as the LLM's export_llm "4,32": it lowers to
        # quantized_decomposed.embedding_4bit (torchao's IntxWeightOnlyConfig leaves dequantize_affine, no ET kernel).
        from executorch.examples.models.llama.source_transformation.quantize import (
            get_quant_embedding_transform,
        )
        get_quant_embedding_transform("4,32")(model.model.decoder)
    elif extra:
        raise SystemExit(f"unknown quant {quant}")
    lin = lambda m, fqn: isinstance(m, nn.Linear) and "alignment_head" not in fqn
    at8 = lambda fqn: bool(keep8) and any(fqn == k or fqn.startswith(k + ".") for k in keep8)
    if keep8:
        quantize_(model, Int8DynamicActivationIntxWeightConfig(weight_dtype=torch.int8, weight_granularity=PerAxis(0)),
                  filter_fn=lambda m, fqn: lin(m, fqn) and at8(fqn))
    quantize_(model, Int8DynamicActivationIntxWeightConfig(weight_dtype=bits, weight_granularity=gran),
              filter_fn=lambda m, fqn: lin(m, fqn) and not at8(fqn))
    # Word timing: the CTC head is a 768 -> 14965 pointwise convolution, 46 MB in fp32; as a linear at 8-bit it is
    # 11.5 MB. The word boundary head (1.9M weights) stays fp32.
    heads = model.alignment_head.word_timestamp_head
    for name, child in list(heads.named_children()):
        heads[name] = Pointwise(child).linear                   # the head transposes itself: [B, S, 768] in
    quantize_(heads, Int8DynamicActivationIntxWeightConfig(weight_dtype=torch.int8, weight_granularity=PerAxis(0)),
              filter_fn=lambda m, fqn: isinstance(m, nn.Linear))


def s_of(t):
    """Encoder frames for T samples: T // HOP mel frames, then three stride-2 convolutions (kernel 3, padding 1)."""
    s = t // HOP
    for _ in range(3):
        s = (s - 1) // 2 + 1
    return s
