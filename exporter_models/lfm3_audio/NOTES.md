# lfm3_audio

LiquidAI/LFM3-Audio-2B, pinned at revision
`9d49701c372d6011d900f6abb40c6b296fb706dd`, exported for **audio in, text
out** (ASR, speech translation to text, spoken questions). The text decoder is
the LFM3-1.7B architecture (`lfm3_text/NOTES.md`; code copied) with its own
weights under `lfm.model.`. Speech output (depth decoder, 12 codebooks,
LiquidCodec) is not exported: RNE has no audio-generating LLM runner.

## Contract

```
audio_encoder   f32[1, 400 + 160k] 16 kHz mono, k <= 2997 (30 s) -> f32[1, T, 2048], T = ceil((k + 1) / 8)
token_embedding i64[1, 1..256]                                   -> f32[1, S, 2048]
text_decoder    f32[1, 1..256, 2048], i64[S]                     -> f32[1, 128000]
```

The caller right-pads the clip the way the feature extractor does (to at
least 400 samples, then up to the next 160-sample hop); `get_model_schema`
declares the waveform dim as a range with step 160. One audio token per 8
mel frames (12.5 tokens/s). In the prompt, a clip is a bare run of T
`<|audio|>` tokens (no start/end markers). Context 8192. The constant method
`get_audio_frames_per_token` (8) lets the runner size the encoder output
without hardcoding the downsampler stride.

`text_decoder` adds a constant mask that sets `<|audio|>`, `<|audio_out|>`,
`<|audio_start|>` and `<|mixed_start|>` logits to -inf, which is what
upstream `generate(suppress_mixed=True, suppress_audio_out=True)` does for
text-only output, so an on-device sampler cannot switch into speech mode.

## Audio encoder (`_lfm3/audio.py`)

The log-mel front end is in the graph: a stride-160 conv1d against a
Hann-windowed DFT basis (no `aten.stft`), |X|^2, Slaney mel filters (from
`transformers.audio_utils.mel_filter_bank`, the extractor's own call), log10
clamped at -12, then (x + 4) / 4. Then three stride-2 convs, a 17-layer LFM2
trunk (short convs, attention limited to the last 32 tokens, causal) and the
LayerNorm/GELU projector. Against upstream `get_audio_features` (bf16
reference): per-token cosine >= 0.99985 on the 18.4 s Harvard-sentences clip
(230 tokens). Unquantized, like the VL vision tower.

## Results

Teacher-forced greedy vs HF (bf16), 18.4 s clip, 48 tokens, transcript "The
stale smell of old beer lingers. It takes heat to bring out the odor. ...":

| | size | worst prefill cos | greedy |
|---|---|---|---|
| eager vendored | | | 48/48 |
| xnnpack 8da4w | 1.72 GB | 0.99811 | 48/48 |
| mlx int4 | 1.16 GB | 0.99826 | 48/48 |
| mlx int8 | 2.02 GB | 0.99996 | 48/48 |

XNNPACK `audio_encoder`: 101 delegate calls. Attention uses 3-D `bmm` (a 4-D
matmul leaves expand copies on host: 122 -> 101 calls); the 49 RMSNorm means
stay on host, as in the text decoder. MLX: one delegate per method, with the
log-mel front end kept fp32 and the encoder RoPE built in-graph (MLX keeps a
`[:T]` slice of a constant table at its full length).

No Vulkan export: see `lfm3_text/NOTES.md`.

## Decoder cache rewinds

The text decoder saves the gated short-convolution input at each absolute token
position. This lets a decoder call reuse the preceding activations after a
rewind. Starting at zero uses zero left padding. The audio encoder, suppressed
logit IDs, and attention KV-cache geometry are unchanged.
