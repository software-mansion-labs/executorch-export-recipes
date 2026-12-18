# D1 Omni 600M multimodal decisions

This recipe exports the shared backbone, vision and audio encoders and decision head of
[LiquidAI/d1-omni-600M](https://huggingface.co/LiquidAI/d1-omni-600M/tree/02b55d7076f15129e59ab3f94783f32c4b088674).
The [LFM license](https://huggingface.co/LiquidAI/d1-omni-600M/blob/02b55d7076f15129e59ab3f94783f32c4b088674/LICENSE)
applies to the upstream model. Each variant produces one program
with three inference methods and the matching tokenizer. No generation loop
or KV cache is needed.

## Export

From the repository root on Apple Silicon with Python 3.10, run

```sh
model=exporter_models/d1_omni_600m
out=exports/d1_omni_600m/xnnpack

uv run --project "$model" --locked exporter export d1_omni_600m --backend xnnpack --output-dir "$out"
uv run --project "$model" --locked exporter export d1_omni_600m --backend xnnpack --variant fp32 --output-dir "$out"
```

By default the recipe fetches the pinned source files. For an offline export, set
`D1_CHECKPOINT` to a directory containing `encoder.py`, `vision.py`, `audio.py`, `config.json`,
`model.safetensors` and `tokenizer.json` from that revision. The recipe checks the
hash of each Python source file before importing it. Both variants copy the same tokenizer.

The default variant quantizes the backbone and audio linear layers with dynamic int8 activations
and int4 weights in groups of 32. The embedding, vision encoder, projector and decision head stay in FP32.

## Runtime contract

One question per call. The embedded `get_model_schema` describes the dynamic
sequence length S (2 to 512 tokens, including delimiters). The 512 in the
configuration is the upper bound. The two masks are bytes, with 1 for valid
entries.

For a text request, use a zero prefix length. For media, run one encoder,
then supply its output and the active prefix length to `forward`.

| Method | Input | Active prefix length |
| --- | --- | ---: |
| `encode_vision` | FP32 RGB [1, 3, 256, 256], normalized with pixel / 127.5 − 1 | 64 |
| `encode_audio` | FP32 mono PCM [1, 32000] at 16 kHz, padded with silence | 25 |

Each method returns FP32 [1, 64, 1024]. Audio pads its last 39 slots
so both encoders can share the same destination tensor. The vision path
uses a single crop. The audio path processes two seconds of audio.

### Forward

| Ordered input | Shape | Type |
| --- | --- | --- |
| Token IDs | 1 × S | int64 |
| Valid token mask | 1 × S | uint8 |
| Option marker positions | 1 × 32 | int64 |
| Active option mask | 1 × 32 | uint8 |
| Question type | 1 | int64 |
| Media embeddings | 1 × 64 × 1024 | float32 |
| Active prefix length | 1 | int64 |

Use the checkpoint's [prompt formatter](https://huggingface.co/LiquidAI/d1-omni-600M/blob/02b55d7076f15129e59ab3f94783f32c4b088674/prompt.py)
with `max_len=512 - prefix_length` and the matching modality. Prepend
one placeholder ID per active media slot. Mark those positions valid and
offset every active marker by the prefix length. Fill unused positions with zero. The head gathers all slots
before masking them, so even unused indices must be in bounds.

The output is 1 × 32 FP32 logits. Select active entries and apply softmax.
For text only, first divide by the checkpoint temperature for the question
type and active option count.
Choice (0) follows label order. Score (1) takes the expected zero-based level.
Boolean (2, upstream `noul`) reads the second probability as P(true).

## Verification

Both XNNPACK variants passed host checks of `get_model_schema` and the
method names, input/output counts, shapes and dtypes. The execution plans
contain 139 XNNPACK partitions for the backbone, 50 for vision and 146 for
audio. These counts do not measure time spent in the delegate.

Each variant reproduced the logits of its previous text-only export exactly
on nine inputs covering choice, boolean, score, escaped delimiters, a full
512-token prompt and 32 options. The FP32 and 8da4w winners differed on
the synthetic 32-choice prompt.

With the question “What color is the image?” and options red, green and
blue, FP32 classified all three solid RGB test images correctly. The 8da4w
model classified red and green correctly but selected green for blue.
Both variants selected volume for a synthetic recording of “Please turn
the volume up” padded to two seconds. Check quality on representative
inputs before setting confidence thresholds.

| Artifact | SHA-256 |
| --- | --- |
| d1_omni_multimodal_xnnpack_8da4w.pte | `1185d8f8a7d3cded8e573a2ef666d8e4973a202d8aa7dd8c5393d60a9a89d1c1` |
| d1_omni_multimodal_xnnpack_fp32.pte | `8ac408d76643f02378230094f70ead4c5e99d24e69d3d9d532a32add6aea829e` |
| tokenizer.json | `1efc3a6609abf6b63b1f47188d139f3b59973a6a434dffe970a7261a51ed2711` |
