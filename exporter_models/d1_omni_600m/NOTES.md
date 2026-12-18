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
uv run --project "$model" --locked exporter export d1_omni_600m --backend xnnpack --variant 8da8w --output-dir "$out"
uv run --project "$model" --locked exporter export d1_omni_600m --backend xnnpack --variant fp32 --output-dir "$out"
```

By default the recipe fetches the pinned source files. For an offline export, set
`D1_CHECKPOINT` to a directory containing `encoder.py`, `vision.py`, `audio.py`, `config.json`,
`model.safetensors` and `tokenizer.json` from that revision. The recipe checks the
hash of each Python source file before importing it. All variants copy the same tokenizer.

The quantized variants use dynamic int8 activations on the backbone and
audio linear layers. The 8da8w variant uses per-channel int8 weights and
8da4w uses int4 weights in groups of 32. The embedding, vision encoder,
projector and decision head stay in FP32.

## Runtime contract

One question per call. The embedded `get_model_schema` describes the dynamic
sequence length S (2 to 887 tokens, including the media prefix and delimiters). The 887 in the
configuration is the upper bound. The two masks are bytes, with 1 for valid
entries.

For a text request, use a zero prefix length. For media, run one encoder,
then supply its output and the active prefix length to `forward`.

| Method | Input | Active prefix length |
| --- | --- | ---: |
| `encode_vision` | FP32 RGB [1, 3, 256, 256], normalized with pixel / 127.5 − 1 | 64 |
| `encode_audio` | FP32 mono PCM [1, B, 1280] at 16 kHz and int64 sample count [1] | Up to 375 |

Both methods return FP32 [1, 375, 1024]. Only the active prefix is used.
The vision path uses a single crop. The audio path accepts up to 30 seconds.

1. Reject an empty clip or more than 480,000 samples. Pad a clip shorter than
   8,000 samples to half a second. Let N be this sample count.
2. Round up to B = ceil(N / 1280) blocks. Pad the last block with zeros and
   pass N separately to exclude that extra padding from mel normalization.
3. Compute the active prefix as ceil(floor(N / 160) / 8). One trailing
   partial mel frame can make this smaller than B.

### Forward

| Ordered input | Shape | Type |
| --- | --- | --- |
| Token IDs | 1 × S | int64 |
| Valid token mask | 1 × S | uint8 |
| Option marker positions | 1 × 32 | int64 |
| Active option mask | 1 × 32 | uint8 |
| Question type | 1 | int64 |
| Media embeddings | 1 × 375 × 1024 | float32 |
| Active prefix length | 1 | int64 |

Use the checkpoint's [prompt formatter](https://huggingface.co/LiquidAI/d1-omni-600M/blob/02b55d7076f15129e59ab3f94783f32c4b088674/prompt.py)
with `max_len=887 - prefix_length` and the matching modality. Prepend
one placeholder ID per active media slot. Mark those positions valid and
offset every active marker by the prefix length. Fill unused positions with zero. The head gathers all slots
before masking them, so even unused indices must be in bounds.

The output is 1 × 32 FP32 logits. Select active entries and apply softmax.
For text only, first divide by the checkpoint temperature for the question
type and active option count.
Choice (0) follows label order. Score (1) takes the expected zero-based level.
Boolean (2, upstream `noul`) reads the second probability as P(true).

## Verification

All three programs passed host checks of the embedded schema, method
names, tensor shapes and data types. The host ran clips from 0.5 to 30
seconds and a full 887-token prompt. A Galaxy S20+ arm64 release build
also ran 8da8w on text, an image and audio up to 30 seconds. Repeating
the first text and audio inputs after the longest clip reproduced their
probabilities exactly.

The host comparison used the same 95 text, 74 image and 69 two-second
audio questions at each precision. The checkpoint answered 181 of 238
correctly. For ordered scales this comparison counts the most likely
level. The set includes synthetic scenes and repeated commands, so check
quality on representative inputs before choosing confidence thresholds.

| Precision | Correct | Top answers changed from checkpoint |
| --- | ---: | ---: |
| fp32 | 181/238 | 0 |
| 8da8w | 176/238 | 5 |
| 8da4w | 172/238 | 24 |

| Artifact | SHA-256 |
| --- | --- |
| d1_omni_multimodal_xnnpack_8da4w.pte | `d09cce1a8e174f87bfe2b5428048a2f72cf58cba3609239f6faf540e89975a59` |
| d1_omni_multimodal_xnnpack_8da8w.pte | `550d4fbb12b8a69c0df6cadb73e4ea4d13863580c90918acfdcd8fc8dfdf5ceb` |
| d1_omni_multimodal_xnnpack_fp32.pte | `53a01c033fb5d004514f69ab32c6a51a49bb1ba05dc8def74803fa4665b97f50` |
| tokenizer.json | `1efc3a6609abf6b63b1f47188d139f3b59973a6a434dffe970a7261a51ed2711` |
