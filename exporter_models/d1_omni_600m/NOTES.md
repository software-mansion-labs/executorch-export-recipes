# D1 Omni 600M text decisions

This recipe uses the text encoder and decision head of
[LiquidAI/d1-omni-600M](https://huggingface.co/LiquidAI/d1-omni-600M/tree/02b55d7076f15129e59ab3f94783f32c4b088674).
The [LFM license](https://huggingface.co/LiquidAI/d1-omni-600M/blob/02b55d7076f15129e59ab3f94783f32c4b088674/LICENSE)
applies to the upstream model. The checkpoint includes vision and audio weights.
Only the text path is loaded and exported. No generation loop or KV cache is needed.

## Export

From the repository root on Apple Silicon with Python 3.10, run

```sh
model=exporter_models/d1_omni_600m
out=exports/d1_omni_600m/xnnpack

uv run --project "$model" --locked exporter export d1_omni_600m --backend xnnpack --output-dir "$out"
uv run --project "$model" --locked exporter export d1_omni_600m --backend xnnpack --variant fp32 --output-dir "$out"
```

By default the recipe fetches the pinned source files. For an offline export, set
`D1_CHECKPOINT` to a directory containing `encoder.py`, `config.json`,
`model.safetensors` and `tokenizer.json` from that revision. The recipe checks the
encoder source hash before importing it. Both variants copy the same tokenizer.

The default variant quantizes encoder linear layers with dynamic int8 activations
and int4 weights in groups of 32. The embedding and decision head stay in FP32.

## Runtime contract

One question per call. The embedded `get_model_schema` describes the dynamic
sequence length S (2 to 512 tokens, including delimiters). The 512 in the
configuration is the upper bound. The two masks are bytes, with 1 for valid
entries. The text encoder has no media prefix.

| Ordered input | Shape | Type |
| --- | --- | --- |
| Token IDs | 1 × S | int64 |
| Valid token mask | 1 × S | uint8 |
| Option marker positions | 1 × 32 | int64 |
| Active option mask | 1 × 32 | uint8 |
| Question type | 1 | int64 |

Use the checkpoint's [prompt formatter](https://huggingface.co/LiquidAI/d1-omni-600M/blob/02b55d7076f15129e59ab3f94783f32c4b088674/prompt.py)
with `max_len=512`. Fill unused positions with zero. The head gathers all slots
before masking them, so even unused indices must be in bounds.

The output is 1 × 32 FP32 logits. Select active entries, divide by the checkpoint
temperature for the question type and active option count, then apply softmax.
Choice (0) follows label order. Score (1) takes the expected zero-based level.
Boolean (2, upstream `noul`) reads the second probability as P(true).

## Verification

Tested with the locked torch 2.14.0 and ExecuTorch 1.4.1 on macOS arm64.
Both programs expose `forward` and `get_model_schema`. Inspection of the
forward execution plans found 139 XNNPACK partitions per variant. This is a
partition count, not a measure of time spent on delegated operations.

The test used the original encoder, decision head and prompt.py at the pinned
revision. Nine inputs covered three settings commands, positive and negative
refund questions, a four-level urgency score, escaped marker text, a truncated
512-token state and a synthetic 32-choice question. Maximum absolute probability
error between eager FP32 and FP32 ExecuTorch was 0.0000027. All nine winners
matched. The 8da4w program matched the FP32 winner on eight of nine cases.
The synthetic 32-choice case changed winners. The largest probability shift
was 0.198. These checks cover integration, not calibration on a representative
dataset. Revalidate thresholds before relying on them for routing.

| Artifact | SHA-256 |
| --- | --- |
| d1_omni_text_xnnpack_8da4w.pte | `0c0930679f44ab20d4a8290b9b1d291482143c299750cb630952312fda63184f` |
| d1_omni_text_xnnpack_fp32.pte | `d2b16ecfd9f201627d6529d6806585ac1235a90ec3506b7125c539b5186bc9e7` |
| tokenizer.json | `1efc3a6609abf6b63b1f47188d139f3b59973a6a434dffe970a7261a51ed2711` |

### Android performance

Samsung SM-G986B (Exynos 990, Android 13), arm64 release build, XNNPACK 8da4w.
Each row uses three warmups followed by 20 sequential calls. The three
setting options and instructions stay fixed. Longer inputs extend the
state with repeated text. Token counts include the whole prompt. The last
row repeats the first input after the longer runs.

| Tokens | Native forward p50 / p95 (ms) | Async decide p50 / p95 (ms) |
| --- | --- | --- |
| 40 | 105.8 / 120.4 | 107.4 / 122.3 |
| 128 | 333.0 / 348.1 | 335.2 / 350.2 |
| 512 | 1728.1 / 1783.9 | 1732.7 / 1788.8 |
| 40 again | 119.2 / 139.7 | 121.1 / 141.7 |

Native time comes from the execution profiler. End-to-end time measures
the awaited call, including tokenization, worklet scheduling and decoding.
The p95 is the 19th sorted observation. One fresh app process took 768 ms
to load the local model and tokenizer and 203 ms for the first 40-token
decision. The OS file cache was not cleared.

Android dumpsys meminfo reported 173 MiB total app PSS before loading,
563 MiB after loading, 587 MiB after the nine verification cases and
247 MiB after disposal. These are snapshots, not peak memory.

All nine Android results matched the desktop 8da4w program within 1e-7
absolute probability error. Results are specific to this phone and workload.
