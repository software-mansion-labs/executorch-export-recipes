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
uv run --project "$model" --locked exporter export d1_omni_600m --backend xnnpack --variant 8da4w --output-dir "$out"
uv run --project "$model" --locked exporter export d1_omni_600m --backend xnnpack --variant fp32 --output-dir "$out"

for backend in coreml vulkan mlx; do
  uv run --project "$model" --locked exporter export d1_omni_600m --backend "$backend" \
    --output-dir "exports/d1_omni_600m/$backend"
done
```

By default the recipe fetches the pinned source files. For an offline export, set
`D1_CHECKPOINT` to a directory containing `encoder.py`, `vision.py`, `audio.py`, `config.json`,
`model.safetensors` and `tokenizer.json` from that revision. The recipe checks the
hash of each Python source file before importing it. All variants copy the same tokenizer.

The quantized XNNPACK variants use dynamic int8 activations on the backbone and
audio linear layers. The default 8da8w variant uses per-channel int8 weights and
8da4w uses int4 weights in groups of 32. The embedding, vision encoder,
projector and decision head stay in FP32.

### Qualcomm QNN

Build on x86-64 Linux with the [QNN setup](../../skills/backends/qnn/SKILL.md)
and the [Software Mansion ExecuTorch fork](https://github.com/software-mansion-labs/executorch/tree/d99742545775bf316efdad4b374db9354200d0c5)
with QNN and XNNPACK enabled. The tested environment used Python 3.11,
PyTorch 2.15.0 CPU, TorchAO 0.18.0, Transformers 5.14.1 and QAIRT 2.51.0.260929.

```sh
PYTHONPATH="src:$PYTHONPATH" python -m exporter.cli export d1_omni_600m \
  --backend qnn --all-variants --output-dir exports/d1_omni_600m/qnn
```

The [QNN programs](https://huggingface.co/software-mansion/d1-omni-600M-ExecuTorch/tree/main/qnn)
target Hexagon v69, v73, v75, v79 and v81. Without `--all-variants`, the
default is v81. Match the filename suffix to the device's Hexagon version.
Only image requests use the HTP. Text and audio requests run on the CPU.

## Backend selection

The [published programs](https://huggingface.co/software-mansion/d1-omni-600M-ExecuTorch/tree/v1.1.0-dev)
use XNNPACK 8da8w on Android and MLX with Core ML vision on physical iOS
devices with a bounded MLX cache. The other exports are for comparison.

| Backend | Decision backbone | Vision tower and projector | Audio |
| --- | --- | --- | --- |
| xnnpack | XNNPACK | XNNPACK FP32 | XNNPACK |
| qnn | XNNPACK 8da8w | QNN FP16 | XNNPACK 8da8w |
| vulkan | XNNPACK 8da8w | Vulkan FP16 | XNNPACK 8da8w |
| coreml | XNNPACK 8da8w | Core ML FP16 | XNNPACK 8da8w |
| mlx | MLX 8-bit weights | Core ML FP16 | XNNPACK 8da8w |

Link all the backends in the selected row. The Apple variants target iOS 18
or newer. MLX requires a physical device and the matching Metal library.
The MLX export checks the operator numbering against the native runtime.
It uses groups of 64 for the linear and embedding weights. The decision
head keeps its original weights.

The Vulkan and Core ML defaults keep FP32 token embeddings. Add
`--variant 8da8w_fp16_embedding` to store the table in FP16 and convert only
the selected rows to FP32. This saves 128 MiB but changes some decisions.

Only vision has a fixed input shape. The Vulkan graph folds attention scaling
into the query projection and uses unmasked attention for the full crop.
The MLX graph slices precomputed rotary tables and selects marker rows
with `index_select`. This keeps the whole backbone in one delegate partition.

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

## XNNPACK verification

All three XNNPACK programs passed host checks of the embedded schema, method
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

## Exported files

| Artifact | SHA-256 |
| --- | --- |
| d1_omni_multimodal_xnnpack_8da4w.pte | `d09cce1a8e174f87bfe2b5428048a2f72cf58cba3609239f6faf540e89975a59` |
| d1_omni_600m_xnnpack_8da8w.pte | `550d4fbb12b8a69c0df6cadb73e4ea4d13863580c90918acfdcd8fc8dfdf5ceb` |
| d1_omni_multimodal_xnnpack_fp32.pte | `53a01c033fb5d004514f69ab32c6a51a49bb1ba05dc8def74803fa4665b97f50` |
| tokenizer.json | `1efc3a6609abf6b63b1f47188d139f3b59973a6a434dffe970a7261a51ed2711` |
| d1_omni_multimodal_coreml_8da8w.pte | `3dcd2a27607ee6828ae296953407c281f039058438438731d1edfea8c8dc534d` |
| d1_omni_multimodal_coreml_8da8w_fp16_embedding.pte | `5063570e9f665792c776e3d815719618012a08f17fe5e3c8fa7f108186d73914` |
| d1_omni_600m_coreml_mlx_int8.pte | `e4cd42db096d9a7587916e88c4a96d5fa97a05ca316901394e007b8b873b1019` |
| d1_omni_multimodal_vulkan_8da8w.pte | `d5579142958ccbaa34d9b94006ec845863885031d93d0e539d7e52a37a851474` |
| d1_omni_multimodal_vulkan_8da8w_fp16_embedding.pte | `2aa85e5cbcc318ed80417767ceb13c48069a12faabd214a28fff670a7080a8d7` |

## Device results

The native runner used the arm64 libraries from React Native ExecuTorch on
a Galaxy S20+ (SM-G986B) and iPhone SE (3rd generation). It replayed the same
238 labeled questions as the host test. Each time is the median across one
modality, including the encoder and decision call. Inputs were pretokenized
and media was already resized or decoded. Model loading, JS, tokenization
and file reads are excluded.

| Device and backend | Correct | Changed vs checkpoint | Text | Image | Audio |
| --- | ---: | ---: | ---: | ---: | ---: |
| Galaxy S20+ / XNNPACK | 176/238 | 9 | 121 ms | 716 ms | 270 ms |
| Galaxy S20+ / Vulkan | 177/238 | 8 | 126 ms | 697 ms | 272 ms |
| Galaxy S20+ / Vulkan, FP16 embeddings | 175/238 | 11 | 127 ms | 662 ms | 272 ms |
| iPhone SE 3 / XNNPACK | 176/238 | 9 | 129 ms | 783 ms | 303 ms |
| iPhone SE 3 / Core ML | 177/238 | 8 | 135 ms | 224 ms | 265 ms |
| iPhone SE 3 / Core ML, FP16 embeddings | 177/238 | 7 | 146 ms | 323 ms | 422 ms |
| iPhone SE 3 / MLX + Core ML, 64 MiB cache | 181/238 | 0 | 79 ms | 150 ms | 283 ms |
| iPhone SE 3 / MLX + Core ML, 256 MiB cache | 181/238 | 0 | 71 ms | 117 ms | 171 ms |

Device XNNPACK and MLX + Core ML picked different answers on nine questions.
MLX + Core ML matched the checkpoint on all nine. It got seven right where
XNNPACK was wrong, and XNNPACK got two right where the checkpoint was wrong.
That gives MLX + Core ML five more correct answers overall (181 versus 176).
The Core ML vision variant with an XNNPACK backbone is a separate export.

These runs share devices with other workloads. Some iOS runs resumed after
interruption. Treat the timings as directional. The Android Vulkan default
had a slower image p90 than XNNPACK (1,041 vs 752 ms). The iOS Core ML
default reduced median vision encoding from 575 to 15 ms. The two
XNNPACK device runs agreed on every answer. Four audio answers differed
from host XNNPACK, even though the number correct stayed the same.

### MLX memory and startup

The MLX + Core ML program has one MLX partition for the backbone, one
Core ML partition for vision and XNNPACK partitions for audio. It is
important to limit the MLX cache in the runtime. The program cannot set
the process-wide allocator limit.

The native runner used the cache function from
[React Native ExecuTorch #1718](https://github.com/software-mansion/react-native-executorch/pull/1718/commits/387e02d9d68ebb01dd8a8136ca3c1426f751cdfb)
with native libraries 1.0.4. It set `cache_limit_bytes` to 256 MiB through
the MLX backend before loading the program. All 20 warmup calls and 238
labeled calls completed in one process. The largest physical footprint
sampled after a call was 829 MiB and the last was 753 MiB. The largest
cache sample was 258 MiB. The recorded logits matched the 64 MiB run.
Loading took 7.41 s and the first text inference took another 3.81 s.
The runtimes differed between runs, so timing differences cannot be
attributed to the cache size alone.

In an earlier run with the default allocator settings, iOS terminated the runner with signal 9
after 53 labeled cases. The last sample showed a 2,088 MiB physical footprint
and 1,569 MiB in the MLX cache. The test runner then called
`mlx::core::set_cache_limit(64 * 1024 * 1024)` before loading the same program.
That run finished in one process. Its largest footprint sampled **after**
a call was 642 MiB. Transient allocations during inference can be higher.
This is a native test setting. Applications must configure it separately.

Loading all three methods took 9.77 s on that run. Before the labeled cases,
the runner executed four calls each for text, an image and a spoken command
repeated to 2, 10 and 30 seconds. The median of the last three 30-second
calls was 1.70 s. This checks length handling, not accuracy on long recordings.
The 238 decisions matched the reference winners. Probabilities still differ,
so evaluate any confidence threshold on representative data.
