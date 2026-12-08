# EmbeddingGemma 2

Source is [google/embeddinggemma-2](https://huggingface.co/google/embeddinggemma-2/tree/f9972ac22e696a105c482202646979e33e4b5a1e) at `f9972ac22e696a105c482202646979e33e4b5a1e`, under Apache-2.0. The recipe uses the pinned Hugging Face model and processor and fetches the weights at export time.

## XNNPACK

```sh
uv run --project exporter_models/embeddinggemma_2 exporter export embeddinggemma_2 \
  --backend xnnpack --output-dir exports/embeddinggemma_2/xnnpack
```

The PTE exposes three methods. A caller uses the upstream processor to tokenize text and code, resize and patch images and video frames, and extract the 128-bin features and validity mask for 16 kHz audio.

| Method | Contract |
| --- | --- |
| `encode_vision` | One image or sampled video frame, using the processor's 140-soft-token budget (1,260 patches). Pass `-1` for both coordinates of padded patches. Returns 140 rows of width 512 and an int32 mask. |
| `encode_audio` | One audio segment, right-padded to 1,120 feature frames with zero mask entries for padding. Returns 280 rows of width 512 and an int32 mask. |
| `forward` | Batch 1, 2–1,024 token positions, int64 token IDs, int32 attention mask, and an aligned float32 tensor with 512 channels per token. Returns one L2-normalized 768-dimension float32 embedding. |

The caller processes each media item separately, including one vision call per sampled video frame. Insert valid rows from each encoder in the processor's placeholder order for that modality and pass the combined tensor to `forward`. Pass zeros for the aligned media tensor at text and padding positions. Select the number of frames or media items before preprocessing so the expanded sequence fits 1,024 tokens. Each call accepts a single prompt.

## MLX and XNNPACK on iOS

```sh
uv run --project exporter_models/embeddinggemma_2 exporter export embeddinggemma_2 \
  --backend mlx --output-dir exports/embeddinggemma_2/mlx
```

This recipe lowers the shared embedding method and audio encoder to MLX.
The vision method uses XNNPACK, including for video frames. The native
runtime needs both delegates enabled. Use the iOS device slice and provision
`mlx.metallib` from the same React Native ExecuTorch release as the MLX library.
The delegate serialization uses the ExecuTorch 1.6 wire format
(`StackNode` at union value 112).

## Real-input validation

Fixture sources are the [cat photo](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/pipeline-cat-chonk.jpeg), [JFK speech](https://huggingface.co/datasets/Xenova/transformers.js-docs/resolve/main/jfk.wav), and [concert video](https://huggingface.co/datasets/merve/vlm_test_images/resolve/main/concert.mp4). The fixture generator uses ffmpeg to take the first four seconds of speech and three video frames at 1 fps. It runs the original Transformers forward pass with attention-mask mean pooling and L2 normalization, compares the export adapters, and writes preprocessed inputs and reference embeddings for identical host and device checks. It also checks the minimum and maximum backbone lengths, including padding and the sliding-window boundary.

```sh
uv run --project exporter_models/embeddinggemma_2 \
  python exporter_models/embeddinggemma_2/validate.py prepare \
  exports/embeddinggemma_2/fixtures cat.jpg jfk.wav concert.mp4
uv run --project exporter_models/embeddinggemma_2 \
  python exporter_models/embeddinggemma_2/validate.py check \
  exports/embeddinggemma_2/xnnpack/embeddinggemma_2_fp32_xnnpack.pte \
  exports/embeddinggemma_2/fixtures
```

The FP32 embedding tolerance is `atol=rtol=1e-4`. The eager adapters passed all
eight cases with maximum absolute error `8.06e-8`. The recipe PTE's method
metadata and embedded RNE schema matched the declared contract. Host runtime
parity passed all eight cases with maximum absolute error `9.75e-5`.

The media fixtures were prepared with FFmpeg 8.1.2. Source SHA-256 values:

| File | SHA-256 |
| --- | --- |
| `cat.jpg` | `88b9eb3e6ec026c5ab96aab516f4a4a2773522a474abc52e934a52d86bba21e5` |
| `jfk.wav` | `aa81c2552465568567e670f3823117e633900d16bd6202346a72f3c8464c74c8` |
| `concert.mp4` | `63e7da1ecf0e1d0079d0d31e0fa3a7a13730daef28d8ea1741cfae23611ba7c4` |

## Device runners

`device/` builds a benchmark against the installed headers and binaries in
the neighboring `react-native-executorch` repository's `main` checkout. It
runs the ExecuTorch native module with the same binary fixtures as the host.
Timing begins after reading the fixtures, and includes media inference,
prompt assembly and backbone inference. It reports the first invocation
separately from warmed median and p95, and reports peak process RSS.

```sh
RNE_NATIVE="$(cd ../react-native-executorch/packages/react-native-executorch/third-party && pwd)"
cmake -S exporter_models/embeddinggemma_2/device -B exports/eg2-android -G Ninja \
  -DCMAKE_TOOLCHAIN_FILE="$ANDROID_NDK_HOME/build/cmake/android.toolchain.cmake" \
  -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-28 -DANDROID_STL=c++_shared \
  -DCMAKE_BUILD_TYPE=Release -DET_NATIVE="$RNE_NATIVE"
cmake --build exports/eg2-android
```

Push the runner, fixtures, PTE, and the `arm64-v8a` shared libraries to an
ADB shell directory. Include the NDK's `libc++_shared.so` and, if required by
the core binary, `libfbjni.so` from the React Native Gradle dependency.
Use the core binary's SONAME (or a symlink with that name). Set
`LD_PRELOAD=./libexecutorch.so` to share the core registry with the delegate.

```sh
LD_PRELOAD=./libexecutorch.so LD_LIBRARY_PATH=. ./embedding_bench \
  ./libxnnpack_executorch_backend.so embeddinggemma_2_fp32_xnnpack.pte \
  fixtures 2 10 0.0001
```

On iOS, configure a device build with `-G Xcode -DCMAKE_SYSTEM_NAME=iOS
-DCMAKE_OSX_ARCHITECTURES=arm64 -DCMAKE_OSX_DEPLOYMENT_TARGET=18.0`, the same
`ET_NATIVE`, and `-DET_BUNDLE_ID=<your-development-bundle-id>`. Build and sign
the `embedding_bench` target. Install with `xcrun devicectl device install app`,
copy the PTE and fixtures into the app's `Documents` directory, then launch
with `xcrun devicectl device process launch --console`. After the bundle ID,
pass the PTE filename, warmup count, measured iteration count, tolerance and
optionally the fixture names. For memory-constrained runs, pass
`--release-methods` before the fixture names. That mode unloads delegates
as stages complete, so its timings include method reinitialization.

For Core ML diagnostics, set `DEVICECTL_CHILD_EMBEDDINGGEMMA_COREML_COMPUTE_UNIT`
when launching with `devicectl` to override the artifact's compute units.

## Physical-device results

The device binaries came from React Native ExecuTorch `main` at
`5129316f3f80528abe58b6806e2a2b918962c1a8`, with the pinned `v0.11.5-libs`
runtime (ExecuTorch 1.6.0). The Galaxy S20+ uses Exynos 990 and Android 13.
The iPhone SE (3rd generation) runs iOS 27.2.1. Both phones were cabled.

| Fixture | Prompt tokens | Galaxy S20+ median / p95 | iPhone SE median / p95 |
| --- | ---: | ---: | ---: |
| Text | 17 | 79.47 / 99.45 ms | 48.53 / 50.63 ms |
| Code | 26 | 105.18 / 105.56 ms | 72.09 / 74.29 ms |
| Image | 134 | 6.523 / 6.578 s | 5.170 / 6.279 s |
| Audio | 104 | 2.770 / 2.829 s | 2.297 / 2.409 s |
| Three-frame video | 368 | 21.363 / 23.447 s | 17.771 / 17.866 s |
| Mixed | 613 | 31.594 / 31.931 s | 30.50 s first, 30.73 s second |

All six workloads passed parity on both phones. The worst absolute error was
`9.76e-5`. The Galaxy also passed the 2- and 1,024-token bounds. The iPhone
passed the 1,024-token bound on this runtime. Measurements used four threads,
one warmup and five timed calls after the first invocation. The iPhone audio
case ran in a separate process. The iPhone mixed case used two calls with
`--release-methods` and peaked at 1.28 GiB RSS. Its times include reloading the
methods. Peak RSS for the Galaxy sweep was 2.82 GiB. Android thermal status rose
from 1 to 3, and iOS moved from fair to serious during its main sweep.

The benchmark PTE was 2,979,640,576 bytes, SHA-256
`fbb466c4a87b13f16309c33e63d1117267d83ee476edb847191810d5855490c5`.
The recipe with the embedded RNE schema produced a 2,979,641,600-byte PTE,
SHA-256 `3f23b923ec30c0c57cf91450f6522d6a087c74df971b90e57ec99d718fd253dd`.
That PTE passed all eight parity fixtures on both the macOS and Galaxy
runtimes. Offline inspection found 507 XNNPACK partitions in the backbone,
213 in vision and 461 in audio. Per-operator timings were unmeasured.

## Delegate investigation

- Fully delegated MLX FP32 passed text and code, audio, and both sequence bounds
  on the iPhone. The warmed medians were 40.90 ms for text, 45.28 ms for code and
  464.21 ms for audio. A static vision-mask rewrite fixed the returned token
  count. Image, video and mixed parity still failed, with minimum cosine
  similarities of 0.9654, 0.9829 and 0.9864 respectively.
- Core ML FP16 with CPU/GPU compute units passed text and code on the iPhone,
  with medians of 136.74 and 146.35 ms and maximum absolute error `2.46e-4`.
  The first text call took 46.82 s. Core ML failed while compiling the image
  partition because the device ran out of storage. The trial used iOS 18
  deployment, independent Core ML partitions per method, and an integer cast
  around the audio mask gather for Core ML's input dtype constraint.
- The Vulkan FP16 trial used a dynamic Vulkan backbone, a static Vulkan vision
  graph, 2,048-dimension texture limits, and XNNPACK audio. The Galaxy loaded
  the program and registered both delegates. The ADB shell stopped responding
  before the first result. Vulkan has no correctness or latency result.
- An experimental 761 MiB dynamic INT8 XNNPACK build used per-channel linears
  and weight-only INT8 token embeddings with the original embedding scale.
  The host wheel lacks `quantized_decomposed::embedding_byte.dtype_out`, and
  Android's USB connection dropped during the artifact transfer.

### MLX with XNNPACK vision

The hybrid passed all eight iPhone cases at `atol=rtol=1e-4`. Its worst absolute
error was `8.98e-5`. The PTE contains one MLX backbone partition, 13 MLX audio
partitions and 213 XNNPACK vision partitions. It is 2,978,605,824 bytes,
SHA-256 `143ea6cc2a884db21868dac7b4fc10561e6996b6c294533d7db6f009efe7f4dc`.

| Fixture | First / second invocation |
| --- | ---: |
| Text | 5.608 s / 56.10 ms |
| Code | 58.32 / 66.26 ms |
| Image | 8.066 / 7.812 s |
| Audio | 5.992 / 3.381 s |
| Three-frame video | 18.437 / 19.675 s |
| Mixed | 28.118 / 28.262 s |

This run released methods between stages and used two calls per fixture, so
these are individual timings including method load. The iPhone's thermal state
changed from critical to serious. Peak process RSS was 939.8 MiB. This counter
does not measure GPU allocations.

The registered `--backend mlx` export produced a byte-distinct build of the
same size, SHA-256
`22dc39c6d02bd0f852326b768a4ddc2d8d3e1dd77e2fa324f0ca2ee6e3e34082`.
The delegate graphs had matching execution metadata and weight contents,
with different prefixes in some named weight references. The registered
artifact passed text and the full mixed prompt on the iPhone. The mixed
prompt took 23.980 s on the first call and 29.015 s on the second, with
maximum absolute error `8.98e-5`.

## 70-token vision experiment

The smaller XNNPACK build uses 630 patches and up to 70 soft tokens per image
or frame. The processor preserves aspect ratio, and the video fixture still
uses the same three frames. The FP32 checkpoint, audio encoder, and backbone
are shared with the 140-token experiment. The smaller variant is produced
through the experimental command below.

```sh
model=exporter_models/embeddinggemma_2
out=exports/embeddinggemma_2/vision70
uv run --project "$model" python "$model/validate.py" export-vision70 "$out"
uv run --project "$model" python "$model/validate.py" prepare \
  "$out/fixtures" cat.jpg jfk.wav concert.mp4 --vision-soft-tokens 70
uv run --project "$model" python "$model/validate.py" check \
  "$out/embeddinggemma_2_fp32_xnnpack_vision70.pte" "$out/fixtures" --vision-soft-tokens 70
```

Each budget used its matching processor setting for the inputs and eager
references. Both PTEs are 2,979,641,600 bytes. The FP32 runtime parity threshold
is `atol=rtol=1e-4` against each variant's own eager reference. Cross-budget
embedding cosine measures the change due to the visual token budget.

| Fixture | Prompt tokens at 140 / 70 | Eager cosine across budgets |
| --- | ---: | ---: |
| Photo | 134 / 67 | 0.97853 |
| Three-frame video | 368 / 206 | 0.97518 |
| Mixed | 613 / 384 | 0.97740 |

These are fixture-level comparisons. The paper's broader ablation reports a
larger quality drop for visual documents. [EmbeddingGemma 2 paper, section 3.4](https://arxiv.org/html/2610.37364v1#S3.SS4)

### Galaxy S20+ XNNPACK comparison

Both runs used the same photo and three video frames, four threads, one
warmup, and five timed calls after the first invocation. The timed interval
includes the vision encoder, prompt assembly, and backbone. Host preprocessing
is outside the interval. Android thermal status started at 0 in both runs and
ended at 3 for 140 tokens and 2 for 70 tokens.

| Fixture | First at 140 / 70 | Median / p95 at 140 | Median / p95 at 70 | Median speedup |
| --- | ---: | ---: | ---: | ---: |
| Photo | 8.55 / 3.49 s | 5.89 / 5.99 s | 2.59 / 2.62 s | 2.28× |
| Three-frame video | 18.14 / 7.97 s | 19.39 / 19.74 s | 8.33 / 8.65 s | 2.33× |

Peak process RSS in the two-fixture sweep was 1,679 MiB at 140 tokens and
1,541 MiB at 70 tokens. The 140-token PTE passed both checks. The 70-token
PTE missed the strict FP32 threshold on both fixtures, with maximum absolute
errors of `1.3500e-4` for the photo and `1.0234e-4` for video. Each had cosine
above `0.999999` against its own 70-token eager reference. Text, code, audio,
the mixed prompt, and both sequence bounds passed. On the host, the vision
validity masks matched eager. Both the delegated backbone with eager vision
and the eager backbone with delegated vision passed the final embedding
threshold for photo and video when tested separately. The complete delegated
path exceeded it for four values in the photo embedding and one in video.

The 70-token artifact SHA-256 is
`5b32673439be0f30589db168cdb12fae9d5925986ad9509d4fee5d2db45bbb28`.
The 140-token export remains the default.

## Split XNNPACK export

The split recipe packages each method of the 70-token build in a separate PTE.
Applications can ship the backbone alone for text and code, add vision for
images and video, and add audio for speech or other audio inputs. A mixed
prompt uses each encoder it needs and passes the assembled soft tokens to the
same backbone. In each encoder, keep the rows selected by `valid_tokens` and
insert them in placeholder order, as in the single-file caller contract.

| File | Method | Contract |
| --- | --- | --- |
| `embeddinggemma_2_backbone_fp32_xnnpack.pte` | `forward` | Token IDs, attention mask, and aligned 512-wide media tokens in, one normalized 768-dimensional embedding out. Text-only callers pass zeros for the media tensor. Carries the dynamic `get_model_schema`. |
| `embeddinggemma_2_vision70_fp32_xnnpack.pte` | `encode_vision` | 630 patches and their coordinates in, 70 512-wide soft-token rows and a validity mask out. Call once per image or sampled video frame. |
| `embeddinggemma_2_audio_fp32_xnnpack.pte` | `encode_audio` | Preprocessed audio padded to 1,120 frames and its mask in, 280 512-wide soft-token rows and a validity mask out. |

```sh
model=exporter_models/embeddinggemma_2
out=exports/embeddinggemma_2/split70
uv run --project "$model" exporter export embeddinggemma_2 --backend xnnpack \
  --local-spec "$model/xnnpack/config.split.json" --output-dir "$out"
uv run --project "$model" python "$model/validate.py" prepare \
  "$out/fixtures" cat.jpg jfk.wav concert.mp4 --vision-soft-tokens 70
uv run --project "$model" python "$model/validate.py" check "$out" "$out/fixtures"
```

Pass the component directory in place of the model file to `embedding_bench`.
The benchmark opens the vision and audio files when a fixture needs their
methods. `validate.py check` accepts `--compare-pte` pointing to the single-file
70-token build for an exact end-to-end comparison on the same host runtime.
It still reports strict FP32 parity against the matching eager references.

| Component | Bytes | SHA-256 |
| --- | ---: | --- |
| Backbone | 1,084,931,584 | `7a7e29f504d83a222fe82ab2b38a4099c78b8e108b4d973430aea439f9e39739` |
| Vision at 70 tokens | 671,554,304 | `9c9fd55f29e65252413130cadd094b02a3c9a2c21cb8499c254f362005555c5c` |
| Audio | 1,223,156,864 | `1e86e38fa5176edaf5dac7949a692975f214caed220c94dabb74d99c742c89a2` |

All three total 2,979,642,752 bytes. On the Galaxy, the backbone passed text
and code with both media files absent. The backbone and vision files produced
the photo embedding with audio absent, with the same `0.999999503` cosine and
strict tolerance miss as the single-file 70-token benchmark.

On the host, each component's method names, shapes, and dtypes matched the
split spec. The backbone's schema constant matched, and all eight final
embeddings matched the single-file 70-token PTE exactly. The split build
retained the strict eager tolerance misses for photo and video.

| Galaxy S20+ fixture | First / median / p95 | Cosine vs 70-token eager |
| --- | ---: | ---: |
| Photo | 3.42 / 2.51 / 2.55 s | 0.999999503 |
| Three-frame video | 7.74 / 8.04 / 8.09 s | 0.999999769 |

The Galaxy sweep used the same four-thread setup, one warmup, and five timed
calls after the first invocation. Thermal status rose from 0 to 1 and peak
process RSS was 1,541 MiB. Both cases reproduced the single-file maximum
absolute errors on this device.

| Fixture | Galaxy S20+ first / second | iPhone SE (3rd gen) first / second |
| --- | ---: | ---: |
| Text | 581.63 / 66.04 ms | 1,137.46 / 377.79 ms |
| Code | 85.95 / 89.66 ms | 463.12 / 281.49 ms |
| Photo | See five-call sweep above | 4.03 / 2.12 s |
| Audio | 3.35 / 2.54 s | 6.53 / 4.65 s |
| Three-frame video | See five-call sweep above | 7.01 / 5.63 s |
| Mixed | 14.03 / 13.64 s | 14.26 / 15.89 s |

Both phones used the React Native ExecuTorch `main` runtime listed above.
Text, code, audio, mixed, and both sequence bounds passed strict eager parity
on both phones. Photo and video exceeded the strict threshold while retaining
cosine above `0.999999` against the 70-token eager references. The iPhone ran
over USB and released methods between stages, so its two samples per fixture
include method loading. Its thermal state went from nominal to fair and peak
process RSS was 1,316 MiB. The Galaxy's second process kept methods loaded and
peaked at 2,736 MiB while running the mixed case and sequence bounds.
