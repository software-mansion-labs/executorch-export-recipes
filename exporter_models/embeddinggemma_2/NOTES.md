# EmbeddingGemma 2

The recipes use Google's [EmbeddingGemma 2 checkpoint](https://huggingface.co/google/embeddinggemma-2) at revision `f9972ac22e696a105c482202646979e33e4b5a1e` under Apache-2.0. They cover text, code, images, sampled video frames, audio, and prompts that combine them.

## Export

```sh
model=exporter_models/embeddinggemma_2
uv run --project "$model" exporter export embeddinggemma_2 --backend xnnpack \
  --output-dir exports/embeddinggemma_2/xnnpack
uv run --project "$model" exporter export embeddinggemma_2 --backend coreml \
  --output-dir exports/embeddinggemma_2/coreml
```

XNNPACK uses dynamic INT8 activations with group-32 INT4 linear weights and INT8 token embeddings. The optional XNNPACK split is selected with `--local-spec "$model/xnnpack/config.split.json"`. It puts the shared backbone, vision encoder, and audio encoder in separate files so apps can fetch the components they use.

For the Core ML package, call `forward` on the XNNPACK file and call `encode_vision` and `encode_audio` on the Core ML file. The Core ML media encoders use FP16 compute and per-channel INT8 weight compression. The MLX package puts all three methods in one file. Its backbone and audio use group-64 INT8 MLX weights, and its vision encoder uses 8da4w XNNPACK.

Export MLX in the source-built ExecuTorch fork using the serialization format supported by the RNE 1.6 native binaries. See the [MLX build instructions](../../skills/backends/mlx/SKILL.md).

```sh
PYTHONPATH=src python -m exporter.cli export embeddinggemma_2 \
  --backend mlx --output-dir exports/embeddinggemma_2/mlx
PYTHONPATH=src python -m exporter.cli export embeddinggemma_2 \
  --backend mlx --variant int8_coreml_vision \
  --output-dir exports/embeddinggemma_2/mlx-coreml
```

The `int8_coreml_vision` variant puts all three methods in one PTE with
Core ML FP16 compute and INT8 weights for `encode_vision`, and group-64
INT8 MLX weights for `encode_audio` and `forward`. Load the file once on an
iOS runtime that registers both delegates and invoke the same methods.

## Runtime contract

| Method | Inputs | Outputs |
| --- | --- | --- |
| `forward` | `[1, L]` int64 token IDs, `[1, L]` int32 attention mask, and `[1, L, 512]` FP32 aligned media rows | `[1, 768]` normalized FP32 embedding |
| `encode_vision` | `[1, 630, 768]` FP32 patches and `[1, 630, 2]` int64 coordinates | `[1, 70, 512]` FP32 features and `[1, 70]` int32 validity mask |
| `encode_audio` | `[1, 1120, 128]` FP32 features and `[1, 1120]` int32 mask | `[1, 280, 512]` FP32 features and `[1, 280]` int32 validity mask |
| `preprocess_vision` | `[1, 483840]` FP32 packed buffer with normalized CHW pixels at the beginning, and `[2]` int32 resized height and width | Patches and coordinates for `encode_vision` |
| `preprocess_audio` | `[1, 179360]` FP32 mono 16 kHz PCM and `[1]` int32 valid sample count | Log-mel features and mask for `encode_audio` |

Use the checkpoint processor and pass `-1` for both coordinates of padded vision patches. Call the vision encoder once per image or sampled video frame. Insert valid media rows in placeholder order, with zeros at text or padding positions. The expanded prompt must have 2–1,024 tokens. The backbone embeds its dynamic input contract in `get_model_schema`.

The fused `_preprocess.pte` files include both preprocessing methods. Resize
each image to an aspect-ratio-preserving size that fits 630 patches, round each
side down to a multiple of 48, and normalize pixels to `[0, 1]` in CHW order.
The RNE task uses its existing image preprocessor for these steps.

## Verification

The fixtures use a [cat photo](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/pipeline-cat-chonk.jpeg), [JFK speech](https://huggingface.co/datasets/Xenova/transformers.js-docs/resolve/main/jfk.wav), and [concert video](https://huggingface.co/datasets/merve/vlm_test_images/resolve/main/concert.mp4). The generator uses four seconds of speech and three video frames sampled at 1 fps. It records eager embeddings from the checkpoint and verifies the export wrappers on those inputs. The other cases include text, code, a mixed prompt, and the two backbone sequence bounds.

```sh
model=exporter_models/embeddinggemma_2
uv run --project "$model" python "$model/validate.py" prepare \
  exports/embeddinggemma_2/fixtures cat.jpg jfk.wav concert.mp4
uv run --project "$model" python "$model/validate.py" check-frontends \
  exports/embeddinggemma_2/xnnpack/embeddinggemma_2_8da4w_xnnpack_preprocess.pte \
  exports/embeddinggemma_2/fixtures jfk.wav
```

Compile `device/` with CMake and set `ET_NATIVE` to the neighboring React Native ExecuTorch package's `third-party` directory. For Android, set the NDK toolchain, `ANDROID_ABI=arm64-v8a`, and `ANDROID_STL=c++_shared`. Launch from the directory with the native libraries and files.

```sh
LD_PRELOAD=./libexecutorch.so LD_LIBRARY_PATH=. ./embedding_bench \
  ./libxnnpack_executorch_backend.so embeddinggemma_2_8da4w_xnnpack_preprocess.pte \
  fixtures 1 5 0.0001
```

Pass a component directory for a split benchmark. For iOS, use `-G Xcode -DCMAKE_SYSTEM_NAME=iOS -DCMAKE_OSX_ARCHITECTURES=arm64 -DCMAKE_OSX_DEPLOYMENT_TARGET=18.0 '-DET_IOS_BACKENDS=Xnnpack;CoreML;MLX'`, sign the `embedding_bench` app, and place the model files and fixtures in its Documents directory. The iOS app accepts the model filename or component directory, warmup count, measured iteration count, tolerance, optional `--release-methods`, and optional fixture names.

For fused files, pass `--eager-load-methods` after the tolerance and before fixture names on either platform to mirror React Native ExecuTorch's eager method initialization.

## Device measurements

These inference measurements used the original encoder-input fixtures.

The devices used the neighboring React Native ExecuTorch `main` at
`6fc060c43a52be4fbfa238e1d71c4220bbee2a88` and its `v0.11.5-libs` binaries
(ExecuTorch 1.6). Timings exclude preprocessing. Vision used a 70-token budget
per image or frame. XNNPACK medians use four threads, one warmup, and five
timed calls after the first invocation. The MLX and Core ML columns report the
second call of a two-call run.

| Fixture | Galaxy S20+ XNNPACK | iPhone SE XNNPACK | iPhone SE Core ML + XNNPACK | iPhone SE MLX + XNNPACK | iPhone SE Core ML vision + MLX |
| --- | ---: | ---: | ---: | ---: | ---: |
| Text | 32.19 ms | 28.60 ms | 29.70 ms | 63.73 ms | 47.12 ms |
| Code | 43.20 ms | 37.21 ms | 36.77 ms | 30.98 ms | 31.15 ms |
| Photo | 1,257.32 ms | 751.06 ms | 468.15 ms | 709.19 ms | 405.89 ms |
| Audio | 1,134.69 ms | 1,026.90 ms | 502.46 ms | 426.23 ms | 448.03 ms |
| Mixed prompt | 6,852.79 ms | 4,776.94 ms | 2,389.08 ms | 3,510.10 ms | 2,284.84 ms |
| 2 tokens | 9.75 ms | 14.06 ms | 10.57 ms | 14.53 ms | 14.72 ms |
| 1,024 tokens | 3,023.42 ms | 2,715.92 ms | 1,953.28 ms | 744.47 ms | 773.86 ms |

The mixed prompt combines text, a cat photo, four seconds of JFK speech, and
three concert frames into one embedding.

| Fused artifact and device | File size | Peak RSS | Program load | First text | First photo | First audio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| XNNPACK 8da4w · Galaxy S20+ | 536.1 MB | 834.8 MiB | 1.10 ms | 368.38 ms | 1,480.34 ms | 1,623.15 ms |
| XNNPACK 8da4w · iPhone SE | 536.1 MB | 775.0 MiB | 0.37 ms | 160.97 ms | 826.37 ms | 1,237.39 ms |
| MLX + XNNPACK vision · iPhone SE | 763.5 MB | 325.3 MiB | 0.85 ms | 4,822.75 ms | 1,387.61 ms | 2,410.57 ms |
| MLX + Core ML vision · iPhone SE | 799.0 MB | 1,072.5 MiB | 0.77 ms | 4,724.72 ms | 5,165.37 ms | 2,502.54 ms |

Program load measures opening the memory-mapped PTE before lazy method
initialization. Text is the first inference in a fresh benchmark process.
Photo and audio show the first call to each encoder with the backbone already
initialized. Timings exclude app launch and preprocessing. Peak RSS is the
benchmark process high-water mark over the fixture run.

### Eager method loading

The native benchmark mirrored `eagerLoadMethods: true` using RNE's ExecuTorch 1.6 binaries. Eager load includes opening the PTE and initializing all methods in a fresh process. First-call times are measured after loading. Both exclude app launch and preprocessing.

| Fused artifact and device | Eager load | First text | First photo | First audio | Peak RSS at ready | Peak RSS during run |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| XNNPACK 8da4w · Galaxy S20+ | 896.47 ms | 108.82 ms | 1,229.04 ms | 1,086.45 ms | 667.9 MiB | 835.1 MiB |
| XNNPACK 8da4w · iPhone SE | 433.78 ms | 43.06 ms | 681.27 ms | 888.19 ms | 655.5 MiB | 826.4 MiB |
| MLX + XNNPACK vision · iPhone SE | 1,186.22 ms | 3,731.39 ms | 896.62 ms | 2,054.10 ms | 208.0 MiB | 331.1 MiB |
| MLX + Core ML vision · iPhone SE | 5,567.60 ms | 4,093.35 ms | 626.07 ms | 2,699.17 ms | 1,080.2 MiB | 1,087.5 MiB |

The iPhone started nominal for XNNPACK and MLX + XNNPACK vision, and fair for MLX + Core ML vision. All four eager runs produced finite outputs and matched the corresponding lazy runs' reported cosine scores on all eight fixtures.

### Output quality and artifact hashes

All five runs produced finite embeddings for all eight cases including the
sequence bounds. XNNPACK's minimum cosine against the
original eager reference was 0.96503, from the code fixture. Against the
matching quantized eager model on Android, the minimum was 0.99718. A small
held-out eager retrieval check preserved top-1 on six of six text queries
against nine candidate documents. The Core ML and MLX hybrid minimum cosine
was 0.96503 and 0.98650, respectively. The one-file Core ML + MLX
variant's minimum cosine was 0.99975, and its thermal state stayed nominal.
These compressed builds exceeded the strict FP32 elementwise tolerance.

The Galaxy photo thread sweep at thermal status 1 measured 2,010 ms with two
threads, 1,423 ms with four threads, and 1,655 ms with six threads. The main
Galaxy run moved from thermal status 0 to 1. The iPhone XNNPACK sweep went
from nominal to serious. The MLX hybrid stayed nominal.

| Device-tested package | Bytes | SHA-256 |
| --- | ---: | --- |
| XNNPACK 8da4w | 536,077,312 | `e2a8cf57dede8171b76201fc099620cf39e0d8ddd3a032046edbfd6a741c4bee` |
| MLX INT8 backbone/audio with 8da4w XNNPACK vision | 763,507,200 | `2fbf98938a0018e8353a64d90803aba27dc9fdf654fec0f35a0e15a18fd9fec6` |
| Core ML INT8 media file | 897,696,564 | `79c70749eca685bf1815a5973a39577fc524dd4849000a4e0da2af63a8056210` |
| Core ML INT8 vision with MLX INT8 backbone/audio | 798,981,504 | `0bdac03079f8f98f5c1023894981908d1663a0591d286054b9295b8303ec9517` |

The Core ML package totals 1,433,773,876 bytes with its XNNPACK companion.

The split XNNPACK package has a 213,484,160-byte backbone, a 149,179,008-byte
vision encoder, and a 173,415,552-byte audio encoder. The standalone
backbone's Galaxy medians were 30.59 ms for text and 41.80 ms for code.
The split package produced finite embeddings with the same reported cosine
as the fused package on all eight Galaxy fixtures.

## Verification with preprocessing methods

| Fused artifact | Bytes | SHA-256 |
| --- | ---: | --- |
| XNNPACK 8da4w | 536,891,904 | `1061df379b0abb64d0268fe3d460f4ed6db6dce41fa93567f151f4e5db29060b` |
| MLX + XNNPACK vision | 764,318,724 | `d336131453c8693a551e34ab51741f0996fbf1fa5dde1f7f0f36cd3b8a0e6cf1` |
| MLX + Core ML vision | 799,793,028 | `21b2a95196901af7200d8020bcc78568ef4ff62e2d8d7b6ce55299119204e0b6` |

The Galaxy S20+ reproduced the reference vision patches, patch coordinates,
and audio mask exactly with the full XNNPACK file. The maximum log-mel
absolute difference was 0.00515. The encoder benchmarks preserved the
previous reported cosine scores on all eight fixtures.

Both Apple files ran in the React Native Release app on iPhone SE
(3rd generation). Minimum cosine against Transformers across text, photo,
audio, and a text + photo + audio prompt was 0.98666 for XNNPACK vision and
0.99638 for Core ML vision. The RNE pipeline uses the shared image
preprocessor directly.
