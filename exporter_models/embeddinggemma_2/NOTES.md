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

The benchmark fixtures use a [cat photo](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/pipeline-cat-chonk.jpeg) and four seconds of [JFK speech](https://huggingface.co/datasets/Xenova/transformers.js-docs/resolve/main/jfk.wav). The generator records eager embeddings from the checkpoint and verifies the export wrappers on those inputs. The other cases include text, code, a mixed prompt, and the two backbone sequence bounds.

```sh
model=exporter_models/embeddinggemma_2
uv run --project "$model" python "$model/validate.py" prepare \
  exports/embeddinggemma_2/fixtures cat.jpg jfk.wav --raw-media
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

## Benchmarks with fused preprocessing

Galaxy S20+ and iPhone SE (3rd gen), using the React Native ExecuTorch main branch’s ExecuTorch 1.6 binaries. Timings include the PTE preprocessing methods, media encoders, prompt assembly, and backbone. Fixtures supply decoded, resized and normalized pixels and decoded mono PCM. App launch and tokenization are excluded.

The mixed fixture contains text, a cat photo, and four seconds of JFK speech. Warm results are medians of five calls after the first invocation and one warmup, with four threads.

| Fixture | Galaxy S20+ XNNPACK 8da4w | iPhone SE XNNPACK 8da4w | iPhone SE MLX + XNNPACK vision | iPhone SE MLX + Core ML vision |
| --- | ---: | ---: | ---: | ---: |
| Text | 34.77 ms | 28.74 ms | 28.31 ms | 28.24 ms |
| Code | 46.15 ms | 36.66 ms | 31.00 ms | 31.11 ms |
| Photo | 1,308.50 ms | 723.21 ms | 769.10 ms | 419.57 ms |
| Audio | 1,135.04 ms | 974.63 ms | 531.53 ms | 512.72 ms |
| Text + photo + audio | 2,493.16 ms | 1,878.42 ms | 1,210.62 ms | 884.89 ms |
| 2 tokens | 9.51 ms | 9.66 ms | 14.62 ms | 15.07 ms |
| 1,024 tokens | 2,965.48 ms | 1,871.16 ms | 783.30 ms | 806.84 ms |

### Lazy startup and peak memory

| Fused artifact | File size | Peak RSS | Program load | First text | First photo | First audio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Galaxy S20+ XNNPACK 8da4w | 536.9 MB | 850.0 MiB | 1.82 ms | 369.90 ms | 1,553.24 ms | 1,696.06 ms |
| iPhone SE XNNPACK 8da4w | 536.9 MB | 820.8 MiB | 1.16 ms | 157.68 ms | 809.64 ms | 1,193.68 ms |
| iPhone SE MLX + XNNPACK vision | 764.3 MB | 355.7 MiB | 0.25 ms | 4,751.15 ms | 1,049.11 ms | 2,829.96 ms |
| iPhone SE MLX + Core ML vision | 799.8 MB | 1,074.4 MiB | 0.31 ms | 4,649.96 ms | 5,427.76 ms | 3,377.40 ms |

Program load opens the mapped PTE. Text is the first inference in a fresh benchmark process. Photo and audio are the first encoder calls with the backbone already initialized. Peak RSS is the process high-water mark over all seven fixtures.

### Eager startup and peak memory

| Fused artifact | Eager load | First text | First photo | First audio | Peak RSS at ready | Peak RSS during run |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Galaxy S20+ XNNPACK 8da4w | 902.91 ms | 96.37 ms | 1,220.82 ms | 1,057.72 ms | 682.7 MiB | 849.8 MiB |
| iPhone SE XNNPACK 8da4w | 501.78 ms | 65.49 ms | 733.94 ms | 912.49 ms | 512.2 MiB | 784.1 MiB |
| iPhone SE MLX + XNNPACK vision | 1,015.91 ms | 3,827.27 ms | 951.62 ms | 2,766.65 ms | 219.3 MiB | 338.2 MiB |
| iPhone SE MLX + Core ML vision | 5,869.98 ms | 4,767.96 ms | 658.05 ms | 3,264.46 ms | 1,071.6 MiB | 1,079.2 MiB |

Eager load mirrors RNE's native method initialization before the first inference. Peak RSS during the run includes model loading.

All runs returned finite embeddings and eager and lazy runs matched cosine scores within 0.000001. The compressed exports exceeded the strict FP32 elementwise tolerance. The iPhone XNNPACK runs were nominal. The Apple hybrids ran at fair thermal state, except for the MLX + XNNPACK vision eager run, which started at serious and ended at fair.

## Verification with preprocessing methods

| Fused artifact | Bytes | SHA-256 |
| --- | ---: | --- |
| XNNPACK 8da4w | 536,891,904 | `1061df379b0abb64d0268fe3d460f4ed6db6dce41fa93567f151f4e5db29060b` |
| MLX + XNNPACK vision | 764,318,724 | `d336131453c8693a551e34ab51741f0996fbf1fa5dde1f7f0f36cd3b8a0e6cf1` |
| MLX + Core ML vision | 799,793,028 | `21b2a95196901af7200d8020bcc78568ef4ff62e2d8d7b6ce55299119204e0b6` |

The Galaxy S20+ reproduced the reference vision patches, patch coordinates,
and audio mask exactly with the full XNNPACK file. The maximum log-mel
absolute difference was 0.00515. Minimum benchmark cosine against Transformers was 0.96503 for XNNPACK on
the Galaxy, from the code fixture, and 0.99975 for the Core ML + MLX variant.

Both Apple files ran in the React Native Release app on iPhone SE
(3rd generation). Minimum cosine against Transformers across text, photo,
audio, and a text + photo + audio prompt was 0.98666 for XNNPACK vision and
0.99638 for Core ML vision. The RNE pipeline uses the shared image
preprocessor directly.
