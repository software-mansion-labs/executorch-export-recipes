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
