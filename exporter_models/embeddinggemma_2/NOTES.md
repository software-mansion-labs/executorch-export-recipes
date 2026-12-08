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

The FP32 embedding tolerance is `atol=rtol=1e-4`. The eager adapter passed all eight cases with maximum absolute error `8.06e-8`. Device validation and benchmarks are in progress.
