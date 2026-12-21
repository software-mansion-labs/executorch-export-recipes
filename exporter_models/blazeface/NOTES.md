# BlazeFace

The default size `back` keeps the 256×256 [back-camera model](https://huggingface.co/software-mansion/BlazeFace-ExecuTorch).
Use `--size short` for the 128×128 [BlazeFace Short model](https://huggingface.co/software-mansion/BlazeFace-Short-ExecuTorch).
Both return 896 pixel-space xyxy boxes, face probabilities and six landmarks
per box. Supply NCHW RGB floats in [-1, 1] and apply weighted NMS externally.

## Export BlazeFace Short

Run from the repository root on Apple silicon. The short model has its own
Python 3.11 lock because ExecuTorch 1.6.0 needs Python 3.11 or newer. The
harness still targets Python 3.10, so import its source via PYTHONPATH.
The 1.6.0 release wheel produced both programs tested with RNE on Android.
The older environment pins in this directory and in `vulkan/` apply to `back`.

```sh
for backend in xnnpack vulkan; do
  PYTHONPATH=src uv run --locked --project exporter_models/blazeface/short \
    python -m exporter.cli export blazeface --size short --backend "$backend" \
    --output-dir "exports/blazeface/$backend"
done
```

The loader checks the SHA-256 of Google's [MediaPipe BlazeFace Short Range FP16 v1](https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite)
before reading the weights with LiteRT. It converts the filters to PyTorch
layout and builds the two anchor grids in feature-map order. The existing
[BlazeFace-PyTorch](https://github.com/hollance/BlazeFace-PyTorch) front-camera
architecture matches this checkpoint. The older public PyTorch weights gave
different scores. See the [model license](https://huggingface.co/software-mansion/BlazeFace-Short-ExecuTorch/blob/main/LICENSE).

## Verification

Published with PyTorch 2.15.0 and ExecuTorch 1.6.0 at `v1.1.0-dev`.

| Backend | SHA-256 | Delegate partitions | Median forward |
| --- | --- | ---: | ---: |
| XNNPACK FP32 | `116e7bd51e41ec0910bc89b9bf2ec64fd63befcb7927b7400f75f2e1d12c1915` | 3 | 1.54 ms |
| Vulkan FP16 | `2c61ce8da8f6849af6e0453e8a9a3ae5471f4998a3c37d264fb8a4d87350bc08` | 1 | 4.12 ms |

Measured native forward on a Galaxy S20+ 5G (Exynos 990, Mali-G77, Android 13)
with RNE's ExecuTorch 1.6.0 libraries. Each figure is the median of three
interleaved runs with 20 warm-ups and 100 timed calls per run. Preprocessing
and NMS are excluded. Vulkan timings varied with device state.

Compared [three sample images](https://github.com/hollance/BlazeFace-PyTorch/tree/852bfd8e3d44ed6775761105bdcead4ef389a538)
(`1face.png`, `3faces.png`, `4faces.png`), a mirror of the first image and
two constant inputs (0 and -1). All inputs were resized directly to 128×128
to isolate the model. Android XNNPACK matched the host XNNPACK outputs
exactly. Against decoded LiteRT, box and landmark coordinates matched and
score error was below 7e-8. Both Android backends agreed on every threshold
decision at 0.5 and 0.75. For anchors scoring at least 0.5, Vulkan differed
from XNNPACK by at most 0.050 px for boxes and 0.039 px for landmarks.
Rejected anchors could differ substantially (up to 163 px on black input).
These checks cover conversion fidelity on six inputs, not task accuracy.

A separate Core ML FP16 experiment ran on macOS. iPhone validation is
pending. Only XNNPACK and Vulkan are published.
