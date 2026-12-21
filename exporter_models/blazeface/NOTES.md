# BlazeFace

The default size `back` keeps the 256×256 [back-camera model](https://huggingface.co/software-mansion/BlazeFace-ExecuTorch).
Use `--size short` for the 128×128 [BlazeFace Short model](https://huggingface.co/software-mansion/BlazeFace-Short-ExecuTorch).
Both return 896 pixel-space xyxy boxes, face probabilities and six landmarks
per box. Supply NCHW RGB floats in [-1, 1] and apply weighted NMS externally.

## Export BlazeFace Short

Run from the repository root on Apple silicon. The short model has its own
Python 3.11 lock because ExecuTorch 1.6.0 needs Python 3.11 or newer. The
harness still targets Python 3.10, so import its source via PYTHONPATH.
BlazeFace Short ships only on XNNPACK. Vulkan remains available for `back`.
The older environment pins in this directory and in `vulkan/` apply to `back`.

```sh
PYTHONPATH=src uv run --locked --project exporter_models/blazeface/short \
  python -m exporter.cli export blazeface --size short --backend xnnpack \
  --output-dir exports/blazeface/xnnpack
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

The XNNPACK file matched decoded LiteRT on all 896 boxes and landmark
coordinates, with a maximum confidence difference below 7e-8. Inputs were
the [three sample images](https://github.com/hollance/BlazeFace-PyTorch/tree/852bfd8e3d44ed6775761105bdcead4ef389a538)
(`1face.png`, `3faces.png`, `4faces.png`), a mirror of the first image and
two constant inputs (0 and -1). On a Galaxy S20+ 5G and an iPhone SE
(3rd generation), native XNNPACK output matched the host byte for byte.
Native forward on the Galaxy took 1.54 ms, compared with 1.52 ms on the SE.

## React Native results

Median milliseconds per awaited `useKeypointDetector().detectKeypoints` call
in a release app with React Native 0.86.3 and RNE 1.1 development sources.
The same input buffer was reused. The 640×480 sample centers a 480×480
resize of the first image on gray. Timings include worklet dispatch,
letterboxing, normalization, inference, weighted NMS and coordinate scaling.
Each cell reports the median of three run medians, with 20 warm-ups and
100 timed calls per run.

| Device | XNNPACK 128×128 input | XNNPACK 640×480 input |
| --- | ---: | ---: |
| Galaxy S20+ 5G (Exynos 990) | 3.03 | 4.48 |
| iPhone SE (3rd generation) | 1.74 | 1.93 |

The two devices returned identical boxes, scores and six landmarks across
seven inputs. Both constant images produced no detections. This checks
conversion and integration on a small sample, not detection accuracy.
An experimental Vulkan build took 22.16 and 24.15 ms respectively on the
Galaxy. It was excluded from the release.
