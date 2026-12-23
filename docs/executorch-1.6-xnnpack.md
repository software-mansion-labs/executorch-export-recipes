# ExecuTorch 1.6 XNNPACK re-export

Unlike the 1.4.1 bump ([executorch-1.4.1-bump.md](executorch-1.4.1-bump.md)), moving XNNPACK
exports from 1.4.1 to 1.6 is **not** a no-op: 1.6 lowers ops that 1.4.1 left to portable
kernels (`mean`, `max_pool2d_with_indices`, …), so graphs split into fewer delegates
(`selfie_segmentation`: 11 → 1, `blazeface`: 7 → 3).

The models below get an `xnnpack/pyproject.toml` on `executorch==1.6.0`; their other
backends stay on `../pyproject.toml` until they are re-exported and measured too.
The published files were exported from a source build of 1.6; `all_minilm_l6_v2` from
`uv run --project exporter_models/all_minilm_l6_v2/xnnpack` on macOS matches them byte for byte.

## Measured (Galaxy S26, Snapdragon, ET 1.6 runtime, median ms, 2026-12-22)

Same runtime for both columns; only the `.pte` differs.

| Variant | 1.4.1 export | 1.6 export | Speedup |
|---|---|---|---|
| `selfie_segmentation_xnnpack_fp32` | 12.9 | 3.1 | 4.17x |
| `blazeface_xnnpack_fp32` | 9.5 | 2.4 | 4.03x |
| `lfm_2_5_embedding_350m_xnnpack_8da4w` | 122.5 | 32.3 | 3.79x |
| `u2netp_xnnpack_int8` | 317.1 | 112.6 | 2.82x |
| `lfm_2_5_colbert_350m_xnnpack_8da4w` | 73.5 | 28.8 | 2.55x |
| `paraphrase_multilingual_minilm_l12_v2_xnnpack_8da4w` | 13.4 | 6.4 | 2.10x |
| `yolo26n_pose_640_xnnpack_int8` | 40.3 | 20.8 | 1.94x |
| `all_mpnet_base_v2_xnnpack_int8` | 14.3 | 7.9 | 1.80x |
| `all_minilm_l6_v2_xnnpack_int8` | 5.2 | 2.9 | 1.79x |
| `ssdlite320_mobilenet_v3_large_xnnpack_fp32` | 15.1 | 8.5 | 1.78x |
| `clip_vit_base_patch32_text_xnnpack_int8` | 14.6 | 8.3 | 1.76x |
| `facemesh_xnnpack_fp32` | 1.7 | 1.0 | 1.72x |
| `deeplab_v3_resnet50_xnnpack_int8` | 164.7 | 100.8 | 1.63x |
| `clip_vit_base_patch32_image_xnnpack_int8` | 14.8 | 10.3 | 1.44x |
| `fcn_resnet50_xnnpack_int8` | 144.3 | 100.6 | 1.43x |
| `style_transfer_candy_xnnpack_int8` | 254.0 | 257.1 | 0.99x |
| `efficientnet_v2_s_xnnpack_int8` | 20.6 | 23.3 | 0.88x |
| `lraspp_mobilenet_v3_large_xnnpack_int8` | 18.6 | 25.1 | 0.74x |
| `rfdetr_nano_xnnpack_int8` | 111.6 | 187.2 | 0.60x |

Only the models above 1.4x moved to 1.6. Sibling sizes (DeepLab r101/mbv3, FCN r101,
YOLO26 Pose 384/512, selfie landscape, U2NetP fp32, multi-qa) moved with their family.
`pp_ocrv6` does not: 1.6 rejects its `detect` method (`StaticConstantPad` invalid parameter).

## Outputs

Every moved file was compared with its 1.4.1 counterpart on the same input: fp32 files are
bit-identical, re-quantized int8/8da4w files reach cosine ≥ 0.995. YOLO26 Pose was checked on
40 VOC images (same detections, mean IoU 0.988, keypoints within 0.65 px) and ColBERT on real
queries (per-token cosine 0.995, same top-1 retrieval).

## XNNPACK now beats Vulkan for embedders

| Model | S26 XNNPACK / Vulkan | S10 (Mali) XNNPACK / Vulkan |
|---|---|---|
| all-MiniLM-L6-v2 | 2.9 / 3.9 | 20.0 / 39.4 |
| all-mpnet-base-v2 | 7.9 / 17.5 | 63.5 / 142.9 |
| paraphrase-multilingual-MiniLM-L12-v2 | 6.4 / 7.4 | 49.4 / 101.8 |
| CLIP ViT-B/32 text | 8.3 / 12.3 | 58.5 / 215.2 |
| CLIP ViT-B/32 image | 10.3 / 17.4 | 81.5 / 271.4 |
