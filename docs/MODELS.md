# CoreML Model Contract & Sources

`MeshLockKit` ships **no neural network weights**. Stage the CoreML bundles below in your app bundle (`Bundle.main` or `CoreML/`) or pass a directory via `MeshLockConfig(coreMLDirectory:)`.

## Required & Optional Bundles

| Bundle Name | Required | Upstream Source & License | Inputs | Outputs |
| --- | --- | --- | --- | --- |
| `DINOv2Small` | Yes | [Meta DINOv2-Small-Reg4](https://github.com/facebookresearch/dinov2) (`dinov2_vits14_reg`) · **Apache-2.0** | `rgb`: `fp32 [1, 3, 224, 224]` (ImageNet-normalized RGB) | `patch_tokens`: `fp32 [1, 256, D]` (e.g. `D = 384`)<br>`cls_token`: `fp32 [1, D]` |
| `FoundationPoseRefine` | Yes | [NVIDIA FoundationPose ONNX](https://huggingface.co/nvidia/foundationpose/tree/18d8309afc9790cddc03a1d50bc69954dc058693) (`refiner_net.onnx`) · **NOML** | `render_input`: `fp32 [B, 6, 160, 160]` (`B ∈ [1, 64]`, default `1`)<br>`obs_input`: `fp32 [B, 6, 160, 160]` | `trans`: `fp32 [B, 3]`<br>`rot`: `fp32 [B, 3]` |
| `FoundationPoseRefine_B16` | Optional | Same as `FoundationPoseRefine` exported with fixed `B = 16` for ANE throughput | `render_input`: `fp32 [16, 6, 160, 160]`<br>`obs_input`: `fp32 [16, 6, 160, 160]` | `trans`: `fp32 [16, 3]`<br>`rot`: `fp32 [16, 3]` |
| `FoundationPoseScoreFeature` | Yes | [NVIDIA FoundationPose ONNX](https://huggingface.co/nvidia/foundationpose/tree/18d8309afc9790cddc03a1d50bc69954dc058693) (`score_net.onnx`, encoder) · **NOML** | `render_input`: `fp32 [B, 6, 160, 160]` (`B ∈ [1, 64]`, default `16`)<br>`obs_input`: `fp32 [B, 6, 160, 160]` | `feat`: `fp32 [B, 512]` |
| `FoundationPoseScoreCross` | Yes | [NVIDIA FoundationPose ONNX](https://huggingface.co/nvidia/foundationpose/tree/18d8309afc9790cddc03a1d50bc69954dc058693) (`score_net.onnx`, cross-attention head) · **NOML** | `feats`: `fp32 [1, L, 512]` (`L ∈ [1, 512]`) | `score_logit`: `fp32 [1, L]` |

Both `.mlmodelc` (precompiled) and `.mlpackage` (auto-compiled and cached on first load) formats are accepted.

## One-Command Model Export

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r scripts/requirements.txt
python scripts/export_models.py --out-dir ./CoreML
```

This downloads Meta's stock DINOv2-Small-Reg4 (`dinov2_vits14_reg`, **Apache-2.0**) and the NVIDIA FoundationPose pinned ONNX release (`18d8309afc9790cddc03a1d50bc69954dc058693`, **NOML**, SHA-256 verified), then outputs all five `.mlpackage` bundles (`DINOv2Small.mlpackage`, `FoundationPoseRefine.mlpackage`, `FoundationPoseRefine_B16.mlpackage`, `FoundationPoseScoreFeature.mlpackage`, `FoundationPoseScoreCross.mlpackage`) into `./CoreML`. Drag those bundles into Xcode or pass `./CoreML` to `MeshLockConfig(coreMLDirectory:)`. The FoundationPose exporter also writes `NOTICE.txt` for NOML §3.1 redistribution.

Individual exporters are available for targeted rebuilds: `python scripts/export_dinov2_coreml.py --out-dir ./CoreML` and `python scripts/export_foundationpose_onnx.py --download --out-dir ./CoreML` (see `--help` for `--only`, `--skip-b16`, `--verify`, `--backbone`, and other options).

## Tensor & Coordinate Conventions

- **Crop tensors (`[B, 6, 160, 160]`):** Channels `0...2` are RGB in `[0, 1]`; channels `3...5` are centered-object-frame XYZ coordinates normalized by mesh radius (`(p_cam - t_hypothesis) / radius`), zeroed where depth is invalid or `|norm| >= 2`.
- **Crop ratios:** `RefineNet` uses `1.2 × diameter`; `ScoreNet` uses `1.1 × diameter`.
- **Rotation delta (`rot`):** Axis-angle vector in radians scaled by `rot_normalizer = 20°` (`0.34906585 rad`), applied in the bounding-box-centered CAD frame (`PoseMath.applyRefineDelta`).
- **Detector metadata (optional):** CoreML `userDefinedMetadata` may set `meshlock.min_detection_score` (float string) and `meshlock.detector_id` to override the SDK's default detection peak threshold (`0.245`).

## Licensing & Redistribution

- Review the [NVIDIA Open Model License (NOML)](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/) before downloading or redistributing FoundationPose conversions. Per NOML §3.1, redistributed apps must bundle a copy of the agreement and a `Notice` file stating: `Licensed by NVIDIA Corporation under the NVIDIA Open Model License`.
- See [`THIRD_PARTY_LICENSES.md`](../THIRD_PARTY_LICENSES.md) for all component notices.
