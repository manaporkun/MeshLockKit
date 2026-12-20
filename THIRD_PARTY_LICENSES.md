# Third-Party Licenses & Notices

All source code authored in **MeshLockKit** (`Sources/MeshLockKit/`, `Tests/`, `core/`) is licensed under the **Apache License 2.0** (see [`LICENSE`](LICENSE)).

**No third-party source code is vendored in this repository, and no neural network weights (`.mlpackage`, `.mlmodelc`, `.onnx`, `.pth`) are distributed.** Host applications convert and stage model weights separately and must comply with each upstream model's license:

| Component | Upstream Project | License | Commercial Use |
| --- | --- | --- | --- |
| **DINOv2-Small-Reg4** (`dinov2_vits14_reg`) | [facebookresearch/dinov2](https://github.com/facebookresearch/dinov2) (Meta AI) | Apache-2.0 | Permitted under Apache-2.0 |
| **FoundationPose ONNX release** | [NVIDIA on Hugging Face](https://huggingface.co/nvidia/foundationpose/tree/18d8309afc9790cddc03a1d50bc69954dc058693) | [NVIDIA Open Model License (NOML)](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/) | Commercially usable subject to NOML terms |

## NVIDIA FoundationPose Redistribution Notice

When redistributing NVIDIA FoundationPose ONNX weights or Core ML conversions derived from the pinned Hugging Face release (`18d8309afc9790cddc03a1d50bc69954dc058693`), include a copy of the [NVIDIA Open Model License](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/) and a `Notice` text file containing the attribution required by NOML §3.1:

> Licensed by NVIDIA Corporation under the NVIDIA Open Model License
