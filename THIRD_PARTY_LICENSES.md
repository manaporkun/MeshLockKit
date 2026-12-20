# Third-Party Licenses & Notices

All source code authored in **MeshLockKit** (`Sources/MeshLockKit/`, `Tests/`, `core/`) is licensed under the **Apache License 2.0** (see [`LICENSE`](LICENSE)).

**No neural network weights (`.mlpackage`, `.mlmodelc`, `.onnx`, `.pth`) are distributed in this repository.** Host applications convert and stage weights separately and must comply with each upstream model's license:

| Component | Upstream Project | License | Commercial Use |
| --- | --- | --- | --- |
| **DINOv2-Small-Reg4** (`dinov2_vits14_reg`) | [facebookresearch/dinov2](https://github.com/facebookresearch/dinov2) (Meta AI) | Apache-2.0 | Permitted under Apache-2.0 |
| **FoundationPose ONNX release** | [NVIDIA on Hugging Face](https://huggingface.co/nvidia/foundationpose/tree/18d8309afc9790cddc03a1d50bc69954dc058693) | [NVIDIA Open Model License (NOML)](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/) | Commercially usable subject to NOML terms |
| **meshoptimizer v1.3** *(vendored)* | [zeux/meshoptimizer](https://github.com/zeux/meshoptimizer) | MIT | Permitted under MIT |
| **CATIA V5 CGR specification** *(reference)* | [cadmpeg/cadmpeg](https://github.com/cadmpeg/cadmpeg) | CC-BY-4.0 | Clean-room implementation with attribution |

## NVIDIA FoundationPose Redistribution Notice

When redistributing NVIDIA FoundationPose ONNX weights or Core ML conversions derived from the pinned Hugging Face release (`18d8309afc9790cddc03a1d50bc69954dc058693`), include a copy of the [NVIDIA Open Model License](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/) and a `Notice` text file containing the attribution required by NOML §3.1:

> Licensed by NVIDIA Corporation under the NVIDIA Open Model License

## Vendored Dependencies

- `Sources/CMeshOptimizer/` contains selected source files from [zeux/meshoptimizer](https://github.com/zeux/meshoptimizer) v1.3 (`simplifier.cpp`, `indexgenerator.cpp`, `meshoptimizer.h`), Copyright (c) 2016-2026 Arseny Kapoulkine, distributed under the **MIT License**. Full license text: [`Sources/CMeshOptimizer/LICENSE.md`](Sources/CMeshOptimizer/LICENSE.md).

## Format Specifications

- `Sources/MeshLockKit/CATPartMeshLoader.swift` implements a clean-room Swift reader for CATIA V5 `V5_CFV2` / `CB0001` CGR display tessellation streams referencing the open CATIA V5 format specification from [cadmpeg/cadmpeg](https://github.com/cadmpeg/cadmpeg) (`docs/formats/catia.md`), released under **CC-BY-4.0**. CATIA is a registered trademark of Dassault Systèmes.
