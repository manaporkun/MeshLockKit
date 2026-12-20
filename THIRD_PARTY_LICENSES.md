# Third-Party Models & Licenses

All source code authored in **MeshLock** (`sdk/`, `packages/`, `tools/`, `benchmarks/`, `examples/`, `scripts/`) is licensed under the **Apache License 2.0** (see [LICENSE](LICENSE)).

**No neural network weights (`.mlpackage`, `.mlmodelc`, `.onnx`, `.pth`) are distributed in this repository or in the SDK release archive.** Users convert and stage weights locally using the scripts in `tools/export/` (repository tooling, not part of the SDK release) and must comply with each upstream model's license:

| Component | Upstream Project | License | Commercial Use |
| --- | --- | --- | --- |
| **DINOv2-Small-Reg4** (`dinov2_vits14_reg`) | [facebookresearch/dinov2](https://github.com/facebookresearch/dinov2) (Meta AI) | Apache-2.0 | Permitted under Apache-2.0 |
| **FoundationPose ONNX release** | [NVIDIA on Hugging Face](https://huggingface.co/nvidia/foundationpose/tree/18d8309afc9790cddc03a1d50bc69954dc058693) | [NVIDIA Open Model License (NOML)](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/) | NVIDIA describes this release as commercially usable subject to the agreement. |
| **FoundationPose legacy PyTorch path** | [NVlabs/FoundationPose](https://github.com/NVlabs/FoundationPose) | [NVIDIA Source Code License, §3.3](https://github.com/NVlabs/FoundationPose/blob/main/LICENSE) for the repository work | Optional research and evaluation path. Commercial rights for the exact checkpoints remain unverified. |
| **BOP datasets for DINOv2 LoRA fine-tuning** | [BOP benchmark datasets](https://bop.felk.cvut.cz/datasets/) | CC-BY-4.0 for the BOP training datasets used here | Preserve dataset attribution and check the terms for each selected dataset and any additional training data. |
| **DINOv3** (optional detector experiments) | [facebookresearch/dinov3](https://github.com/facebookresearch/dinov3) | [Custom DINOv3 License](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md) | Subject to Meta's model-specific use and redistribution terms. |

The primary FoundationPose exporter, `tools/export/export_foundationpose_onnx.py`,
converts NVIDIA's pinned Hugging Face ONNX graphs directly to Core ML
and checks both source files against pinned SHA-256 digests and sizes.
The [model card](https://huggingface.co/nvidia/foundationpose) states that
downloading constitutes acceptance of its license terms. Its License and
Explainability sections identify NOML, while the Privacy table links the
NVIDIA Community Model License in the Applicable NVIDIA Privacy Policy row.

When redistributing the ONNX models or their Core ML conversions, include
a copy of the NOML agreement and a `Notice` text file containing the required
attribution under [NOML §3](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/):

> Licensed by NVIDIA Corporation under the NVIDIA Open Model License

The optional legacy/research exporter, `tools/export/export_coreml.py`,
loads PyTorch checkpoints for runs `2023-10-28-18-33-37` and
`2024-01-11-20-02-45`. Keep source, revision, checksums and applicable terms
with each export.

## Sample CAD Assets (repository fixtures — not in the SDK release archive)

- `assets/DualSense/` contains a normalized CAD test geometry used exclusively for reproducible benchmarks and SDK unit tests. See `assets/DualSense/asset.json` for provenance metadata.
- `assets/GameBoyDMG/` is a normalized exterior subset of the Game Boy DMG-01 FreeCAD model from [tiansongyu/open-console-cad](https://github.com/tiansongyu/open-console-cad), distributed under the **MIT License** (study geometry fitted to Nintendo's published 90 × 148 × 32 mm envelope; internal/cartridge components removed). See `assets/GameBoyDMG/asset.json` for provenance metadata. Nintendo and Game Boy are trademarks of Nintendo; this model is not affiliated with or endorsed by Nintendo.

## SDK Vendored Dependencies

- `sdk/Sources/CMeshOptimizer/` contains selected source files from
  [zeux/meshoptimizer](https://github.com/zeux/meshoptimizer) v1.3
  (`simplifier.cpp`, `indexgenerator.cpp`, `meshoptimizer.h`), Copyright (c) 2016-2026
  Arseny Kapoulkine, distributed under the **MIT License**. The full license text is at
  `sdk/Sources/CMeshOptimizer/LICENSE.md`. Used for quadric-error-metric mesh decimation.

## Format Specifications

- `sdk/Sources/MeshLockKit/CATPartMeshLoader.swift` implements a clean-room Swift reader for CATIA V5 `V5_CFV2` / `CB0001` CGR display tessellation streams referencing the open CATIA V5 format specification from [cadmpeg/cadmpeg](https://github.com/cadmpeg/cadmpeg) (`docs/formats/catia.md`), released under **CC-BY-4.0**. CATIA is a registered trademark of Dassault Systèmes.
