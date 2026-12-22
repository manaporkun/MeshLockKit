# MeshLockKit

[![CI](https://github.com/manaporkun/MeshLockKit/actions/workflows/ci.yml/badge.svg)](https://github.com/manaporkun/MeshLockKit/actions/workflows/ci.yml)
![Swift 5.9+](https://img.shields.io/badge/Swift-5.9%2B-orange)
![Platforms](https://img.shields.io/badge/Platforms-iOS%2017%2B%20%7C%20macOS%2014%2B-blue)
![C99 Core](https://img.shields.io/badge/C99%20Core-libmeshlock%202.0.0-lightgrey)
![License](https://img.shields.io/badge/License-Apache%202.0-green)

On-device 6DoF CAD pose initialization for Apple platforms, paired with a zero-dependency C99 math and geometry core (`libmeshlock`).

Given a metric Z-up CAD mesh and a synchronized RGB + metric LiDAR frame, `MeshLockKit` estimates the camera-relative 6DoF pose (`T_cv_cam_from_cad`) and returns a heuristic `LockConfidenceGrade` (`.trackerReady`, `.marginal`, or `.rejected`) so your host app or downstream tracker can decide whether to lock, ask for another view, or wait.

## Demo

[![MeshLockKit — Automatic CAD Alignment (0:46)](https://i.ytimg.com/vi/nz-kZ_q8xp0/maxresdefault.jpg)](https://youtu.be/nz-kZ_q8xp0)

## Capabilities

- **Clean CAD input (pure Swift, zero C++):** Built-in metric Z-up loading for open formats (`.usdz`/`.usd`, `.obj`, `.stl`, `.ply`) with automatic USD/USDC/USDZ `metersPerUnit` and `upAxis` stage metadata scaling, plus direct triangle-buffer ingestion (`makePreparedMesh(vertices:normals:colors:indices:)` / `UniversalMeshLoader.normalizeAndBuildMesh`) so you can plug in any external CAD kernel or 3D engine (STEP, SolidWorks, CATIA, Assimp, RealityKit, etc.).
- **Swift Concurrency & Typed Errors:** Native `async/await` wrappers on `MeshLockAligner` (off the caller's actor with cooperative `Task` cancellation into `CancellationError`), plus typed `MeshLockError` (preserving the legacy `"MeshLockAligner"` `NSError` domain via `CustomNSError`) and `MultiViewReadiness` capture progress.
- **Optional ARKit bridge (`MeshLockARKit`):** One-line `ARFrame` → `RGBDInputFrame`, `UIInterfaceOrientation` → `rotation90CW`, LiDAR session config, and RealityKit `Transform` helpers — while keeping core `MeshLockKit` 100% free of ARKit/UIKit dependencies.
- **One-command CoreML export:** Standalone [`scripts/export_models.py`](scripts/export_models.py) converts Meta's stock DINOv2-Small-Reg4 (Apache-2.0) and NVIDIA's pinned FoundationPose ONNX release (NOML, SHA-256 verified) into ANE-ready `.mlpackage` bundles.
- **Detection & Tap-to-Detect:** Contrastive DINOv2-Small-Reg4 detection with viewpoint voting, LiDAR foreground segmentation, and optional user tap hints (`hintSensorUV`).
- **6DoF Registration:** Batched Metal crop rasterization, FoundationPose refinement/scoring on ANE/GPU, GPU free-space + silhouette-edge re-ranking, and opt-in multi-view verification (`alignMultiView`).
- **Portable C99 core:** Zero-dependency SO(3)/SE(3) math, CPU rasterizer, crop packing, re-ranking, detection helpers, and Gauss-Newton tracking primitive in [`core/`](core/README.md).

## Requirements & CoreML Models

- **Apple platforms:** iOS/iPadOS 17+ or macOS 14+ (Metal, CoreML, CoreVideo, Accelerate, ModelIO). Live capture requires hardware LiDAR (`kCVPixelFormatType_DepthFloat32`, metres).
- **No model weights are shipped in this repository.** Provide locally converted CoreML bundles in `Bundle.main`, `CoreML/`, or `MeshLockConfig(coreMLDirectory:)`:
  - `DINOv2Small` *(Meta DINOv2-Small-Reg4, Apache-2.0)*
  - `FoundationPoseRefine`, `FoundationPoseScoreFeature`, `FoundationPoseScoreCross` *(NVIDIA FoundationPose ONNX release, NOML)*
  - Optional fixed-batch `FoundationPoseRefine_B16` *(falls back to `FoundationPoseRefine` if absent)*

Export all five bundles locally in one command:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r scripts/requirements.txt
python scripts/export_models.py --out-dir ./CoreML
```

See [`docs/MODELS.md`](docs/MODELS.md) for exact tensor names, shapes, and upstream model references, and [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md) for redistribution notices.

## Installation

### Swift Package Manager

Add `MeshLockKit` in Xcode (**File → Add Package Dependencies…**) or in `Package.swift`:

```swift
dependencies: [
    .package(url: "https://github.com/manaporkun/MeshLockKit.git", from: "2.2.1"),
]
```

Link `.product(name: "MeshLockKit", package: "MeshLockKit")` to your target (and optionally `.product(name: "MeshLockARKit", package: "MeshLockKit")` on iOS for `ARFrame` / RealityKit helpers). In Xcode Build Settings, set `COREML_CODEGEN_LANGUAGE = None` when bundling `.mlpackage` files directly.

### Portable C99 Core (CMake)

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel && ctest --test-dir build --output-on-failure
```

See [`core/README.md`](core/README.md) for Android NDK, Linux, Windows, Unity, and Unreal integration.

## Quick Start

For a complete, copy-pasteable iOS 17+ SwiftUI + `ARView` starter app, see [`Examples/MinimalARKitApp.swift`](Examples/MinimalARKitApp.swift).

```swift
import MeshLockARKit // optional iOS bridge for ARFrame + RealityKit
import MeshLockKit

let aligner = try MeshLockAligner(configuration: MeshLockConfig(
    coreMLDirectory: modelsURL, // nil searches Bundle.main and CoreML/
    preset: .auto
))
try aligner.loadCAD(from: cadURL) // .usdz / .usd / .obj / .stl / .ply
// Or bring your own CAD/3D parser:
// let mesh = try aligner.makePreparedMesh(vertices: v, normals: n, colors: c, indices: idx)
// try aligner.loadPreparedMesh(mesh)

// With MeshLockARKit (on iOS):
let frame = try arFrame.makeMeshLockInputFrame(orientation: interfaceOrientation)
// Or construct RGBDInputFrame(...) directly without ARKit.

if let hit = try aligner.align(frame: frame, hintSensorUV: tappedSensorUV),
   let handoff = TrackerHandoffPayload.makeIfReady(
       from: hit,
       modelID: "part-01",
       arkitWorldFromCam: arFrame.camera.transform,
       intrinsics: frame.intrinsics,
       timestamp: frame.timestamp
   ) {
    // handoff.cvCamFromCAD (OpenCV) and handoff.realityKitTransform (ARKit/RealityKit) are ready.
}
```

**Input & threading contract:**
- `rgbBuffer`: `kCVPixelFormatType_420YpCbCr8BiPlanarFullRange` (2 planes); `depthBuffer`: `kCVPixelFormatType_DepthFloat32` in metres (`[0.06, 4.0)` m, `>25%` valid pixels required — otherwise throws `LiDARInputError.insufficientDepth`).
- `cvCamFromCAD` maps CAD points into OpenCV camera space (`+X` right, `+Y` down, `+Z` forward). Convert to ARKit with `PoseMath.arkitWorldFromCAD(arkitWorldFromCam:cvCamFromCAD:)`.
- Heavy calls are available in both synchronous forms (with an optional `shouldCancel: (() -> Bool)?` cooperative cancellation hook) and Swift `async/await` wrappers that run on a dedicated serial queue off the caller's actor and bridge `Task` cancellation into `CancellationError`. Pass `logger:` in `MeshLockConfig` for structured logs (silent by default).

## Core API Overview

| Method | Purpose |
| --- | --- |
| `loadCAD(from:unitMode:upAxisMode:templates:)` | Load an open-format CAD file (`.usdz`/`.usd`, `.obj`, `.stl`, `.ply`), normalize to metric Z-up, and build or load viewpoint templates (default `.autoGenerated()` renders 24 standard + 12 close-up = 36 views). |
| `makePreparedMesh(...)` / `loadPreparedMesh(_:templates:)` | Supply raw metric Z-up triangle buffers from your own CAD loader or 3D engine with zero file parsing, or reuse a cached `CADTrackingMesh`. |
| `setTemplateBank(_:)` | Hot-swap a template bank (`try aligner.setTemplateBank(.precomputedBundle(bankURL))`) without reloading CoreML models. |
| `align(frame:hintSensorUV:speed:progress:)` | Full detection + 6DoF registration (`RegistrationSpeed`: `.fast`, `.full`, `.upright`, `.anyOrientation`, `.precision`), sync or `async throws`. Optional `hintSensorUV` focuses detection on a user-tapped point. Adaptive escalation runs on marginal fits for non-`.full`/`.precision` modes unless `escalateOnMarginalFit = false`. |
| `alignMultiView(frames:config:progress:)` | Opt-in multi-view initialization over `1+` `PositionedRGBDFrame` captures (selects up to 2–4 views via `config.maxViews`, default `3`; falls back to single-frame automatically). Use `config.readiness(for:)` (`MultiViewReadiness`) to track live baseline/orbit capture progress. |
| `quickPresenceCheck(frame:)` | Fast DINOv2-only presence probe (~4 ms) to gate Auto-Lock (sync or `async`). |
| `trackOne(frame:seedCvCamFromCAD:iterations:)` | Single-frame neural RefineNet pose refinement from a prior pose (sync or `async`). |
| `trackHybrid(frame:seedCvCamFromCAD:refineIterations:polishEdges:)` | RefineNet update followed by optional 6DoF GPU silhouette-edge polish (sync or `async`). |
| `recoverLocal(frame:lastCvCamFromCAD:)` | Local 6DoF recovery near a recently lost pose without full-frame search (sync or `async`). |
| `switchDetector(named:in:templates:)` | Hot-swap the active detector CoreML bundle at runtime. |

<details>
<summary>Advanced options: Precomputed template banks and opt-in Fast pose culling</summary>

- **Precomputed template banks (`.meshlockbank`):** Call `try aligner.exportActiveTemplateBank()` (or `try aligner.buildTemplateBank(from: snapshots)`), save with `try bank.save(to: bankURL)`, and reload via `templates: .precomputedBundle(bankURL)` or `.precomputed(bank)` to skip ~135 ms of Metal view rendering. Supply custom host renders via `.snapshots([CADViewpointSnapshot])` (224×224 sRGB + alpha mask).
- **Opt-in Fast pose culling (`MeshLockConfig.fastPoseCulling`):** Defaults to `.disabled`. Modes: `.depth` (GPU depth/violation shortlist before ScoreNet), `.depthAndRGB` (depth + YCbCr color shortlist), or `.guided` (32 depth-guided + grid starts without early-stop). Set `optimizeFastFallback = true` (default) to stop weak shortlists early (`AlignmentResult.fastShortlistStop`).

</details>

## Testing

```bash
swift test -c release                            # 251 MeshLockKit + 3 MeshLockARKit XCTests
swift test -c release --filter LockQualityTests  # Grade & handoff logic without model weights
python3 -m unittest scripts/test_export_scripts.py -v  # Offline export script checks
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build && ctest --test-dir build --output-on-failure  # 437 C99 checks
```

Optional environment variables for local fixtures: `MESHLOCK_TEST_COREML_DIR`, `MESHLOCK_TEST_CAD`, `MESHLOCK_TEST_MULTIVIEW_MESH`, `MESHLOCK_TEST_MULTIVIEW_CLIP`.

## License

`MeshLockKit` is released under the **Apache License 2.0** ([`LICENSE`](LICENSE)).
No third-party code is vendored and no neural network weights are included — see [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md).
