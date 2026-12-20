# MeshLockKit — On-Device 6DoF CAD Pose Initialization SDK

MeshLockKit estimates a camera-relative 6DoF pose from a CAD mesh and one
synchronized RGB and LiDAR frame. The host can use the grade to decide whether
to initialize its tracker, ask for another view, or wait. A grade is a heuristic.
It cannot guarantee an accurate pose. Continuous tracking is separate.

## Installation (Swift Package Manager)

Add `MeshLockKit` directly in Xcode (**File → Add Package Dependencies…**) or in `Package.swift`:

```swift
dependencies: [
    .package(url: "https://github.com/manaporkun/MeshLockKit.git", from: "1.3.0"),
]
```

And link `MeshLockKit` to your target:

```swift
.product(name: "MeshLockKit", package: "MeshLockKit")
```

To verify locally without model weights, run `swift test -c release --filter LockQualityTests`
(or `swift test -c release` for the full suite including Metal shader tests). See the
[model setup guide](https://github.com/manaporkun/MeshLock/blob/main/docs/SETUP.md)
in the source repository for the optional export tools.

## What is in the SDK

| Area | Files | Responsibility |
| --- | --- | --- |
| CAD ingestion | `UniversalMeshLoader`, `SLDPRTMeshLoader`, `CATPartMeshLoader`, `CADTrackingMesh` | Load USDZ/USD/GLB/OBJ/STL/3MF/PLY plus supported display meshes from SolidWorks `.SLDPRT` and CATIA V5 `.CATPart`/`.CGR`, normalize to metric Z-up, optional opt-in quadric decimation (meshoptimizer), upload Metal buffers |
| Sensor contract | `LiDARInput`, `LiDARForegroundSegmenter` | Validate full-range 420f RGB + Float32 LiDAR depth, segment foreground/table support |
| Detection | `DINOv2CadDetector` | Contrastive DINOv2-Reg4 heatmap detection, optional user-guided tap hint (`hintSensorUV`), contrastive threshold, occlusion-aware seeds and viewpoint priors |
| Registration | `PoseMath`, `MetalCropRenderer`, `CropRasterizer.metal`, `FoundationPoseEngine` | Crop rasterization, batched FoundationPose refinement, physics re-ranking, precision/upright/any-orientation search |
| Public facade | `MeshLockAligner`, `TrackerHandoff`, `MeshLockLogger` | `loadCAD`, `align`, `quickPresenceCheck`, `trackOne`, `recoverLocal`, `LockQualityMetrics` / grade, optional handoff payload and opt-in logging |
| Portable C99 core | `core/` | Zero-dependency math, crop rasterizer/packer, re-rank, detection seed/vote helpers; independent of CoreML/Metal |

Live per-frame tracking, velocity filtering, stationary pose fusion, marker/datum guided
relock, and ARKit tracking guards are separate optional code in the monorepo
(`packages/MeshLockTracking`). They are not required to align a CAD model and are not
included in the SDK release archive.

## Experimental multi-view initialization (additive, opt-in)

`MeshLockAligner.alignMultiView(frames:config:progress:)` accepts 2–4 `PositionedRGBDFrame`
values (`frames.last` is the live reference view, with ARKit `T_world_from_cam` recorded
per frame) and exploits natural camera motion across keyframes. It keeps the single-frame
`align(frame:)` path unchanged and falls back to it automatically when baseline/orbit is
too small, the object appears to have moved in ARKit world space, or supporting detections
disappear. The pipeline fuses DINO viewpoint priors in world coordinates, verifies a small
reference-view proposal batch on supporting views with one GPU rerank + ScoreNet batch per
view, runs a joint multi-view 6-DoF Tukey-IRLS RGB silhouette edge polish using the exact
block-diagonal adjoint `Q = blockdiag(R_{v0}, R_{v0})` (`H_ref = Q^T H_v Q`, `b_ref = Q^T b_v`),
and applies conservative multi-view grade vetoes/parallax-verified consensus credit. See
`MultiViewAlignmentConfig` for thresholds and escalation controls.

## Requirements

- Apple platform: iOS/iPadOS 17+ or macOS 14+ (Metal + CoreML + CoreVideo + Accelerate).
- Hardware LiDAR scene depth for live capture (`kCVPixelFormatType_DepthFloat32`, metres).
- **Neural network weights are not shipped with this SDK.** Export/stage the CoreML
  bundles yourself (see repository `tools/export/`) and either bundle them in your app
  or pass `MeshLockConfig(coreMLDirectory:)`. The aligner looks for these names:
  - `DINOv2Small`
  - `FoundationPoseRefine`
  - `FoundationPoseScoreFeature`
  - `FoundationPoseScoreCross`
  - optional fixed-batch variant `FoundationPoseRefine_B16` (falls back to flexible
    `FoundationPoseRefine` if absent)

Use `tools/export/export_foundationpose_onnx.py` from the
[MeshLock source repository](https://github.com/manaporkun/MeshLock/blob/main/docs/SETUP.md)
to convert NVIDIA's pinned, SHA-256-verified ONNX release to Core ML.
The NVIDIA Open Model License (NOML) permits commercial use subject to its
terms. When redistributing the FoundationPose bundles, include the agreement
and a `Notice` file with the attribution below.

> Licensed by NVIDIA Corporation under the NVIDIA Open Model License

Meta publishes stock DINOv2-Small-Reg4 under Apache-2.0. The optional
`export_coreml.py` PyTorch checkpoint path is for legacy research and
evaluation. See `THIRD_PARTY_LICENSES.md` in the archive for the model terms.

## Installation

### Swift Package Manager (source)

Add this `sdk/` directory as a local Swift package in Xcode
(**File → Add Package Dependencies → Add Local…**) or in `Package.swift`:

```swift
.package(path: "path/to/sdk")
```

The release archive root (for example `MeshLockKit-<version>/`) is itself a valid local package path. Add the library product `MeshLockKit` to your app target. No ARKit, RealityKit, SwiftUI,
or UIKit dependency is required by the SDK.

### Release archive

Run `scripts/package_sdk.sh` from the repository root to produce
`dist/meshlock-sdk-<version>.zip`. The archive contains only `Package.swift`,
`Sources/MeshLockKit`, `Tests/MeshLockKitTests`, `core/`, `CMakeLists.txt`, this README,
`LICENSE`, and `THIRD_PARTY_LICENSES.md` — no demo app, no companion tracker, no tools,
benchmarks, assets, or model weights. The archive is itself a working SwiftPM package
and CMake project.

### C99 core (optional portable layer)

```bash
cmake -S core -B core/build -DCMAKE_BUILD_TYPE=Release
cmake --build core/build --parallel
ctest --test-dir core/build --output-on-failure
```

See [`core/README.md`](core/README.md) for the C ABI and cross-platform build notes.

## Minimal Swift Integration

```swift
import MeshLockKit

// Create one aligner; call all heavy methods from one serial background queue.
let aligner = try MeshLockAligner(configuration: MeshLockConfig(
    coreMLDirectory: modelsDirectory,   // nil searches Bundle.main and Bundle.main/CoreML
    preset: .auto,
    minimumDetectionScore: 0.245
))

// Load any supported CAD file (or loadBundledPLY for an already metric Z-up mesh).
try aligner.loadCAD(from: cadURL, unitMode: .auto, upAxisMode: .auto)

// Build an RGBDInputFrame from a synchronized 420f RGB buffer + Float32 LiDAR depth.
let frame = RGBDInputFrame(
    rgbBuffer: rgbPixelBuffer,
    depthBuffer: lidarDepthBuffer,
    intrinsics: cameraK,                                   // OpenCV intrinsics for RGB pixels
    gravityUpInCvCam: gravityUp,                           // world up in OpenCV camera axes
    rotation90CW: rotation90CW,                            // 0...3, matches intrinsics/buffers
    timestamp: timestamp
)

if let hit = try aligner.align(frame: frame) {            // uses preset default speed (.fast)
    // hit.cvCamFromCAD: T_cv_cam_from_cad (OpenCV camera: +X right, +Y down, +Z forward)
    // hit.grade: .trackerReady / .marginal / .rejected
    // hit.quality: inliers, free-space violation, edge score, valid depth, consensus
    if hit.grade == .trackerReady {
        let handoff = TrackerHandoffPayload(
            modelID: "my-part",
            modelDisplayName: "My Part",
            timestamp: frame.timestamp,
            cvCamFromCAD: hit.cvCamFromCAD,
            arkitWorldFromCAD: PoseMath.arkitWorldFromCAD(
                arkitWorldFromCam: arkitWorldFromCam,
                cvCamFromCAD: hit.cvCamFromCAD
            ),
            intrinsics: frame.intrinsics,
            quality: hit.quality,
            grade: hit.grade
        )
        // Hand `hit.cvCamFromCAD` / `handoff` to your downstream model-based tracker.

        // Optional single-pose FoundationPose refinement from the accepted seed (does not
        // call the model-based tracker; useful for burst validation or refinement).
        let refined = try aligner.trackOne(frame: frame, seedCvCamFromCAD: hit.cvCamFromCAD)
    }
}
```

### Input contract

- `rgbBuffer`: `kCVPixelFormatType_420YpCbCr8BiPlanarFullRange` (`420f`), 2 planes.
- `depthBuffer`: `kCVPixelFormatType_DepthFloat32`, metres, valid range `[0.06, 4.0)`.
  More than 25% of depth pixels must be valid or `align` throws
  `LiDARInputError.insufficientDepth`.
- `intrinsics`: native sensor-space OpenCV `K` (`fx, fy, cx, cy`) for the RGB frame; the
  SDK scales them internally for the depth resolution.
- `gravityUpInCvCam`: pass `PoseMath.gravityUpInOpenCVCam(arkitWorldFromCam:)` if you
  have an ARKit camera transform, or the equivalent up vector in OpenCV camera axes.
- `rotation90CW`: integer `0...3` matching the orientation of the supplied buffers.

All heavy calls are synchronous and use shared Metal/ANE resources. `MeshLockAligner`
guards pipeline state with an internal lock and is `@unchecked Sendable` for safe queue
handoff; still call each aligner from one serial background queue for predictable GPU/ANE
scheduling. Logging is off by default (`MeshLockLogSink` level `.off`); pass a sink only
for diagnostics.

### Lean Composer-style workflow (prepared mesh + pluggable templates)

`MeshLockKit` does not require CAD parsing, decimation, Metal template rendering, or DINO
encoding at startup. Imported meshes are not decimated by default; enable
`MeshLockConfig.meshDecimationEnabled` to opt in to topology-preserving quadric
decimation at the preset triangle cap, or prepare your mesh in your host app or offline
tool, build a `CADTrackingMesh` on the aligner's Metal device, and choose where the
detector template bank comes from via `TemplateBankSource`.

```swift
// 1. Caller-prepared mesh: zero file parsing and zero SDK-side decimation.
let mesh = try aligner.makePreparedMesh(
    vertices: preparedVertices,  // metric Z-up, centred/scaled as needed
    normals: preparedNormals,
    colors: preparedColors,
    indices: preparedIndices
)

// 2a. Default auto-generated Metal views (24 Fibonacci views, fully backward compatible).
try aligner.loadPreparedMesh(mesh)

// 2b. Author your own 224x224 RGB/mask snapshots (e.g. Blender / CAD Composer / PBR renders).
let snapshot = try CADViewpointSnapshot(
    rgbaBytes: rgbaBytes,        // interleaved RGBA8, any size (bilinear resampled to 224x224)
    width: width,
    height: height,
    rotationCamFromCAD: R_cam_from_cad, // OpenCV camera axes
    metadata: TemplateViewMetadata(distanceMeters: 0.45, label: "ring_full_00")
)
try aligner.loadPreparedMesh(mesh, templates: .snapshots([snapshot, /* ... */]))

// 2c. Export once, then reload a portable precomputed `.meshlockbank/` bundle
//     (zero Metal rendering and zero DINO encoding at startup).
let bank = try aligner.exportActiveTemplateBank()
let bankURL = cacheDirectory.appendingPathComponent("MyPart.meshlockbank")
try bank.save(to: bankURL, storageType: .float32)  // or .float16 for smaller files
try aligner.loadPreparedMesh(mesh, templates: .precomputedBundle(bankURL))
// Also available: aligner.setTemplateBank(.precomputedBundle(bankURL)) to hot-swap
// without reloading CoreML models, and `templates:` on loadCAD(...) / loadBundledPLY(...).
```

`CADViewpointSnapshot` also accepts a `CGImage` directly (rendered into a 224x224 sRGB RGBA
buffer with straight-alpha un-premultiplication). A `CADTemplateBank` stores the detector model
name, adapter, descriptor dimension, rotations, metadata, CLS tokens, and foreground/background
descriptors with SHA-256 checksums in `manifest.json` plus binary payloads. `validate()` catches
dimension mismatches (for example a 384-d bank loaded against a 768-d detector), non-finite
values, bad CLS token norms, and corrupted bundles. When `switchDetector(named:)` changes the
CoreML backbone, custom snapshots are re-encoded for the new detector; precomputed banks fall
back to `.autoGenerated` unless you pass a matching `templates:` argument.

Auto-generated templates now include a LiDAR-distance-adaptive close-up ring by default:
`.autoGenerated(viewCount: 24, distanceScale: 1.45, closeUpViewCount: 12, closeUpDistanceScale: 0.72)`
renders 12 extra magnified views at `max(diameter * 0.72, 0.12)`. Detection scores those
close-up descriptors only on patches whose per-patch LiDAR projected diameter fraction is
high (strictly zero below `0.80`, ramping to `1.0` at `1.05`), so normal/distant frames keep
the unchanged single-ring behavior. Pass `closeUpViewCount: 0` for a standard-only bank; the
upper LiDAR depth gate scales from `2.2 m` up to `4.5 m` for CADs larger than `0.88 m`.

### Other alignment entry points (still core)

- `align(frame:speed:progress:)` accepts `.fast` (default), `.full`, `.upright`,
  `.anyOrientation`, or `.precision`; adaptive Fast → Full escalation is enabled unless
  `escalateOnMarginalFit` is false.
- `quickPresenceCheck(frame:)` is a detection-only presence poll useful
  for auto-lock loops before paying for full registration.
- `recoverLocal(frame:lastCvCamFromCAD:)` is a bounded local FoundationPose relock from
  a recent camera-space pose that returns only a normal `trackerReady` result.
- `effectiveMinimumDetectionScore` reports the threshold actually in force, including
  model-bundle metadata when configured at the default.

### Optional pose culling for Fast

Set `fastPoseCulling` when creating the aligner. Start with `.depth` for unpainted
parts and meshes with placeholder colors, `.depthAndRGB` when mesh colors represent
the physical object, or `.guided` for a smaller mixed Fast search without a separate
shortlist fallback. The default is `.disabled`.

```swift
let config = MeshLockConfig(
    coreMLDirectory: modelsDirectory,
    fastPoseCulling: .depth, // or .depthAndRGB / .guided
    optimizeFastFallback: true
)
let aligner = try MeshLockAligner(configuration: config)
try aligner.loadCAD(from: cadURL)
if let hit = try aligner.align(frame: frame, speed: .fast) {
    print(hit.grade, hit.acceptedFastShortlist, hit.fastShortlistStop as Any, hit.elapsedMs)
}
```

After detection, Metal ranks sparse projections of the CAD surface against LiDAR
depth and the foreground mask. The RGB option also compares brightness and color
in the camera's YCbCr space. Color can lower a rank but cannot approve a pose.
All options still require the usual RGB and depth buffers.

With `.depth` or `.depthAndRGB`, FoundationPose refines one batch of 16 starts,
including three 180° alternatives to the leading orientation. Early acceptance
requires depth and silhouette support, a clear lead over competing poses and at
least three agreeing estimates. Up to five additional starts can check agreement.
`acceptedFastShortlist` is true on an early return. `hypothesesEvaluated` includes
the cheap GPU projections. If the GPU search is unavailable or the evidence is
weak, the usual Fast search and configured Full escalation still run. Trying both
searches can increase latency on difficult frames.

With `.guided`, Fast replaces the larger rotation pool with 16 diverse area-weighted
depth-guided starts plus 16 evenly subsampled starts from the original rotation grid
(32 total), and runs Fast's normal final ranking and configured Full escalation
without an early-return gate (`acceptedFastShortlist` remains `false`). If fewer
than 16 distinct, depth-supported starts exist, it falls back to the original pool.

Compare accuracy and tail latency on your own parts before enabling any culling
option. Other registration speeds, `quickPresenceCheck`, `recoverLocal` and
`trackOne` are unchanged.

`optimizeFastFallback` defaults to `true`. When a shortlist needs fallback, it
stops after one refinement iteration if every start lacks foreground or contour
support (`fastShortlistStop == .afterFirstRefinement`). After full refinement,
if no candidate can pass the handoff physical gates even with the strongest
neural score, neural scoring is skipped (`fastShortlistStop == .beforeScoring`).
Both cases return `nil` from the shortlist and continue with the standard search,
so `fastShortlistStop` can be set even when a later Full pass wins. Set
`optimizeFastFallback` to `false` to run the complete original shortlist.

## Tests

```bash
swift test -c release  # from the extracted ZIP root or sdk/ in the monorepo (170+ tests)
```

(The core suite has performance assertions calibrated for release builds; the default
debug configuration is not a valid latency check.) Optional real-part and CoreML model tests use `MESHLOCK_TEST_CATPART`, `MESHLOCK_TEST_SLDPRT`, or `MESHLOCK_TEST_COREML_DIR`; leave unset to skip them.

## License

SDK source code is Apache-2.0 (see `LICENSE`). Model weights are not included; see
`THIRD_PARTY_LICENSES.md` for upstream model and format notices.
