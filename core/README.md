# libmeshlock — zero-dependency C99 CAD pre-alignment core

MeshLock SDK version **1.3.0** (`sdk/VERSION`). Live capture requires
synchronized RGB and metric LiDAR depth. The portable core can also process
recorded LiDAR frames and synthetic benchmark data.

`libmeshlock` is the portable C99 math engine behind this repo's on-device CAD
pre-alignment pipeline (DINOv2 CAD detection + NVIDIA FoundationPose
refinement/scoring), extracted as a clean library with a single public header,
[`include/meshlock.h`](include/meshlock.h). The same translation units run on
macOS/iOS, Linux, Windows, Android (NDK/JNI), Unity (C# P/Invoke) and Unreal —
no dependencies beyond the C standard library and libm.

Every formula is an exact port of the verified reference pipeline
(FoundationPose/CoreML tensor contract, the Python benchmark, and the
Apple Swift/Metal engine), checked two ways: 335 hand-derived unit
assertions (`tests/test_core.c`) and a ctypes parity harness against the
Python bench in the source repository (rotation bank ≤0.02°,
re-rank scores ≤3e-8, rasterizer bit-identical, pack ≤1.1e-6).

Paths such as `benchmarks/` and `tools/` mentioned below refer to the
source monorepo and are not part of the SDK release archive.

## What is (and is not) in the core

### Scope: C99 core vs. Swift `MeshLockKit`

The C99 library is the portable, zero-dependency math/rasterizer/re-rank/
detector core described in the table below. The full Apple-platform
production pipeline lives in the Swift `MeshLockKit` package
(`sdk/Sources/MeshLockKit/`), which adds the Metal rasterizer
(`CropRasterizer.metal` / `MetalCropRenderer`), `HalfTurnDepth`,
`SilhouetteEdgePolish`, and `MultiViewAlignment`, along with CoreML model
orchestration and ARKit integration. Use the C99 core for cross-platform
integration and reference parity; use `MeshLockKit` directly on Apple
platforms for the complete pipeline.

In the core — everything except the neural networks themselves:

| Stage | Entry points |
|---|---|
| Pose math | `mlk_so3_exp_map`, `mlk_se3_exp`, `mlk_se3_log`, `mlk_apply_refine_delta`, `mlk_compute_crop_window` |
| Tracking helper (optional) | `mlk_track_gn_step` — robust edge + point-to-plane LiDAR SE(3) Gauss-Newton refinement primitive |
| Hypothesis bank | `mlk_make_hybrid_rotations` (8° dedupe), `mlk_expand_viewpoint_priors`, `mlk_sensor_prior_rotation` |
| Rendering + packing | `mlk_rasterize_batch`, `mlk_pack_crop_pair` → `[B,6,160,160]` |
| Re-ranking | `mlk_rerank_components`, `mlk_rerank_fuse`, `mlk_evaluate_lock_grade` |
| Detection | `mlk_detect_seeds_from_heatmap`, `mlk_vote_viewpoints` |

Not in the core — the four neural models. Run them with whatever runtime
your platform already has (CoreML on Apple, ONNX Runtime / NNAPI /
DirectML / TensorRT elsewhere, Unity Sentis, Unreal NNE), exported from
this repo:

```bash
# FoundationPose (Apple CoreML / NOML pinned Hugging Face ONNX release):
#   tools/export/export_foundationpose_onnx.py
# DINOv2 (Apple CoreML, Apache-2.0):
#   tools/export/export_dinov2_coreml.py
# ONNX:   tools/export/export_onnx.py  (dynamic batch B / N, FP32)
python tools/export/export_onnx.py --out-dir .fp-cache/onnx --verify
# -> DINOv2SmallReg.onnx, FoundationPoseRefine.onnx,
#    FoundationPoseScoreFeature.onnx, FoundationPoseScoreCross.onnx
```

The legacy `tools/export/export_coreml.py` PyTorch checkpoint exporter is an
optional research/evaluation path; the primary FoundationPose exporter is
`tools/export/export_foundationpose_onnx.py`.

### ⚠️ Weight licensing boundary (read before shipping)

This library contains **no weights**, and exported weight bundles must
never be committed to this repo (`.fp-cache/` is gitignored):

- **DINOv2-Small-Reg4** (`DINOv2SmallReg.onnx` / `.mlpackage`): Meta AI,
  **Apache-2.0** — commercial use and redistribution are fine with the
  license + NOTICE attached.
- **FoundationPose RefineNet / ScoreNet**. Export from NVIDIA's pinned
  [Hugging Face ONNX release](https://huggingface.co/nvidia/foundationpose/tree/18d8309afc9790cddc03a1d50bc69954dc058693)
  with the primary `tools/export/export_foundationpose_onnx.py` exporter.
  That release is under the [NVIDIA Open Model License (NOML)](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/),
  which NVIDIA describes as commercially usable subject to its terms.
  When redistributing the ONNX models or their Core ML conversions, include
  the NOML agreement and a `Notice` text file with the attribution "Licensed
  by NVIDIA Corporation under the NVIDIA Open Model License". The optional
  legacy PyTorch research path (`tools/export/export_coreml.py`) is for
  evaluation only; commercial rights for those exact checkpoints remain
  unverified. See `THIRD_PARTY_LICENSES.md` in the SDK archive.

## Conventions

- OpenCV camera frame (+X right, +Y down, +Z forward), metres everywhere.
- Matrices are **row-major** (`m[r*3+c]`); poses are `T_cam_from_object`
  4×4 with translation at indices 3, 7, 11.
- SE(3) twists use `[vx, vy, vz, wx, wy, wz]`; the tracker applies left
  perturbations (`T_new = exp(delta) * T`) and combines 1D image-edge
  residuals with robust metric point-to-plane LiDAR constraints.
- FoundationPose poses live in the **bbox-centred mesh frame**
  (CONTRACT.md §2): centre your mesh once at load
  (`v -= (min+max)/2`), and convert back to the original CAD frame only
  at your API boundary.
- All buffers are caller-owned; functions are re-entrant and thread-safe.
  Versioned input structs carry a `struct_size` first field
  (`sizeof(...)`); check `mlk_abi_version()` against `MLK_ABI_VERSION`
  when loading the shared library dynamically.

## Build

Run these commands from the SDK package root (`sdk/` in the monorepo, or the extracted
archive root; from the monorepo root, use `sdk/core` instead of `core`).

```bash
# macOS / Linux
cmake -S core -B core/build -DCMAKE_BUILD_TYPE=Release
cmake --build core/build
ctest --test-dir core/build -V        # libmeshlock.a + .so/.dylib

# No CMake? Plain compiler works too (this is how the tests are smoke-run):
clang -std=c99 -O2 -Wall -Wextra -Werror -Icore/include \
  core/src/*.c core/tests/test_core.c -o /tmp/test_core -lm
```

```bat
:: Windows (MSVC): produces meshlock.dll + meshlock.lib
cmake -S core -B core\build -G "Visual Studio 17 2022" -A x64
cmake --build core\build --config Release
ctest --test-dir core\build -C Release -V
```

```bash
# Android NDK (static lib to link into your JNI .so, or ship the .so)
cmake -S core -B core/build-android \
  -DCMAKE_TOOLCHAIN_FILE=$ANDROID_NDK/build/cmake/android.toolchain.cmake \
  -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-24
cmake --build core/build-android

# iOS (static, arm64) — or just add the .c files to your target
cmake -S core -B core/build-ios -DCMAKE_SYSTEM_NAME=iOS \
  -DCMAKE_OSX_ARCHITECTURES=arm64 -DMLK_BUILD_TESTS=OFF
```

## Pipeline walkthrough (C)

One registration, end to end. Neural calls are shown as comments — wire
them to CoreML/ONNX Runtime tensors with the names in CONTRACT.md §1.

```c
#include "meshlock.h"
#include <string.h>

/* 1. DETECT: DINOv2 heatmap [16*16] + depth [192*256] -> 3D seeds. */
mlk_seed_detect_params dp; memset(&dp, 0, sizeof dp);
dp.struct_size = sizeof dp;
dp.grid = 16; dp.depth_w = 256; dp.depth_h = 192;
dp.K_depth = K_scaled_to_depth;              /* fx, fy, cx, cy */
dp.gravity_up_cv[1] = -1.0f;                 /* from VIO, OpenCV cam */
dp.mesh_diameter = diam;
dp.crop_u1 = dp.crop_v1 = 1.0f; dp.max_seeds = 4;
float seeds[4 * 3], peak; int n_seeds = 0; uint8_t hot[16 * 16];
mlk_detect_seeds_from_heatmap(&dp, heatmap, depth, seeds, &n_seeds,
                              &peak, NULL, hot);
/* Use the peak after optional zoom. Calibrate for your CAD family. */
if (!n_seeds || !(peak >= 0.245f)) return;
/* 2. VOTE (optional priors): sim_fg is the [256 x fg] matrix you already
 * computed for the heatmap. Map view ids -> template rotations, rotate
 * them into sensor axes with mlk_sensor_prior_rotation. */
int32_t views[4]; int n_views = 0;
mlk_vote_viewpoints(sim_fg, 256, fg_count, fg_view_ids, hot, 24, 4,
                    views, NULL, &n_views);
/* 3. HYPOTHESES: priors first, 8-degree pruned. */
float rots[256 * 9]; int n_rots = 0;
mlk_make_hybrid_rotations(dp.gravity_up_cv, 16, 16, 3,
                          prior_rots, n_views, 3, rots, 256, &n_rots);
/* poses[b] = [rots[b] | seeds[0]] ... per seed. */

/* 4. REFINE loop (x5 cold / x2 tracking): per pose, */
mlk_crop_window win;
mlk_compute_crop_window(pose, &K_rgb, diam, MLK_REFINE_CROP_RATIO, 160, &win);
mlk_rasterize_batch(&mesh, 1, pose, &K_rgb, win.render_bbox, 160, 160, 1,
                    rcol, rxyz);
mlk_pack_crop_pair(1, rcol, rxyz, rgb, W, H, depth, dW, dH, pose, &win,
                   &K_rgb, diam, MLK_REFINE_Z_INVALID, render_in, obs_in);
/*    -> RefineNet(render_in, obs_in) = (trans, rot)                     */
mlk_apply_refine_delta(pose, trans, rot, diam);

/* 5. SCORE: pack with MLK_SCORE_CROP_RATIO / MLK_SCORE_Z_INVALID,
 *    ScoreFeature -> feats [1,N,512] -> ScoreCross -> logits. Then the
 *    physics re-rank over the top-16 (weights 0.85 depth / 0.70 edge):  */
mlk_rerank_scores comps[16]; float fused[16];
mlk_rerank_components(render_in16, obs_in16, top16_poses, 16, diam, comps);
mlk_rerank_fuse(logits16, comps, 16, 0.85f, 0.70f, fused, NULL);
/* winner = argmax(fused) */

/* 6. GRADE the lock before handing it to a downstream edge tracker. */
mlk_lock_quality q; memset(&q, 0, sizeof q);
q.struct_size = sizeof q;
q.scorenet_logit = logits16[winner];
q.dino_peak_score = peak;
q.visible_inlier_fraction = comps[winner].inlier_fraction;
q.free_space_violation_fraction = comps[winner].violation_fraction;
q.visible_edge_score = comps[winner].edge_score;
q.valid_depth_fraction = comps[winner].valid_fraction;
q.distance_meters = comps[winner].tz;
mlk_lock_grade g = mlk_evaluate_lock_grade(&q);
/* The ABI accepts single-pose metrics. For SDK-equivalent handoff, also
 * count unpadded finalists within 15 mm and 12 degrees of the winning
 * centered pose, including the winner. */
if (g == MLK_LOCK_TRACKER_READY && agreeing_finalists < 3)
    g = MLK_LOCK_MARGINAL;
```

## Unity (C# P/Invoke)

Copy the native library into `Assets/Plugins/` (`.dll` / `.dylib` /
`.so` / Android `.so` per platform) and pin buffers while calling:

```csharp
using System;
using System.Runtime.InteropServices;

public static class CadPrealign
{
    const string Lib = "meshlock"; // meshlock.dll / .dylib / .so

    [StructLayout(LayoutKind.Sequential)]
    public struct Intrinsics { public float fx, fy, cx, cy; }

    [StructLayout(LayoutKind.Sequential)]
    public struct CropWindow
    {
        public float left, top, right, bottom;
        [MarshalAs(UnmanagedType.ByValArray, SizeConst = 4)]
        public float[] renderBbox;
        public int outSize;
    }

    [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)]
    public static extern void mlk_so3_exp_map(
        [In] float[] omega, [Out] float[] outR);            // 3 -> 9

    [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)]
    public static extern int mlk_apply_refine_delta(
        [In, Out] float[] pose16, [In] float[] trans, [In] float[] rot,
        float meshDiameter);                                  // 0 == ok

    [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)]
    public static extern int mlk_compute_crop_window(
        [In] float[] pose16, ref Intrinsics K, float meshDiameter,
        float cropRatio, int outSize, out CropWindow win);

    // .NET arrays are pinned automatically for the duration of each call.
    // Remember: row-major here, Unity Matrix4x4 is column-major — transpose
    // at the boundary, and poses are centred-mesh / OpenCV-camera frame.
}
```

Declare the remaining functions the same way (flat `float[]`/`byte[]`
buffers; `mlk_rerank_scores` and the parameter structs as
`LayoutKind.Sequential`). Pair with Unity Sentis (or ONNX Runtime's C#
API) running the four exported `.onnx` graphs.

## Unreal

Add the four `.c` files (or the prebuilt static library) to a module,
`#include "meshlock.h"`, and call it directly — the header is
`extern "C"`-safe from C++. Run the graphs through NNE/ONNX Runtime.

## Notes on exactness

- `mlk_pack_crop_pair` matches `virtual_bench` `pack_crops` (floor-sampled
  RGB, nearest depth). The iOS Metal packer bilinear-filters RGB instead
  (CONTRACT.md §6.1); both feed the identical normalization/masking
  contract (`z_invalid`, per-component `|norm| >= 2 → 0`).
- `mlk_detect_seeds_from_heatmap` starts from a precomputed contrastive
  heatmap aligned with the depth image. Display-rotation remapping and
  the optional second zoomed DINOv2 pass stay host-side; for a zoom pass,
  set `crop_u0..v1` to the normalized zoom rect.
- The software rasterizer is the reference CPU path (bit-identical to
  `fast_rasterizer.c`). GPU hosts may keep their own rasterizer and still
  use `mlk_pack_crop_pair` — its inputs are just the rendered HWC
  color/XYZ buffers.

## Layout

```
core/
  include/meshlock.h   <- the whole public ABI (read this first)
  src/mlk_math.c           <- SO(3), refine delta, crop window, rotation bank
  src/mlk_rasterizer.c     <- triangle rasterizer + [B,6,160,160] packing
  src/mlk_rerank.c         <- free-space/edge re-ranking + lock grade
  src/mlk_detector.c       <- heatmap seeds + viewpoint voting
  src/mlk_tracker.c        <- SE(3) exp/log + robust edge/LiDAR tracker
  tests/test_core.c        <- unit assertions, run via CTest
  CMakeLists.txt           <- static + shared libmeshlock, install rules
```

The Apple SwiftPM package (`Sources/MeshLockKit/` in this SDK) consumes the
same contracts. Optional live-tracking/guided-seed helpers live in the separate
`packages/MeshLockTracking` companion package in the source monorepo; neither
the companion nor the ARKit reference app is part of the SDK release archive.
