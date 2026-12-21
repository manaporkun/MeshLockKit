/*
 * meshlock.h -- libmeshlock: zero-dependency C99 CAD pre-alignment core.
 *
 * The platform-independent math engine behind the on-device CAD pre-alignment
 * pipeline (DINOv2 CAD detection + NVIDIA FoundationPose refinement/scoring):
 * SO(3) pose updates, FoundationPose crop windows, hybrid rotation hypothesis
 * banks, a software triangle rasterizer, [B,6,160,160] crop packing,
 * asymmetric free-space + silhouette-edge re-ranking, tracker-handoff lock
 * grading, DINOv2 heatmap seed detection, and viewpoint voting.
 *
 * Every formula is an exact port of the verified reference implementations:
 *   - docs/CONTRACT.md                         (neural I/O contract)
 *   - benchmarks/run_coreml_bench.py           (Python reference pipeline)
 *   - benchmarks/fast_rasterizer.c             (CPU rasterizer)
 *   - swift/Sources/MeshLockKit/PoseMath.swift,
 *     DINOv2CadDetector.swift, FoundationPoseEngine.swift,
 *     TrackerHandoff.swift, CropRasterizer.metal (iOS production path)
 *
 * Conventions (identical everywhere in this header):
 *   - Camera frame is OpenCV: +X right, +Y down, +Z forward. Units: metres.
 *   - Matrices are ROW-major: mat3 m[9] with m[r*3+c], mat4 m[16] likewise.
 *     Poses are T_cam_from_object: p_cam = R * p_obj + t (column vectors).
 *   - FoundationPose poses live in the bbox-CENTERED mesh frame (CONTRACT.md
 *     section 2); convert to the original CAD frame only at your boundary.
 *   - All buffers are caller-owned. No function retains pointers, allocates
 *     output storage, or uses globals: every function is re-entrant and
 *     thread-safe. (Rasterizer/detector use transient malloc internally.)
 *   - Porting: plain C99 + libm only. The same translation units build for
 *     macOS/iOS, Linux, Windows (MSVC/MinGW), Android NDK (JNI), Unity
 *     (C# P/Invoke) and Unreal. See core/README.md.
 *
 * Licensing boundary: this library contains NO neural-network weights.
 * DINOv2-Reg4 weights are Apache-2.0 (Meta AI). FoundationPose weights are
 * exported from NVIDIA's pinned Hugging Face ONNX release under the NVIDIA
 * Open Model License (NOML) via tools/export/export_foundationpose_onnx.py;
 * the legacy PyTorch research export is optional. Redistributing exported
 * FoundationPose weights requires including the NOML agreement and the
 * required Notice text (see THIRD_PARTY_LICENSES.md).
 */
#ifndef MESHLOCK_H
#define MESHLOCK_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ------------------------------------------------------------------ */
/* Versioning                                                          */
/* ------------------------------------------------------------------ */

#define MLK_VERSION_MAJOR 2
#define MLK_VERSION_MINOR 0
#define MLK_VERSION_PATCH 0
/* (major << 16) | (minor << 8) | patch */
#define MLK_ABI_VERSION \
    ((MLK_VERSION_MAJOR << 16) | (MLK_VERSION_MINOR << 8) | MLK_VERSION_PATCH)

#if defined(_WIN32) && defined(MLK_BUILD_SHARED)
#define MLK_API __declspec(dllexport)
#elif defined(_WIN32) && defined(MLK_USE_SHARED)
#define MLK_API __declspec(dllimport)
#elif defined(__GNUC__) || defined(__clang__)
#define MLK_API __attribute__((visibility("default")))
#else
#define MLK_API
#endif

/* Fixed neural crop size (CONTRACT.md sections 4-6). */
#define MLK_CROP_SIZE 160
/* RefineNet rot_normalizer: 20 degrees in radians (CONTRACT.md section 7). */
#define MLK_ROT_NORMALIZER 0.3490658503988659
/* RefineNet / ScoreNet crop ratios and raw-z validity thresholds. */
#define MLK_REFINE_CROP_RATIO 1.2f
#define MLK_SCORE_CROP_RATIO 1.1f
#define MLK_REFINE_Z_INVALID 0.001f
#define MLK_SCORE_Z_INVALID 0.1f

typedef enum mlk_status {
    MLK_OK = 0,
    MLK_ERR_INVALID_ARG = 1,    /* NULL pointer, bad size/count, non-finite */
    MLK_ERR_NO_MEMORY = 2,      /* transient allocation failed */
    MLK_ERR_BUFFER_TOO_SMALL = 3 /* caller output capacity insufficient */
} mlk_status;

/* "1.3.0" style semantic version string for the linked library build. */
MLK_API const char *mlk_version_string(void);
/* Same value as MLK_ABI_VERSION of the linked library build. */
MLK_API uint32_t mlk_abi_version(void);

/* ------------------------------------------------------------------ */
/* Small value types (POD, stable layout)                              */
/* ------------------------------------------------------------------ */

typedef struct mlk_vec3 {
    float x, y, z;
} mlk_vec3;

/* Row-major 3x3: element (r, c) at m[r*3 + c]. */
typedef struct mlk_mat3 {
    float m[9];
} mlk_mat3;

/* Row-major 4x4 rigid pose T_cam_from_object: R at m[0..2,4..6,8..10],
 * t at m[3], m[7], m[11]; last row (0,0,0,1). */
typedef struct mlk_mat4 {
    float m[16];
} mlk_mat4;

/* Pinhole intrinsics for the pixel grid in use:
 * u = fx * x / z + cx, v = fy * y / z + cy (zero skew, matching upstream). */
typedef struct mlk_intrinsics {
    float fx, fy, cx, cy;
} mlk_intrinsics;

/* FoundationPose box_3d crop window (CONTRACT.md section 4).
 * (left, top, right, bottom) are integer-valued floats in full-image pixels.
 * render_bbox is the exact bbox2d_ori ROI the rasterizer must use:
 * (left, top, left + (S-1)/S*(right-left), top + (S-1)/S*(bottom-top)). */
typedef struct mlk_crop_window {
    float left, top, right, bottom;
    float render_bbox[4];
    int32_t out_size; /* 160 */
} mlk_crop_window;

/* Borrowed view of a bbox-centered CAD tracking mesh (metres).
 * vertices/normals/colors: [vertex_count * 3]; colors in [0,1].
 * faces: [face_count * 3] vertex indices. The caller keeps ownership. */
typedef struct mlk_mesh_view {
    uint32_t struct_size; /* set to sizeof(mlk_mesh_view) */
    const float *vertices;
    const float *normals;
    const float *colors;
    const int32_t *faces;
    int32_t vertex_count;
    int32_t face_count;
} mlk_mesh_view;

/* ------------------------------------------------------------------ */
/* Pose math (CONTRACT.md section 7)                                   */
/* ------------------------------------------------------------------ */

/* Standard Rodrigues SO(3) exponential map R_exp(omega).
 * For |omega| < 1e-4 returns I + [omega]x (upstream small-angle branch). */
MLK_API void mlk_so3_exp_map(const float omega[3], float out_R[9]);

/* Rotation about +Z by angle_rad (== mlk_so3_exp_map of (0,0,angle)). */
MLK_API void mlk_rotation_z(float angle_rad, float out_R[9]);

/* out_R = A * B for row-major 3x3 matrices (aliasing out_R with A/B is OK). */
MLK_API void mlk_mat3_mul(const float A[9], const float B[9], float out_R[9]);

/* Geodesic angle between two rotations in degrees:
 * acos(clamp((trace(A^T B) - 1) / 2, -1, 1)). */
MLK_API float mlk_rotation_angle_deg(const float A[9], const float B[9]);

/* Exact RefineNet pose update (CONTRACT.md section 7):
 *   dt     = trans_out * (mesh_diameter / 2)        (NO tanh, NO normalizer)
 *   w      = tanh(rot_out) * MLK_ROT_NORMALIZER
 *   dR     = R_exp(w)^T    (critical transpose, == R_exp(-w))
 *   R_new  = dR * R_pose,  t_new = t_pose + dt      (egocentric, centered)
 * in_out_pose holds the centered-mesh pose and is updated in place.
 * Returns MLK_ERR_INVALID_ARG on NULL or mesh_diameter <= 0. */
MLK_API mlk_status mlk_apply_refine_delta(float in_out_pose[16],
                                           const float trans_out[3],
                                           const float rot_out[3],
                                           float mesh_diameter);

/* Full SE(3) exponential/logarithm. Twist order is [vx, vy, vz, wx, wy, wz]
 * (translation velocity followed by angular velocity); poses are row-major
 * T_cam_from_object matrices. Exp uses Rodrigues and the SO(3) left Jacobian.
 * A NULL input/output is ignored (Exp writes identity when possible, Log
 * writes a zero twist when possible). */
MLK_API void mlk_se3_exp(const float twist[6], float out_pose[16]);
MLK_API void mlk_se3_log(const float pose[16], float out_twist[6]);

/* 1D image-space silhouette/crease correspondence. u_obs is the observed
 * pixel coordinate (u,v); non-positive weight marks an occluded point. */
typedef struct mlk_edge_corr {
    float p_cad[3];  /* CAD point in centred CAD frame, metres */
    float n_2d[2];   /* unit image-space edge normal */
    float u_obs[2];  /* observed pixel coordinate */
    float weight;    /* <= 0 means ignored */
} mlk_edge_corr;

/* Point-to-plane LiDAR correspondence. n_cad is a unit surface normal in
 * the CAD frame, and q_cam is a measured OpenCV-camera point, metres. */
typedef struct mlk_icp_corr {
    float p_cad[3];
    float n_cad[3];
    float q_cam[3];
    float weight;    /* <= 0 means ignored */
} mlk_icp_corr;

typedef struct mlk_track_gn_params {
    uint32_t struct_size; /* set to sizeof(mlk_track_gn_params) */
    mlk_intrinsics K;
    int32_t max_iters;
    float edge_huber_px; /* default/recommended: 3 px */
    float icp_huber_m;   /* default/recommended: 0.015 m */
    float icp_weight;    /* relative ICP objective weight */
    float damping;       /* non-negative diagonal LM damping */
    float max_step_m;    /* maximum translation component-vector norm */
    float max_step_rad;  /* maximum angular component-vector norm */
} mlk_track_gn_params;

typedef struct mlk_track_gn_result {
    uint32_t struct_size; /* set to sizeof(mlk_track_gn_result) */
    float out_pose[16];
    float rms_edge_px;
    float rms_icp_mm;
    float edge_inlier_fraction;
    float icp_inlier_fraction;
    int32_t used_edge_count;
    int32_t used_icp_count;
    int32_t iters_run;
} mlk_track_gn_result;

/* Robust model-based edge + point-to-plane LiDAR Gauss-Newton refinement.
 * Uses left perturbations T_new = exp(delta) * T and OpenCV camera axes.
 * Set both struct_size fields to their respective sizeof values. Correspondence
 * arrays may be NULL only when their count is zero. At least six valid,
 * positive-weight scalar constraints are required. */
MLK_API mlk_status mlk_track_gn_step(const float init_pose[16],
                                      const mlk_track_gn_params *params,
                                      const mlk_edge_corr *edges, int edge_count,
                                      const mlk_icp_corr *icps, int icp_count,
                                      mlk_track_gn_result *out_result);

/* Exact FoundationPose crop window (CONTRACT.md section 4).
 * r3d = diam * crop_ratio / 2; four axis probes around t at z = max(tz, .05);
 * r_px = max(16, max probe offset); integer-rounded square bounds with a
 * minimum 2-px span. out_size is 160 for both RefineNet and ScoreNet. */
MLK_API mlk_status mlk_compute_crop_window(const float pose_centered[16],
                                           const mlk_intrinsics *K,
                                           float mesh_diameter,
                                           float crop_ratio, int out_size,
                                           mlk_crop_window *out_window);

/* ------------------------------------------------------------------ */
/* Rotation hypothesis bank (bench make_hybrid_rotations / PoseMath)  */
/* ------------------------------------------------------------------ */

/* Expand each viewpoint prior with in-plane twists about the camera +Z
 * axis: out = RotZ(2*pi*s/twists) * R. Premultiplication keeps the view
 * direction (third row of R) fixed while sweeping the in-plane spin that
 * patch voting cannot resolve. out_rots holds count*twists row-major 3x3.
 * Sets *out_count to the rotations written (or required capacity). */
MLK_API mlk_status mlk_expand_viewpoint_priors(const float *priors,
                                               int prior_count, int twists,
                                               float *out_rots, int out_capacity,
                                               int *out_count);

/* Map a DINOv2 template-bank rotation (unrotated OpenCV axes) into native
 * sensor axes for a display rotated rotation90cw * 90 deg CW:
 * out = RotZ(-rotation90cw * pi/2) * template_R. */
MLK_API void mlk_sensor_prior_rotation(const float template_R[9],
                                       uint32_t rotation90cw, float out_R[9]);

/* Upper bound on rotations mlk_make_hybrid_rotations can emit:
 * prior_count*prior_inplane_steps + upright_yaws + sphere_views*inplane.
 * Returns 0 if any count is negative or if the result would overflow int. */
MLK_API int mlk_hybrid_rotation_capacity(int prior_count, int prior_inplane_steps,
                                         int upright_yaws, int sphere_views,
                                         int inplane_steps);

/* Build the hybrid rotation bank, exactly matching the reference pipeline:
 *   0. Viewpoint priors x in-plane twists (first, so they win ties)
 *   1. Gravity-aligned upright yaw ring: CAD +Z == gravity_up_cv,
 *      upright_yaws steps (16 => a seed within ~11 deg of any resting pose)
 *   2. Fibonacci-sphere viewpoints x in-plane spins (handheld coverage)
 * When at least one prior is present, any later rotation within 8 degrees
 * of an already kept rotation is dropped (trace(A^T B) > 2.9806), exactly
 * like PoseMath.makeHybridRotationGrid / bench dedupe_rotations(8 deg).
 * With no priors the bank is the plain ring + sphere grid.
 * out_rots: caller buffer of out_capacity row-major 3x3 rotations.
 * On MLK_ERR_BUFFER_TOO_SMALL *out_count still receives the kept count. */
MLK_API mlk_status mlk_make_hybrid_rotations(const float gravity_up_cv[3],
                                             int upright_yaws, int sphere_views,
                                             int inplane_steps,
                                             const float *prior_rots,
                                             int prior_count,
                                             int prior_inplane_steps,
                                             float *out_rots, int out_capacity,
                                             int *out_count);

/* ------------------------------------------------------------------ */
/* Software rasterizer + crop packing (CONTRACT.md sections 5-6)       */
/* ------------------------------------------------------------------ */

/* Exact CPU port of virtual_bench/fast_rasterizer.c (which matches
 * mac_rasterizer.py and iOS CropRasterizer.metal): perspective-correct
 * barycentric interpolation, nearest-surface z-buffer, headlight shading
 * rgb = clamp(albedo * (0.8 + 0.5 * clamp(-nz_cam, 0, 1)), 0, 1).
 * Poses with non-finite t or tz outside (0.02, 20] render black; triangles
 * with any camera z <= 0.01 are skipped.
 *   poses:           [batch * 16] row-major centered-mesh poses
 *   render_bboxes:   [batch * 4] (l, t, r, b), e.g. window.render_bbox
 *   out_color/xyz:   [batch * out_h * out_w * 3] HWC, zero background;
 *                    xyz is camera-space position in metres.
 * use_light != 0 enables the headlight term (otherwise shade = 1). */
MLK_API mlk_status mlk_rasterize_batch(const mlk_mesh_view *mesh, int batch,
                                       const float *poses,
                                       const mlk_intrinsics *K,
                                       const float *render_bboxes,
                                       int out_h, int out_w, int use_light,
                                       float *out_color, float *out_xyz);

/* Pack one batch of rendered + observed 160x160 crops into the neural
 * tensors of CONTRACT.md section 6: contiguous NCHW float32 [B,6,160,160],
 * channels (R, G, B, Xnorm, Ynorm, Znorm).
 *   rendered_color/xyz: [B*160*160*3] HWC from mlk_rasterize_batch
 *   obs_rgb:            [obs_h*obs_w*3] float in [0,1], full resolution
 *   obs_depth:          [depth_h*depth_w] metres (0 / non-finite = invalid)
 *   poses:              [B*16] centered poses (t_A drives normalization)
 *   windows:            [B] crop windows (same ones used to render)
 * Normalization, identical for both tensors:
 *   norm = (xyz - t_A) / (diam/2); raw z < z_invalid  => (0,0,0);
 *   per-component |norm| >= 2.0 => 0.
 * Observed sampling matches virtual_bench pack_crops: the crop grid maps
 * u = left + (x+0.5)*(right-left)/160 (same for v); RGB takes the floor
 * texel (zero outside the frame; the iOS Metal path bilinear-filters RGB,
 * CONTRACT.md section 6.1), depth samples floor(u*dW/W), floor(v*dH/H)
 * nearest and is valid iff finite and max(z_invalid, 0.06) <= z < 4.5;
 * observed XYZ is back-projected with K at (u, v). */
MLK_API mlk_status mlk_pack_crop_pair(int batch,
                                      const float *rendered_color,
                                      const float *rendered_xyz,
                                      const float *obs_rgb, int obs_w, int obs_h,
                                      const float *obs_depth,
                                      int depth_w, int depth_h,
                                      const float *poses,
                                      const mlk_crop_window *windows,
                                      const mlk_intrinsics *K,
                                      float mesh_diameter, float z_invalid,
                                      float *out_render_input,
                                      float *out_obs_input);

/* ------------------------------------------------------------------ */
/* Re-ranking + tracker-handoff lock grade                             */
/* ------------------------------------------------------------------ */

/* Per-candidate physics scores over one packed score crop (bench
 * rerank_components / Metal fp_rerank_scores). dz = z_obs - z_render:
 *   dz < -15 mm  occluder in front of the CAD surface: FREE (no penalty)
 *   |dz| <= 12 mm visible surface inlier (reward)
 *   dz > 20 mm   rendered CAD inside measured empty space (violation)
 * depth_score = inlier_fraction - 1.6 * violation_fraction.
 * edge_score = mean tanh(3 * Sobel) of observed luma over visible
 * (non-occluded) silhouette pixels; 0 when fewer than 12 such pixels.
 * Candidates with < 50 foreground or < 20 depth-valid pixels are zeroed. */
typedef struct mlk_rerank_scores {
    float depth_score;
    float edge_score;
    float inlier_fraction;
    float violation_fraction;
    float occluded_fraction;  /* fraction with dz < -15 mm (diagnostic) */
    float valid_fraction;     /* depth-valid coverage of the silhouette */
    float tz;                 /* candidate translation z (m) */
    int32_t fg_count;         /* rendered CAD pixels */
    int32_t valid_count;      /* CAD pixels with valid observed depth */
    int32_t edge_count;       /* visible silhouette pixels */
} mlk_rerank_scores;

/* Compute components for a batch of packed [B,6,160,160] crop pairs.
 * Diameter un-normalizes channel 5 back to metres: z = zn*diam/2 + tz. */
MLK_API mlk_status mlk_rerank_components(const float *render_input,
                                         const float *obs_input,
                                         const float *poses, int batch,
                                         float mesh_diameter,
                                         mlk_rerank_scores *out_comps);

/* ScoreNet-dominant fusion (bench rerank_fuse / FoundationPoseEngine):
 *   fused = z(logits; floor .5) + w_depth*gate*z(depth; .05)
 *                                + w_edge *gate*z(edge;  .04)
 * with population z-scores and a distance/coverage reliability gate
 *   gate = clip((1.05 - median tz)/0.65, .15, 1)
 *        * clip(mean valid_fraction * 1.6, .25, 1)
 * Production weights are w_depth = 0.85, w_edge = 0.70. out_gate may be
 * NULL. out_fused receives count scores; argmax is the re-ranked winner. */
MLK_API mlk_status mlk_rerank_fuse(const float *logits,
                                   const mlk_rerank_scores *comps,
                                   int count, float w_depth, float w_edge,
                                   float *out_fused, float *out_gate);

typedef enum mlk_lock_grade {
    MLK_LOCK_REJECTED = 0,     /* unsafe to hand off to an edge tracker */
    MLK_LOCK_MARGINAL = 1,     /* visual lock, weak physics: verify fit */
    MLK_LOCK_TRACKER_READY = 2 /* passes every handoff gate */
} mlk_lock_grade;

/* Inputs of the tracker-handoff confidence gate (TrackerHandoff.swift).
 * burst_* describe the optional multi-frame VIO polish burst; pass
 * burst_total_frames = 0 when no burst was run (treated as stable). */
typedef struct mlk_lock_quality {
    uint32_t struct_size; /* set to sizeof(mlk_lock_quality) */
    float scorenet_logit;
    float dino_peak_score;
    float visible_inlier_fraction;
    float free_space_violation_fraction;
    float visible_edge_score;
    float valid_depth_fraction;
    float distance_meters;
    int32_t burst_accepted_frames;
    int32_t burst_total_frames;
    float burst_max_jitter_mm;
} mlk_lock_quality;

/* Depth, edge and burst gates. The caller checks detector confidence and
 * agreement among finalists separately (see core/README.md).
 * Hard reject on severe
 * free-space violation (threshold relaxed by 0.08 beyond 0.75 m) or near-
 * zero inliers with a negative ScoreNet logit (only when depth coverage
 * >= 0.20); TRACKER_READY additionally needs the depth, edge and burst
 * stability gates; everything else is MARGINAL. */
MLK_API mlk_lock_grade mlk_evaluate_lock_grade(const mlk_lock_quality *quality);

/* ------------------------------------------------------------------ */
/* DINOv2 seed detection + viewpoint voting                            */
/* ------------------------------------------------------------------ */

/* Parameters for mlk_detect_seeds_from_heatmap. Zero-init, set struct_size,
 * then fill the fields (see README for a worked example). */
typedef struct mlk_seed_detect_params {
    uint32_t struct_size; /* set to sizeof(mlk_seed_detect_params) */
    int32_t grid;         /* DINOv2 patch grid: 16 (224 px) or 24 (336 px) */
    int32_t depth_w, depth_h;   /* depth image size, e.g. 256 x 192 */
    mlk_intrinsics K_depth;     /* intrinsics scaled to the depth grid */
    float gravity_up_cv[3];     /* world up in OpenCV cam; (0,0,0) disables
                                   the gravity occlusion filter/projection */
    float mesh_diameter;        /* metres */
    /* Normalized crop rect the heatmap covers in the depth image:
     * (0,0,1,1) for a full-frame pass, a sub-rect for a zoomed pass. */
    float crop_u0, crop_v0, crop_u1, crop_v1;
    int32_t max_seeds; /* production uses 4; clamped to [1, 8] */
} mlk_seed_detect_params;

/* Turn a contrastive DINOv2 heatmap (top5_fg - 0.75*top5_bg per patch,
 * [grid*grid] row-major) plus a metric depth image into 1..max_seeds 3D
 * seed centers in the OpenCV camera frame (metres). Exact port of the
 * production detector (DINOv2CadDetector.detect / bench
 * detect_seeds_dinov2 with contrastive+depth-gate+tight-fg+occlusion):
 *   - patches gated to >25% valid depth in (0.08, 2.2) m
 *   - hot threshold median + 0.55*(max-median) over valid patches;
 *     up to 2 peaks with 7x7 suppression (2nd needs 75% of the excess)
 *   - 8-connected hot component per peak; squared-excess-weighted
 *     centroid; core (>= median + 0.72*excess) patch p30 depth
 *   - base seed = surface point pushed 0.28*radius along the view ray
 *   - clipped blobs get outward frame-edge shifts (0.30x / 0.50x diam);
 *     otherwise 8-direction 3D ray-occlusion probes (closer by >8 mm,
 *     gravity-filtered against the support plane at dh < -15 mm) shift
 *     the seed toward the occluded side (0.28x / 0.46x diam, projected
 *     parallel to the support plane); partial/close blobs fall back to
 *     a 0.62*radius push along the view ray.
 * out_seeds receives *out_seed_count * 3 floats (capacity max_seeds).
 * Optional outputs (pass NULL to skip): out_peak_score (max valid heat),
 * out_partial_or_clipped (0/1), out_hot_mask ([grid*grid] bytes marking
 * the rank-0 core patches -- feed it to mlk_vote_viewpoints).
 * MLK_OK with *out_seed_count == 0 means "no detection", not an error. */
MLK_API mlk_status mlk_detect_seeds_from_heatmap(
    const mlk_seed_detect_params *params, const float *heatmap,
    const float *depth, float *out_seeds, int *out_seed_count,
    float *out_peak_score, int *out_partial_or_clipped, uint8_t *out_hot_mask);

/* Vote the CAD template viewpoints from the DINOv2 foreground similarity
 * matrix already computed for the heatmap (zero extra DINO/matmul cost):
 * each hot patch contributes its top-5 foreground matches with squared
 * positive similarities to the owning template view (bench
 * vote_for_viewpoints / DINOv2CadDetector.votedPriorRotations).
 *   sim_fg:      [patch_count * fg_count] row-major cosine similarities
 *   fg_view_ids: [fg_count] template view index per bank token
 *   hot_mask:    [patch_count] nonzero for voting patches
 * Ranked by votes descending, ties to the lower view index; zero-vote
 * views are dropped. out_view_ids receives up to top_k indices (and
 * out_votes, if non-NULL, their vote totals); *out_count is the number
 * written. Convert ids to rotations via your template bank +
 * mlk_sensor_prior_rotation, then mlk_expand_viewpoint_priors. */
MLK_API mlk_status mlk_vote_viewpoints(const float *sim_fg, int patch_count,
                                       int fg_count, const int32_t *fg_view_ids,
                                       const uint8_t *hot_mask, int num_views,
                                       int top_k, int32_t *out_view_ids,
                                       float *out_votes, int *out_count);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* MESHLOCK_H */


