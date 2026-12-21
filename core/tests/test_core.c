/* Comprehensive unit tests for libmeshlock. Every exported function is
 * exercised against independently computed reference values from
 * CONTRACT.md, virtual_bench/run_coreml_bench.py, PoseMath.swift,
 * DINOv2CadDetector.swift and TrackerHandoff.swift. */
#include "meshlock.h"

#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static int g_checks = 0;
static int g_failures = 0;

#define CHECK(cond)                                                            \
    do {                                                                       \
        g_checks++;                                                            \
        if (!(cond)) {                                                         \
            g_failures++;                                                      \
            printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);             \
        }                                                                      \
    } while (0)

#define CHECK_NEAR(a, b, tol)                                                  \
    do {                                                                       \
        double _d = fabs((double)(a) - (double)(b));                           \
        g_checks++;                                                            \
        if (!(_d <= (double)(tol))) {                                          \
            g_failures++;                                                      \
            printf("FAIL %s:%d: %s=%g vs %s=%g (tol %g)\n", __FILE__,          \
                   __LINE__, #a, (double)(a), #b, (double)(b),                 \
                   (double)(tol));                                             \
        }                                                                      \
    } while (0)

static void mul_mv(const float R[9], const float v[3], float out[3]) {
    int r, c;
    for (r = 0; r < 3; r++) {
        float s = 0.0f;
        for (c = 0; c < 3; c++) s += R[r * 3 + c] * v[c];
        out[r] = s;
    }
}

static float det3(const float R[9]) {
    return R[0] * (R[4] * R[8] - R[5] * R[7]) - R[1] * (R[3] * R[8] - R[5] * R[6]) +
           R[2] * (R[3] * R[7] - R[4] * R[6]);
}

static int is_orthonormal(const float R[9], float tol) {
    float g[9];
    int r, c, k;
    for (r = 0; r < 3; r++) {
        for (c = 0; c < 3; c++) {
            float s = 0.0f;
            for (k = 0; k < 3; k++) s += R[k * 3 + r] * R[k * 3 + c]; /* R^T R */
            g[r * 3 + c] = s;
        }
    }
    for (r = 0; r < 3; r++) {
        for (c = 0; c < 3; c++) {
            float expect = (r == c) ? 1.0f : 0.0f;
            if (fabsf(g[r * 3 + c] - expect) > tol) return 0;
        }
    }
    return 1;
}

static void make_identity_pose(float pose[16], float tx, float ty, float tz) {
    memset(pose, 0, 16 * sizeof(float));
    pose[0] = 1.0f; pose[5] = 1.0f; pose[10] = 1.0f; pose[15] = 1.0f;
    pose[3] = tx; pose[7] = ty; pose[11] = tz;
}

static void test_version_and_so3(void) {
    float R[9], R2[9], v[3], out[3];
    float w_zero[3] = {0.0f, 0.0f, 0.0f};
    float w_z90[3] = {0.0f, 0.0f, (float)(M_PI / 2.0)};
    float w_gen[3] = {0.3f, -0.5f, 0.8f};
    float w_neg[3] = {-0.3f, 0.5f, -0.8f};
    float w_tiny[3] = {1e-5f, -2e-5f, 3e-5f}; /* |w| < 1e-4 branch */
    int i;

    CHECK(mlk_version_string() != NULL);
    CHECK(mlk_abi_version() == (uint32_t)MLK_ABI_VERSION);

    mlk_so3_exp_map(w_zero, R);
    for (i = 0; i < 9; i++) CHECK_NEAR(R[i], (i % 4 == 0) ? 1.0f : 0.0f, 1e-7f);

    /* +90 deg about Z maps +X to +Y. */
    mlk_so3_exp_map(w_z90, R);
    v[0] = 1.0f; v[1] = 0.0f; v[2] = 0.0f;
    mul_mv(R, v, out);
    CHECK_NEAR(out[0], 0.0f, 1e-6f);
    CHECK_NEAR(out[1], 1.0f, 1e-6f);
    CHECK_NEAR(out[2], 0.0f, 1e-6f);

    /* General axis: proper rotation, and exp(-w) == exp(w)^T. */
    mlk_so3_exp_map(w_gen, R);
    mlk_so3_exp_map(w_neg, R2);
    CHECK(is_orthonormal(R, 1e-5f));
    CHECK_NEAR(det3(R), 1.0f, 1e-5f);
    {
        int r, c, ok = 1;
        for (r = 0; r < 3; r++)
            for (c = 0; c < 3; c++)
                if (fabsf(R2[r * 3 + c] - R[c * 3 + r]) > 1e-5f) ok = 0;
        CHECK(ok);
    }
    CHECK_NEAR(mlk_rotation_angle_deg(R, R), 0.0f, 1e-3f);
    {
        float I[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
        float theta = sqrtf(0.3f * 0.3f + 0.5f * 0.5f + 0.8f * 0.8f);
        CHECK_NEAR(mlk_rotation_angle_deg(R, I), theta * (float)(180.0 / M_PI), 0.05f);
    }

    /* Small-angle branch: I + [w]x exactly. */
    mlk_so3_exp_map(w_tiny, R);
    CHECK_NEAR(R[1], -w_tiny[2], 1e-9f);
    CHECK_NEAR(R[2], w_tiny[1], 1e-9f);
    CHECK_NEAR(R[3], w_tiny[2], 1e-9f);
    CHECK_NEAR(R[8], 1.0f, 1e-9f);
}

static void test_refine_delta(void) {
    float pose[16], orig[16];
    float zero[3] = {0.0f, 0.0f, 0.0f};
    float trans[3] = {0.1f, -0.2f, 0.5f};
    float rot[3] = {2.0f, -1.0f, 0.5f};
    float w[3], dRt[9], Rexp[9];
    int r, c, ok;

    /* Zero outputs leave the pose untouched. */
    make_identity_pose(pose, 0.01f, -0.02f, 0.5f);
    memcpy(orig, pose, sizeof(pose));
    CHECK(mlk_apply_refine_delta(pose, zero, zero, 0.2f) == MLK_OK);
    CHECK(memcmp(pose, orig, sizeof(pose)) == 0);

    /* Translation only: dt = trans * diam/2 (no tanh!). */
    CHECK(mlk_apply_refine_delta(pose, trans, zero, 0.2f) == MLK_OK);
    CHECK_NEAR(pose[3], 0.01f + 0.1f * 0.1f, 1e-6f);
    CHECK_NEAR(pose[7], -0.02f - 0.2f * 0.1f, 1e-6f);
    CHECK_NEAR(pose[11], 0.5f + 0.5f * 0.1f, 1e-6f);

    /* Rotation: R_new = exp(tanh(rot)*k)^T * R_A with R_A = I. A missing
     * transpose (the classic FoundationPose bug) flips the sign of w. */
    make_identity_pose(pose, 0.0f, 0.0f, 0.6f);
    CHECK(mlk_apply_refine_delta(pose, zero, rot, 0.2f) == MLK_OK);
    w[0] = (float)(tanh(2.0) * MLK_ROT_NORMALIZER);
    w[1] = (float)(tanh(-1.0) * MLK_ROT_NORMALIZER);
    w[2] = (float)(tanh(0.5) * MLK_ROT_NORMALIZER);
    mlk_so3_exp_map(w, Rexp);
    for (r = 0; r < 3; r++)
        for (c = 0; c < 3; c++) dRt[r * 3 + c] = Rexp[c * 3 + r];
    ok = 1;
    for (r = 0; r < 3; r++)
        for (c = 0; c < 3; c++)
            if (fabsf(pose[r * 4 + c] - dRt[r * 3 + c]) > 1e-5f) ok = 0;
    CHECK(ok);

    /* tanh saturation: huge rot outputs clamp to +-20 deg per axis, so
     * |w| <= sqrt(3)*0.34907 and the delta angle stays bounded. */
    {
        float huge[3] = {1e4f, 1e4f, 1e4f};
        float I[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
        float RR[9];
        make_identity_pose(pose, 0.0f, 0.0f, 0.6f);
        CHECK(mlk_apply_refine_delta(pose, zero, huge, 0.2f) == MLK_OK);
        for (r = 0; r < 3; r++)
            for (c = 0; c < 3; c++) RR[r * 3 + c] = pose[r * 4 + c];
        CHECK(mlk_rotation_angle_deg(RR, I) <= 34.65f);
        CHECK(is_orthonormal(RR, 1e-4f));
    }
    CHECK(mlk_apply_refine_delta(pose, zero, zero, 0.0f) == MLK_ERR_INVALID_ARG);
    CHECK(mlk_apply_refine_delta(NULL, zero, zero, 0.2f) == MLK_ERR_INVALID_ARG);

    /* Non-finite deltas or input pose reject without mutating the pose. */
    {
        float bad[3] = {0.0f, 0.0f, 0.0f};
        float badPose[16];
        make_identity_pose(badPose, 0.0f, 0.0f, 0.6f);
        memcpy(orig, badPose, sizeof(orig));
        bad[0] = NAN;
        CHECK(mlk_apply_refine_delta(badPose, bad, zero, 0.2f) ==
              MLK_ERR_INVALID_ARG);
        CHECK(memcmp(badPose, orig, sizeof(badPose)) == 0);
        bad[0] = 0.0f; bad[1] = INFINITY;
        CHECK(mlk_apply_refine_delta(badPose, bad, zero, 0.2f) ==
              MLK_ERR_INVALID_ARG);
        bad[1] = 0.0f; bad[2] = NAN;
        CHECK(mlk_apply_refine_delta(badPose, zero, bad, 0.2f) ==
              MLK_ERR_INVALID_ARG);
        make_identity_pose(badPose, 0.0f, 0.0f, 0.6f);
        badPose[4] = NAN;
        CHECK(mlk_apply_refine_delta(badPose, zero, zero, 0.2f) ==
              MLK_ERR_INVALID_ARG);
    }
}

static void test_crop_window(void) {
    mlk_intrinsics K = {500.0f, 500.0f, 320.0f, 240.0f};
    mlk_crop_window win;
    float pose[16];

    /* t=(0,0,1), diam .2, ratio 1.2: r3d=.12, probe offset=500*.12/1=60 px. */
    make_identity_pose(pose, 0.0f, 0.0f, 1.0f);
    CHECK(mlk_compute_crop_window(pose, &K, 0.2f, 1.2f, 160, &win) == MLK_OK);
    CHECK_NEAR(win.left, 260.0f, 1e-4f);
    CHECK_NEAR(win.right, 380.0f, 1e-4f);
    CHECK_NEAR(win.top, 180.0f, 1e-4f);
    CHECK_NEAR(win.bottom, 300.0f, 1e-4f);
    /* Render ROI shrinks by 159/160 (CONTRACT.md section 4.7). */
    CHECK_NEAR(win.render_bbox[0], 260.0f, 1e-4f);
    CHECK_NEAR(win.render_bbox[2], 260.0f + 159.0f / 160.0f * 120.0f, 1e-3f);
    CHECK(win.out_size == 160);

    /* Score crop ratio 1.1: offset = 500*.11/1 = 55 px. */
    CHECK(mlk_compute_crop_window(pose, &K, 0.2f, 1.1f, 160, &win) == MLK_OK);
    CHECK_NEAR(win.right - win.left, 110.0f, 1e-4f);

    /* Tiny distant object: half-width floor of 16 px applies. */
    make_identity_pose(pose, 0.0f, 0.0f, 10.0f);
    CHECK(mlk_compute_crop_window(pose, &K, 0.02f, 1.2f, 160, &win) == MLK_OK);
    CHECK_NEAR(win.right - win.left, 32.0f, 1e-4f);

    /* Off-axis centre projects with K. */
    make_identity_pose(pose, 0.1f, -0.05f, 0.5f);
    CHECK(mlk_compute_crop_window(pose, &K, 0.2f, 1.2f, 160, &win) == MLK_OK);
    /* u0=500*.1/.5+320=420, v0=500*(-.05)/.5+240=190, offset=500*.12/.5=120. */
    CHECK_NEAR(win.left, 300.0f, 1e-4f);
    CHECK_NEAR(win.top, 70.0f, 1e-4f);
    CHECK(mlk_compute_crop_window(pose, &K, -1.0f, 1.2f, 160, &win) ==
          MLK_ERR_INVALID_ARG);

    /* Non-finite K/pose/diameter/ratio reject cleanly. */
    {
        mlk_intrinsics badK = K;
        float badPose[16];
        make_identity_pose(badPose, 0.0f, 0.0f, 1.0f);
        badK.fx = NAN;
        CHECK(mlk_compute_crop_window(badPose, &badK, 0.2f, 1.2f, 160, &win) ==
              MLK_ERR_INVALID_ARG);
        badK = K; badK.fy = INFINITY;
        CHECK(mlk_compute_crop_window(badPose, &badK, 0.2f, 1.2f, 160, &win) ==
              MLK_ERR_INVALID_ARG);
        badK = K; badK.cx = NAN;
        CHECK(mlk_compute_crop_window(badPose, &badK, 0.2f, 1.2f, 160, &win) ==
              MLK_ERR_INVALID_ARG);
        badK = K; badK.fx = -500.0f;
        CHECK(mlk_compute_crop_window(badPose, &badK, 0.2f, 1.2f, 160, &win) ==
              MLK_ERR_INVALID_ARG);
        make_identity_pose(badPose, 0.0f, 0.0f, 1.0f);
        badPose[3] = NAN;
        CHECK(mlk_compute_crop_window(badPose, &K, 0.2f, 1.2f, 160, &win) ==
              MLK_ERR_INVALID_ARG);
        make_identity_pose(badPose, 0.0f, 0.0f, 1.0f);
        CHECK(mlk_compute_crop_window(badPose, &K, INFINITY, 1.2f, 160, &win) ==
              MLK_ERR_INVALID_ARG);
        CHECK(mlk_compute_crop_window(badPose, &K, 0.2f, NAN, 160, &win) ==
              MLK_ERR_INVALID_ARG);
    }
}

static void test_hybrid_rotations(void) {
    float up[3] = {0.0f, -1.0f, 0.0f}; /* gravity up, OpenCV cam (level) */
    float rots[512 * 9];
    int count = -1, i, ok;

    /* No priors: exact count upright + sphere*inplane, no dedupe. */
    CHECK(mlk_make_hybrid_rotations(up, 16, 16, 3, NULL, 0, 3, rots, 512,
                                    &count) == MLK_OK);
    CHECK(count == 16 + 16 * 3);
    ok = 1;
    for (i = 0; i < count; i++)
        if (!is_orthonormal(rots + (size_t)i * 9, 1e-4f)) ok = 0;
    CHECK(ok);
    /* First block is the upright ring: third column (CAD +Z) == up. */
    ok = 1;
    for (i = 0; i < 16; i++) {
        const float *R = rots + (size_t)i * 9;
        if (fabsf(R[2] - up[0]) > 1e-4f || fabsf(R[5] - up[1]) > 1e-4f ||
            fabsf(R[8] - up[2]) > 1e-4f) {
            ok = 0;
        }
    }
    CHECK(ok);
    /* Upright neighbours are 22.5 deg apart (16 yaws). */
    CHECK_NEAR(mlk_rotation_angle_deg(rots, rots + 9), 22.5f, 0.1f);

    /* A missing gravity measurement must leave the level-camera ring usable. */
    {
        const float missing[][3] = {
            {0, 0, 0}, {1e-9f, 0, 0}, {NAN, 0, 0}, {0, INFINITY, 0}
        };
        float ring[16 * 9];
        int j, k;
        for (j = 0; j < 4; ++j) {
            CHECK(mlk_make_hybrid_rotations(missing[j], 16, 0, 1, NULL, 0, 1,
                                            ring, 16, &count) == MLK_OK);
            CHECK(count == 16);
            ok = 1;
            for (k = 0; k < 16 * 9; ++k)
                if (!isfinite(ring[k]) || ring[k] != rots[k]) ok = 0;
            CHECK(ok);
        }
    }

    /* With a prior equal to one ring rotation, 8-deg dedupe drops near
     * duplicates while priors come first. */
    {
        float prior[9];
        int n_prior = -1, cap;
        memcpy(prior, rots, sizeof(prior)); /* first upright rotation */
        CHECK(mlk_make_hybrid_rotations(up, 16, 16, 3, prior, 1, 3, rots, 512,
                                        &n_prior) == MLK_OK);
        cap = mlk_hybrid_rotation_capacity(1, 3, 16, 16, 3);
        CHECK(cap == 3 + 16 + 48);
        CHECK(n_prior < cap);           /* duplicates removed */
        CHECK(n_prior >= 3);
        /* First kept rotation is the prior itself (twist 0). */
        CHECK_NEAR(mlk_rotation_angle_deg(rots, prior), 0.0f, 0.01f);
        /* No two kept rotations within (8 - eps) degrees. */
        ok = 1;
        {
            int a, b;
            for (a = 0; a < n_prior && ok; a++) {
                for (b = a + 1; b < n_prior; b++) {
                    if (mlk_rotation_angle_deg(rots + (size_t)a * 9,
                                               rots + (size_t)b * 9) < 7.9f) {
                        ok = 0;
                        break;
                    }
                }
            }
        }
        CHECK(ok);
    }

    /* Buffer-too-small still reports the required count. */
    {
        float small[9 * 4];
        int need = -1;
        CHECK(mlk_make_hybrid_rotations(up, 16, 16, 3, NULL, 0, 3, small, 4,
                                        &need) == MLK_ERR_BUFFER_TOO_SMALL);
        CHECK(need == 64);
    }

    /* Prior expansion: premultiplied RotZ keeps the view direction
     * (third row) fixed for every twist. */
    {
        float prior[9] = {0, 0, 1, 0, 1, 0, -1, 0, 0};
        float expanded[4 * 9];
        int n_exp = -1, s;
        CHECK(mlk_expand_viewpoint_priors(prior, 1, 4, expanded, 4, &n_exp) ==
              MLK_OK);
        CHECK(n_exp == 4);
        ok = 1;
        for (s = 0; s < 4; s++) {
            const float *R = expanded + (size_t)s * 9;
            if (fabsf(R[6] + 1.0f) > 1e-5f || fabsf(R[7]) > 1e-5f ||
                fabsf(R[8]) > 1e-5f) {
                ok = 0;
            }
            if (!is_orthonormal(R, 1e-4f)) ok = 0;
        }
        CHECK(ok);
        CHECK_NEAR(mlk_rotation_angle_deg(expanded, expanded + 9), 90.0f, 0.1f);

        /* Edge cases: zero priors, clamped twists, and NULL capacity query. */
        n_exp = -1;
        CHECK(mlk_expand_viewpoint_priors(NULL, 0, 4, NULL, 0, &n_exp) == MLK_OK);
        CHECK(n_exp == 0);
        n_exp = -1;
        CHECK(mlk_expand_viewpoint_priors(prior, 1, 0, expanded, 4, &n_exp) ==
              MLK_OK);
        CHECK(n_exp == 1);
        n_exp = -1;
        CHECK(mlk_expand_viewpoint_priors(prior, 1, 4, NULL, 0, &n_exp) ==
              MLK_ERR_BUFFER_TOO_SMALL);
        CHECK(n_exp == 4);

        /* Overflow and negative capacity guards. */
        {
            float priors2[2 * 9];
            float sentinel[4 * 9];
            int k;
            memcpy(priors2, prior, sizeof(prior));
            memcpy(priors2 + 9, prior, sizeof(prior));
            for (k = 0; k < 4 * 9; k++) sentinel[k] = 42.0f;
            n_exp = -1;
            CHECK(mlk_expand_viewpoint_priors(priors2, 2, 1073741824, sentinel,
                                              4, &n_exp) ==
                  MLK_ERR_INVALID_ARG);
            CHECK(mlk_expand_viewpoint_priors(priors2, INT_MAX, 2, sentinel, 4,
                                              &n_exp) == MLK_ERR_INVALID_ARG);
            CHECK(mlk_expand_viewpoint_priors(prior, 1, 4, sentinel, -1,
                                              &n_exp) == MLK_ERR_INVALID_ARG);
            CHECK(mlk_expand_viewpoint_priors(NULL, 0, 4, NULL, -1, &n_exp) ==
                  MLK_ERR_INVALID_ARG);
            CHECK_NEAR(sentinel[0], 42.0f, 0.0f);
        }
    }

    /* Capacity overflow and negative-input guards. */
    CHECK(mlk_hybrid_rotation_capacity(2, 1073741824, 0, 0, 1) == 0);
    CHECK(mlk_hybrid_rotation_capacity(INT_MAX, 2, 0, 0, 1) == 0);
    CHECK(mlk_hybrid_rotation_capacity(0, 1, 0, 2, 1073741824) == 0);
    CHECK(mlk_hybrid_rotation_capacity(INT_MAX, 1, 1, 0, 1) == 0);
    CHECK(mlk_hybrid_rotation_capacity(INT_MAX - 1, 1, 1, 1, 1) == 0);
    CHECK(mlk_hybrid_rotation_capacity(INT_MAX - 2, 1, 1, 1, 1) == INT_MAX);
    CHECK(mlk_hybrid_rotation_capacity(-1, 1, 0, 0, 1) == 0);
    CHECK(mlk_hybrid_rotation_capacity(0, 1, -1, 0, 1) == 0);
    CHECK(mlk_hybrid_rotation_capacity(0, 1, 0, -1, 1) == 0);

    /* mlk_make_hybrid_rotations must reject overflowing total capacities
     * before looping (preventing signed int overflow in bank_append). */
    {
        float prior[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
        float sentinel[4 * 9];
        int k, ov_count = -7;
        for (k = 0; k < 4 * 9; k++) sentinel[k] = 19.0f;
        CHECK(mlk_make_hybrid_rotations(up, 0, 0, 1, prior, 2, 1073741824,
                                        sentinel, 4, &ov_count) ==
              MLK_ERR_INVALID_ARG);
        CHECK(mlk_make_hybrid_rotations(up, 0, 0, 1, prior, INT_MAX, 2,
                                        sentinel, 4, &ov_count) ==
              MLK_ERR_INVALID_ARG);
        CHECK(mlk_make_hybrid_rotations(up, 0, 2, 1073741824, NULL, 0, 1,
                                        sentinel, 4, &ov_count) ==
              MLK_ERR_INVALID_ARG);
        CHECK(mlk_make_hybrid_rotations(up, INT_MAX, 1, 1, NULL, 0, 1,
                                        sentinel, 4, &ov_count) ==
              MLK_ERR_INVALID_ARG);
        CHECK(mlk_make_hybrid_rotations(up, 1, 1, 1, prior, INT_MAX - 1, 1,
                                        sentinel, 4, &ov_count) ==
              MLK_ERR_INVALID_ARG);
        CHECK(ov_count == -7);
        CHECK_NEAR(sentinel[0], 19.0f, 0.0f);
    }

    /* Sensor prior: k=0 is identity mapping; k=1 is RotZ(-90 deg) * R. */
    {
        float I[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
        float out[9], v[3] = {1, 0, 0}, o[3];
        mlk_sensor_prior_rotation(I, 0, out);
        CHECK(memcmp(out, I, sizeof(I)) == 0);
        mlk_sensor_prior_rotation(I, 1, out);
        mul_mv(out, v, o);
        CHECK_NEAR(o[0], 0.0f, 1e-6f);
        CHECK_NEAR(o[1], -1.0f, 1e-6f);
    }
}

/* Unit cube centred at origin, half extent h. Returns counts. */
static void build_cube(float h, float *verts, float *normals, float *colors,
                       int32_t *faces) {
    static const float V[8][3] = {
        {-1, -1, -1}, {1, -1, -1}, {1, 1, -1}, {-1, 1, -1},
        {-1, -1, 1}, {1, -1, 1}, {1, 1, 1}, {-1, 1, 1}};
    static const int32_t F[12][3] = {
        {0, 2, 1}, {0, 3, 2}, {4, 5, 6}, {4, 6, 7}, {0, 1, 5}, {0, 5, 4},
        {2, 3, 7}, {2, 7, 6}, {1, 2, 6}, {1, 6, 5}, {3, 0, 4}, {3, 4, 7}};
    int i, c;
    for (i = 0; i < 8; i++) {
        float n = 0.0f;
        for (c = 0; c < 3; c++) {
            verts[i * 3 + c] = V[i][c] * h;
            n += V[i][c] * V[i][c];
        }
        n = sqrtf(n);
        for (c = 0; c < 3; c++) normals[i * 3 + c] = V[i][c] / n;
        colors[i * 3 + 0] = 0.4f; colors[i * 3 + 1] = 0.5f; colors[i * 3 + 2] = 0.6f;
    }
    memcpy(faces, F, sizeof(F));
}

static void test_rasterizer(void) {
    /* Single fronto-parallel triangle at z=0 (obj), pose t=(0,0,1):
     * K 100/100 c=(16,16) on 32x32, bbox full frame. Camera-space verts
     * (-.1,-.1,1) (.1,-.1,1) (0,.1,1) -> pixels (6,6) (26,6) (16,26). */
    float verts[9] = {-0.1f, -0.1f, 0.0f, 0.1f, -0.1f, 0.0f, 0.0f, 0.1f, 0.0f};
    float normals[9] = {0, 0, -1, 0, 0, -1, 0, 0, -1}; /* facing camera */
    float colors[9] = {0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f};
    int32_t faces[3] = {0, 1, 2};
    mlk_mesh_view mesh;
    mlk_intrinsics K = {100.0f, 100.0f, 16.0f, 16.0f};
    float pose[16], bbox[4] = {0.0f, 0.0f, 32.0f, 32.0f};
    float color[32 * 32 * 3], xyz[32 * 32 * 3];
    size_t centre = (size_t)12 * 32 + 16; /* inside the triangle */

    memset(&mesh, 0, sizeof(mesh));
    mesh.struct_size = sizeof(mesh);
    mesh.vertices = verts; mesh.normals = normals; mesh.colors = colors;
    mesh.faces = faces; mesh.vertex_count = 3; mesh.face_count = 1;
    make_identity_pose(pose, 0.0f, 0.0f, 1.0f);
    CHECK(mlk_rasterize_batch(&mesh, 1, pose, &K, bbox, 32, 32, 1, color,
                              xyz) == MLK_OK);
    CHECK_NEAR(xyz[centre * 3 + 2], 1.0f, 1e-5f);
    /* Headlight: diffuse=clamp(-(-1))=1 -> shade=1.3 -> 0.5*1.3=0.65. */
    CHECK_NEAR(color[centre * 3 + 0], 0.65f, 1e-5f);
    /* Background corner stays zero. */
    CHECK_NEAR(xyz[2], 0.0f, 0.0f);
    CHECK_NEAR(color[0], 0.0f, 0.0f);
    /* Back-facing normals: diffuse 0 -> shade 0.8 -> 0.40. */
    normals[2] = 1.0f; normals[5] = 1.0f; normals[8] = 1.0f;
    CHECK(mlk_rasterize_batch(&mesh, 1, pose, &K, bbox, 32, 32, 1, color,
                              xyz) == MLK_OK);
    CHECK_NEAR(color[centre * 3 + 0], 0.40f, 1e-5f);
    /* use_light=0 -> raw albedo. */
    CHECK(mlk_rasterize_batch(&mesh, 1, pose, &K, bbox, 32, 32, 0, color,
                              xyz) == MLK_OK);
    CHECK_NEAR(color[centre * 3 + 0], 0.50f, 1e-5f);
    /* Behind-camera pose renders black (tz guard). */
    make_identity_pose(pose, 0.0f, 0.0f, -1.0f);
    CHECK(mlk_rasterize_batch(&mesh, 1, pose, &K, bbox, 32, 32, 1, color,
                              xyz) == MLK_OK);
    CHECK_NEAR(xyz[centre * 3 + 2], 0.0f, 0.0f);

    /* Cube: front face (z = tz - h) wins the z-buffer at the centre. */
    {
        float cv[24], cn[24], cc[24];
        int32_t cf[36];
        mlk_mesh_view cube;
        float cpose[16];
        float ccol[64 * 64 * 3], cxyz[64 * 64 * 3];
        float cbbox[4] = {0.0f, 0.0f, 64.0f, 64.0f};
        mlk_intrinsics K2 = {200.0f, 200.0f, 32.0f, 32.0f};
        size_t mid = (size_t)34 * 64 + 30; /* interior, off the shared diagonal */
        build_cube(0.05f, cv, cn, cc, cf);
        memset(&cube, 0, sizeof(cube));
        cube.struct_size = sizeof(cube);
        cube.vertices = cv; cube.normals = cn; cube.colors = cc;
        cube.faces = cf; cube.vertex_count = 8; cube.face_count = 12;
        make_identity_pose(cpose, 0.0f, 0.0f, 0.5f);
        CHECK(mlk_rasterize_batch(&cube, 1, cpose, &K2, cbbox, 64, 64, 1,
                                  ccol, cxyz) == MLK_OK);
        CHECK_NEAR(cxyz[mid * 3 + 2], 0.45f, 2e-3f); /* 0.5 - 0.05 */
        CHECK(ccol[mid * 3 + 0] > 0.0f);
        CHECK_NEAR(cxyz[2], 0.0f, 0.0f);
    }
    CHECK(mlk_rasterize_batch(NULL, 1, pose, &K, bbox, 32, 32, 1, color,
                              xyz) == MLK_ERR_INVALID_ARG);

    /* struct_size must match; non-finite rotations/bboxes reject cleanly. */
    mesh.struct_size--;
    CHECK(mlk_rasterize_batch(&mesh, 1, pose, &K, bbox, 32, 32, 1, color,
                              xyz) == MLK_ERR_INVALID_ARG);
    mesh.struct_size = sizeof(mesh);
    {
        float badPose[16], badBbox[4] = {0.0f, 0.0f, 32.0f, 32.0f};
        make_identity_pose(badPose, 0.0f, 0.0f, 1.0f);
        badPose[1] = NAN;
        CHECK(mlk_rasterize_batch(&mesh, 1, badPose, &K, bbox, 32, 32, 1,
                                  color, xyz) == MLK_ERR_INVALID_ARG);
        make_identity_pose(badPose, 0.0f, 0.0f, 1.0f);
        badBbox[2] = NAN;
        CHECK(mlk_rasterize_batch(&mesh, 1, badPose, &K, badBbox, 32, 32, 1,
                                  color, xyz) == MLK_ERR_INVALID_ARG);
    }
}

#define PLANE (160 * 160)

static void test_pack_crop_pair(void) {
    /* Window = full 160x160 frame so crop pixel (x,y) samples u=x+0.5.
     * diam=0.2 (inv_r=10), t=(0,0,0.5), K f=160 c=(80,80). */
    static float rcol[PLANE * 3], rxyz[PLANE * 3];
    static float orgb[PLANE * 3], odepth[PLANE];
    static float rout[6 * PLANE], oout[6 * PLANE];
    mlk_crop_window win;
    mlk_intrinsics K = {160.0f, 160.0f, 80.0f, 80.0f};
    float pose[16];
    size_t p0 = 0;                    /* (0,0) */
    size_t p1 = (size_t)80 * 160 + 80; /* centre */
    size_t p2 = (size_t)10 * 160 + 10;

    memset(rcol, 0, sizeof(rcol));
    memset(rxyz, 0, sizeof(rxyz));
    memset(odepth, 0, sizeof(odepth));
    {
        size_t i;
        for (i = 0; i < PLANE; i++) {
            orgb[i * 3 + 0] = 0.2f; orgb[i * 3 + 1] = 0.4f; orgb[i * 3 + 2] = 0.6f;
            odepth[i] = 0.5f;
        }
    }
    /* Rendered centre pixel sits exactly at t_A -> norm (0,0,0). */
    rcol[p1 * 3 + 0] = 0.9f;
    rxyz[p1 * 3 + 0] = 0.0f; rxyz[p1 * 3 + 1] = 0.0f; rxyz[p1 * 3 + 2] = 0.5f;
    /* p2: x far out (|norm|>=2 masked per-component), y/z in range. */
    rxyz[p2 * 3 + 0] = 0.25f; /* (0.25-0)*10 = 2.5 -> 0 */
    rxyz[p2 * 3 + 1] = 0.05f; /* 0.5 kept */
    rxyz[p2 * 3 + 2] = 0.55f; /* (0.55-0.5)*10 = 0.5 kept */
    /* p0 rendered z below Refine z_invalid=0.001 -> whole triple zero,
     * even though x/y look plausible. */
    rxyz[p0 * 3 + 0] = 0.01f; rxyz[p0 * 3 + 1] = 0.01f; rxyz[p0 * 3 + 2] = 0.0f;
    /* Observed: centre depth valid, p2 depth 5.0 (>=4.5 invalid),
     * p0 depth 0.05 (< max(z_invalid,0.06) invalid). */
    odepth[p2] = 5.0f;
    odepth[p0] = 0.05f;

    memset(&win, 0, sizeof(win));
    win.left = 0.0f; win.top = 0.0f; win.right = 160.0f; win.bottom = 160.0f;
    win.out_size = 160;
    make_identity_pose(pose, 0.0f, 0.0f, 0.5f);
    CHECK(mlk_pack_crop_pair(1, rcol, rxyz, orgb, 160, 160, odepth, 160, 160,
                             pose, &win, &K, 0.2f, MLK_REFINE_Z_INVALID, rout,
                             oout) == MLK_OK);
    /* NCHW layout: channel planes of 160*160. */
    CHECK_NEAR(rout[0 * PLANE + p1], 0.9f, 1e-6f);
    CHECK_NEAR(rout[3 * PLANE + p1], 0.0f, 1e-6f);
    CHECK_NEAR(rout[5 * PLANE + p1], 0.0f, 1e-6f);
    CHECK_NEAR(rout[3 * PLANE + p2], 0.0f, 1e-6f);  /* outlier masked */
    CHECK_NEAR(rout[4 * PLANE + p2], 0.5f, 1e-5f);  /* siblings kept */
    CHECK_NEAR(rout[5 * PLANE + p2], 0.5f, 1e-5f);
    CHECK_NEAR(rout[3 * PLANE + p0], 0.0f, 1e-6f);  /* z_invalid masks all */
    CHECK_NEAR(rout[4 * PLANE + p0], 0.0f, 1e-6f);
    /* Observed RGB passes through; XYZ back-projected + normalized:
     * centre u=80.5,v=80.5,z=.5 -> x=(0.5)*.5/160, norm x10 = 0.015625. */
    CHECK_NEAR(oout[0 * PLANE + p1], 0.2f, 1e-6f);
    CHECK_NEAR(oout[3 * PLANE + p1], 0.015625f, 1e-5f);
    CHECK_NEAR(oout[5 * PLANE + p1], 0.0f, 1e-6f);
    CHECK_NEAR(oout[5 * PLANE + p2], 0.0f, 1e-6f);  /* z=5 invalid */
    CHECK_NEAR(oout[5 * PLANE + p0], 0.0f, 1e-6f);  /* z=0.05 invalid */

    /* ScoreNet z_invalid=0.1: a rendered z of 0.05 is now invalid too. */
    rxyz[p2 * 3 + 2] = 0.05f;
    CHECK(mlk_pack_crop_pair(1, rcol, rxyz, orgb, 160, 160, odepth, 160, 160,
                             pose, &win, &K, 0.2f, MLK_SCORE_Z_INVALID, rout,
                             oout) == MLK_OK);
    CHECK_NEAR(rout[4 * PLANE + p2], 0.0f, 1e-6f);

    /* Out-of-frame crop window -> observed RGB/XYZ zero-padded. */
    win.left = -160.0f; win.right = 0.0f;
    CHECK(mlk_pack_crop_pair(1, rcol, rxyz, orgb, 160, 160, odepth, 160, 160,
                             pose, &win, &K, 0.2f, MLK_REFINE_Z_INVALID, rout,
                             oout) == MLK_OK);
    CHECK_NEAR(oout[0 * PLANE + p1], 0.0f, 1e-6f);
    CHECK(mlk_pack_crop_pair(0, rcol, rxyz, orgb, 160, 160, odepth, 160, 160,
                             pose, &win, &K, 0.2f, 0.001f, rout, oout) ==
          MLK_ERR_INVALID_ARG);

    /* Non-finite K/pose/window/z_invalid reject; huge finite window and NaN
     * raw_z must not trigger float-to-int UB or leak NaN channels. */
    win.left = 0.0f; win.right = 160.0f; win.top = 0.0f; win.bottom = 160.0f;
    {
        mlk_intrinsics badK = K;
        float badPose[16];
        mlk_crop_window badWin = win;
        badK.fx = NAN;
        CHECK(mlk_pack_crop_pair(1, rcol, rxyz, orgb, 160, 160, odepth, 160, 160,
                                 pose, &win, &badK, 0.2f, MLK_REFINE_Z_INVALID,
                                 rout, oout) == MLK_ERR_INVALID_ARG);
        badK = K; badK.fy = 0.0f;
        CHECK(mlk_pack_crop_pair(1, rcol, rxyz, orgb, 160, 160, odepth, 160, 160,
                                 pose, &win, &badK, 0.2f, MLK_REFINE_Z_INVALID,
                                 rout, oout) == MLK_ERR_INVALID_ARG);
        memcpy(badPose, pose, sizeof(badPose));
        badPose[5] = NAN;
        CHECK(mlk_pack_crop_pair(1, rcol, rxyz, orgb, 160, 160, odepth, 160, 160,
                                 badPose, &win, &K, 0.2f, MLK_REFINE_Z_INVALID,
                                 rout, oout) == MLK_ERR_INVALID_ARG);
        badWin.left = NAN;
        CHECK(mlk_pack_crop_pair(1, rcol, rxyz, orgb, 160, 160, odepth, 160, 160,
                                 pose, &badWin, &K, 0.2f, MLK_REFINE_Z_INVALID,
                                 rout, oout) == MLK_ERR_INVALID_ARG);
        CHECK(mlk_pack_crop_pair(1, rcol, rxyz, orgb, 160, 160, odepth, 160, 160,
                                 pose, &win, &K, 0.2f, NAN, rout, oout) ==
              MLK_ERR_INVALID_ARG);
        badWin = win;
        badWin.left = -1e30f; badWin.right = 1e30f;
        CHECK(mlk_pack_crop_pair(1, rcol, rxyz, orgb, 160, 160, odepth, 160, 160,
                                 pose, &badWin, &K, 0.2f, MLK_REFINE_Z_INVALID,
                                 rout, oout) == MLK_OK);
        rxyz[p1 * 3 + 2] = NAN;
        CHECK(mlk_pack_crop_pair(1, rcol, rxyz, orgb, 160, 160, odepth, 160, 160,
                                 pose, &win, &K, 0.2f, MLK_REFINE_Z_INVALID,
                                 rout, oout) == MLK_OK);
        CHECK_NEAR(rout[3 * PLANE + p1], 0.0f, 0.0f);
        CHECK_NEAR(rout[4 * PLANE + p1], 0.0f, 0.0f);
        CHECK_NEAR(rout[5 * PLANE + p1], 0.0f, 0.0f);
        rxyz[p1 * 3 + 2] = 0.5f;
    }
}

/* Fill a packed crop pair with a solid fg square [60,100)x[60,100) whose
 * rendered z is tz and observed z is tz+dz (radius .1 => zn=dz*10 offsets). */
static void fill_rerank_pair(float *rin, float *oin, float dz, int edge_rgb) {
    int x, y;
    memset(rin, 0, 6 * PLANE * sizeof(float));
    memset(oin, 0, 6 * PLANE * sizeof(float));
    for (y = 60; y < 100; y++) {
        for (x = 60; x < 100; x++) {
            size_t idx = (size_t)y * 160 + (size_t)x;
            rin[3 * PLANE + idx] = 0.1f; /* fg marker; zn=0 -> zr=tz */
            oin[3 * PLANE + idx] = 0.1f;
            oin[5 * PLANE + idx] = dz * 10.0f; /* zo = zn*0.1 + tz = tz+dz */
        }
    }
    if (edge_rgb) {
        /* Bright inside the square, dark outside: Sobel fires on the
         * silhouette boundary pixels. */
        for (y = 0; y < 160; y++) {
            for (x = 0; x < 160; x++) {
                size_t idx = (size_t)y * 160 + (size_t)x;
                float v = (x >= 60 && x < 100 && y >= 60 && y < 100) ? 1.0f : 0.0f;
                oin[0 * PLANE + idx] = v; oin[1 * PLANE + idx] = v; oin[2 * PLANE + idx] = v;
            }
        }
    }
}

static void test_rerank(void) {
    static float rin[3 * 6 * PLANE], oin[3 * 6 * PLANE];
    float poses[3 * 16];
    mlk_rerank_scores comps[3];
    float logits[3] = {1.0f, 0.0f, -1.0f};
    float fused[3], gate = -1.0f;
    int b;
    for (b = 0; b < 3; b++) make_identity_pose(poses + (size_t)b * 16, 0, 0, 0.5f);

    /* b0 coincident (inlier), b1 occluder dz=-100mm (free), b2 empty
     * space dz=+100mm (violation). Asymmetry: depth(b1) >> depth(b2). */
    fill_rerank_pair(rin, oin, 0.0f, 1);
    fill_rerank_pair(rin + 6 * PLANE, oin + 6 * PLANE, -0.10f, 0);
    fill_rerank_pair(rin + 12 * PLANE, oin + 12 * PLANE, 0.10f, 0);
    CHECK(mlk_rerank_components(rin, oin, poses, 3, 0.2f, comps) == MLK_OK);
    CHECK_NEAR(comps[0].inlier_fraction, 1.0f, 1e-6f);
    CHECK_NEAR(comps[0].depth_score, 1.0f, 1e-6f);
    /* Exact reference edge_score for [60,100)x[60,100) step edge:
     * 152 side pixels have Sobel mag = 0.5, 4 corner pixels have
     * mag = sqrt(0.375^2 + 0.375^2). */
    {
        float side_mag = 0.5f;
        float corner_mag = sqrtf(0.375f * 0.375f + 0.375f * 0.375f);
        float expected_edge = (float)((152.0 * tanh((double)side_mag * 3.0) +
                                       4.0 * tanh((double)corner_mag * 3.0)) /
                                      156.0);
        CHECK(comps[0].edge_count == 156);
        CHECK_NEAR(comps[0].edge_score, expected_edge, 1e-6f);
    }
    CHECK(comps[0].fg_count == 1600);
    CHECK_NEAR(comps[1].occluded_fraction, 1.0f, 1e-6f);
    CHECK_NEAR(comps[1].depth_score, 0.0f, 1e-6f);  /* occluder is FREE */
    CHECK(comps[1].edge_count == 0);
    CHECK_NEAR(comps[1].edge_score, 0.0f, 1e-6f);   /* boundary occluded */
    CHECK_NEAR(comps[2].violation_fraction, 1.0f, 1e-6f);
    CHECK_NEAR(comps[2].depth_score, -1.6f, 1e-5f); /* 1.6x penalty */
    CHECK(comps[1].depth_score > comps[2].depth_score);

    /* Crop-border silhouette pixels (both top-left [0,10)x[0,10) and
     * bottom-right [150,160)x[150,160)) with non-grayscale RGB inputs and
     * partial boundary occlusion, checked against an independent dense
     * luma+Sobel reference. */
    {
        static float ref_gray[PLANE];
        int x, y;
        /* Case A: top-left [0,10)x[0,10) with non-grayscale RGB gradient and
         * partial occlusion on y == 9 boundary (10 pixels occluded, 26 visible). */
        memset(rin, 0, 6 * PLANE * sizeof(float));
        memset(oin, 0, 6 * PLANE * sizeof(float));
        for (y = 0; y < 160; y++) {
            for (x = 0; x < 160; x++) {
                size_t idx = (size_t)y * 160 + (size_t)x;
                float r = (float)((x * 7 + y * 3) % 17) / 16.0f;
                float g = (float)((x * 5 + y * 11) % 19) / 18.0f;
                float bv = (float)((x * 13 + y * 2) % 23) / 22.0f;
                oin[0 * PLANE + idx] = r;
                oin[1 * PLANE + idx] = g;
                oin[2 * PLANE + idx] = bv;
                ref_gray[idx] = 0.299f * r + 0.587f * g + 0.114f * bv;
            }
        }
        for (y = 0; y < 10; y++) {
            for (x = 0; x < 10; x++) {
                size_t idx = (size_t)y * 160 + (size_t)x;
                rin[3 * PLANE + idx] = 0.1f;
                oin[3 * PLANE + idx] = 0.1f;
                oin[5 * PLANE + idx] = (y == 9) ? -1.0f : 0.0f; /* dz=-0.10m on y==9 */
            }
        }
        {
            double ref_sum = 0.0;
            int ref_n = 0;
            for (y = 0; y < 10; y++) {
                for (x = 0; x < 10; x++) {
                    int is_bnd = (x == 0 || y == 0 || x == 9 || y == 9);
                    float g[9], gx, gy, mag;
                    int gi = 0, dx, dy;
                    if (!is_bnd || y == 9) continue;
                    for (dy = -1; dy <= 1; dy++) {
                        for (dx = -1; dx <= 1; dx++) {
                            int cx = x + dx < 0 ? 0 : (x + dx > 159 ? 159 : x + dx);
                            int cy = y + dy < 0 ? 0 : (y + dy > 159 ? 159 : y + dy);
                            g[gi++] = ref_gray[(size_t)cy * 160 + (size_t)cx];
                        }
                    }
                    gx = (-g[0] - 2.0f * g[3] - g[6] + g[2] + 2.0f * g[5] + g[8]) * 0.125f;
                    gy = (-g[0] - 2.0f * g[1] - g[2] + g[6] + 2.0f * g[7] + g[8]) * 0.125f;
                    mag = sqrtf(gx * gx + gy * gy);
                    ref_sum += tanh((double)mag * 3.0);
                    ref_n++;
                }
            }
            CHECK(mlk_rerank_components(rin, oin, poses, 1, 0.2f, comps) == MLK_OK);
            CHECK(comps[0].fg_count == 100);
            CHECK(comps[0].edge_count == 26);
            CHECK(ref_n == 26);
            CHECK_NEAR(comps[0].edge_score, (float)(ref_sum / (double)ref_n), 0.0f);
        }

        /* Case B: bottom-right [150,160)x[150,160) exercises cx/cy clamping at S-1. */
        memset(rin, 0, 6 * PLANE * sizeof(float));
        memset(oin + 3 * PLANE, 0, 3 * PLANE * sizeof(float));
        for (y = 150; y < 160; y++) {
            for (x = 150; x < 160; x++) {
                size_t idx = (size_t)y * 160 + (size_t)x;
                rin[3 * PLANE + idx] = 0.1f;
                oin[3 * PLANE + idx] = 0.1f;
                oin[5 * PLANE + idx] = 0.0f;
            }
        }
        {
            double ref_sum = 0.0;
            int ref_n = 0;
            for (y = 150; y < 160; y++) {
                for (x = 150; x < 160; x++) {
                    int is_bnd = (x == 150 || y == 150 || x == 159 || y == 159);
                    float g[9], gx, gy, mag;
                    int gi = 0, dx, dy;
                    if (!is_bnd) continue;
                    for (dy = -1; dy <= 1; dy++) {
                        for (dx = -1; dx <= 1; dx++) {
                            int cx = x + dx < 0 ? 0 : (x + dx > 159 ? 159 : x + dx);
                            int cy = y + dy < 0 ? 0 : (y + dy > 159 ? 159 : y + dy);
                            g[gi++] = ref_gray[(size_t)cy * 160 + (size_t)cx];
                        }
                    }
                    gx = (-g[0] - 2.0f * g[3] - g[6] + g[2] + 2.0f * g[5] + g[8]) * 0.125f;
                    gy = (-g[0] - 2.0f * g[1] - g[2] + g[6] + 2.0f * g[7] + g[8]) * 0.125f;
                    mag = sqrtf(gx * gx + gy * gy);
                    ref_sum += tanh((double)mag * 3.0);
                    ref_n++;
                }
            }
            CHECK(mlk_rerank_components(rin, oin, poses, 1, 0.2f, comps) == MLK_OK);
            CHECK(comps[0].edge_count == 36);
            CHECK(ref_n == 36);
            CHECK_NEAR(comps[0].edge_score, (float)(ref_sum / (double)ref_n), 0.0f);
        }

        /* Case C: fewer than 12 visible boundary pixels -> edge_score == 0.0f. */
        for (y = 150; y < 160; y++) {
            for (x = 150; x < 160; x++) {
                size_t idx = (size_t)y * 160 + (size_t)x;
                int is_bnd = (x == 150 || y == 150 || x == 159 || y == 159);
                /* Keep only 10 boundary pixels (y == 150) unoccluded. */
                if (is_bnd && y != 150) oin[5 * PLANE + idx] = -1.0f;
            }
        }
        CHECK(mlk_rerank_components(rin, oin, poses, 1, 0.2f, comps) == MLK_OK);
        CHECK(comps[0].edge_count == 10);
        CHECK_NEAR(comps[0].edge_score, 0.0f, 0.0f);
    }

    /* Restore b0/b1/b2 for mlk_rerank_fuse checks below. */
    fill_rerank_pair(rin, oin, 0.0f, 1);
    fill_rerank_pair(rin + 6 * PLANE, oin + 6 * PLANE, -0.10f, 0);
    fill_rerank_pair(rin + 12 * PLANE, oin + 12 * PLANE, 0.10f, 0);
    CHECK(mlk_rerank_components(rin, oin, poses, 3, 0.2f, comps) == MLK_OK);

    /* Fuse: gate at tz=0.5 with full coverage =
     * clip((1.05-.5)/.65)=0.84615 * clip(1.6)=1 -> 0.84615. Winner b0. */
    CHECK(mlk_rerank_fuse(logits, comps, 3, 0.85f, 0.70f, fused, &gate) ==
          MLK_OK);
    CHECK_NEAR(gate, 0.55f / 0.65f, 1e-4f);
    CHECK(fused[0] > fused[1] && fused[1] > fused[2]);
    /* Far + sparse -> gate floor 0.15*0.25=0.0375 (ScoreNet dominates). */
    {
        mlk_rerank_scores far[2];
        float fl[2] = {0.0f, 1.0f}, ff[2], fg = 0.0f;
        memset(far, 0, sizeof(far));
        far[0].tz = 2.0f; far[1].tz = 2.0f;
        far[0].valid_fraction = 0.0f; far[1].valid_fraction = 0.0f;
        far[0].depth_score = 1.0f; far[1].depth_score = -1.0f;
        CHECK(mlk_rerank_fuse(fl, far, 2, 0.85f, 0.70f, ff, &fg) == MLK_OK);
        CHECK_NEAR(fg, 0.0375f, 1e-5f);
        CHECK(ff[1] > ff[0]); /* logit winner survives tiny physics term */
    }
    /* Too-small silhouette -> zeroed components. */
    memset(rin, 0, 6 * PLANE * sizeof(float));
    memset(oin, 0, 6 * PLANE * sizeof(float));
    rin[3 * PLANE + 100] = 0.1f;
    oin[3 * PLANE + 100] = 0.1f;
    CHECK(mlk_rerank_components(rin, oin, poses, 1, 0.2f, comps) == MLK_OK);
    CHECK(comps[0].fg_count == 1);
    CHECK_NEAR(comps[0].depth_score, 0.0f, 0.0f);
    CHECK_NEAR(comps[0].valid_fraction, 0.0f, 0.0f);

    /* Non-finite fusion inputs reject instead of producing NaN scores. */
    {
        float badLogits[3] = {1.0f, NAN, -1.0f};
        mlk_rerank_scores badComps[3];
        float ff[3], fg = 0.0f;
        CHECK(mlk_rerank_fuse(badLogits, comps, 3, 0.85f, 0.70f, ff, &fg) ==
              MLK_ERR_INVALID_ARG);
        memcpy(badComps, comps, sizeof(badComps));
        badComps[0].tz = NAN;
        CHECK(mlk_rerank_fuse(logits, badComps, 3, 0.85f, 0.70f, ff, &fg) ==
              MLK_ERR_INVALID_ARG);
        memcpy(badComps, comps, sizeof(badComps));
        badComps[1].depth_score = INFINITY;
        CHECK(mlk_rerank_fuse(logits, badComps, 3, 0.85f, 0.70f, ff, &fg) ==
              MLK_ERR_INVALID_ARG);
        memcpy(badComps, comps, sizeof(badComps));
        badComps[2].valid_fraction = NAN;
        CHECK(mlk_rerank_fuse(logits, badComps, 3, 0.85f, 0.70f, ff, &fg) ==
              MLK_ERR_INVALID_ARG);
        CHECK(mlk_rerank_fuse(logits, comps, 3, NAN, 0.70f, ff, &fg) ==
              MLK_ERR_INVALID_ARG);
        CHECK(mlk_rerank_fuse(logits, comps, 3, 0.85f, INFINITY, ff, &fg) ==
              MLK_ERR_INVALID_ARG);
    }
}

static mlk_lock_quality good_quality(void) {
    mlk_lock_quality q;
    memset(&q, 0, sizeof(q));
    q.struct_size = sizeof(q);
    q.scorenet_logit = -80.0f;
    q.dino_peak_score = 0.5f;
    q.visible_inlier_fraction = 0.8f;
    q.free_space_violation_fraction = 0.02f;
    q.visible_edge_score = 0.4f;
    q.valid_depth_fraction = 0.9f;
    q.distance_meters = 0.5f;
    q.burst_accepted_frames = 3;
    q.burst_total_frames = 3;
    q.burst_max_jitter_mm = 2.0f;
    return q;
}

static void test_lock_grade(void) {
    mlk_lock_quality q = good_quality();
    CHECK(mlk_evaluate_lock_grade(&q) == MLK_LOCK_TRACKER_READY);
    /* Severe free-space violation -> hard reject. */
    q = good_quality();
    q.free_space_violation_fraction = 0.5f;
    CHECK(mlk_evaluate_lock_grade(&q) == MLK_LOCK_REJECTED);
    /* Near-zero inliers (< 0.16) hard-reject unconditionally when depth
     * coverage >= 0.20, regardless of ScoreNet logit sign. */
    q = good_quality();
    q.visible_inlier_fraction = 0.05f;
    CHECK(mlk_evaluate_lock_grade(&q) == MLK_LOCK_REJECTED);
    q.scorenet_logit = 1.0f;
    CHECK(mlk_evaluate_lock_grade(&q) == MLK_LOCK_REJECTED);
    q.scorenet_logit = 40.0f;
    CHECK(mlk_evaluate_lock_grade(&q) == MLK_LOCK_REJECTED);
    /* OOD positive ScoreNet logit (> 6.0) + failed Ready physics -> reject. */
    q = good_quality();
    q.scorenet_logit = 45.56f;
    q.visible_inlier_fraction = 0.24f;
    q.free_space_violation_fraction = 0.07f;
    q.visible_edge_score = 0.07f;
    CHECK(mlk_evaluate_lock_grade(&q) == MLK_LOCK_REJECTED);
    q = good_quality();
    q.scorenet_logit = 25.0f;
    q.visible_inlier_fraction = 0.50f;
    CHECK(mlk_evaluate_lock_grade(&q) == MLK_LOCK_REJECTED);
    q = good_quality();
    q.scorenet_logit = 25.0f;
    q.free_space_violation_fraction = 0.18f;
    CHECK(mlk_evaluate_lock_grade(&q) == MLK_LOCK_REJECTED);
    q = good_quality();
    q.scorenet_logit = 25.0f;
    q.visible_edge_score = 0.10f;
    CHECK(mlk_evaluate_lock_grade(&q) == MLK_LOCK_REJECTED);
    /* OOD logit with strong inlier/edge and borderline violation (0.165 <= 0.17)
     * stays marginal (matches Swift borderlineViolationSlack contract). */
    q = good_quality();
    q.scorenet_logit = 25.0f;
    q.visible_inlier_fraction = 0.70f;
    q.free_space_violation_fraction = 0.165f;
    q.visible_edge_score = 0.30f;
    CHECK(mlk_evaluate_lock_grade(&q) == MLK_LOCK_MARGINAL);
    /* Multi-cue weak geometry (low inlier + weak edge / moderate viol / positive logit). */
    q = good_quality();
    q.scorenet_logit = -5.0f;
    q.visible_inlier_fraction = 0.30f;
    q.visible_edge_score = 0.08f;
    CHECK(mlk_evaluate_lock_grade(&q) == MLK_LOCK_REJECTED);
    q = good_quality();
    q.scorenet_logit = -5.0f;
    q.visible_inlier_fraction = 0.30f;
    q.free_space_violation_fraction = 0.22f;
    CHECK(mlk_evaluate_lock_grade(&q) == MLK_LOCK_REJECTED);
    /* Positive neural mismatch + sub-marginal near inlier (< 0.45) -> reject;
     * far relaxed (>= 0.37) with decent edge/viol remains marginal. */
    q = good_quality();
    q.scorenet_logit = 2.53f;
    q.visible_inlier_fraction = 0.44f;
    q.free_space_violation_fraction = 0.02f;
    q.visible_edge_score = 0.20f;
    q.distance_meters = 0.60f;
    CHECK(mlk_evaluate_lock_grade(&q) == MLK_LOCK_REJECTED);
    q.distance_meters = 1.20f;
    q.visible_inlier_fraction = 0.40f;
    CHECK(mlk_evaluate_lock_grade(&q) == MLK_LOCK_MARGINAL);
    /* Real iPad Pro true positive profiles remain TRACKER_READY. */
    q = good_quality();
    q.scorenet_logit = -12.66f;
    q.visible_inlier_fraction = 0.654f;
    q.free_space_violation_fraction = 0.07f;
    q.visible_edge_score = 0.284f;
    CHECK(mlk_evaluate_lock_grade(&q) == MLK_LOCK_TRACKER_READY);
    /* Weak edges despite strong inlier support -> marginal. */
    q = good_quality();
    q.visible_edge_score = 0.0f;
    q.visible_inlier_fraction = 0.85f;
    CHECK(mlk_evaluate_lock_grade(&q) == MLK_LOCK_MARGINAL);
    /* Unstable burst (0/3 accepted) -> marginal. */
    q = good_quality();
    q.burst_accepted_frames = 0;
    CHECK(mlk_evaluate_lock_grade(&q) == MLK_LOCK_MARGINAL);
    /* No burst at all counts as stable. */
    q = good_quality();
    q.burst_total_frames = 0;
    q.burst_accepted_frames = 0;
    CHECK(mlk_evaluate_lock_grade(&q) == MLK_LOCK_TRACKER_READY);
    /* Far relax: viol 0.22 fails the near ready gate (0.16) but passes
     * the relaxed far gate (0.24); min inlier relaxes to 0.48. */
    q = good_quality();
    q.distance_meters = 0.9f;
    q.free_space_violation_fraction = 0.22f;
    q.visible_inlier_fraction = 0.50f;
    CHECK(mlk_evaluate_lock_grade(&q) == MLK_LOCK_TRACKER_READY);
    q.distance_meters = 0.5f;
    CHECK(mlk_evaluate_lock_grade(&q) == MLK_LOCK_MARGINAL);
    /* Sparse LiDAR coverage cannot authorize a handoff, even on strong edges. */
    q = good_quality();
    q.valid_depth_fraction = 0.10f;
    q.free_space_violation_fraction = 0.9f;
    q.visible_inlier_fraction = 0.0f;
    q.visible_edge_score = 0.4f;
    CHECK(mlk_evaluate_lock_grade(&q) == MLK_LOCK_MARGINAL);
    CHECK(mlk_evaluate_lock_grade(NULL) == MLK_LOCK_REJECTED);
    /* Version mismatch and non-finite metrics hard-reject instead of passing. */
    q = good_quality();
    q.struct_size--;
    CHECK(mlk_evaluate_lock_grade(&q) == MLK_LOCK_REJECTED);
    q = good_quality();
    q.free_space_violation_fraction = NAN;
    CHECK(mlk_evaluate_lock_grade(&q) == MLK_LOCK_REJECTED);
    q = good_quality();
    q.visible_inlier_fraction = NAN;
    CHECK(mlk_evaluate_lock_grade(&q) == MLK_LOCK_REJECTED);
    q = good_quality();
    q.scorenet_logit = NAN;
    CHECK(mlk_evaluate_lock_grade(&q) == MLK_LOCK_REJECTED);
    q = good_quality();
    q.valid_depth_fraction = NAN;
    CHECK(mlk_evaluate_lock_grade(&q) == MLK_LOCK_REJECTED);
    q = good_quality();
    q.distance_meters = INFINITY;
    CHECK(mlk_evaluate_lock_grade(&q) == MLK_LOCK_REJECTED);
}

/* Detector fixture: 256x192 depth, 16x16 patch grid, K_d f=200 c=(128,96),
 * diam=0.16. Heat blob of hot patches centred on patch (8,7) (py,px). */
#define DW 256
#define DH 192
#define GRID 16

static void fill_detector_fixture(float *heatmap, float *depth, float z) {
    int i, py, px;
    for (i = 0; i < DW * DH; i++) depth[i] = z;
    for (i = 0; i < GRID * GRID; i++) heatmap[i] = 0.1f;
    for (py = 7; py <= 9; py++)
        for (px = 7; px <= 9; px++) heatmap[py * GRID + px] = 0.85f;
    heatmap[8 * GRID + 8] = 1.0f;
}

static mlk_seed_detect_params detector_params(void) {
    mlk_seed_detect_params p;
    memset(&p, 0, sizeof(p));
    p.struct_size = sizeof(p);
    p.grid = GRID;
    p.depth_w = DW; p.depth_h = DH;
    p.K_depth.fx = 200.0f; p.K_depth.fy = 200.0f;
    p.K_depth.cx = 128.0f; p.K_depth.cy = 96.0f;
    p.gravity_up_cv[0] = 0.0f; p.gravity_up_cv[1] = -1.0f; p.gravity_up_cv[2] = 0.0f;
    p.mesh_diameter = 0.16f;
    p.crop_u0 = 0.0f; p.crop_v0 = 0.0f; p.crop_u1 = 1.0f; p.crop_v1 = 1.0f;
    p.max_seeds = 4;
    return p;
}

static void test_detector_and_voting(void) {
    static float heatmap[GRID * GRID], depth[DW * DH];
    mlk_seed_detect_params p = detector_params();
    float seeds[4 * 3];
    int n_seeds = -1, partial = -1;
    float peak = 0.0f;
    uint8_t hot[GRID * GRID];

    /* Flat plane, centred blob: exactly the base seed near the blob
     * centroid pushed 0.28*radius along the view ray. */
    fill_detector_fixture(heatmap, depth, 0.6f);
    CHECK(mlk_detect_seeds_from_heatmap(&p, heatmap, depth, seeds, &n_seeds,
                                        &peak, &partial, hot) == MLK_OK);
    CHECK(n_seeds >= 1);
    CHECK_NEAR(peak, 1.0f, 1e-6f);
    /* Centroid ~ depth px (136,102) -> surface ~(.024,.018,.6); seed z a
     * touch beyond the plane from the 0.28*radius view-ray push. */
    CHECK(seeds[2] > 0.60f && seeds[2] < 0.64f);
    CHECK(fabsf(seeds[0]) < 0.06f && fabsf(seeds[1]) < 0.06f);
    CHECK(hot[8 * GRID + 8] == 1);   /* core patches exported for voting */
    CHECK(partial == 0);

    /* The central validity window covers 8 * 6 samples, starting at
     * (128, 96). Exactly one quarter is insufficient. */
    {
        int i;
        fill_detector_fixture(heatmap, depth, 0.6f);
        for (i = 12; i < 48; ++i) {
            depth[(96 + 2 * (i / 8)) * DW + 128 + 2 * (i % 8)] = NAN;
        }
        CHECK(mlk_detect_seeds_from_heatmap(&p, heatmap, depth, seeds, &n_seeds,
                                            &peak, NULL, NULL) == MLK_OK);
        CHECK_NEAR(peak, 0.85f, 1e-6f);
        depth[98 * DW + 136] = 0.6f;
        CHECK(mlk_detect_seeds_from_heatmap(&p, heatmap, depth, seeds, &n_seeds,
                                            &peak, NULL, NULL) == MLK_OK);
        CHECK_NEAR(peak, 1.0f, 1e-6f);
    }

    /* A single hot patch samples seven columns (129, 131, ..., 141)
     * in six rows. Rank floor(0.30 * 42) is the third column even
     * with repeated depths. Include the view-ray push in the expected Z. */
    {
        int i;
        float u = (8.5f / GRID * (DW - 1) - p.K_depth.cx) / p.K_depth.fx;
        float v = (8.5f / GRID * (DH - 1) - p.K_depth.cy) / p.K_depth.fy;
        float push_z = 0.14f * p.mesh_diameter / sqrtf(1.0f + u * u + v * v);
        for (i = 0; i < GRID * GRID; i++) heatmap[i] = 0.1f;
        heatmap[8 * GRID + 8] = 1.0f;
        for (i = 0; i < DW * DH; i++) depth[i] = 0.50f + 0.001f * (float)(i % DW);
        CHECK(mlk_detect_seeds_from_heatmap(&p, heatmap, depth, seeds, &n_seeds,
                                            NULL, NULL, NULL) == MLK_OK);
        CHECK(n_seeds >= 1);
        CHECK_NEAR(seeds[2], 0.633f + push_z, 1e-6f);
    }

    /* Closer slab on the +X side of the blob -> gravity-filtered
     * occlusion shift seeds toward +X. Slab covers u in [158,256), just
     * outside the blob sample boxes (max_u ~157) but inside probe reach. */
    {
        int x, y;
        fill_detector_fixture(heatmap, depth, 0.6f);
        for (y = 40; y < 160; y++)
            for (x = 158; x < DW; x++) depth[y * DW + x] = 0.35f;
        n_seeds = -1;
        CHECK(mlk_detect_seeds_from_heatmap(&p, heatmap, depth, seeds,
                                            &n_seeds, NULL, &partial,
                                            NULL) == MLK_OK);
        CHECK(n_seeds >= 2);
        CHECK(partial == 1);
        CHECK(seeds[1 * 3 + 0] > seeds[0 * 3 + 0] + 0.02f); /* shifted +X */
    }

    /* Closer slab only BELOW the blob (v >= 120, inside probe reach): a slanted desk the
     * gravity filter (dh < -15 mm, up=(0,-1,0)) must reject, so no
     * lateral occlusion shift appears. */
    {
        int x, y, s, shifted = 0;
        fill_detector_fixture(heatmap, depth, 0.6f);
        for (y = 120; y < DH; y++)
            for (x = 40; x < 220; x++) depth[y * DW + x] = 0.35f;
        n_seeds = -1;
        CHECK(mlk_detect_seeds_from_heatmap(&p, heatmap, depth, seeds,
                                            &n_seeds, NULL, NULL, NULL) ==
              MLK_OK);
        CHECK(n_seeds >= 1);
        for (s = 1; s < n_seeds; s++) {
            float dxs = seeds[s * 3 + 0] - seeds[0];
            float dys = seeds[s * 3 + 1] - seeds[1];
            if (sqrtf(dxs * dxs + dys * dys) > 0.02f) shifted = 1;
        }
        CHECK(!shifted);
    }

    /* No valid depth anywhere -> no seeds (not an error). */
    fill_detector_fixture(heatmap, depth, 0.0f);
    n_seeds = -1;
    CHECK(mlk_detect_seeds_from_heatmap(&p, heatmap, depth, seeds, &n_seeds,
                                        NULL, NULL, NULL) == MLK_OK);
    CHECK(n_seeds == 0);

    /* A valid hot patch whose component has no valid depth samples must not
     * mark out_hot_mask (no seed is emitted for it). */
    {
        int x, y, i, any_hot = 0;
        fill_detector_fixture(heatmap, depth, 0.0f);
        for (y = 96; y <= 106; y += 2)
            for (x = 128; x <= 142; x += 2)
                depth[y * DW + x] = 0.6f;
        for (i = 0; i < GRID * GRID; i++) hot[i] = 0xAA;
        n_seeds = -1;
        CHECK(mlk_detect_seeds_from_heatmap(&p, heatmap, depth, seeds,
                                            &n_seeds, NULL, NULL, hot) ==
              MLK_OK);
        CHECK(n_seeds == 0);
        for (i = 0; i < GRID * GRID; i++) if (hot[i]) any_hot = 1;
        CHECK(any_hot == 0);
    }

    /* struct_size and non-finite/out-of-range detector params reject. */
    {
        mlk_seed_detect_params bad = p;
        n_seeds = -1;
        bad.struct_size--;
        CHECK(mlk_detect_seeds_from_heatmap(&bad, heatmap, depth, seeds,
                                            &n_seeds, NULL, NULL, NULL) ==
              MLK_ERR_INVALID_ARG);
        bad = p; bad.K_depth.fx = NAN;
        CHECK(mlk_detect_seeds_from_heatmap(&bad, heatmap, depth, seeds,
                                            &n_seeds, NULL, NULL, NULL) ==
              MLK_ERR_INVALID_ARG);
        bad = p; bad.K_depth.fy = NAN;
        CHECK(mlk_detect_seeds_from_heatmap(&bad, heatmap, depth, seeds,
                                            &n_seeds, NULL, NULL, NULL) ==
              MLK_ERR_INVALID_ARG);
        bad = p; bad.K_depth.cx = NAN;
        CHECK(mlk_detect_seeds_from_heatmap(&bad, heatmap, depth, seeds,
                                            &n_seeds, NULL, NULL, NULL) ==
              MLK_ERR_INVALID_ARG);
        bad = p; bad.K_depth.fx = -1.0f;
        CHECK(mlk_detect_seeds_from_heatmap(&bad, heatmap, depth, seeds,
                                            &n_seeds, NULL, NULL, NULL) ==
              MLK_ERR_INVALID_ARG);
        bad = p; bad.mesh_diameter = INFINITY;
        CHECK(mlk_detect_seeds_from_heatmap(&bad, heatmap, depth, seeds,
                                            &n_seeds, NULL, NULL, NULL) ==
              MLK_ERR_INVALID_ARG);
        bad = p; bad.crop_u0 = NAN;
        CHECK(mlk_detect_seeds_from_heatmap(&bad, heatmap, depth, seeds,
                                            &n_seeds, NULL, NULL, NULL) ==
              MLK_ERR_INVALID_ARG);
        bad = p; bad.crop_u0 = 0.7f; bad.crop_u1 = 0.4f;
        CHECK(mlk_detect_seeds_from_heatmap(&bad, heatmap, depth, seeds,
                                            &n_seeds, NULL, NULL, NULL) ==
              MLK_ERR_INVALID_ARG);
        bad = p; bad.crop_v1 = 1.5f;
        CHECK(mlk_detect_seeds_from_heatmap(&bad, heatmap, depth, seeds,
                                            &n_seeds, NULL, NULL, NULL) ==
              MLK_ERR_INVALID_ARG);
    }

    /* Viewpoint voting: two hot patches whose top matches are view 2;
     * a cold patch favouring view 1 must not vote. fg layout: 6 tokens,
     * views {0,1,2,2,1,2}. */
    {
        float sim[3 * 6] = {
            0.1f, 0.2f, 0.9f, 0.8f, 0.1f, 0.7f,  /* patch0 hot -> view2 */
            0.0f, 0.3f, 0.6f, 0.5f, -0.4f, 0.4f, /* patch1 hot -> view2 */
            0.9f, 0.95f, 0.1f, 0.1f, 0.9f, 0.1f  /* patch2 cold (view1) */
        };
        int32_t views[6] = {0, 1, 2, 2, 1, 2};
        uint8_t mask[3] = {1, 1, 0};
        int32_t out_ids[3];
        float out_votes[3];
        int n_out = -1;
        CHECK(mlk_vote_viewpoints(sim, 3, 6, views, mask, 3, 2, out_ids,
                                  out_votes, &n_out) == MLK_OK);
        CHECK(n_out >= 1);
        CHECK(out_ids[0] == 2);
        /* Squared votes: .81+.64+.49+.36+.25+.16 = 2.71 for view 2; the
         * negative similarity token contributes nothing. */
        CHECK_NEAR(out_votes[0], 2.71f, 0.01f);
        CHECK(mlk_vote_viewpoints(NULL, 3, 6, views, mask, 3, 2, out_ids,
                                  out_votes, &n_out) == MLK_ERR_INVALID_ARG);
    }
}

static void transform_point(const float pose[16], const float p[3], float q[3]) {
    int r;
    for (r = 0; r < 3; ++r)
        q[r] = pose[r * 4] * p[0] + pose[r * 4 + 1] * p[1] +
               pose[r * 4 + 2] * p[2] + pose[r * 4 + 3];
}

static void compose_pose_for_test(const float A[16], const float B[16],
                                  float out[16]) {
    float tmp[16];
    int r, c, k;
    for (r = 0; r < 4; ++r) {
        for (c = 0; c < 4; ++c) {
            float s = 0.0f;
            for (k = 0; k < 4; ++k) s += A[r * 4 + k] * B[k * 4 + c];
            tmp[r * 4 + c] = s;
        }
    }
    memcpy(out, tmp, sizeof(tmp));
}

static float pose_translation_error(const float a[16], const float b[16]) {
    float x = a[3] - b[3], y = a[7] - b[7], z = a[11] - b[11];
    return sqrtf(x * x + y * y + z * z);
}

static float pose_rotation_error_deg(const float a[16], const float b[16]) {
    float ar[9], br[9];
    int r, c;
    for (r = 0; r < 3; ++r) for (c = 0; c < 3; ++c) {
        ar[r * 3 + c] = a[r * 4 + c];
        br[r * 3 + c] = b[r * 4 + c];
    }
    return mlk_rotation_angle_deg(ar, br);
}

static mlk_track_gn_params tracking_params(void) {
    mlk_track_gn_params p;
    memset(&p, 0, sizeof(p));
    p.struct_size = sizeof(p);
    p.K.fx = 620.0f; p.K.fy = 615.0f;
    p.K.cx = 320.0f; p.K.cy = 240.0f;
    p.max_iters = 60;
    p.edge_huber_px = 3.0f;
    p.icp_huber_m = 0.015f;
    p.icp_weight = 1.0f;
    p.damping = 1e-8f;
    p.max_step_m = 0.04f;
    p.max_step_rad = 0.20f;
    return p;
}

static void build_tracker_data(const float target[16], mlk_edge_corr *edges,
                               mlk_icp_corr *icps, int count,
                               int edge_outliers, int icp_outliers,
                               int occluded) {
    int i;
    for (i = 0; i < count; ++i) {
        float p[3], q[3], a = (float)i;
        p[0] = 0.12f * sinf(a * 0.37f);
        p[1] = 0.09f * cosf(a * 0.21f);
        p[2] = 0.07f * sinf(a * 0.13f);
        memcpy(edges[i].p_cad, p, sizeof(p));
        transform_point(target, p, q);
        edges[i].n_2d[0] = cosf(a * 0.73f);
        edges[i].n_2d[1] = sinf(a * 0.73f);
        edges[i].u_obs[0] = 620.0f * q[0] / q[2] + 320.0f;
        edges[i].u_obs[1] = 615.0f * q[1] / q[2] + 240.0f;
        if (i < edge_outliers) {
            float sign = (i % 2 == 0) ? 1.0f : -1.0f;
            edges[i].u_obs[0] += sign * 90.0f * edges[i].n_2d[0];
            edges[i].u_obs[1] += sign * 90.0f * edges[i].n_2d[1];
        }
        edges[i].weight = (i >= edge_outliers && i < edge_outliers + occluded)
                              ? 0.0f : 1.0f;

        p[0] = 0.11f * sinf(a * 0.31f + 0.2f);
        p[1] = 0.10f * cosf(a * 0.17f + 0.4f);
        p[2] = 0.08f * sinf(a * 0.23f + 0.7f);
        memcpy(icps[i].p_cad, p, sizeof(p));
        icps[i].n_cad[0] = sinf(a * 0.43f);
        icps[i].n_cad[1] = cosf(a * 0.29f);
        icps[i].n_cad[2] = sinf(a * 0.19f + 0.5f);
        {
            float n = sqrtf(icps[i].n_cad[0] * icps[i].n_cad[0] +
                            icps[i].n_cad[1] * icps[i].n_cad[1] +
                            icps[i].n_cad[2] * icps[i].n_cad[2]);
            icps[i].n_cad[0] /= n;
            icps[i].n_cad[1] /= n;
            icps[i].n_cad[2] /= n;
        }
        transform_point(target, p, q);
        if (i < icp_outliers) {
            float nc[3];
            float sign = (i % 2 == 0) ? 1.0f : -1.0f;
            int r;
            for (r = 0; r < 3; ++r)
                nc[r] = target[r * 4] * icps[i].n_cad[0] +
                        target[r * 4 + 1] * icps[i].n_cad[1] +
                        target[r * 4 + 2] * icps[i].n_cad[2];
            q[0] += sign * 0.12f * nc[0]; q[1] += sign * 0.12f * nc[1];
            q[2] += sign * 0.12f * nc[2];
        }
        memcpy(icps[i].q_cam, q, sizeof(q));
        icps[i].weight = (i >= icp_outliers && i < icp_outliers + occluded)
                             ? 0.0f : 1.0f;
    }
    /* Pair the synthetic gross outliers around identical inlier constraints.
     * This gives a balanced 40% corruption without accidentally biasing the
     * robust objective in one direction. */
    for (i = 0; i + 1 < edge_outliers; i += 2) {
        int source = i / 2 + count * 3 / 5;
        edges[i] = edges[source];
        edges[i + 1] = edges[source];
        edges[i].u_obs[0] += 90.0f * edges[i].n_2d[0];
        edges[i].u_obs[1] += 90.0f * edges[i].n_2d[1];
        edges[i + 1].u_obs[0] -= 90.0f * edges[i + 1].n_2d[0];
        edges[i + 1].u_obs[1] -= 90.0f * edges[i + 1].n_2d[1];
        icps[i] = icps[source];
        icps[i + 1] = icps[source];
        {
            int r;
            for (r = 0; r < 3; ++r) {
                float nc = target[r * 4] * icps[i].n_cad[0] +
                           target[r * 4 + 1] * icps[i].n_cad[1] +
                           target[r * 4 + 2] * icps[i].n_cad[2];
                icps[i].q_cam[r] -= 0.12f * nc;
                icps[i + 1].q_cam[r] += 0.12f * nc;
            }
        }
    }
}

static void make_perturbed_pose(const float target[16], const float shift[3],
                                const float omega[3], float out[16]) {
    float xi[6] = {0, 0, 0, omega[0], omega[1], omega[2]};
    float d[16];
    mlk_se3_exp(xi, d);
    compose_pose_for_test(d, target, out);
    out[3] = target[3] + shift[0];
    out[7] = target[7] + shift[1];
    out[11] = target[11] + shift[2];
}

static void test_se3_and_tracker(void) {
    float twists[4][6] = {
        {0, 0, 0, 0, 0, 0},
        {0.03f, -0.02f, 0.01f, 1e-6f, -2e-6f, 3e-6f},
        {0.12f, -0.08f, 0.04f, 0.3f, -0.5f, 0.8f},
        {-0.02f, 0.05f, 0.11f, 0.2f, -0.4f, 0.9f * (float)M_PI}};
    mlk_track_gn_params params = tracking_params();
    mlk_track_gn_result result;
    float target[16], init[16], pose[16], recovered[6];
    static mlk_edge_corr edges[160];
    static mlk_icp_corr icps[160];
    int i, j;

    for (i = 0; i < 4; ++i) {
        mlk_se3_exp(twists[i], pose);
        mlk_se3_log(pose, recovered);
        for (j = 0; j < 6; ++j) CHECK_NEAR(recovered[j], twists[i][j], 2e-5f);
        for (j = 0; j < 16; ++j) CHECK(isfinite(pose[j]));
        for (j = 0; j < 6; ++j) CHECK(isfinite(recovered[j]));
    }
    mlk_se3_exp(twists[0], pose);
    for (i = 0; i < 16; ++i)
        CHECK_NEAR(pose[i], (i % 5 == 0) ? 1.0f : 0.0f, 1e-7f);

    make_identity_pose(target, 0.0f, 0.0f, 0.75f);
    memset(&result, 0, sizeof(result));
    result.struct_size = sizeof(result);

    /* Edge-only: 12 mm and 8 degree initial error. */
    {
        float shift[3] = {0.009f, -0.007f, 0.004f};
        float omega[3] = {0.0f, 0.0f, (float)(8.0 * M_PI / 180.0)};
        build_tracker_data(target, edges, icps, 160, 0, 0, 0);
        make_perturbed_pose(target, shift, omega, init);
        params.icp_weight = 0.0f;
        result.struct_size = sizeof(result);
        CHECK(mlk_track_gn_step(init, &params, edges, 160, NULL, 0, &result) ==
              MLK_OK);
        CHECK(pose_translation_error(result.out_pose, target) < 0.0001f);
        CHECK(pose_rotation_error_deg(result.out_pose, target) < 0.05f);
        CHECK(result.used_edge_count == 160);
        CHECK(result.used_icp_count == 0);
        CHECK(result.rms_edge_px < 0.001f);
        CHECK(result.iters_run > 0 && result.iters_run <= params.max_iters);
    }

    /* ICP-only: 15 mm and 10 degree initial error. */
    {
        float shift[3] = {0.010f, -0.008f, 0.008f};
        float omega[3] = {0.0f, 0.0f, (float)(10.0 * M_PI / 180.0)};
        build_tracker_data(target, edges, icps, 160, 0, 0, 0);
        make_perturbed_pose(target, shift, omega, init);
        params.icp_weight = 1.0f;
        result.struct_size = sizeof(result);
        CHECK(mlk_track_gn_step(init, &params, NULL, 0, icps, 160, &result) ==
              MLK_OK);
        CHECK(pose_translation_error(result.out_pose, target) < 0.0001f);
        CHECK(pose_rotation_error_deg(result.out_pose, target) < 0.05f);
        CHECK(result.used_edge_count == 0);
        CHECK(result.used_icp_count == 160);
        CHECK(result.rms_icp_mm < 0.01f);
        CHECK(result.icp_inlier_fraction > 0.99f);
    }

    /* Combined modality: 40% gross outliers plus zero-weight occlusions. */
    {
        float shift[3] = {0.008f, -0.009f, 0.006f};
        float omega[3] = {0.0f, 0.0f, (float)(9.0 * M_PI / 180.0)};
        build_tracker_data(target, edges, icps, 160, 64, 64, 16);
        make_perturbed_pose(target, shift, omega, init);
        params.icp_weight = 1.0f;
        result.struct_size = sizeof(result);
        CHECK(mlk_track_gn_step(init, &params, edges, 160, icps, 160, &result) ==
              MLK_OK);
        CHECK(pose_translation_error(result.out_pose, target) < 0.0005f);
        CHECK(pose_rotation_error_deg(result.out_pose, target) < 0.3f);
        CHECK(result.used_edge_count == 144);
        CHECK(result.used_icp_count == 144);
        CHECK(result.edge_inlier_fraction > 0.50f);
        CHECK(result.icp_inlier_fraction > 0.50f);
    }

    /* Bad pointers/counts and versioned-struct size mismatches fail cleanly. */
    result.struct_size = sizeof(result);
    CHECK(mlk_track_gn_step(NULL, &params, edges, 160, NULL, 0, &result) ==
          MLK_ERR_INVALID_ARG);
    CHECK(mlk_track_gn_step(target, &params, NULL, 1, NULL, 0, &result) ==
          MLK_ERR_INVALID_ARG);
    CHECK(mlk_track_gn_step(target, &params, NULL, -1, NULL, 0, &result) ==
          MLK_ERR_INVALID_ARG);
    CHECK(mlk_track_gn_step(target, &params, NULL, 0, NULL, -1, &result) ==
          MLK_ERR_INVALID_ARG);
    CHECK(mlk_track_gn_step(target, &params, edges, 2, NULL, 0, &result) ==
          MLK_ERR_INVALID_ARG);
    params.struct_size--;
    CHECK(mlk_track_gn_step(target, &params, edges, 160, NULL, 0, &result) ==
          MLK_ERR_INVALID_ARG);
    params.struct_size = sizeof(params);
    result.struct_size--;
    CHECK(mlk_track_gn_step(target, &params, edges, 160, NULL, 0, &result) ==
          MLK_ERR_INVALID_ARG);
}

int main(void) {
    test_version_and_so3();
    test_refine_delta();
    test_crop_window();
    test_hybrid_rotations();
    test_rasterizer();
    test_pack_crop_pair();
    test_rerank();
    test_lock_grade();
    test_detector_and_voting();
    test_se3_and_tracker();
    printf("meshlock test_core: %d checks, %d failures\n", g_checks,
           g_failures);
    return g_failures == 0 ? 0 : 1;
}



