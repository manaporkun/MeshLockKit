/* Pose math + rotation hypothesis bank. See meshlock.h. */
#include "meshlock.h"

#include <limits.h>
#include <math.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

const char *mlk_version_string(void) { return "2.0.0"; }
uint32_t mlk_abi_version(void) { return (uint32_t)MLK_ABI_VERSION; }

static float clampf(float x, float lo, float hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}

static int finite_floats(const float *v, int n) {
    int i;
    for (i = 0; i < n; i++) {
        if (!isfinite(v[i])) return 0;
    }
    return 1;
}

void mlk_mat3_mul(const float A[9], const float B[9], float out_R[9]) {
    float r[9];
    int i, j, k;
    for (i = 0; i < 3; i++) {
        for (j = 0; j < 3; j++) {
            float s = 0.0f;
            for (k = 0; k < 3; k++) s += A[i * 3 + k] * B[k * 3 + j];
            r[i * 3 + j] = s;
        }
    }
    memcpy(out_R, r, sizeof(r));
}

void mlk_so3_exp_map(const float omega[3], float out_R[9]) {
    float wx = omega[0], wy = omega[1], wz = omega[2];
    float theta = sqrtf(wx * wx + wy * wy + wz * wz);
    float kx, ky, kz, c, s, t;
    if (theta < 1e-4f) {
        /* I + [w]x, row-major (bench so3_exp_map small-angle branch). */
        out_R[0] = 1.0f; out_R[1] = -wz;  out_R[2] = wy;
        out_R[3] = wz;   out_R[4] = 1.0f; out_R[5] = -wx;
        out_R[6] = -wy;  out_R[7] = wx;   out_R[8] = 1.0f;
        return;
    }
    kx = wx / theta; ky = wy / theta; kz = wz / theta;
    c = cosf(theta); s = sinf(theta); t = 1.0f - c;
    /* Rodrigues: I + sin(t)[k]x + (1-cos(t))[k]x^2, row-major. */
    out_R[0] = t * kx * kx + c;        out_R[1] = t * kx * ky - s * kz; out_R[2] = t * kx * kz + s * ky;
    out_R[3] = t * kx * ky + s * kz;   out_R[4] = t * ky * ky + c;      out_R[5] = t * ky * kz - s * kx;
    out_R[6] = t * kx * kz - s * ky;   out_R[7] = t * ky * kz + s * kx; out_R[8] = t * kz * kz + c;
}

void mlk_rotation_z(float angle_rad, float out_R[9]) {
    float w[3];
    w[0] = 0.0f; w[1] = 0.0f; w[2] = angle_rad;
    mlk_so3_exp_map(w, out_R);
}

float mlk_rotation_angle_deg(const float A[9], const float B[9]) {
    /* trace(A^T B) = sum_ij A_ij * B_ij */
    double tr = 0.0;
    int i;
    for (i = 0; i < 9; i++) tr += (double)A[i] * (double)B[i];
    return (float)(acos(clampf((float)((tr - 1.0) * 0.5), -1.0f, 1.0f)) * (180.0 / M_PI));
}

mlk_status mlk_apply_refine_delta(float in_out_pose[16], const float trans_out[3],
                                  const float rot_out[3], float mesh_diameter) {
    float w[3], dR[9], Rexp[9], RA[9], RB[9];
    float half_diam;
    int r, c;
    if (!in_out_pose || !trans_out || !rot_out ||
        !finite_floats(trans_out, 3) || !finite_floats(rot_out, 3) ||
        !finite_floats(in_out_pose, 16) ||
        !isfinite(mesh_diameter) || !(mesh_diameter > 0.0f)) {
        return MLK_ERR_INVALID_ARG;
    }
    half_diam = mesh_diameter * 0.5f;
    w[0] = (float)(tanh((double)rot_out[0]) * MLK_ROT_NORMALIZER);
    w[1] = (float)(tanh((double)rot_out[1]) * MLK_ROT_NORMALIZER);
    w[2] = (float)(tanh((double)rot_out[2]) * MLK_ROT_NORMALIZER);
    mlk_so3_exp_map(w, Rexp);
    for (r = 0; r < 3; r++)
        for (c = 0; c < 3; c++) dR[r * 3 + c] = Rexp[c * 3 + r]; /* transpose */
    for (r = 0; r < 3; r++)
        for (c = 0; c < 3; c++) RA[r * 3 + c] = in_out_pose[r * 4 + c];
    mlk_mat3_mul(dR, RA, RB);
    for (r = 0; r < 3; r++)
        for (c = 0; c < 3; c++) in_out_pose[r * 4 + c] = RB[r * 3 + c];
    in_out_pose[3] += trans_out[0] * half_diam;
    in_out_pose[7] += trans_out[1] * half_diam;
    in_out_pose[11] += trans_out[2] * half_diam;
    return MLK_OK;
}

mlk_status mlk_compute_crop_window(const float pose_centered[16],
                                   const mlk_intrinsics *K, float mesh_diameter,
                                   float crop_ratio, int out_size,
                                   mlk_crop_window *out_window) {
    float tx, ty, z, r3d, u0, v0, r_px, left, top, right, bottom, f;
    float probes[4][2];
    int i;
    if (!pose_centered || !K || !out_window || out_size < 2 ||
        !finite_floats(pose_centered, 16) ||
        !isfinite(K->fx) || !isfinite(K->fy) ||
        !isfinite(K->cx) || !isfinite(K->cy) ||
        !(K->fx > 0.0f) || !(K->fy > 0.0f) ||
        !isfinite(mesh_diameter) || !(mesh_diameter > 0.0f) ||
        !isfinite(crop_ratio) || !(crop_ratio > 0.0f)) {
        return MLK_ERR_INVALID_ARG;
    }
    tx = pose_centered[3]; ty = pose_centered[7];
    z = pose_centered[11] > 0.05f ? pose_centered[11] : 0.05f;
    r3d = mesh_diameter * crop_ratio * 0.5f;
    u0 = K->fx * tx / z + K->cx;
    v0 = K->fy * ty / z + K->cy;
    probes[0][0] = tx + r3d; probes[0][1] = ty;
    probes[1][0] = tx - r3d; probes[1][1] = ty;
    probes[2][0] = tx;       probes[2][1] = ty + r3d;
    probes[3][0] = tx;       probes[3][1] = ty - r3d;
    r_px = 16.0f;
    for (i = 0; i < 4; i++) {
        float du = fabsf(K->fx * probes[i][0] / z + K->cx - u0);
        float dv = fabsf(K->fy * probes[i][1] / z + K->cy - v0);
        if (du > r_px) r_px = du;
        if (dv > r_px) r_px = dv;
    }
    left = roundf(u0 - r_px);
    top = roundf(v0 - r_px);
    right = roundf(u0 + r_px);   if (right < left + 2.0f) right = left + 2.0f;
    bottom = roundf(v0 + r_px);  if (bottom < top + 2.0f) bottom = top + 2.0f;
    f = (float)(out_size - 1) / (float)out_size;
    out_window->left = left; out_window->top = top;
    out_window->right = right; out_window->bottom = bottom;
    out_window->render_bbox[0] = left;
    out_window->render_bbox[1] = top;
    out_window->render_bbox[2] = left + f * (right - left);
    out_window->render_bbox[3] = top + f * (bottom - top);
    out_window->out_size = out_size;
    return MLK_OK;
}

/* ---------------- rotation hypothesis bank ---------------- */

static void normalize3(float v[3]) {
    float n = sqrtf(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
    if (n > 1e-12f) { v[0] /= n; v[1] /= n; v[2] /= n; }
}

static void cross3(const float a[3], const float b[3], float out[3]) {
    out[0] = a[1] * b[2] - a[2] * b[1];
    out[1] = a[2] * b[0] - a[0] * b[2];
    out[2] = a[0] * b[1] - a[1] * b[0];
}

/* Build row-major R with columns (x, y, z). */
static void from_columns(const float x[3], const float y[3], const float z[3],
                         float out_R[9]) {
    out_R[0] = x[0]; out_R[1] = y[0]; out_R[2] = z[0];
    out_R[3] = x[1]; out_R[4] = y[1]; out_R[5] = z[1];
    out_R[6] = x[2]; out_R[7] = y[2]; out_R[8] = z[2];
}

mlk_status mlk_expand_viewpoint_priors(const float *priors, int prior_count,
                                       int twists, float *out_rots,
                                       int out_capacity, int *out_count) {
    int tw, total, n = 0, i, s;
    if (!out_count || prior_count < 0 || (prior_count > 0 && !priors) ||
        out_capacity < 0) {
        return MLK_ERR_INVALID_ARG;
    }
    tw = twists < 1 ? 1 : twists;
    if (prior_count > INT_MAX / tw) {
        return MLK_ERR_INVALID_ARG;
    }
    total = prior_count * tw;
    *out_count = total;
    if (total == 0) return MLK_OK;
    if (!out_rots || out_capacity < total) return MLK_ERR_BUFFER_TOO_SMALL;
    for (i = 0; i < prior_count; i++) {
        for (s = 0; s < tw; s++) {
            float rz[9];
            mlk_rotation_z((float)(2.0 * M_PI * (double)s / (double)tw), rz);
            mlk_mat3_mul(rz, priors + (size_t)i * 9, out_rots + (size_t)n * 9);
            n++;
        }
    }
    return MLK_OK;
}

void mlk_sensor_prior_rotation(const float template_R[9], uint32_t rotation90cw,
                               float out_R[9]) {
    float rz[9];
    mlk_rotation_z((float)(-(double)rotation90cw * M_PI / 2.0), rz);
    mlk_mat3_mul(rz, template_R, out_R);
}

static int hybrid_rotation_capacity_checked(int prior_count,
                                            int prior_inplane_steps,
                                            int upright_yaws, int sphere_views,
                                            int inplane_steps, int *out_cap) {
    int tw = prior_inplane_steps < 1 ? 1 : prior_inplane_steps;
    int ip = inplane_steps < 1 ? 1 : inplane_steps;
    int prior_total, sphere_total, sum;
    if (prior_count < 0 || upright_yaws < 0 || sphere_views < 0) return 0;
    if (prior_count > INT_MAX / tw) return 0;
    prior_total = prior_count * tw;
    if (sphere_views > INT_MAX / ip) return 0;
    sphere_total = sphere_views * ip;
    if (prior_total > INT_MAX - upright_yaws) return 0;
    sum = prior_total + upright_yaws;
    if (sum > INT_MAX - sphere_total) return 0;
    *out_cap = sum + sphere_total;
    return 1;
}

int mlk_hybrid_rotation_capacity(int prior_count, int prior_inplane_steps,
                                 int upright_yaws, int sphere_views,
                                 int inplane_steps) {
    int cap = 0;
    return hybrid_rotation_capacity_checked(prior_count, prior_inplane_steps,
                                            upright_yaws, sphere_views,
                                            inplane_steps, &cap)
               ? cap
               : 0;
}

/* Append R unless dedupe is on and it lies within 8 deg of a kept one
 * (trace(kept^T R) > 1 + 2 cos(8 deg) = 2.9806, as in PoseMath). Counted
 * even when the buffer is full so callers learn the required capacity. */
static void bank_append(float *out_rots, int out_capacity, int dedupe,
                        const float R[9], int *kept) {
    int i, j;
    if (dedupe) {
        int stored = *kept < out_capacity ? *kept : out_capacity;
        for (i = 0; i < stored; i++) {
            const float *k = out_rots + (size_t)i * 9;
            float tr = 0.0f;
            for (j = 0; j < 9; j++) tr += k[j] * R[j];
            if (tr > 2.9806f) return;
        }
    }
    if (*kept < out_capacity) memcpy(out_rots + (size_t)(*kept) * 9, R, 9 * sizeof(float));
    if (*kept < INT_MAX) (*kept)++;
}

mlk_status mlk_make_hybrid_rotations(const float gravity_up_cv[3],
                                     int upright_yaws, int sphere_views,
                                     int inplane_steps, const float *prior_rots,
                                     int prior_count, int prior_inplane_steps,
                                     float *out_rots, int out_capacity,
                                     int *out_count) {
    int dedupe, kept = 0, max_total = 0, i, s;
    float up[3], ref[3], bx[3], by[3], base_up[9];
    if (!gravity_up_cv || !out_count || upright_yaws < 0 || sphere_views < 0 ||
        prior_count < 0 || (prior_count > 0 && !prior_rots) || out_capacity < 0 ||
        (out_capacity > 0 && !out_rots) ||
        !hybrid_rotation_capacity_checked(prior_count, prior_inplane_steps,
                                          upright_yaws, sphere_views,
                                          inplane_steps, &max_total)) {
        return MLK_ERR_INVALID_ARG;
    }
    (void)max_total;
    dedupe = prior_count > 0;

    /* 0. Viewpoint priors x in-plane twists. */
    {
        int tw = prior_inplane_steps < 1 ? 1 : prior_inplane_steps;
        for (i = 0; i < prior_count; i++) {
            for (s = 0; s < tw; s++) {
                float rz[9], r[9];
                mlk_rotation_z((float)(2.0 * M_PI * (double)s / (double)tw), rz);
                mlk_mat3_mul(rz, prior_rots + (size_t)i * 9, r);
                bank_append(out_rots, out_capacity, dedupe, r, &kept);
            }
        }
    }

    /* 1. Gravity-aligned upright yaw ring (CAD +Z == up). */
    up[0] = gravity_up_cv[0]; up[1] = gravity_up_cv[1]; up[2] = gravity_up_cv[2];
    float up_len2 = up[0] * up[0] + up[1] * up[1] + up[2] * up[2];
    if (!isfinite(up_len2) || up_len2 < 1e-12f) {
        up[0] = 0.0f; up[1] = -1.0f; up[2] = 0.0f; /* OpenCV-cam default up */
    }
    normalize3(up);
    if (fabsf(up[2]) < 0.9f) { ref[0] = 0.0f; ref[1] = 0.0f; ref[2] = 1.0f; }
    else { ref[0] = 1.0f; ref[1] = 0.0f; ref[2] = 0.0f; }
    cross3(ref, up, bx); normalize3(bx);
    cross3(up, bx, by); normalize3(by);
    from_columns(bx, by, up, base_up);
    for (i = 0; i < upright_yaws; i++) {
        float w[3], rz[9], r[9];
        w[0] = 0.0f; w[1] = 0.0f;
        w[2] = (float)(2.0 * M_PI * (double)i / (double)(upright_yaws < 1 ? 1 : upright_yaws));
        mlk_so3_exp_map(w, rz);
        mlk_mat3_mul(base_up, rz, r);
        bank_append(out_rots, out_capacity, dedupe, r, &kept);
    }

    /* 2. Fibonacci-sphere viewpoints x in-plane spins. */
    {
        double golden = M_PI * (3.0 - sqrt(5.0));
        int ip = inplane_steps < 1 ? 1 : inplane_steps;
        for (i = 0; i < sphere_views; i++) {
            float y = 1.0f - ((float)i + 0.5f) / (float)sphere_views * 2.0f;
            float rad = sqrtf(y * y < 1.0f ? 1.0f - y * y : 0.0f);
            float th = (float)(golden * (double)i);
            float p[3], z[3], x[3], yy[3], r_cam_in_ob[9];
            float ez[3];
            p[0] = cosf(th) * rad; p[1] = y; p[2] = sinf(th) * rad;
            z[0] = -p[0]; z[1] = -p[1]; z[2] = -p[2]; normalize3(z);
            ez[0] = 0.0f; ez[1] = 0.0f; ez[2] = 1.0f;
            cross3(ez, z, x);
            if (sqrtf(x[0] * x[0] + x[1] * x[1] + x[2] * x[2]) < 1e-4f) {
                x[0] = 1.0f; x[1] = 0.0f; x[2] = 0.0f;
            } else {
                normalize3(x);
            }
            cross3(z, x, yy); normalize3(yy);
            from_columns(x, yy, z, r_cam_in_ob);
            for (s = 0; s < ip; s++) {
                float w[3], rz[9], tmp[9], r[9];
                int a, b;
                w[0] = 0.0f; w[1] = 0.0f;
                w[2] = (float)(2.0 * M_PI * (double)s / (double)ip);
                mlk_so3_exp_map(w, rz);
                mlk_mat3_mul(r_cam_in_ob, rz, tmp);
                for (a = 0; a < 3; a++)
                    for (b = 0; b < 3; b++) r[a * 3 + b] = tmp[b * 3 + a];
                bank_append(out_rots, out_capacity, dedupe, r, &kept);
            }
        }
    }

    *out_count = kept;
    return kept > out_capacity ? MLK_ERR_BUFFER_TOO_SMALL : MLK_OK;
}
