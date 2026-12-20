#include "meshlock.h"

#include <math.h>
#include <string.h>

#define MLK_PI 3.14159265358979323846

static int finite_array(const float *v, int n) {
    int i;
    for (i = 0; i < n; ++i) {
        if (!isfinite(v[i])) return 0;
    }
    return 1;
}

static void identity_pose(float pose[16]) {
    memset(pose, 0, 16 * sizeof(float));
    pose[0] = pose[5] = pose[10] = pose[15] = 1.0f;
}

static void skew3(const double w[3], double W[9]) {
    W[0] = 0.0;  W[1] = -w[2]; W[2] = w[1];
    W[3] = w[2]; W[4] = 0.0;   W[5] = -w[0];
    W[6] = -w[1];W[7] = w[0]; W[8] = 0.0;
}

static void mat3_mul_d(const double A[9], const double B[9], double C[9]) {
    int r, c, k;
    double tmp[9];
    for (r = 0; r < 3; ++r) {
        for (c = 0; c < 3; ++c) {
            double s = 0.0;
            for (k = 0; k < 3; ++k) s += A[r * 3 + k] * B[k * 3 + c];
            tmp[r * 3 + c] = s;
        }
    }
    memcpy(C, tmp, sizeof(tmp));
}

static void exp_d(const double xi[6], double T[16]) {
    double w[3] = {xi[3], xi[4], xi[5]};
    double v[3] = {xi[0], xi[1], xi[2]};
    double W[9], W2[9], R[9], V[9];
    double theta2 = w[0] * w[0] + w[1] * w[1] + w[2] * w[2];
    double theta = sqrt(theta2), A, B, C;
    int i, r, c;

    skew3(w, W);
    mat3_mul_d(W, W, W2);
    if (theta < 1e-4) {
        double t4 = theta2 * theta2;
        A = 1.0 - theta2 / 6.0 + t4 / 120.0;
        B = 0.5 - theta2 / 24.0 + t4 / 720.0;
        C = 1.0 / 6.0 - theta2 / 120.0 + t4 / 5040.0;
    } else {
        A = sin(theta) / theta;
        B = (1.0 - cos(theta)) / theta2;
        C = (theta - sin(theta)) / (theta2 * theta);
    }
    for (i = 0; i < 9; ++i) {
        double I = (i % 4 == 0) ? 1.0 : 0.0;
        R[i] = I + A * W[i] + B * W2[i];
        V[i] = I + B * W[i] + C * W2[i];
    }
    for (i = 0; i < 16; ++i) T[i] = 0.0;
    T[15] = 1.0;
    for (r = 0; r < 3; ++r) {
        for (c = 0; c < 3; ++c) T[r * 4 + c] = R[r * 3 + c];
        T[r * 4 + 3] = V[r * 3] * v[0] + V[r * 3 + 1] * v[1] +
                       V[r * 3 + 2] * v[2];
    }
}

void mlk_se3_exp(const float twist[6], float out_pose[16]) {
    double xi[6], T[16];
    int i;
    if (out_pose == NULL) return;
    if (twist == NULL || !finite_array(twist, 6)) {
        identity_pose(out_pose);
        return;
    }
    for (i = 0; i < 6; ++i) xi[i] = twist[i];
    exp_d(xi, T);
    for (i = 0; i < 16; ++i) out_pose[i] = (float)T[i];
}

void mlk_se3_log(const float pose[16], float out_twist[6]) {
    double R[9], w[3], W[9], W2[9], Vinv[9];
    double theta, cos_theta, sin_theta, A, v[3];
    int i, r, c;
    if (out_twist == NULL) return;
    memset(out_twist, 0, 6 * sizeof(float));
    if (pose == NULL || !finite_array(pose, 16)) return;
    for (r = 0; r < 3; ++r)
        for (c = 0; c < 3; ++c) R[r * 3 + c] = pose[r * 4 + c];

    cos_theta = (R[0] + R[4] + R[8] - 1.0) * 0.5;
    if (cos_theta > 1.0) cos_theta = 1.0;
    if (cos_theta < -1.0) cos_theta = -1.0;
    theta = acos(cos_theta);
    sin_theta = sin(theta);
    if (theta < 1e-4) {
        w[0] = 0.5 * (R[7] - R[5]);
        w[1] = 0.5 * (R[2] - R[6]);
        w[2] = 0.5 * (R[3] - R[1]);
    } else if (MLK_PI - theta < 1e-4) {
        double axis[3];
        int largest = 0;
        axis[0] = sqrt(fmax(0.0, (R[0] + 1.0) * 0.5));
        axis[1] = sqrt(fmax(0.0, (R[4] + 1.0) * 0.5));
        axis[2] = sqrt(fmax(0.0, (R[8] + 1.0) * 0.5));
        if (axis[1] > axis[largest]) largest = 1;
        if (axis[2] > axis[largest]) largest = 2;
        if (largest == 0 && axis[0] > 1e-10) {
            axis[1] = (R[1] + R[3]) / (4.0 * axis[0]);
            axis[2] = (R[2] + R[6]) / (4.0 * axis[0]);
        } else if (largest == 1 && axis[1] > 1e-10) {
            axis[0] = (R[1] + R[3]) / (4.0 * axis[1]);
            axis[2] = (R[5] + R[7]) / (4.0 * axis[1]);
        } else if (axis[2] > 1e-10) {
            axis[0] = (R[2] + R[6]) / (4.0 * axis[2]);
            axis[1] = (R[5] + R[7]) / (4.0 * axis[2]);
        }
        /* Resolve the otherwise ambiguous axis sign using the skew part. */
        if ((R[7] - R[5]) * axis[0] + (R[2] - R[6]) * axis[1] +
                (R[3] - R[1]) * axis[2] < 0.0) {
            axis[0] = -axis[0]; axis[1] = -axis[1]; axis[2] = -axis[2];
        }
        for (i = 0; i < 3; ++i) w[i] = theta * axis[i];
    } else {
        double scale = theta / (2.0 * sin_theta);
        w[0] = scale * (R[7] - R[5]);
        w[1] = scale * (R[2] - R[6]);
        w[2] = scale * (R[3] - R[1]);
    }
    skew3(w, W);
    mat3_mul_d(W, W, W2);
    if (theta < 1e-4) {
        double theta2 = theta * theta;
        A = 1.0 / 12.0 + theta2 / 720.0 +
            theta2 * theta2 / 30240.0;
    } else {
        A = 1.0 / (theta * theta) -
            (1.0 + cos_theta) / (2.0 * theta * sin_theta);
    }
    for (i = 0; i < 9; ++i) {
        double I = (i % 4 == 0) ? 1.0 : 0.0;
        Vinv[i] = I - 0.5 * W[i] + A * W2[i];
    }
    for (r = 0; r < 3; ++r) {
        v[r] = Vinv[r * 3] * pose[3] + Vinv[r * 3 + 1] * pose[7] +
               Vinv[r * 3 + 2] * pose[11];
        out_twist[r] = (float)v[r];
        out_twist[r + 3] = (float)w[r];
    }
}

static void pose_point(const float T[16], const float p[3], double out[3]) {
    int r;
    for (r = 0; r < 3; ++r)
        out[r] = (double)T[r * 4] * p[0] + (double)T[r * 4 + 1] * p[1] +
                 (double)T[r * 4 + 2] * p[2] + T[r * 4 + 3];
}

static double robust_weight(double residual, double huber) {
    double a = fabs(residual);
    return (a <= huber || a == 0.0) ? 1.0 : huber / a;
}

static void accumulate(double H[36], double g[6], const double J[6],
                       double residual, double weight) {
    int r, c;
    for (r = 0; r < 6; ++r) {
        g[r] += weight * J[r] * residual;
        for (c = 0; c < 6; ++c)
            H[r * 6 + c] += weight * J[r] * J[c];
    }
}

static int solve_cholesky(const double H[36], const double g[6],
                          double x[6]) {
    double L[36] = {0.0}, y[6];
    int i, j, k;
    for (i = 0; i < 6; ++i) {
        for (j = 0; j <= i; ++j) {
            double s = H[i * 6 + j];
            for (k = 0; k < j; ++k) s -= L[i * 6 + k] * L[j * 6 + k];
            if (i == j) {
                if (!(s > 1e-18) || !isfinite(s)) return 0;
                L[i * 6 + j] = sqrt(s);
            } else {
                L[i * 6 + j] = s / L[j * 6 + j];
            }
        }
    }
    for (i = 0; i < 6; ++i) {
        double s = -g[i];
        for (j = 0; j < i; ++j) s -= L[i * 6 + j] * y[j];
        y[i] = s / L[i * 6 + i];
    }
    for (i = 5; i >= 0; --i) {
        double s = y[i];
        for (j = i + 1; j < 6; ++j) s -= L[j * 6 + i] * x[j];
        x[i] = s / L[i * 6 + i];
    }
    for (i = 0; i < 6; ++i) if (!isfinite(x[i])) return 0;
    return 1;
}

/* Pivot-free LDL^T fallback. The diagonal damping makes the expected normal
 * equations positive definite; a tiny pivot still signals unusable data. */
static int solve_ldlt(const double H[36], const double g[6], double x[6]) {
    double L[36] = {0.0}, D[6], y[6], z[6];
    int i, j, k;
    for (i = 0; i < 6; ++i) {
        L[i * 6 + i] = 1.0;
        for (j = 0; j < i; ++j) {
            double s = H[i * 6 + j];
            for (k = 0; k < j; ++k)
                s -= L[i * 6 + k] * D[k] * L[j * 6 + k];
            if (fabs(D[j]) < 1e-18) return 0;
            L[i * 6 + j] = s / D[j];
        }
        D[i] = H[i * 6 + i];
        for (k = 0; k < i; ++k) D[i] -= L[i * 6 + k] * L[i * 6 + k] * D[k];
        if (!(D[i] > 1e-18) || !isfinite(D[i])) return 0;
    }
    for (i = 0; i < 6; ++i) {
        double s = -g[i];
        for (j = 0; j < i; ++j) s -= L[i * 6 + j] * y[j];
        y[i] = s;
        z[i] = y[i] / D[i];
    }
    for (i = 5; i >= 0; --i) {
        x[i] = z[i];
        for (j = i + 1; j < 6; ++j) x[i] -= L[j * 6 + i] * x[j];
    }
    for (i = 0; i < 6; ++i) if (!isfinite(x[i])) return 0;
    return 1;
}

static int build_system(const float T[16], const mlk_track_gn_params *p,
                        const mlk_edge_corr *edges, int ne,
                        const mlk_icp_corr *icps, int ni,
                        double H[36], double g[6],
                        int *used_e, int *used_i) {
    int i, r, total = 0;
    memset(H, 0, 36 * sizeof(double));
    memset(g, 0, 6 * sizeof(double));
    *used_e = *used_i = 0;
    for (i = 0; i < ne; ++i) {
        const mlk_edge_corr *e = &edges[i];
        double pc[3], du[3], dv[3], Jp[3], J[6], residual, base_w;
        double x, y, z;
        if (!isfinite(e->weight)) return -1;
        if (!(e->weight > 0.0f)) continue;
        if (!finite_array(e->p_cad, 3) || !finite_array(e->n_2d, 2) ||
            !finite_array(e->u_obs, 2)) return -1;
        pose_point(T, e->p_cad, pc);
        x = pc[0]; y = pc[1]; z = pc[2];
        if (!(z > 0.02)) continue;
        residual = e->n_2d[0] * (p->K.fx * x / z + p->K.cx - e->u_obs[0]) +
                   e->n_2d[1] * (p->K.fy * y / z + p->K.cy - e->u_obs[1]);
        du[0] = p->K.fx / z; du[1] = 0.0; du[2] = -p->K.fx * x / (z * z);
        dv[0] = 0.0; dv[1] = p->K.fy / z; dv[2] = -p->K.fy * y / (z * z);
        for (r = 0; r < 3; ++r)
            Jp[r] = e->n_2d[0] * du[r] + e->n_2d[1] * dv[r];
        J[0] = Jp[0]; J[1] = Jp[1]; J[2] = Jp[2];
        /* J_rotation = J_projection * (-[p_cam]_x). */
        J[3] = -Jp[1] * pc[2] + Jp[2] * pc[1];
        J[4] = Jp[0] * pc[2] - Jp[2] * pc[0];
        J[5] = -Jp[0] * pc[1] + Jp[1] * pc[0];
        base_w = e->weight * robust_weight(residual, p->edge_huber_px);
        accumulate(H, g, J, residual, base_w);
        ++*used_e;
        ++total;
    }
    for (i = 0; i < ni; ++i) {
        const mlk_icp_corr *q = &icps[i];
        double pc[3], nc[3], cross[3], J[6], residual, base_w;
        if (!isfinite(q->weight)) return -1;
        if (!(q->weight > 0.0f)) continue;
        if (!finite_array(q->p_cad, 3) || !finite_array(q->n_cad, 3) ||
            !finite_array(q->q_cam, 3)) return -1;
        pose_point(T, q->p_cad, pc);
        for (r = 0; r < 3; ++r)
            nc[r] = (double)T[r * 4] * q->n_cad[0] +
                    (double)T[r * 4 + 1] * q->n_cad[1] +
                    (double)T[r * 4 + 2] * q->n_cad[2];
        residual = nc[0] * (pc[0] - q->q_cam[0]) +
                   nc[1] * (pc[1] - q->q_cam[1]) +
                   nc[2] * (pc[2] - q->q_cam[2]);
        /* Required point-to-plane left-update Jacobian [n, p x n]. */
        cross[0] = pc[1] * nc[2] - pc[2] * nc[1];
        cross[1] = pc[2] * nc[0] - pc[0] * nc[2];
        cross[2] = pc[0] * nc[1] - pc[1] * nc[0];
        for (r = 0; r < 3; ++r) {
            J[r] = nc[r];
            J[r + 3] = cross[r];
        }
        base_w = p->icp_weight * q->weight *
                 robust_weight(residual, p->icp_huber_m);
        if (base_w <= 0.0) continue;
        accumulate(H, g, J, residual, base_w);
        ++*used_i;
        ++total;
    }
    return total;
}

static void compose_left(const float A[16], const float B[16], float out[16]) {
    float tmp[16];
    int r, c, k;
    for (r = 0; r < 3; ++r) {
        for (c = 0; c < 3; ++c) {
            double s = 0.0;
            for (k = 0; k < 3; ++k) s += A[r * 4 + k] * B[k * 4 + c];
            tmp[r * 4 + c] = (float)s;
        }
        {
            double s = A[r * 4 + 3];
            for (k = 0; k < 3; ++k) s += A[r * 4 + k] * B[k * 4 + 3];
            tmp[r * 4 + 3] = (float)s;
        }
    }
    tmp[12] = 0.0f; tmp[13] = 0.0f; tmp[14] = 0.0f; tmp[15] = 1.0f;
    memcpy(out, tmp, sizeof(tmp));
}

static void clamp_vector(double v[3], double maximum) {
    double n = sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
    if (n > maximum) {
        double scale = maximum / n;
        v[0] *= scale; v[1] *= scale; v[2] *= scale;
    }
}

static void compute_metrics(const float T[16], const mlk_track_gn_params *p,
                            const mlk_edge_corr *edges, int ne,
                            const mlk_icp_corr *icps, int ni,
                            mlk_track_gn_result *out) {
    double e2 = 0.0, i2 = 0.0;
    int ec = 0, ic = 0, ein = 0, iin = 0, k, r;
    for (k = 0; k < ne; ++k) {
        const mlk_edge_corr *e = &edges[k];
        double pc[3], z, res;
        if (!(e->weight > 0.0f)) continue;
        pose_point(T, e->p_cad, pc);
        z = pc[2];
        if (!(z > 0.02)) continue;
        res = e->n_2d[0] * (p->K.fx * pc[0] / z + p->K.cx - e->u_obs[0]) +
              e->n_2d[1] * (p->K.fy * pc[1] / z + p->K.cy - e->u_obs[1]);
        e2 += res * res;
        ++ec;
        if (fabs(res) <= p->edge_huber_px) ++ein;
    }
    for (k = 0; k < ni; ++k) {
        const mlk_icp_corr *q = &icps[k];
        double pc[3], nc[3], res;
        if (!(q->weight > 0.0f) || p->icp_weight <= 0.0f) continue;
        pose_point(T, q->p_cad, pc);
        for (r = 0; r < 3; ++r)
            nc[r] = (double)T[r * 4] * q->n_cad[0] +
                    (double)T[r * 4 + 1] * q->n_cad[1] +
                    (double)T[r * 4 + 2] * q->n_cad[2];
        res = nc[0] * (pc[0] - q->q_cam[0]) +
              nc[1] * (pc[1] - q->q_cam[1]) +
              nc[2] * (pc[2] - q->q_cam[2]);
        i2 += res * res;
        ++ic;
        if (fabs(res) <= p->icp_huber_m) ++iin;
    }
    out->used_edge_count = ec;
    out->used_icp_count = ic;
    out->rms_edge_px = ec ? (float)sqrt(e2 / ec) : 0.0f;
    out->rms_icp_mm = ic ? (float)(1000.0 * sqrt(i2 / ic)) : 0.0f;
    out->edge_inlier_fraction = ec ? (float)ein / ec : 0.0f;
    out->icp_inlier_fraction = ic ? (float)iin / ic : 0.0f;
}

mlk_status mlk_track_gn_step(const float init_pose[16],
                             const mlk_track_gn_params *params,
                             const mlk_edge_corr *edges, int edge_count,
                             const mlk_icp_corr *icps, int icp_count,
                             mlk_track_gn_result *out_result) {
    float T[16];
    int iter, i;
    if (init_pose == NULL || params == NULL || out_result == NULL ||
        (edge_count > 0 && edges == NULL) || (icp_count > 0 && icps == NULL) ||
        edge_count < 0 || icp_count < 0 ||
        params->struct_size != sizeof(*params) ||
        out_result->struct_size != sizeof(*out_result) ||
        !finite_array(init_pose, 16) || !isfinite(params->K.fx) ||
        !isfinite(params->K.fy) || !isfinite(params->K.cx) ||
        !isfinite(params->K.cy) || !(params->K.fx > 0.0f) ||
        !(params->K.fy > 0.0f) || params->max_iters <= 0 ||
        params->max_iters > 1000 || !(params->edge_huber_px > 0.0f) ||
        !(params->icp_huber_m > 0.0f) || params->icp_weight < 0.0f ||
        params->damping < 0.0f || !(params->max_step_m > 0.0f) ||
        !(params->max_step_rad > 0.0f) ||
        !isfinite(params->edge_huber_px) || !isfinite(params->icp_huber_m) ||
        !isfinite(params->icp_weight) || !isfinite(params->damping) ||
        !isfinite(params->max_step_m) || !isfinite(params->max_step_rad)) {
        return MLK_ERR_INVALID_ARG;
    }
    memcpy(T, init_pose, sizeof(T));
    out_result->iters_run = 0;
    for (iter = 0; iter < params->max_iters; ++iter) {
        double H[36], g[6], delta[6] = {0.0};
        double max_diag = 0.0, trans[3], rot[3], xi[6], dT[16];
        float dTf[16], next[16];
        int ue, ui, count, ok;
        count = build_system(T, params, edges, edge_count, icps, icp_count,
                             H, g, &ue, &ui);
        if (count < 6) return MLK_ERR_INVALID_ARG;
        for (i = 0; i < 6; ++i)
            if (H[i * 6 + i] > max_diag) max_diag = H[i * 6 + i];
        for (i = 0; i < 6; ++i) {
            double diag = H[i * 6 + i];
            if (diag < max_diag * 1e-8) diag = max_diag * 1e-8;
            H[i * 6 + i] += params->damping * diag;
        }
        ok = solve_cholesky(H, g, delta);
        if (!ok) ok = solve_ldlt(H, g, delta);
        if (!ok) return MLK_ERR_INVALID_ARG;
        for (i = 0; i < 3; ++i) {
            trans[i] = delta[i];
            rot[i] = delta[i + 3];
        }
        clamp_vector(trans, params->max_step_m);
        clamp_vector(rot, params->max_step_rad);
        for (i = 0; i < 3; ++i) {
            xi[i] = trans[i];
            xi[i + 3] = rot[i];
        }
        exp_d(xi, dT);
        for (i = 0; i < 16; ++i) dTf[i] = (float)dT[i];
        compose_left(dTf, T, next);
        memcpy(T, next, sizeof(T));
        out_result->iters_run = iter + 1;
        if (sqrt(trans[0] * trans[0] + trans[1] * trans[1] +
                 trans[2] * trans[2]) < 1e-7 &&
            sqrt(rot[0] * rot[0] + rot[1] * rot[1] + rot[2] * rot[2]) <
                1e-7) {
            break;
        }
    }
    memcpy(out_result->out_pose, T, sizeof(T));
    compute_metrics(T, params, edges, edge_count, icps, icp_count, out_result);
    return MLK_OK;
}
