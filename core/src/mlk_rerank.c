/* Asymmetric free-space + silhouette-edge re-ranking and the
 * tracker-handoff confidence gate. See meshlock.h. */
#include "meshlock.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

static int fg_at(const float *crop, size_t plane, float radius, float tz,
                 size_t idx) {
    float zn = crop[5 * plane + idx];
    float z = zn * radius + tz;
    return (crop[3 * plane + idx] != 0.0f || crop[4 * plane + idx] != 0.0f ||
            zn != 0.0f) && z > 0.01f;
}

/* Edge-replicated 3x3 Sobel magnitude of observed luma at (xx, yy). */
static float sobel_luma_at(const float *oin, int S, size_t plane,
                           int xx, int yy) {
    float g[9];
    int gi = 0, dx, dy;
    float gx, gy;
    for (dy = -1; dy <= 1; dy++) {
        int cy = yy + dy;
        if (cy < 0) cy = 0;
        if (cy > S - 1) cy = S - 1;
        for (dx = -1; dx <= 1; dx++) {
            int cx = xx + dx;
            size_t cidx;
            if (cx < 0) cx = 0;
            if (cx > S - 1) cx = S - 1;
            cidx = (size_t)cy * (size_t)S + (size_t)cx;
            g[gi++] = 0.299f * oin[0 * plane + cidx] +
                      0.587f * oin[1 * plane + cidx] +
                      0.114f * oin[2 * plane + cidx];
        }
    }
    gx = (-g[0] - 2.0f * g[3] - g[6] + g[2] + 2.0f * g[5] + g[8]) * 0.125f;
    gy = (-g[0] - 2.0f * g[1] - g[2] + g[6] + 2.0f * g[7] + g[8]) * 0.125f;
    return sqrtf(gx * gx + gy * gy);
}

mlk_status mlk_rerank_components(const float *render_input,
                                 const float *obs_input, const float *poses,
                                 int batch, float mesh_diameter,
                                 mlk_rerank_scores *out_comps) {
    const int S = MLK_CROP_SIZE;
    const size_t plane = (size_t)S * (size_t)S;
    float radius;
    int b, x, y;
    if (!render_input || !obs_input || !poses || !out_comps || batch < 1 ||
        !(mesh_diameter > 0.0f)) {
        return MLK_ERR_INVALID_ARG;
    }
    radius = mesh_diameter * 0.5f;

    for (b = 0; b < batch; b++) {
        const float *rin = render_input + (size_t)b * 6 * plane;
        const float *oin = obs_input + (size_t)b * 6 * plane;
        float tz = poses[(size_t)b * 16 + 11];
        mlk_rerank_scores comp;
        int n_fg = 0, n_both = 0, n_inl = 0, n_viol = 0, n_occ = 0;
        memset(&comp, 0, sizeof(comp));
        comp.tz = tz;

        for (y = 0; y < S; y++) {
            for (x = 0; x < S; x++) {
                size_t idx = (size_t)y * (size_t)S + (size_t)x;
                float zr, zo;
                int valid;
                if (!fg_at(rin, plane, radius, tz, idx)) continue;
                n_fg++;
                zr = rin[5 * plane + idx] * radius + tz;
                zo = oin[5 * plane + idx] * radius + tz;
                valid = (oin[3 * plane + idx] != 0.0f || oin[4 * plane + idx] != 0.0f ||
                         oin[5 * plane + idx] != 0.0f) && zo >= 0.06f && zo < 4.5f;
                if (!valid) continue;
                n_both++;
                {
                    float dz = zo - zr;
                    if (fabsf(dz) <= 0.012f) n_inl++;
                    if (dz > 0.020f) n_viol++;
                    if (dz < -0.015f) n_occ++;
                }
            }
        }
        comp.fg_count = n_fg;
        comp.valid_count = n_both;
        if (n_fg < 50 || n_both < 20) {
            out_comps[b] = comp; /* zeroed scores, exactly like the bench */
            continue;
        }
        comp.inlier_fraction = (float)n_inl / (float)n_both;
        comp.violation_fraction = (float)n_viol / (float)n_both;
        comp.occluded_fraction = (float)n_occ / (float)n_both;
        comp.depth_score = comp.inlier_fraction - 1.6f * comp.violation_fraction;
        comp.valid_fraction = (float)n_both / (float)n_fg;

        /* Visible silhouette pixels: fg with a non-fg 4-neighbour (image
         * border counts as outside), minus occluded ones (dz < -15 mm).
         * Luma + 3x3 edge-replicated Sobel are computed lazily here. */
        {
            static const int DX[4] = {1, -1, 0, 0};
            static const int DY[4] = {0, 0, 1, -1};
            int n_edge = 0;
            double edge_sum = 0.0;
            int xx, yy, k;
            for (yy = 0; yy < S; yy++) {
                for (xx = 0; xx < S; xx++) {
                    size_t idx = (size_t)yy * (size_t)S + (size_t)xx;
                    int boundary = 0;
                    float zr, zo, dz;
                    int occluded;
                    if (!fg_at(rin, plane, radius, tz, idx)) continue;
                    for (k = 0; k < 4; k++) {
                        int nx = xx + DX[k], ny = yy + DY[k];
                        if (nx < 0 || ny < 0 || nx >= S || ny >= S) { boundary = 1; break; }
                        if (!fg_at(rin, plane, radius, tz,
                                   (size_t)ny * (size_t)S + (size_t)nx)) { boundary = 1; break; }
                    }
                    if (!boundary) continue;
                    zr = rin[5 * plane + idx] * radius + tz;
                    zo = oin[5 * plane + idx] * radius + tz;
                    dz = zo - zr;
                    occluded = (oin[3 * plane + idx] != 0.0f || oin[4 * plane + idx] != 0.0f ||
                                oin[5 * plane + idx] != 0.0f) && zo >= 0.06f && zo < 4.5f &&
                               dz < -0.015f;
                    if (occluded) continue;
                    n_edge++;
                    edge_sum += tanh((double)sobel_luma_at(oin, S, plane, xx, yy) * 3.0);
                }
            }
            comp.edge_count = n_edge;
            comp.edge_score = n_edge >= 12 ? (float)(edge_sum / (double)n_edge) : 0.0f;
        }
        out_comps[b] = comp;
    }

    return MLK_OK;
}

/* Population z-score with a std floor (bench _zscore_floor). */
static void zscore_floor(const double *xs, int n, double floor_std, double *out) {
    double mean = 0.0, var = 0.0, denom;
    int i;
    for (i = 0; i < n; i++) mean += xs[i];
    mean /= (double)n;
    for (i = 0; i < n; i++) var += (xs[i] - mean) * (xs[i] - mean);
    var /= (double)n;
    denom = sqrt(var);
    if (denom < floor_std) denom = floor_std;
    for (i = 0; i < n; i++) out[i] = (xs[i] - mean) / denom;
}

static int cmp_double(const void *a, const void *b) {
    double da = *(const double *)a, db = *(const double *)b;
    int na = isnan(da), nb = isnan(db);
    if (na || nb) return na - nb;
    if (da < db) return -1;
    if (da > db) return 1;
    return 0;
}

static double clipd(double x, double lo, double hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}

static int all_finite(const float *v, int n) {
    int i;
    for (i = 0; i < n; i++) {
        if (!isfinite(v[i])) return 0;
    }
    return 1;
}

mlk_status mlk_rerank_fuse(const float *logits, const mlk_rerank_scores *comps,
                           int count, float w_depth, float w_edge,
                           float *out_fused, float *out_gate) {
    double *zl, *zd, *ze, *tmp;
    double med_z, mean_valid = 0.0, gate;
    int i;
    if (!logits || !comps || !out_fused || count < 1) return MLK_ERR_INVALID_ARG;
    if (!isfinite(w_depth) || !isfinite(w_edge) || !all_finite(logits, count)) {
        return MLK_ERR_INVALID_ARG;
    }
    for (i = 0; i < count; i++) {
        if (!isfinite(comps[i].depth_score) || !isfinite(comps[i].edge_score) ||
            !isfinite(comps[i].valid_fraction) || !isfinite(comps[i].tz)) {
            return MLK_ERR_INVALID_ARG;
        }
    }
    zl = (double *)malloc((size_t)count * sizeof(double));
    zd = (double *)malloc((size_t)count * sizeof(double));
    ze = (double *)malloc((size_t)count * sizeof(double));
    tmp = (double *)malloc((size_t)count * sizeof(double));
    if (!zl || !zd || !ze || !tmp) {
        free(zl); free(zd); free(ze); free(tmp);
        return MLK_ERR_NO_MEMORY;
    }
    for (i = 0; i < count; i++) {
        zl[i] = (double)logits[i];
        zd[i] = (double)comps[i].depth_score;
        ze[i] = (double)comps[i].edge_score;
        tmp[i] = (double)comps[i].tz;
        mean_valid += (double)comps[i].valid_fraction;
    }
    mean_valid /= (double)count;
    qsort(tmp, (size_t)count, sizeof(double), cmp_double);
    med_z = (count % 2 == 0)
                ? (tmp[count / 2 - 1] + tmp[count / 2]) * 0.5
                : tmp[count / 2];
    gate = clipd((1.05 - med_z) / 0.65, 0.15, 1.0) *
           clipd(mean_valid * 1.6, 0.25, 1.0);
    /* Reuse tmp as scratch input copies for the three z-scores. */
    memcpy(tmp, zl, (size_t)count * sizeof(double));
    zscore_floor(tmp, count, 0.5, zl);
    memcpy(tmp, zd, (size_t)count * sizeof(double));
    zscore_floor(tmp, count, 0.05, zd);
    memcpy(tmp, ze, (size_t)count * sizeof(double));
    zscore_floor(tmp, count, 0.04, ze);
    for (i = 0; i < count; i++) {
        out_fused[i] = (float)(zl[i] + (double)w_depth * gate * zd[i] +
                               (double)w_edge * gate * ze[i]);
    }
    if (out_gate) *out_gate = (float)gate;
    free(zl); free(zd); free(ze); free(tmp);
    return MLK_OK;
}

mlk_lock_grade mlk_evaluate_lock_grade(const mlk_lock_quality *q) {
    float far_relax, max_reject_viol, max_ready_viol, min_ready_inlier;
    const float min_ready_edge = 0.12f;
    int burst_stable, depth_ok, edge_ok;
    if (!q || q->struct_size != sizeof(*q)) return MLK_LOCK_REJECTED;
    if (!isfinite(q->scorenet_logit) || !isfinite(q->dino_peak_score) ||
        !isfinite(q->visible_inlier_fraction) ||
        !isfinite(q->free_space_violation_fraction) ||
        !isfinite(q->visible_edge_score) ||
        !isfinite(q->valid_depth_fraction) ||
        !isfinite(q->distance_meters) ||
        !isfinite(q->burst_max_jitter_mm)) {
        return MLK_LOCK_REJECTED;
    }
    far_relax = q->distance_meters > 0.75f ? 0.08f : 0.0f;
    max_reject_viol = 0.32f + far_relax;
    max_ready_viol = 0.16f + far_relax;
    min_ready_inlier = 0.60f - far_relax * 1.5f;

    if (q->valid_depth_fraction >= 0.20f) {
        if (q->free_space_violation_fraction > max_reject_viol) {
            return MLK_LOCK_REJECTED;
        }
        if (q->visible_inlier_fraction < 0.16f) {
            return MLK_LOCK_REJECTED;
        }
        /* OOD positive ScoreNet mismatch (> 6.0) paired with any failed Ready
         * physics gate (beyond the 1% borderline violation slack). */
        if (q->scorenet_logit > 6.0f &&
            (q->visible_inlier_fraction < 0.55f ||
             q->free_space_violation_fraction > max_ready_viol + 0.010f ||
             q->visible_edge_score < min_ready_edge)) {
            return MLK_LOCK_REJECTED;
        }
        /* Multi-cue weak geometry: low LiDAR inliers paired with weak edges,
         * elevated free-space violation, or non-negative neural score. */
        if (q->visible_inlier_fraction < 0.38f &&
            (q->visible_edge_score < 0.10f ||
             q->free_space_violation_fraction > 0.20f + far_relax ||
             q->scorenet_logit > 0.0f)) {
            return MLK_LOCK_REJECTED;
        }
        /* Positive neural mismatch with sub-marginal surface support (< 0.45 near,
         * < 0.37 far) indicates a wrong-CAD partial surface overlap. */
        if (q->visible_inlier_fraction < (0.45f - far_relax) &&
            q->scorenet_logit > 0.0f) {
            return MLK_LOCK_REJECTED;
        }
    }
    burst_stable = (q->burst_total_frames == 0) ||
                   (q->burst_accepted_frames >= 2 && q->burst_max_jitter_mm <= 16.0f) ||
                   (q->burst_total_frames < 3 && q->burst_accepted_frames >= 1);
    depth_ok = q->valid_depth_fraction >= 0.15f &&
               q->free_space_violation_fraction <= max_ready_viol &&
               q->visible_inlier_fraction >= min_ready_inlier;
    edge_ok = q->visible_edge_score >= min_ready_edge;
    if (depth_ok && edge_ok && burst_stable) return MLK_LOCK_TRACKER_READY;
    return MLK_LOCK_MARGINAL;
}
