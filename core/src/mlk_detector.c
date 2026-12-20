/* DINOv2 heatmap seed detection + viewpoint voting. See meshlock.h.
 * Port of DINOv2CadDetector.detect (Swift) / bench detect_seeds_dinov2 in
 * its production configuration (contrastive heatmap, depth gate, tight
 * foreground p30 depth, gravity-filtered ray-occlusion shifts). The C
 * entry point takes a precomputed heatmap, so it covers what runs AFTER
 * the DINOv2 forward pass; display-rotation mapping stays with the host
 * (the heatmap grid is assumed aligned with the depth image). */
#include "meshlock.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

static int cmp_float(const void *a, const void *b) {
    float fa = *(const float *)a, fb = *(const float *)b;
    return (fa > fb) - (fa < fb);
}

static int valid_depth(float z, float lo, float hi) {
    return isfinite(z) && z > lo && z < hi;
}

/* Truncating float-to-int cast after checking finite and an inclusive range. */
static int safe_trunc_float(float x, int lo, int hi) {
    if (!isfinite(x) || x <= (float)lo) return lo;
    if (x >= (float)hi) return hi;
    return (int)x;
}

static int safe_lround_float(float x, int lo, int hi) {
    if (!isfinite(x) || x <= (float)lo) return lo;
    if (x >= (float)hi) return hi;
    return (int)lround((double)x);
}

/* Growable float-vector used for back-projected samples. */
typedef struct fvec {
    float *data;
    int count, capacity;
} fvec;

static int fvec_push(fvec *v, float x) {
    if (v->count == v->capacity) {
        int nc = v->capacity ? v->capacity * 2 : 1024;
        float *nd = (float *)realloc(v->data, (size_t)nc * sizeof(float));
        if (!nd) return 0;
        v->data = nd;
        v->capacity = nc;
    }
    v->data[v->count++] = x;
    return 1;
}

/* Partition only the part containing the requested rank. Depth samples
 * often repeat. Advancing both boundaries on ties guarantees progress,
 * and the scan budget bounds work before falling back to a normal sort. */
static float select_sample(float *v, int n, int k) {
    int lo = 0, hi = n - 1;
    size_t budget = 6 * (size_t)n;
    while (lo < hi) {
        int i = lo, j = hi;
        float pivot = v[k];
        size_t span = (size_t)(hi - lo + 1);
        if (span > budget) {
            qsort(v + lo, span, sizeof(float), cmp_float);
            break;
        }
        budget -= span;
        while (i <= j) {
            while (v[i] < pivot) ++i;
            while (v[j] > pivot) --j;
            if (i <= j) {
                float tmp = v[i];
                v[i++] = v[j];
                v[j--] = tmp;
            }
        }
        if (k <= j) hi = j;
        else if (k >= i) lo = i;
        else break;
    }
    return v[k];
}

static float trimmed_span(fvec samples, int lo, int hi) {
    float upper = select_sample(samples.data, samples.count, hi);
    return upper - select_sample(samples.data, hi, lo);
}

/* Only an unclipped, unoccluded primary peak can need this test. */
static int has_partial_extent(fvec xs, fvec ys, fvec zs, float diam) {
    int lo = (int)((float)zs.count * 0.05f);
    int hi = (int)((float)zs.count * 0.95f);
    float dx, dy, dz;
    if (hi >= zs.count) hi = zs.count - 1;
    dx = trimmed_span(xs, lo, hi);
    dy = trimmed_span(ys, lo, hi);
    dz = trimmed_span(zs, lo, hi);
    return sqrtf(dx * dx + dy * dy + dz * dz) < diam * 0.78f;
}

static void append_seed(float *out_seeds, int max_seeds, int *count,
                        float x, float y, float z) {
    if (*count >= max_seeds) return;
    out_seeds[(size_t)(*count) * 3 + 0] = x;
    out_seeds[(size_t)(*count) * 3 + 1] = y;
    out_seeds[(size_t)(*count) * 3 + 2] = z;
    (*count)++;
}

mlk_status mlk_detect_seeds_from_heatmap(
    const mlk_seed_detect_params *params, const float *heatmap,
    const float *depth, float *out_seeds, int *out_seed_count,
    float *out_peak_score, int *out_partial_or_clipped, uint8_t *out_hot_mask) {
    int grid, npatch, dW, dH, max_seeds, i, rank;
    float span_u, span_v, med_s, max_s, hot_thresh;
    float radius, diam;
    uint8_t *valid_patch = NULL, *used = NULL, *visited = NULL;
    float *scores = NULL;
    int *queue = NULL, *comp = NULL;
    int peaks[2], n_peaks = 0, n_seeds = 0, any_partial = 0;
    mlk_status status = MLK_OK;
    fvec xs = {NULL, 0, 0}, ys = {NULL, 0, 0}, zs = {NULL, 0, 0}, core_zs = {NULL, 0, 0};
    float up[3];
    int have_up;
    double up_len2;

    if (!params || !heatmap || !depth || !out_seeds || !out_seed_count) {
        return MLK_ERR_INVALID_ARG;
    }
    if (params->struct_size != sizeof(*params)) {
        return MLK_ERR_INVALID_ARG;
    }
    grid = params->grid;
    dW = params->depth_w;
    dH = params->depth_h;
    diam = params->mesh_diameter;
    if (grid < 2 || grid > 128 || dW < 8 || dH < 8 ||
        !isfinite(diam) || !(diam > 0.0f) ||
        !isfinite(params->K_depth.fx) || !isfinite(params->K_depth.fy) ||
        !isfinite(params->K_depth.cx) || !isfinite(params->K_depth.cy) ||
        !(params->K_depth.fx > 0.0f) || !(params->K_depth.fy > 0.0f) ||
        !isfinite(params->crop_u0) || !isfinite(params->crop_v0) ||
        !isfinite(params->crop_u1) || !isfinite(params->crop_v1) ||
        !(params->crop_u0 >= 0.0f && params->crop_u0 < params->crop_u1 &&
          params->crop_u1 <= 1.0f) ||
        !(params->crop_v0 >= 0.0f && params->crop_v0 < params->crop_v1 &&
          params->crop_v1 <= 1.0f)) {
        return MLK_ERR_INVALID_ARG;
    }
    npatch = grid * grid;
    max_seeds = params->max_seeds;
    if (max_seeds < 1) max_seeds = 1;
    if (max_seeds > 8) max_seeds = 8;
    span_u = params->crop_u1 - params->crop_u0;
    span_v = params->crop_v1 - params->crop_v0;
    radius = diam * 0.5f;
    *out_seed_count = 0;
    if (out_peak_score) *out_peak_score = 0.0f;
    if (out_partial_or_clipped) *out_partial_or_clipped = 0;
    if (out_hot_mask) memset(out_hot_mask, 0, (size_t)npatch);
    up[0] = params->gravity_up_cv[0];
    up[1] = params->gravity_up_cv[1];
    up[2] = params->gravity_up_cv[2];
    up_len2 = (double)up[0] * up[0] + (double)up[1] * up[1] + (double)up[2] * up[2];
    have_up = up_len2 > 0.25; /* |up| > 0.5, as in the references */
    if (have_up) {
        float inv = 1.0f / sqrtf((float)up_len2);
        up[0] *= inv; up[1] *= inv; up[2] *= inv;
    }

    valid_patch = (uint8_t *)malloc((size_t)npatch);
    used = (uint8_t *)malloc((size_t)npatch);
    visited = (uint8_t *)malloc((size_t)npatch);
    scores = (float *)malloc((size_t)npatch * sizeof(float));
    queue = (int *)malloc((size_t)npatch * sizeof(int));
    comp = (int *)malloc((size_t)npatch * sizeof(int));
    if (!valid_patch || !used || !visited || !scores || !queue || !comp) {
        status = MLK_ERR_NO_MEMORY;
        goto done;
    }

    /* Per-patch depth validity: >25% samples in (0.08, 2.2) m inside a
     * stride-2 window around the patch centre (Swift
     * computeDepthValidPatches). */
    for (i = 0; i < npatch; i++) {
        int py = i / grid, px = i % grid;
        float un = params->crop_u0 + ((float)px + 0.5f) / (float)grid * span_u;
        float vn = params->crop_v0 + ((float)py + 0.5f) / (float)grid * span_v;
        int su = safe_trunc_float(un * (float)(dW - 1), 0, dW - 1);
        int sv = safe_trunc_float(vn * (float)(dH - 1), 0, dH - 1);
        int rad_u = safe_trunc_float((float)dW * span_u / (float)grid * 0.45f,
                                     0, dW);
        int rad_v = safe_trunc_float((float)dH * span_v / (float)grid * 0.45f,
                                     0, dH);
        int u0, u1, v0, v1, ux, vy;
        size_t ok = 0, required;
        if (rad_u < 2) rad_u = 2;
        if (rad_v < 2) rad_v = 2;
        if (su < 0) su = 0;
        if (su > dW - 1) su = dW - 1;
        if (sv < 0) sv = 0;
        if (sv > dH - 1) sv = dH - 1;
        u0 = su - rad_u < 0 ? 0 : su - rad_u;
        u1 = su + rad_u > dW - 1 ? dW - 1 : su + rad_u;
        v0 = sv - rad_v < 0 ? 0 : sv - rad_v;
        v1 = sv + rad_v > dH - 1 ? dH - 1 : sv + rad_v;
        /* Strictly more than one quarter. Once a row crosses the
         * threshold, no later sample can change this patch's decision. */
        required = (size_t)((u1 - u0) / 2 + 1) * (size_t)((v1 - v0) / 2 + 1) / 4 + 1;
        for (vy = v0; vy <= v1 && ok < required; vy += 2) {
            for (ux = u0; ux <= u1; ux += 2) {
                if (valid_depth(depth[(size_t)vy * (size_t)dW + (size_t)ux], 0.08f, 2.2f)) ok++;
            }
        }
        valid_patch[i] = ok >= required;
    }

    /* Median / max over valid patches (fall back to all patches). */
    {
        int n = 0;
        for (i = 0; i < npatch; i++) if (valid_patch[i]) scores[n++] = heatmap[i];
        if (n == 0) {
            memcpy(scores, heatmap, (size_t)npatch * sizeof(float));
            n = npatch;
        }
        /* For an even count, the upper median partitions the array.
         * The maximum of its left partition is the lower median. */
        med_s = select_sample(scores, n, n / 2);
        max_s = med_s;
        for (i = n / 2 + 1; i < n; ++i) if (scores[i] > max_s) max_s = scores[i];
        if (n % 2 == 0) {
            float lower = scores[0];
            for (i = 1; i < n / 2; ++i) if (scores[i] > lower) lower = scores[i];
            med_s = (lower + med_s) * 0.5f;
        }
    }
    if (out_peak_score) *out_peak_score = max_s;
    hot_thresh = med_s + 0.55f * (max_s - med_s);

    /* Up to 2 peaks on valid patches with 7x7 suppression. */
    for (i = 0; i < npatch; i++) used[i] = valid_patch[i] ? 0 : 1;
    for (rank = 0; rank < 2; rank++) {
        int best = -1, py0, px0, dy, dx;
        float best_val = -9.0f;
        for (i = 0; i < npatch; i++) {
            if (!used[i] && heatmap[i] > best_val) { best_val = heatmap[i]; best = i; }
        }
        if (best < 0 || best_val <= -8.0f) break;
        if (n_peaks > 0 && (best_val - med_s) < 0.75f * (max_s - med_s)) break;
        peaks[n_peaks++] = best;
        py0 = best / grid; px0 = best % grid;
        for (dy = -3; dy <= 3; dy++) {
            for (dx = -3; dx <= 3; dx++) {
                int ny = py0 + dy, nx = px0 + dx;
                if (nx >= 0 && nx < grid && ny >= 0 && ny < grid) {
                    used[ny * grid + nx] = 1;
                }
            }
        }
    }

    for (rank = 0; rank < n_peaks; rank++) {
        int peak_idx = peaks[rank];
        float peak_val = heatmap[peak_idx];
        float thresh = hot_thresh;
        float core_thresh = med_s + 0.72f * (peak_val - med_s);
        int qh = 0, qt = 0, n_comp = 0, ci;
        double wu = 0.0, wv = 0.0, tw = 0.0;
        int min_su = dW, max_su = -1, min_sv = dH, max_sv = -1;
        float med_z, uc, vc;
        float surf[3], vdir[3], base[3];
        int touches_l, touches_r, touches_t, touches_b, clipped;

        if (rank > 0) {
            float t2 = med_s + 0.70f * (peak_val - med_s);
            if (t2 > thresh) thresh = t2;
        }
        /* 8-connected BFS over valid hot patches. */
        memset(visited, 0, (size_t)npatch);
        queue[qt++] = peak_idx;
        visited[peak_idx] = 1;
        while (qh < qt) {
            int cur = queue[qh++];
            int cy = cur / grid, cx = cur % grid, dy, dx;
            comp[n_comp++] = cur;
            for (dy = -1; dy <= 1; dy++) {
                for (dx = -1; dx <= 1; dx++) {
                    int ny, nx, ni;
                    if (dx == 0 && dy == 0) continue;
                    ny = cy + dy; nx = cx + dx;
                    if (nx < 0 || nx >= grid || ny < 0 || ny >= grid) continue;
                    ni = ny * grid + nx;
                    if (!visited[ni] && valid_patch[ni] && heatmap[ni] >= thresh) {
                        visited[ni] = 1;
                        queue[qt++] = ni;
                    }
                }
            }
        }
        xs.count = 0; ys.count = 0; zs.count = 0; core_zs.count = 0;
        for (ci = 0; ci < n_comp; ci++) {
            int pi = comp[ci];
            int py = pi / grid, px = pi % grid;
            float diff = heatmap[pi] - med_s;
            float wt;
            float suc, svc;
            int hsu, hsv, u0, u1, v0, v1, ux, vy, is_core;
            int suc_i, svc_i;
            if (diff < 0.01f) diff = 0.01f;
            wt = diff * diff; /* squared excess weight */
            suc = (params->crop_u0 + ((float)px + 0.5f) / (float)grid * span_u) * (float)(dW - 1);
            svc = (params->crop_v0 + ((float)py + 0.5f) / (float)grid * span_v) * (float)(dH - 1);
            wu += (double)suc * (double)wt;
            wv += (double)svc * (double)wt;
            tw += (double)wt;
            hsu = safe_trunc_float((float)dW * span_u / (float)grid * 0.42f, 0, dW);
            if (hsu < 2) hsu = 2;
            hsv = safe_trunc_float((float)dH * span_v / (float)grid * 0.42f, 0, dH);
            if (hsv < 2) hsv = 2;
            suc_i = safe_trunc_float(suc, 0, dW - 1);
            svc_i = safe_trunc_float(svc, 0, dH - 1);
            u0 = suc_i - hsu; if (u0 < 0) u0 = 0;
            u1 = suc_i + hsu; if (u1 > dW - 1) u1 = dW - 1;
            v0 = svc_i - hsv; if (v0 < 0) v0 = 0;
            v1 = svc_i + hsv; if (v1 > dH - 1) v1 = dH - 1;
            if (u0 < min_su) min_su = u0;
            if (u1 > max_su) max_su = u1;
            if (v0 < min_sv) min_sv = v0;
            if (v1 > max_sv) max_sv = v1;
            is_core = (pi == peak_idx) || (heatmap[pi] >= core_thresh);
            for (vy = v0; vy <= v1; vy += 2) {
                for (ux = u0; ux <= u1; ux += 2) {
                    float z = depth[(size_t)vy * (size_t)dW + (size_t)ux];
                    if (!valid_depth(z, 0.08f, 2.5f)) continue;
                    if (!fvec_push(&zs, z) ||
                        (rank == 0 &&
                         (!fvec_push(&xs, ((float)ux - params->K_depth.cx) * z / params->K_depth.fx) ||
                          !fvec_push(&ys, ((float)vy - params->K_depth.cy) * z / params->K_depth.fy)))) {
                        status = MLK_ERR_NO_MEMORY;
                        goto done;
                    }
                    if (is_core && !fvec_push(&core_zs, z)) {
                        status = MLK_ERR_NO_MEMORY;
                        goto done;
                    }
                }
            }
        }
        if (zs.count < 8 || tw <= 0.0) continue;
        if (rank == 0 && out_hot_mask) {
            int any_core = 0;
            for (ci = 0; ci < n_comp; ci++) {
                if (heatmap[comp[ci]] >= core_thresh) { out_hot_mask[comp[ci]] = 1; any_core = 1; }
            }
            if (!any_core) {
                for (ci = 0; ci < n_comp; ci++) out_hot_mask[comp[ci]] = 1;
            }
        }
        if (core_zs.count >= 6) {
            med_z = select_sample(core_zs.data, core_zs.count, (int)((float)core_zs.count * 0.30f));
        } else {
            med_z = select_sample(zs.data, zs.count, zs.count / 2);
        }
        uc = (float)(wu / tw);
        vc = (float)(wv / tw);
        surf[0] = (uc - params->K_depth.cx) * med_z / params->K_depth.fx;
        surf[1] = (vc - params->K_depth.cy) * med_z / params->K_depth.fy;
        surf[2] = med_z;
        {
            float n = sqrtf(surf[0] * surf[0] + surf[1] * surf[1] + surf[2] * surf[2]);
            if (n < 1e-9f) continue;
            vdir[0] = surf[0] / n; vdir[1] = surf[1] / n; vdir[2] = surf[2] / n;
        }
        base[0] = surf[0] + vdir[0] * (0.28f * radius);
        base[1] = surf[1] + vdir[1] * (0.28f * radius);
        base[2] = surf[2] + vdir[2] * (0.28f * radius);
        append_seed(out_seeds, max_seeds, &n_seeds, base[0], base[1], base[2]);

        if (rank != 0) continue;
        touches_l = min_su <= 6;
        touches_r = max_su >= dW - 7;
        touches_t = min_sv <= 6;
        touches_b = max_sv >= dH - 7;
        clipped = touches_l || touches_r || touches_t || touches_b;

        if (clipped) {
            float sx = 0.0f, sy = 0.0f, sl;
            any_partial = 1;
            if (touches_r && !touches_l) sx = 1.0f;
            else if (touches_l && !touches_r) sx = -1.0f;
            if (touches_b && !touches_t) sy = 1.0f;
            else if (touches_t && !touches_b) sy = -1.0f;
            sl = sqrtf(sx * sx + sy * sy);
            if (sl > 0.1f) {
                float dvec[3];
                dvec[0] = sx / sl; dvec[1] = sy / sl; dvec[2] = 0.0f;
                append_seed(out_seeds, max_seeds, &n_seeds,
                            base[0] + dvec[0] * 0.30f * diam + vdir[0] * 0.12f * radius,
                            base[1] + dvec[1] * 0.30f * diam + vdir[1] * 0.12f * radius,
                            base[2] + dvec[2] * 0.30f * diam + vdir[2] * 0.12f * radius);
                append_seed(out_seeds, max_seeds, &n_seeds,
                            base[0] + dvec[0] * 0.50f * diam + vdir[0] * 0.18f * radius,
                            base[1] + dvec[1] * 0.50f * diam + vdir[1] * 0.18f * radius,
                            base[2] + dvec[2] * 0.50f * diam + vdir[2] * 0.18f * radius);
            } else {
                append_seed(out_seeds, max_seeds, &n_seeds,
                            surf[0] + vdir[0] * 0.62f * radius,
                            surf[1] + vdir[1] * 0.62f * radius,
                            surf[2] + vdir[2] * 0.62f * radius);
            }
        } else {
            /* Gravity-filtered 3D ray-occlusion probes (Swift detect). */
            float mz = med_z > 0.12f ? med_z : 0.12f;
            float proj_ru = params->K_depth.fx * radius / mz;
            float proj_rv = params->K_depth.fy * radius / mz;
            float box_ru = (float)(max_su - min_su) * 0.55f;
            float box_rv = (float)(max_sv - min_sv) * 0.55f;
            double ox = 0.0, oy = 0.0, olen;
            int ang_i, mi;
            if (box_ru < proj_ru * 0.55f) box_ru = proj_ru * 0.55f;
            if (box_rv < proj_rv * 0.55f) box_rv = proj_rv * 0.55f;
            for (ang_i = 0; ang_i < 8; ang_i++) {
                double ang = (double)ang_i * (3.14159265358979323846 / 4.0);
                float dx = (float)cos(ang), dy = (float)sin(ang);
                for (mi = 0; mi < 2; mi++) {
                    float mult = mi == 0 ? 0.85f : 1.25f;
                    int pu = safe_lround_float(uc + dx * box_ru * mult, 0, dW - 1);
                    int pv = safe_lround_float(vc + dy * box_rv * mult, 0, dH - 1);
                    float vp[25];
                    int nv = 0, qx, qy;
                    float zp, dz;
                    if (pu < 2 || pu >= dW - 2 || pv < 2 || pv >= dH - 2) continue;
                    for (qy = pv - 2; qy <= pv + 2; qy++) {
                        for (qx = pu - 2; qx <= pu + 2; qx++) {
                            float z = depth[(size_t)qy * (size_t)dW + (size_t)qx];
                            if (valid_depth(z, 0.08f, 2.5f)) vp[nv++] = z;
                        }
                    }
                    if (nv < 4) continue;
                    zp = select_sample(vp, nv, (int)((float)nv * 0.30f));
                    dz = med_z - zp;
                    if (dz <= 0.008f) continue;
                    if (have_up) {
                        float p3d[3], dh;
                        p3d[0] = ((float)pu - params->K_depth.cx) * zp / params->K_depth.fx;
                        p3d[1] = ((float)pv - params->K_depth.cy) * zp / params->K_depth.fy;
                        p3d[2] = zp;
                        dh = (p3d[0] - surf[0]) * up[0] + (p3d[1] - surf[1]) * up[1] +
                             (p3d[2] - surf[2]) * up[2];
                        if (dh < -0.015f) continue; /* slanted desk/floor */
                    }
                    {
                        float w_occ = dz / 0.045f;
                        if (w_occ > 1.5f) w_occ = 1.5f;
                        ox += (double)dx * (double)w_occ;
                        oy += (double)dy * (double)w_occ;
                    }
                }
            }
            olen = sqrt(ox * ox + oy * oy);
            if (olen > 0.40) {
                float occ[3];
                any_partial = 1;
                occ[0] = (float)(ox / olen);
                occ[1] = (float)(oy / olen);
                occ[2] = 0.0f;
                if (have_up) {
                    float dot = occ[0] * up[0] + occ[1] * up[1] + occ[2] * up[2];
                    float hx = occ[0] - dot * up[0];
                    float hy = occ[1] - dot * up[1];
                    float hz = occ[2] - dot * up[2];
                    float hl = sqrtf(hx * hx + hy * hy + hz * hz);
                    if (hl > 0.3f) { occ[0] = hx / hl; occ[1] = hy / hl; occ[2] = hz / hl; }
                }
                append_seed(out_seeds, max_seeds, &n_seeds,
                            base[0] + occ[0] * 0.28f * diam,
                            base[1] + occ[1] * 0.28f * diam,
                            base[2] + occ[2] * 0.28f * diam);
                append_seed(out_seeds, max_seeds, &n_seeds,
                            base[0] + occ[0] * 0.46f * diam,
                            base[1] + occ[1] * 0.46f * diam,
                            base[2] + occ[2] * 0.46f * diam);
            } else if (med_z < 0.40f || has_partial_extent(xs, ys, zs, diam)) {
                any_partial = 1;
                append_seed(out_seeds, max_seeds, &n_seeds,
                            surf[0] + vdir[0] * 0.62f * radius,
                            surf[1] + vdir[1] * 0.62f * radius,
                            surf[2] + vdir[2] * 0.62f * radius);
            }
        }
    }

    *out_seed_count = n_seeds;
    if (out_partial_or_clipped) *out_partial_or_clipped = any_partial;

done:
    free(valid_patch); free(used); free(visited); free(scores);
    free(queue); free(comp);
    free(xs.data); free(ys.data); free(zs.data); free(core_zs.data);
    return status;
}

mlk_status mlk_vote_viewpoints(const float *sim_fg, int patch_count, int fg_count,
                               const int32_t *fg_view_ids, const uint8_t *hot_mask,
                               int num_views, int top_k, int32_t *out_view_ids,
                               float *out_votes, int *out_count) {
    double *votes;
    int *order;
    int p, m, i, n_out = 0;
    if (!sim_fg || !fg_view_ids || !hot_mask || !out_view_ids || !out_count ||
        patch_count < 1 || fg_count < 1 || num_views < 1) {
        return MLK_ERR_INVALID_ARG;
    }
    if (top_k < 1) top_k = 1;
    votes = (double *)calloc((size_t)num_views, sizeof(double));
    order = (int *)malloc((size_t)num_views * sizeof(int));
    if (!votes || !order) {
        free(votes); free(order);
        return MLK_ERR_NO_MEMORY;
    }
    for (p = 0; p < patch_count; p++) {
        float top_val[5];
        int top_idx[5];
        int k = fg_count < 5 ? fg_count : 5;
        int j;
        if (!hot_mask[p]) continue;
        for (j = 0; j < k; j++) { top_val[j] = -1.0f; top_idx[j] = -1; }
        for (m = 0; m < fg_count; m++) {
            float v = sim_fg[(size_t)p * (size_t)fg_count + (size_t)m];
            if (v > top_val[k - 1]) {
                int pos = k - 1;
                while (pos > 0 && v > top_val[pos - 1]) {
                    top_val[pos] = top_val[pos - 1];
                    top_idx[pos] = top_idx[pos - 1];
                    pos--;
                }
                top_val[pos] = v;
                top_idx[pos] = m;
            }
        }
        for (j = 0; j < k; j++) {
            int view;
            if (top_idx[j] < 0 || !(top_val[j] > 0.0f)) continue;
            view = fg_view_ids[top_idx[j]];
            if (view >= 0 && view < num_views) {
                votes[view] += (double)top_val[j] * (double)top_val[j];
            }
        }
    }
    for (i = 0; i < num_views; i++) order[i] = i;
    /* Insertion sort: votes descending, ties to the lower index (stable
     * because order[] starts ascending and comparisons are strict). */
    for (i = 1; i < num_views; i++) {
        int key = order[i], j = i - 1;
        while (j >= 0 && votes[order[j]] < votes[key]) {
            order[j + 1] = order[j];
            j--;
        }
        order[j + 1] = key;
    }
    for (i = 0; i < num_views && n_out < top_k; i++) {
        if (!(votes[order[i]] > 0.0)) break;
        out_view_ids[n_out] = order[i];
        if (out_votes) out_votes[n_out] = (float)votes[order[i]];
        n_out++;
    }
    *out_count = n_out;
    free(votes); free(order);
    return MLK_OK;
}
