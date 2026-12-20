/* Software triangle rasterizer + crop packing. See meshlock.h.
 * The rasterizer is a clean port of virtual_bench/fast_rasterizer.c with
 * argument validation and face-index bounds checks added; the per-pixel
 * math is unchanged. */
#include "meshlock.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

static int finite_floats(const float *v, int n) {
    int i;
    for (i = 0; i < n; i++) {
        if (!isfinite(v[i])) return 0;
    }
    return 1;
}

/* Cast after clamping to an inclusive int range; non-finite input maps to lo. */
static int safe_floor_int(float x, int lo, int hi) {
    if (!isfinite(x) || x <= (float)lo) return lo;
    if (x >= (float)hi) return hi;
    return (int)floorf(x);
}

static int safe_ceil_int(float x, int lo, int hi) {
    if (!isfinite(x) || x <= (float)lo) return lo;
    if (x >= (float)hi) return hi;
    return (int)ceilf(x);
}

mlk_status mlk_rasterize_batch(const mlk_mesh_view *mesh, int batch,
                               const float *poses, const mlk_intrinsics *K,
                               const float *render_bboxes, int out_h, int out_w,
                               int use_light, float *out_color, float *out_xyz) {
    float *pts_cam, *scr, *diff_v, *zbuf;
    size_t pix_count;
    int n_verts, n_faces, b;
    const float w_amb = 0.8f, w_diff = 0.5f;

    if (!mesh || !poses || !K || !render_bboxes || !out_color || !out_xyz ||
        mesh->struct_size != sizeof(*mesh) ||
        batch < 1 || out_h < 1 || out_w < 1 ||
        mesh->vertex_count < 1 || mesh->face_count < 0 || !mesh->vertices ||
        !mesh->normals || !mesh->colors || (mesh->face_count > 0 && !mesh->faces)) {
        return MLK_ERR_INVALID_ARG;
    }
    for (b = 0; b < batch; b++) {
        if (!finite_floats(poses + (size_t)b * 16, 12) ||
            !finite_floats(render_bboxes + (size_t)b * 4, 4)) {
            return MLK_ERR_INVALID_ARG;
        }
    }
    n_verts = mesh->vertex_count;
    n_faces = mesh->face_count;
    pix_count = (size_t)out_h * (size_t)out_w;

    pts_cam = (float *)malloc((size_t)n_verts * 3 * sizeof(float));
    scr = (float *)malloc((size_t)n_verts * 2 * sizeof(float));
    diff_v = (float *)malloc((size_t)n_verts * sizeof(float));
    zbuf = (float *)malloc(pix_count * sizeof(float));
    if (!pts_cam || !scr || !diff_v || !zbuf) {
        free(pts_cam); free(scr); free(diff_v); free(zbuf);
        return MLK_ERR_NO_MEMORY;
    }

    for (b = 0; b < batch; b++) {
        const float *P = poses + (size_t)b * 16;
        float r00 = P[0], r01 = P[1], r02 = P[2], tx = P[3];
        float r10 = P[4], r11 = P[5], r12 = P[6], ty = P[7];
        float r20 = P[8], r21 = P[9], r22 = P[10], tz = P[11];
        float l = render_bboxes[(size_t)b * 4 + 0];
        float tp = render_bboxes[(size_t)b * 4 + 1];
        float r = render_bboxes[(size_t)b * 4 + 2];
        float bt = render_bboxes[(size_t)b * 4 + 3];
        float inv_w = (r - l) > 1e-6f ? ((float)out_w / (r - l)) : 0.0f;
        float inv_h = (bt - tp) > 1e-6f ? ((float)out_h / (bt - tp)) : 0.0f;
        float *col_b = out_color + (size_t)b * pix_count * 3;
        float *xyz_b = out_xyz + (size_t)b * pix_count * 3;
        size_t p;
        int v, f;
        memset(col_b, 0, pix_count * 3 * sizeof(float));
        memset(xyz_b, 0, pix_count * 3 * sizeof(float));
        for (p = 0; p < pix_count; p++) zbuf[p] = 1e30f;

        if (tz <= 0.02f || tz > 20.0f) {
            continue;
        }

        for (v = 0; v < n_verts; v++) {
            float vx = mesh->vertices[v * 3 + 0];
            float vy = mesh->vertices[v * 3 + 1];
            float vz = mesh->vertices[v * 3 + 2];
            float px = r00 * vx + r01 * vy + r02 * vz + tx;
            float py = r10 * vx + r11 * vy + r12 * vz + ty;
            float pz = r20 * vx + r21 * vy + r22 * vz + tz;
            float zsafe, u, vv;
            pts_cam[v * 3 + 0] = px;
            pts_cam[v * 3 + 1] = py;
            pts_cam[v * 3 + 2] = pz;
            zsafe = pz > 1e-5f ? pz : 1e-5f;
            u = K->fx * px / zsafe + K->cx;
            vv = K->fy * py / zsafe + K->cy;
            scr[v * 2 + 0] = (u - l) * inv_w;
            scr[v * 2 + 1] = (vv - tp) * inv_h;
            if (use_light) {
                float nx = mesh->normals[v * 3 + 0];
                float ny = mesh->normals[v * 3 + 1];
                float nz = mesh->normals[v * 3 + 2];
                float cnx = r00 * nx + r01 * ny + r02 * nz;
                float cny = r10 * nx + r11 * ny + r12 * nz;
                float cnz = r20 * nx + r21 * ny + r22 * nz;
                float ln = sqrtf(cnx * cnx + cny * cny + cnz * cnz);
                float d = (ln > 1e-6f) ? (-cnz / ln) : 0.0f;
                diff_v[v] = d > 0.0f ? (d < 1.0f ? d : 1.0f) : 0.0f;
            } else {
                diff_v[v] = 0.0f;
            }
        }

        for (f = 0; f < n_faces; f++) {
            int i0 = mesh->faces[f * 3 + 0];
            int i1 = mesh->faces[f * 3 + 1];
            int i2 = mesh->faces[f * 3 + 2];
            float z0, z1, z2, x0, y0, x1, y1, x2, y2, area, inv_area;
            float fx_min, fx_max, fy_min, fy_max;
            int min_x, max_x, min_y, max_y, px, py;
            float iz0, iz1, iz2;
            if (i0 < 0 || i1 < 0 || i2 < 0 || i0 >= n_verts || i1 >= n_verts ||
                i2 >= n_verts) {
                continue;
            }
            z0 = pts_cam[i0 * 3 + 2]; z1 = pts_cam[i1 * 3 + 2]; z2 = pts_cam[i2 * 3 + 2];
            if (z0 <= 0.01f || z1 <= 0.01f || z2 <= 0.01f) continue;
            x0 = scr[i0 * 2 + 0]; y0 = scr[i0 * 2 + 1];
            x1 = scr[i1 * 2 + 0]; y1 = scr[i1 * 2 + 1];
            x2 = scr[i2 * 2 + 0]; y2 = scr[i2 * 2 + 1];
            area = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0);
            if (!isfinite(area) || fabsf(area) < 1e-7f) continue;
            inv_area = 1.0f / area;
            fx_min = fminf(x0, fminf(x1, x2));
            fx_max = fmaxf(x0, fmaxf(x1, x2));
            fy_min = fminf(y0, fminf(y1, y2));
            fy_max = fmaxf(y0, fmaxf(y1, y2));
            if (!isfinite(fx_min) || !isfinite(fx_max) ||
                !isfinite(fy_min) || !isfinite(fy_max)) {
                continue;
            }
            if (fx_max < 0.0f || fy_max < 0.0f || fx_min >= (float)out_w ||
                fy_min >= (float)out_h) {
                continue;
            }
            min_x = safe_floor_int(fx_min, 0, out_w - 1);
            max_x = safe_ceil_int(fx_max, 0, out_w - 1);
            min_y = safe_floor_int(fy_min, 0, out_h - 1);
            max_y = safe_ceil_int(fy_max, 0, out_h - 1);
            iz0 = 1.0f / z0; iz1 = 1.0f / z1; iz2 = 1.0f / z2;
            for (py = min_y; py <= max_y; py++) {
                float pcy = (float)py + 0.5f;
                for (px = min_x; px <= max_x; px++) {
                    float pcx = (float)px + 0.5f;
                    float w0 = ((x1 - pcx) * (y2 - pcy) - (x2 - pcx) * (y1 - pcy)) * inv_area;
                    float w1, w2, iz, z, a0, a1, a2, shade;
                    size_t idx;
                    int c;
                    if (w0 < 0.0f) continue;
                    w1 = ((x2 - pcx) * (y0 - pcy) - (x0 - pcx) * (y2 - pcy)) * inv_area;
                    if (w1 < 0.0f) continue;
                    w2 = 1.0f - w0 - w1;
                    if (w2 < 0.0f) continue;
                    iz = w0 * iz0 + w1 * iz1 + w2 * iz2;
                    z = 1.0f / iz;
                    idx = (size_t)py * (size_t)out_w + (size_t)px;
                    if (z >= zbuf[idx]) continue;
                    zbuf[idx] = z;
                    a0 = w0 * iz0 * z; a1 = w1 * iz1 * z; a2 = w2 * iz2 * z;
                    xyz_b[idx * 3 + 0] = a0 * pts_cam[i0 * 3 + 0] + a1 * pts_cam[i1 * 3 + 0] + a2 * pts_cam[i2 * 3 + 0];
                    xyz_b[idx * 3 + 1] = a0 * pts_cam[i0 * 3 + 1] + a1 * pts_cam[i1 * 3 + 1] + a2 * pts_cam[i2 * 3 + 1];
                    xyz_b[idx * 3 + 2] = z;
                    shade = use_light ? (w_amb + w_diff * (a0 * diff_v[i0] + a1 * diff_v[i1] + a2 * diff_v[i2])) : 1.0f;
                    for (c = 0; c < 3; c++) {
                        float col = (a0 * mesh->colors[i0 * 3 + c] + a1 * mesh->colors[i1 * 3 + c] +
                                     a2 * mesh->colors[i2 * 3 + c]) * shade;
                        col_b[idx * 3 + c] = col > 1.0f ? 1.0f : (col < 0.0f ? 0.0f : col);
                    }
                }
            }
        }
    }

    free(pts_cam); free(scr); free(diff_v); free(zbuf);
    return MLK_OK;
}

/* ---------------- crop packing (CONTRACT.md section 6) ---------------- */

static float pack_component(float v) {
    return fabsf(v) >= 2.0f ? 0.0f : v;
}

mlk_status mlk_pack_crop_pair(int batch, const float *rendered_color,
                              const float *rendered_xyz, const float *obs_rgb,
                              int obs_w, int obs_h, const float *obs_depth,
                              int depth_w, int depth_h, const float *poses,
                              const mlk_crop_window *windows,
                              const mlk_intrinsics *K, float mesh_diameter,
                              float z_invalid, float *out_render_input,
                              float *out_obs_input) {
    const int S = MLK_CROP_SIZE;
    const size_t plane = (size_t)S * (size_t)S;
    float inv_r, z_floor;
    int b, x, y, c;
    if (!rendered_color || !rendered_xyz || !obs_rgb || !obs_depth || !poses ||
        !windows || !K || !out_render_input || !out_obs_input || batch < 1 ||
        obs_w < 1 || obs_h < 1 || depth_w < 1 || depth_h < 1 ||
        !isfinite(mesh_diameter) || !(mesh_diameter > 0.0f) ||
        !isfinite(z_invalid) ||
        !isfinite(K->fx) || !isfinite(K->fy) ||
        !isfinite(K->cx) || !isfinite(K->cy) ||
        !(K->fx > 0.0f) || !(K->fy > 0.0f)) {
        return MLK_ERR_INVALID_ARG;
    }
    for (b = 0; b < batch; b++) {
        const mlk_crop_window *w = windows + b;
        if (!finite_floats(poses + (size_t)b * 16, 16) ||
            !isfinite(w->left) || !isfinite(w->top) ||
            !isfinite(w->right) || !isfinite(w->bottom) ||
            !finite_floats(w->render_bbox, 4)) {
            return MLK_ERR_INVALID_ARG;
        }
    }
    inv_r = 2.0f / mesh_diameter;
    z_floor = z_invalid > 0.06f ? z_invalid : 0.06f;

    for (b = 0; b < batch; b++) {
        const float *P = poses + (size_t)b * 16;
        float tx = P[3], ty = P[7], tz = P[11];
        const float *rc = rendered_color + (size_t)b * plane * 3;
        const float *rx = rendered_xyz + (size_t)b * plane * 3;
        float *rout = out_render_input + (size_t)b * 6 * plane;
        float *oout = out_obs_input + (size_t)b * 6 * plane;
        float left = windows[b].left, top = windows[b].top;
        float span_x = (windows[b].right - windows[b].left) / (float)S;
        float span_y = (windows[b].bottom - windows[b].top) / (float)S;

        for (y = 0; y < S; y++) {
            for (x = 0; x < S; x++) {
                size_t idx = (size_t)y * (size_t)S + (size_t)x;
                float raw_z = rx[idx * 3 + 2];
                float u, v;
                /* Rendered A: RGB verbatim; XYZ shifted/scaled + masked. */
                for (c = 0; c < 3; c++) rout[(size_t)c * plane + idx] = rc[idx * 3 + c];
                if (!isfinite(raw_z) || raw_z < z_invalid) {
                    rout[3 * plane + idx] = 0.0f;
                    rout[4 * plane + idx] = 0.0f;
                    rout[5 * plane + idx] = 0.0f;
                } else {
                    rout[3 * plane + idx] = pack_component((rx[idx * 3 + 0] - tx) * inv_r);
                    rout[4 * plane + idx] = pack_component((rx[idx * 3 + 1] - ty) * inv_r);
                    rout[5 * plane + idx] = pack_component((raw_z - tz) * inv_r);
                }
                /* Observed B (bench pack_crops sampling). */
                u = left + ((float)x + 0.5f) * span_x;
                v = top + ((float)y + 0.5f) * span_y;
                if (isfinite(u) && isfinite(v) &&
                    u >= 0.0f && u < (float)obs_w &&
                    v >= 0.0f && v < (float)obs_h) {
                    int iu = safe_floor_int(u, 0, obs_w - 1);
                    int iv = safe_floor_int(v, 0, obs_h - 1);
                    const float *px = obs_rgb + ((size_t)iv * (size_t)obs_w + (size_t)iu) * 3;
                    for (c = 0; c < 3; c++) oout[(size_t)c * plane + idx] = px[c];
                } else {
                    for (c = 0; c < 3; c++) oout[(size_t)c * plane + idx] = 0.0f;
                }
                oout[3 * plane + idx] = 0.0f;
                oout[4 * plane + idx] = 0.0f;
                oout[5 * plane + idx] = 0.0f;
                if (isfinite(u) && isfinite(v) &&
                    u >= 0.0f && u < (float)obs_w &&
                    v >= 0.0f && v < (float)obs_h) {
                    float duf = u * (float)depth_w / (float)obs_w;
                    float dvf = v * (float)depth_h / (float)obs_h;
                    if (isfinite(duf) && isfinite(dvf) &&
                        duf >= 0.0f && duf < (float)depth_w &&
                        dvf >= 0.0f && dvf < (float)depth_h) {
                        int du = safe_floor_int(duf, 0, depth_w - 1);
                        int dv = safe_floor_int(dvf, 0, depth_h - 1);
                        if (du >= 0 && du < depth_w && dv >= 0 && dv < depth_h) {
                            float z = obs_depth[(size_t)dv * (size_t)depth_w + (size_t)du];
                            if (isfinite(z) && z >= z_floor && z < 4.5f) {
                                float xyz_x = (u - K->cx) * z / K->fx;
                                float xyz_y = (v - K->cy) * z / K->fy;
                                oout[3 * plane + idx] = pack_component((xyz_x - tx) * inv_r);
                                oout[4 * plane + idx] = pack_component((xyz_y - ty) * inv_r);
                                oout[5 * plane + idx] = pack_component((z - tz) * inv_r);
                            }
                        }
                    }
                }
            }
        }
    }
    return MLK_OK;
}
