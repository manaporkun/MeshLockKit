#include <metal_stdlib>
using namespace metal;

struct VertexIn {
    float3 position;
    float3 normal;
    float3 color;
};

struct RenderUniforms {
    float4x4 pose;      // T_cv_cam_from_centered_cad (OpenCV camera: +X right, +Y down, +Z forward)
    float3x3 K;         // Full-frame OpenCV intrinsics matching obsYTex resolution
    float4 cropBBox;    // (umin, vmin, umax, vmax) in obsYTex pixel coords
    float2 outSize;     // (160, 160)
    float zNear;        // 0.01
    float zFar;         // 10.0
};

struct PackUniforms {
    float4 cropBox;             // (left, top, right, bottom) in obsYTex pixel coords
    float3x3 K;                 // Full-frame OpenCV intrinsics matching obsYTex
    float4 poseTransAndInvRad;  // xyz = t_A (metres), w = 1 / (meshDiameter / 2)
    float zInvalidThreshold;    // 0.001 for RefineNet, 0.1 for ScoreNet
    uint outSize;               // 160
    uint batchIndex;            // 0 .. B-1
    uint obsWidth;
    uint obsHeight;
    uint depthWidth;
    uint depthHeight;
    uint searchOnly;
};

// Translation search reads a fixed 20 x 20 lattice from a 160 x 160 crop.
// Share the mapping between the sparse producer and all search consumers.
inline uint2 fp_search_pixel(uint2 sample) {
    return sample * 8 + 4;
}

struct VertexOut {
    float4 clipPos [[position]];
    float3 camXYZ;
    float3 shadedColor;
};

struct FragmentOut {
    float4 color [[color(0)]];
    float4 xyz   [[color(1)]];
};

// Exact GPU port of foundationpose_macport/mac_rasterizer.py
vertex VertexOut fp_crop_vertex(
    uint vid [[vertex_id]],
    constant VertexIn* vertices [[buffer(0)]],
    constant RenderUniforms& u [[buffer(1)]]
) {
    VertexIn v = vertices[vid];
    float4 pCam4 = u.pose * float4(v.position, 1.0);
    float3 pCam = pCam4.xyz;

    float3x3 R = float3x3(u.pose[0].xyz, u.pose[1].xyz, u.pose[2].xyz);
    float3 nCam = normalize(R * v.normal);

    float diffuse = clamp(-nCam.z, 0.0, 1.0);
    float3 shaded = clamp(v.color * (0.8 + 0.5 * diffuse), 0.0, 1.0);

    float umin = u.cropBBox.x;
    float vmin = u.cropBBox.y;
    float umax = u.cropBBox.z;
    float vmax = u.cropBBox.w;
    float cropW = max(umax - umin, 1e-4);
    float cropH = max(vmax - vmin, 1e-4);

    float z = pCam.z;
    float px_w = u.K[0][0] * pCam.x + u.K[2][0] * z;
    float py_w = u.K[1][1] * pCam.y + u.K[2][1] * z;

    float ndcX_w = 2.0 * (px_w - umin * z) / cropW - z;
    float ndcY_w = z - 2.0 * (py_w - vmin * z) / cropH;
    // The depth buffer interpolates z_clip / w in screen space. With w = z
    // this must be affine in 1/z so a tilted face occludes the right surface.
    float ndcZ_w = (z - u.zNear) * (u.zFar / (u.zFar - u.zNear));

    VertexOut out;
    out.clipPos = float4(ndcX_w, ndcY_w, ndcZ_w, z);
    out.camXYZ = pCam;
    out.shadedColor = shaded;
    return out;
}

fragment FragmentOut fp_crop_fragment(VertexOut in [[stage_in]]) {
    FragmentOut out;
    if (in.camXYZ.z <= 0.01) {
        discard_fragment();
    }
    out.color = float4(in.shadedColor, 1.0);
    out.xyz = float4(in.camXYZ, 1.0);
    return out;
}

// GPU compute kernel: packs both rendered (RGBA+XYZ) and observed (native ARKit YCbCr 420f + LiDAR Float32 depth)
// directly into contiguous CoreML NCHW float32 buffers `[B, 6, 160, 160]`.
// Eliminates all per-pixel CPU loops (~160x faster than Swift Debug loops).
kernel void fp_pack_crop_pair(
    texture2d<float, access::read>   renderColorTex [[texture(0)]],
    texture2d<float, access::read>   renderXyzTex   [[texture(1)]],
    texture2d<float, access::sample> obsYTex        [[texture(2)]],
    texture2d<float, access::sample> obsCbCrTex     [[texture(3)]],
    texture2d<float, access::read>   obsDepthTex    [[texture(4)]],
    device float*                    renderOut      [[buffer(0)]],
    device float*                    obsOut         [[buffer(1)]],
    constant PackUniforms&           u              [[buffer(2)]],
    uint2                            gid            [[thread_position_in_grid]]
) {
    if (u.searchOnly) gid = fp_search_pixel(gid);
    if (gid.x >= u.outSize || gid.y >= u.outSize) {
        return;
    }
    const uint plane = u.outSize * u.outSize;
    const uint base = u.batchIndex * 6 * plane;
    const uint idx = gid.y * u.outSize + gid.x;

    // 1. Rendered crop (A)
    float4 rc = renderColorTex.read(gid);
    float4 rx = renderXyzTex.read(gid);
    renderOut[base + 0 * plane + idx] = rc.r;
    renderOut[base + 1 * plane + idx] = rc.g;
    renderOut[base + 2 * plane + idx] = rc.b;
    if (rx.z < u.zInvalidThreshold) {
        renderOut[base + 3 * plane + idx] = 0.0;
        renderOut[base + 4 * plane + idx] = 0.0;
        renderOut[base + 5 * plane + idx] = 0.0;
    } else {
        float3 normA = (rx.xyz - u.poseTransAndInvRad.xyz) * u.poseTransAndInvRad.w;
        renderOut[base + 3 * plane + idx] = (fabs(normA.x) < 2.0) ? normA.x : 0.0;
        renderOut[base + 4 * plane + idx] = (fabs(normA.y) < 2.0) ? normA.y : 0.0;
        renderOut[base + 5 * plane + idx] = (fabs(normA.z) < 2.0) ? normA.z : 0.0;
    }

    // The search reprojects directly into the original sensor textures.
    if (u.searchOnly) return;

    // 2. Observed crop (B): bilinear YCbCr -> RGB, nearest-neighbor LiDAR depth -> XYZ
    float scaleX = (u.cropBox.z - u.cropBox.x) / float(u.outSize);
    float scaleY = (u.cropBox.w - u.cropBox.y) / float(u.outSize);
    float uPx = u.cropBox.x + (float(gid.x) + 0.5) * scaleX;
    float vPx = u.cropBox.y + (float(gid.y) + 0.5) * scaleY;

    float3 obsRGB = float3(0.0);
    if (uPx >= 0.0 && uPx < float(u.obsWidth) && vPx >= 0.0 && vPx < float(u.obsHeight)) {
        constexpr sampler linearClamp(coord::normalized, address::clamp_to_edge, filter::linear);
        float2 uvNorm = float2(uPx / float(u.obsWidth), vPx / float(u.obsHeight));
        float yv = obsYTex.sample(linearClamp, uvNorm).r;
        float2 cbcr = obsCbCrTex.sample(linearClamp, uvNorm).rg - float2(0.5, 0.5);
        // Full-range BT.601 YCbCr (ARKit 420f) -> RGB in [0, 1]
        obsRGB.r = clamp(yv + 1.402 * cbcr.y, 0.0, 1.0);
        obsRGB.g = clamp(yv - 0.344136 * cbcr.x - 0.714136 * cbcr.y, 0.0, 1.0);
        obsRGB.b = clamp(yv + 1.772 * cbcr.x, 0.0, 1.0);
    }
    obsOut[base + 0 * plane + idx] = obsRGB.r;
    obsOut[base + 1 * plane + idx] = obsRGB.g;
    obsOut[base + 2 * plane + idx] = obsRGB.b;

    int du = int(floor(uPx * float(u.depthWidth) / float(u.obsWidth)));
    int dv = int(floor(vPx * float(u.depthHeight) / float(u.obsHeight)));
    float3 normB = float3(0.0);
    if (du >= 0 && du < int(u.depthWidth) && dv >= 0 && dv < int(u.depthHeight)) {
        float z = obsDepthTex.read(uint2(du, dv)).r;
        if (isfinite(z) && z >= max(u.zInvalidThreshold, 0.06) && z < 4.5) {
            float fx = u.K[0][0];
            float fy = u.K[1][1];
            float cx = u.K[2][0];
            float cy = u.K[2][1];
            float3 xyz = float3((uPx - cx) * z / fx, (vPx - cy) * z / fy, z);
            float3 tn = (xyz - u.poseTransAndInvRad.xyz) * u.poseTransAndInvRad.w;
            normB.x = (fabs(tn.x) < 2.0) ? tn.x : 0.0;
            normB.y = (fabs(tn.y) < 2.0) ? tn.y : 0.0;
            normB.z = (fabs(tn.z) < 2.0) ? tn.z : 0.0;
        }
    }
    obsOut[base + 3 * plane + idx] = normB.x;
    obsOut[base + 4 * plane + idx] = normB.y;
    obsOut[base + 5 * plane + idx] = normB.z;
}

struct TiledRenderPackUniforms {
    float zInvalidThreshold;    // 0.001 for RefineNet, 0.1 for ScoreNet / Stage 0
    uint outSize;               // 160
    uint batchCount;            // 1 .. maxBatch
    uint tileCols;              // 4 for 4x4 tiled atlas
    uint searchOnly;            // 1 = sparse 20x20 search lattice, 0 = full outSize x outSize
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

// Render-only Stage 0 compute packer: reads each pose's tile (b % tileCols, b / tileCols)
// from the 4x4 color and XYZ atlases and packs only the 6 Float32 rendered channels into
// renderOut ([B, 6, outSize, outSize] NCHW). Never binds or writes observed textures/buffers.
kernel void fp_pack_render_batch_tiled(
    texture2d<float, access::read>   renderColorAtlas   [[texture(0)]],
    texture2d<float, access::read>   renderXyzAtlas     [[texture(1)]],
    device float*                    renderOut          [[buffer(0)]],
    constant TiledRenderPackUniforms& u                 [[buffer(1)]],
    constant float4*                 poseTransAndInvRad [[buffer(2)]],
    uint3                            gid                [[thread_position_in_grid]]
) {
    const uint b = gid.z;
    if (b >= u.batchCount) {
        return;
    }
    uint2 localCoord = gid.xy;
    if (u.searchOnly) {
        localCoord = fp_search_pixel(localCoord);
    }
    if (localCoord.x >= u.outSize || localCoord.y >= u.outSize) {
        return;
    }

    const uint tileCol = b % u.tileCols;
    const uint tileRow = b / u.tileCols;
    const uint2 atlasCoord = uint2(tileCol * u.outSize + localCoord.x,
                                   tileRow * u.outSize + localCoord.y);

    const uint plane = u.outSize * u.outSize;
    const uint base = b * 6 * plane;
    const uint idx = localCoord.y * u.outSize + localCoord.x;

    float4 rc = renderColorAtlas.read(atlasCoord);
    float4 rx = renderXyzAtlas.read(atlasCoord);
    renderOut[base + 0 * plane + idx] = rc.r;
    renderOut[base + 1 * plane + idx] = rc.g;
    renderOut[base + 2 * plane + idx] = rc.b;
    if (rx.z < u.zInvalidThreshold) {
        renderOut[base + 3 * plane + idx] = 0.0;
        renderOut[base + 4 * plane + idx] = 0.0;
        renderOut[base + 5 * plane + idx] = 0.0;
    } else {
        float4 transAndInvRad = poseTransAndInvRad[b];
        float3 normA = (rx.xyz - transAndInvRad.xyz) * transAndInvRad.w;
        renderOut[base + 3 * plane + idx] = (fabs(normA.x) < 2.0) ? normA.x : 0.0;
        renderOut[base + 4 * plane + idx] = (fabs(normA.y) < 2.0) ? normA.y : 0.0;
        renderOut[base + 5 * plane + idx] = (fabs(normA.z) < 2.0) ? normA.z : 0.0;
    }
}

struct DinoSampleUniforms {
    float4 cropRectDisplay; // (u0, v0, u1, v1) in normalized upright display coords [0, 1]
    uint outSize;           // 224
    uint rotation90CW;      // 0, 1 (portrait), 2 (landscape-left), 3 (portrait-upside-down)
    uint _pad0;
    uint _pad1;
};

// Sample native ARKit YCbCr 420f frame (full or zoomed crop) into an upright [1, 3, 224, 224] RGB float32 tensor for DINOv2.
kernel void fp_sample_rgb_224(
    texture2d<float, access::sample> obsYTex    [[texture(0)]],
    texture2d<float, access::sample> obsCbCrTex [[texture(1)]],
    device float*                    rgbOut     [[buffer(0)]],
    constant DinoSampleUniforms&     u          [[buffer(1)]],
    uint2                            gid        [[thread_position_in_grid]]
) {
    if (gid.x >= u.outSize || gid.y >= u.outSize) {
        return;
    }
    float fx = (float(gid.x) + 0.5) / float(u.outSize);
    float fy = (float(gid.y) + 0.5) / float(u.outSize);
    float dx = mix(u.cropRectDisplay.x, u.cropRectDisplay.z, fx);
    float dy = mix(u.cropRectDisplay.y, u.cropRectDisplay.w, fy);

    // Map upright display UV -> native landscape-right sensor UV
    float2 uvSensor;
    if (u.rotation90CW == 1) {
        // Portrait (display is sensor rotated 90 deg CW): sensor_u = dy, sensor_v = 1 - dx
        uvSensor = float2(dy, 1.0 - dx);
    } else if (u.rotation90CW == 2) {
        // Landscape-left (180 deg)
        uvSensor = float2(1.0 - dx, 1.0 - dy);
    } else if (u.rotation90CW == 3) {
        // Portrait upside-down (270 deg CW)
        uvSensor = float2(1.0 - dy, dx);
    } else {
        uvSensor = float2(dx, dy);
    }

    constexpr sampler linearClamp(coord::normalized, address::clamp_to_edge, filter::linear);
    float yv = obsYTex.sample(linearClamp, uvSensor).r;
    float2 cbcr = obsCbCrTex.sample(linearClamp, uvSensor).rg - float2(0.5, 0.5);
    float r = clamp(yv + 1.402 * cbcr.y, 0.0, 1.0);
    float g = clamp(yv - 0.344136 * cbcr.x - 0.714136 * cbcr.y, 0.0, 1.0);
    float b = clamp(yv + 1.772 * cbcr.x, 0.0, 1.0);

    const uint plane = u.outSize * u.outSize;
    const uint idx = gid.y * u.outSize + gid.x;
    rgbOut[0 * plane + idx] = r;
    rgbOut[1 * plane + idx] = g;
    rgbOut[2 * plane + idx] = b;
}

// Pack a 224x224 CAD template render over black (0.0) background + foreground mask [224*224].
// Black background pairs with DINOv2-Reg4 contrastive (fg - 0.75 * bg) scoring for clean CAD separation.
kernel void fp_pack_template_224(
    texture2d<float, access::read> renderColorTex [[texture(0)]],
    texture2d<float, access::read> renderXyzTex   [[texture(1)]],
    device float*                  rgbOut         [[buffer(0)]],
    device float*                  fgMaskOut      [[buffer(1)]],
    constant uint&                 outSize        [[buffer(2)]],
    uint2                          gid            [[thread_position_in_grid]]
) {
    if (gid.x >= outSize || gid.y >= outSize) {
        return;
    }
    const uint plane = outSize * outSize;
    const uint idx = gid.y * outSize + gid.x;
    float4 rc = renderColorTex.read(gid);
    float4 rx = renderXyzTex.read(gid);
    bool fg = (rx.z > 0.01);
    rgbOut[0 * plane + idx] = fg ? rc.r : 0.0;
    rgbOut[1 * plane + idx] = fg ? rc.g : 0.0;
    rgbOut[2 * plane + idx] = fg ? rc.b : 0.0;
    fgMaskOut[idx] = fg ? 1.0 : 0.0;
}

struct RerankUniforms {
    float4 cropBox; // (left, top, right, bottom) in obsYTex pixel coords
    uint batchIndex;
    uint outSize;   // 160
    float tz;       // candidate translation z (m)
    float radius;   // meshDiameter / 2 (m)
    uint obsWidth;
    uint obsHeight;
    uint depthWidth;
    uint depthHeight;
};

// Upgrade #1 re-ranker statistics over one packed 160x160 score crop pair.
// Physics per rendered CAD pixel: observed closer than CAD by >15 mm = occluder (free),
// within 12 mm = visible inlier, behind CAD by >20 mm = free-space violation.
// Visible (non-occluded) silhouette pixels accumulate orientation-weighted observed Sobel magnitude.
// Free-space violations are also tallied over eroded CAD interiors (1 px and 2 px rims excluded)
// so LiDAR depth bleed across thin/hollow silhouette edges is not counted as empty space.
// Output per candidate (12 uints): [nFg, nBoth, nInlier, nViol, nVisibleBoundary, edgeSum*1e4,
// nObservedForeground, nCoveredForeground, nInner2Valid, nInner2Viol, nInner1Valid, nInner1Viol].
kernel void fp_rerank_scores(
    device const float*              renderIn    [[buffer(0)]],
    device const float*              obsIn       [[buffer(1)]],
    device atomic_uint*              statsOut    [[buffer(2)]],
    constant RerankUniforms&         u           [[buffer(3)]],
    texture2d<float, access::read>   obsDepthTex [[texture(0)]],
    texture2d<float, access::read>   fgMaskTex   [[texture(1)]],
    uint2                     gid      [[thread_position_in_grid]],
    uint                      lane     [[thread_index_in_simdgroup]]
) {
    const uint S = u.outSize;
    const uint plane = S * S;
    const uint base = u.batchIndex * 6 * plane;
    bool inside = (gid.x < S && gid.y < S);
    uint idx = gid.y * S + gid.x;

    float rz = 0.0; bool fg = false; float oz = 0.0; bool valid = false;
    if (inside) {
        float3 rn = float3(renderIn[base + 3 * plane + idx], renderIn[base + 4 * plane + idx], renderIn[base + 5 * plane + idx]);
        rz = rn.z * u.radius + u.tz;
        fg = (rn.x != 0.0 || rn.y != 0.0 || rn.z != 0.0) && rz > 0.01;
        float3 on = float3(obsIn[base + 3 * plane + idx], obsIn[base + 4 * plane + idx], obsIn[base + 5 * plane + idx]);
        oz = on.z * u.radius + u.tz;
        valid = (on.x != 0.0 || on.y != 0.0 || on.z != 0.0) && oz >= 0.06 && oz < 4.5;
    }
    bool both = fg && valid;
    float dz = oz - rz;

    // Visible foreground support: fraction of the detector's segmented foreground pixels
    // inside this crop that the rendered CAD silhouette actually explains. A compact pose
    // tucked into part of the object leaves the rest of the foreground unexplained.
    uint cObsFg = 0u;
    uint cCoveredFg = 0u;
    if (inside && u.depthWidth > 1 && u.depthHeight > 1
        && fgMaskTex.get_width() == u.depthWidth && fgMaskTex.get_height() == u.depthHeight) {
        float cropW = max(u.cropBox.z - u.cropBox.x, 1.0);
        float cropH = max(u.cropBox.w - u.cropBox.y, 1.0);
        float uPx = u.cropBox.x + (float(gid.x) + 0.5) * (cropW / float(S));
        float vPx = u.cropBox.y + (float(gid.y) + 0.5) * (cropH / float(S));
        int du = int(floor(uPx * float(u.depthWidth) / float(u.obsWidth)));
        int dv = int(floor(vPx * float(u.depthHeight) / float(u.obsHeight)));
        if (du >= 0 && dv >= 0 && du < int(u.depthWidth) && dv < int(u.depthHeight)) {
            float maskValue = fgMaskTex.read(uint2(du, dv)).r;
            bool observedFg = maskValue > 0.25;
            cObsFg = observedFg ? 1u : 0u;
            cCoveredFg = (observedFg && fg) ? 1u : 0u;
        }
    }

    uint cFg = fg ? 1u : 0u;
    uint cBoth = both ? 1u : 0u;
    float farExtra = max(0.0, rz - 1.0);
    float inlTol = 0.012 + farExtra * 0.010;
    float violTol = 0.020 + farExtra * 0.015;
    uint cInl = (both && fabs(dz) <= inlTol) ? 1u : 0u;
    bool isViol = (both && dz > violTol);
    if (isViol && u.depthWidth > 1 && u.depthHeight > 1) {
        // 1-LiDAR-pixel silhouette edge-bleed filter:
        // ARKit's 256x192 smoothed LiDAR blends foreground and background across 1 LiDAR pixel
        // of a silhouette edge, causing thin/hollow parts to look like free-space violations even
        // at the exact ground-truth pose. Excuse a pixel ONLY when BOTH:
        //  (1) a rendered CAD silhouette lies within ~1 LiDAR pixel in the 160x160 crop, AND
        //  (2) the 3x3 LiDAR neighborhood straddles a real depth jump whose foreground side
        //      supports rz (zMin <= rz + 0.015) and background side lies behind rz (zMax > rz + 0.030).
        float cropW = max(u.cropBox.z - u.cropBox.x, 1.0);
        float cropH = max(u.cropBox.w - u.cropBox.y, 1.0);
        int radX = clamp(int(ceil(float(S) * (float(u.obsWidth) / float(u.depthWidth)) / cropW)), 1, 4);
        int radY = clamp(int(ceil(float(S) * (float(u.obsHeight) / float(u.depthHeight)) / cropH)), 1, 4);
        bool nearSil = false;
        const int oxs[8] = {1, -1, 0, 0, 1, -1, 1, -1};
        const int oys[8] = {0, 0, 1, -1, 1, -1, -1, 1};
        for (int k = 0; k < 8; k++) {
            int nx = int(gid.x) + oxs[k] * radX;
            int ny = int(gid.y) + oys[k] * radY;
            if (nx < 0 || ny < 0 || nx >= int(S) || ny >= int(S)) { nearSil = true; break; }
            uint nidx = uint(ny) * S + uint(nx);
            float nz = renderIn[base + 5 * plane + nidx] * u.radius + u.tz;
            bool nfg = (renderIn[base + 3 * plane + nidx] != 0.0 || renderIn[base + 4 * plane + nidx] != 0.0
                        || renderIn[base + 5 * plane + nidx] != 0.0) && nz > 0.01;
            if (!nfg) { nearSil = true; break; }
        }
        if (nearSil) {
            float uPx = u.cropBox.x + (float(gid.x) + 0.5) * (cropW / float(S));
            float vPx = u.cropBox.y + (float(gid.y) + 0.5) * (cropH / float(S));
            int du = int(floor(uPx * float(u.depthWidth) / float(u.obsWidth)));
            int dv = int(floor(vPx * float(u.depthHeight) / float(u.obsHeight)));
            float zMin = 100.0;
            float zMax = 0.0;
            for (int dy = -1; dy <= 1; dy++) {
                int qy = clamp(dv + dy, 0, int(u.depthHeight) - 1);
                for (int dx = -1; dx <= 1; dx++) {
                    int qx = clamp(du + dx, 0, int(u.depthWidth) - 1);
                    float z = obsDepthTex.read(uint2(qx, qy)).r;
                    if (isfinite(z) && z >= 0.06 && z < 4.5) {
                        zMin = min(zMin, z);
                        zMax = max(zMax, z);
                    }
                }
            }
            if (zMin <= rz + 0.015 && zMax > rz + 0.030) {
                isViol = false;
            }
        }
    }
    uint cViol = isViol ? 1u : 0u;

    // Geometry-agnostic silhouette rim erosion for free-space violations.
    // A CAD pixel is interior only when the rendered CAD depth buffer stays connected
    // and depth-consistent across the full neighbourhood (radius 1 and radius 2).
    // Missing CAD pixels and large self-occlusion depth jumps mark the rim. Observed
    // LiDAR bleed from background onto thin/hollow rims therefore drops out of the
    // eroded violation denominator without eroding the inlier fraction.
    uint cInner1Both = 0u;
    uint cInner1Viol = 0u;
    uint cInner2Both = 0u;
    uint cInner2Viol = 0u;
    if (both) {
        const float jumpThreshold = max(0.020, 0.10 * u.radius);
        bool inner1 = true;
        bool inner2 = true;
        for (int dy = -1; dy <= 1 && inner1; dy++) {
            for (int dx = -1; dx <= 1; dx++) {
                if (dx == 0 && dy == 0) { continue; }
                int nx = int(gid.x) + dx;
                int ny = int(gid.y) + dy;
                if (nx < 0 || ny < 0 || nx >= int(S) || ny >= int(S)) {
                    inner1 = false;
                    inner2 = false;
                    break;
                }
                uint nidx = uint(ny) * S + uint(nx);
                float3 nr = float3(
                    renderIn[base + 3 * plane + nidx],
                    renderIn[base + 4 * plane + nidx],
                    renderIn[base + 5 * plane + nidx]
                );
                float nz = nr.z * u.radius + u.tz;
                bool nfg = (nr.x != 0.0 || nr.y != 0.0 || nr.z != 0.0) && nz > 0.01;
                if (!nfg || fabs(nz - rz) > jumpThreshold) {
                    inner1 = false;
                    inner2 = false;
                    break;
                }
            }
        }
        if (inner1) {
            // Ring at Chebyshev radius 2 only; radius 1 was verified above.
            for (int dy = -2; dy <= 2 && inner2; dy++) {
                for (int dx = -2; dx <= 2; dx++) {
                    if (max(abs(dx), abs(dy)) != 2) { continue; }
                    int nx = int(gid.x) + dx;
                    int ny = int(gid.y) + dy;
                    if (nx < 0 || ny < 0 || nx >= int(S) || ny >= int(S)) {
                        inner2 = false;
                        break;
                    }
                    uint nidx = uint(ny) * S + uint(nx);
                    float3 nr = float3(
                        renderIn[base + 3 * plane + nidx],
                        renderIn[base + 4 * plane + nidx],
                        renderIn[base + 5 * plane + nidx]
                    );
                    float nz = nr.z * u.radius + u.tz;
                    bool nfg = (nr.x != 0.0 || nr.y != 0.0 || nr.z != 0.0) && nz > 0.01;
                    if (!nfg || fabs(nz - rz) > jumpThreshold) {
                        inner2 = false;
                        break;
                    }
                }
            }
        }
        if (inner1) {
            cInner1Both = 1u;
            cInner1Viol = isViol ? 1u : 0u;
        }
        if (inner2) {
            cInner2Both = 1u;
            cInner2Viol = isViol ? 1u : 0u;
        }
    }

    uint cBnd = 0u; uint cEdge = 0u;
    if (fg && gid.x > 0 && gid.y > 0 && gid.x + 1 < S && gid.y + 1 < S) {
        // Silhouette: any 4-neighbour outside the rendered CAD mask.
        // Pixels on the crop border (x == 0, S-1 or y == 0, S-1) are artificial
        // crop-clipping edges for large/partial CADs, not true CAD silhouettes.
        bool boundary = false;
        const int dxs[4] = {1, -1, 0, 0};
        const int dys[4] = {0, 0, 1, -1};
        for (int k = 0; k < 4; k++) {
            int nx = int(gid.x) + dxs[k];
            int ny = int(gid.y) + dys[k];
            uint nidx = uint(ny) * S + uint(nx);
            float nz = renderIn[base + 5 * plane + nidx] * u.radius + u.tz;
            bool nfg = (renderIn[base + 3 * plane + nidx] != 0.0 || renderIn[base + 4 * plane + nidx] != 0.0
                        || renderIn[base + 5 * plane + nidx] != 0.0) && nz > 0.01;
            if (!nfg) { boundary = true; break; }
        }
        bool occluded = both && dz < -0.015;
        bool insideCameraFrame = true;
        if (boundary && !occluded && u.obsWidth > 2 && u.obsHeight > 2) {
            float cropW = max(u.cropBox.z - u.cropBox.x, 1.0);
            float cropH = max(u.cropBox.w - u.cropBox.y, 1.0);
            float uPx = u.cropBox.x + (float(gid.x) + 0.5) * (cropW / float(S));
            float vPx = u.cropBox.y + (float(gid.y) + 0.5) * (cropH / float(S));
            if (uPx < 1.0 || uPx >= float(u.obsWidth) - 1.0 || vPx < 1.0 || vPx >= float(u.obsHeight) - 1.0) {
                insideCameraFrame = false;
            }
        }
        if (boundary && !occluded && insideCameraFrame) {
            cBnd = 1u;
            // Sobel magnitude of observed luma (edge-replicated 3x3 neighbourhood),
            // with bounded exposure compensation so dim matte/metallic parts retain
            // true silhouette contrast without amplifying near-black sensor noise.
            float g[9];
            int gi = 0;
            float sumLuma = 0.0;
            for (int dy = -1; dy <= 1; dy++) {
                for (int dx = -1; dx <= 1; dx++) {
                    uint cx = uint(clamp(int(gid.x) + dx, 0, int(S) - 1));
                    uint cy = uint(clamp(int(gid.y) + dy, 0, int(S) - 1));
                    uint cidx = cy * S + cx;
                    float lum = 0.299 * obsIn[base + 0 * plane + cidx]
                              + 0.587 * obsIn[base + 1 * plane + cidx]
                              + 0.114 * obsIn[base + 2 * plane + cidx];
                    g[gi++] = lum;
                    sumLuma += lum;
                }
            }
            float gx = (-g[0] - 2.0 * g[3] - g[6] + g[2] + 2.0 * g[5] + g[8]) * 0.125;
            float gy = (-g[0] - 2.0 * g[1] - g[2] + g[6] + 2.0 * g[7] + g[8]) * 0.125;
            float mag = sqrt(gx * gx + gy * gy);

            // Sobel normal of the rendered foreground silhouette. Reconstruct
            // the mask from the packed rendered XYZ planes so the validity
            // test matches the mask used by the physics statistics above.
            float silhouette[9];
            int si = 0;
            for (int dy = -1; dy <= 1; dy++) {
                for (int dx = -1; dx <= 1; dx++) {
                    uint cx = uint(clamp(int(gid.x) + dx, 0, int(S) - 1));
                    uint cy = uint(clamp(int(gid.y) + dy, 0, int(S) - 1));
                    uint cidx = cy * S + cx;
                    float3 neighbor = float3(
                        renderIn[base + 3 * plane + cidx],
                        renderIn[base + 4 * plane + cidx],
                        renderIn[base + 5 * plane + cidx]
                    );
                    float neighborZ = neighbor.z * u.radius + u.tz;
                    bool neighborFg = (neighbor.x != 0.0 || neighbor.y != 0.0 || neighbor.z != 0.0)
                                      && neighborZ > 0.01;
                    silhouette[si++] = neighborFg ? 1.0 : 0.0;
                }
            }
            float rx = (-silhouette[0] - 2.0 * silhouette[3] - silhouette[6]
                        + silhouette[2] + 2.0 * silhouette[5] + silhouette[8]) * 0.125;
            float ry = (-silhouette[0] - 2.0 * silhouette[1] - silhouette[2]
                        + silhouette[6] + 2.0 * silhouette[7] + silhouette[8]) * 0.125;
            float rLen = sqrt(rx * rx + ry * ry);
            float alignCos = 0.0;
            if (mag > 1e-4 && rLen > 1e-4) {
                float rnx = rx / rLen;
                float rny = ry / rLen;
                alignCos = clamp(fabs(gx * rnx + gy * rny) / mag, 0.0, 1.0);
            }
            float meanLuma = sumLuma * (1.0 / 9.0);
            float exposureGain = clamp(0.42 / max(meanLuma, 0.22), 1.0, 1.8);
            float orientedMagnitude = tanh(mag * 3.0 * exposureGain) * (0.35 + 0.65 * alignCos);
            cEdge = uint(orientedMagnitude * 10000.0 + 0.5);
        }
    }

    // Sum immutable pixel contributions before updating the shared counters.
    uint vals[12] = {
        cFg, cBoth, cInl, cViol, cBnd, cEdge, cObsFg, cCoveredFg,
        cInner2Both, cInner2Viol, cInner1Both, cInner1Viol
    };
    for (uint k = 0; k < 12; k++) {
        uint sum = simd_sum(vals[k]);
        if (lane == 0 && sum > 0) {
            atomic_fetch_add_explicit(&statsOut[u.batchIndex * 12 + k], sum, memory_order_relaxed);
        }
    }
}

// Reproject a sparse sample of the packed CAD surface at each
// translation instead of rasterizing the mesh again for every offset. This
// approximates visibility only for shortlisting. Finalists get fresh renders.
kernel void fp_search_translation_blocks(
    device const float* render [[buffer(0)]],
    constant float4& seedAndRadius [[buffer(1)]],
    constant float4& intrinsics [[buffer(2)]],  // normalized fx, fy, cx, cy
    device float4* results [[buffer(3)]],
    constant uint& appearance [[buffer(4)]],  // 0 = luma, 1 = depth, 2 = RGB, 3 = guided depth
    texture2d<float, access::read> depth [[texture(0)]],
    texture2d<float, access::sample> luma [[texture(1)]],
    texture2d<float, access::read> fgMask [[texture(2)]],
    texture2d<float, access::sample> chroma [[texture(3)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint3 grid [[threadgroups_per_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tgSize [[threads_per_threadgroup]]
) {
    // All translations of a view and roll share the same sparse surface.
    // The first SIMD group compacts in raster order so sums are deterministic.
    const bool sphere = grid.z > 1;
    const uint offsets = sphere ? 7 * 7 * 7 : 13 * 11 * 11;
    const uint simdWidth = 32; // checked by MetalCropRenderer
    const uint sampleCount = 20 * 20;
    const float angle = group.z * 2.0f * M_PI_F / grid.z;
    const float c = cos(angle), s = sin(angle);
    const float radius = seedAndRadius.w;
    const uint plane = 160 * 160;
    const uint base = group.y * 6 * plane;
    threadgroup float4 points[sampleCount];
    threadgroup float2 colors[sampleCount];
    threadgroup uint count;
    if (sg == 0) {
        uint n = 0;
        for (uint start = 0; start < sampleCount; start += simdWidth) {
            uint j = start + lane;
            uint2 pixel = fp_search_pixel(uint2(j % 20, j / 20));
            uint idx = base + pixel.y * 160 + pixel.x;
            float3 v = 0;
            if (j < sampleCount) {
                v = float3(render[idx + 3 * plane], render[idx + 4 * plane], render[idx + 5 * plane]);
            }
            uint keep = any(v != 0.0);
            uint cursor = n + simd_prefix_exclusive_sum(keep);
            n += simd_sum(keep);
            if (keep) {
                if (sphere) v.xy = float2(c * v.x - s * v.y, s * v.x + c * v.y);
                float y = 0;
                if (appearance == 0 || appearance == 2) {
                    float3 rgb = float3(render[idx], render[idx + plane], render[idx + 2 * plane]);
                    y = dot(rgb, float3(0.299, 0.587, 0.114));
                    if (appearance == 2) colors[cursor] = (rgb.br - y) * float2(0.564, 0.713);
                }
                points[cursor] = float4(v, y);
            }
        }
        if (lane == 0) count = n;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float2 depthSize = float2(depth.get_width(), depth.get_height());
    const bool hasFgMask = (fgMask.get_width() == depth.get_width() && fgMask.get_height() == depth.get_height());
    constexpr sampler nearestClamp(coord::normalized, address::clamp_to_edge, filter::nearest);
    const uint k = group.x * tgSize.x + tid;
    // All threads have passed the barrier. Only active lanes participate
    // in the SIMD reduction at the end of the last, partial block.
    if (k >= offsets) return;
    const float3 offset = sphere
        ? float3(k % 7, (k / 7) % 7, k / 49) - 3.0
        : float3(k % 13, (k / 13) % 11, k / (13 * 11)) - float3(6, 5, 5);
    const float3 center = seedAndRadius.xyz + radius * (sphere ? 0.14 : 0.10) * offset;
    float score = 0, valid = 0;
    for (uint j = 0; j < count; j++) {
        float4 point = points[j];
        float3 p = point.xyz * radius + center;
        if (p.z <= 0.06) continue;
        float2 uv = p.xy / p.z * intrinsics.xy + intrinsics.zw;
        if (any(uv < 0) || any(uv >= 1)) continue;
        uint2 dCoord = uint2(uv * depthSize);
        float z = depth.read(dCoord).r;
        if (!(z >= 0.06 && z < 4.5)) continue;
        valid++;
        // Discount luma differences and support-plane pixels. Penalize
        // projected surfaces in free space more than foreground occlusions.
        // Cap depth tolerance smoothly for huge meshes so distant walls/floors
        // do not score as depth inliers.
        float depthSigma = max(min(0.12 * radius, 0.08), 1e-4);
        float dz = (z - p.z) / depthSigma;
        float weight = 1 / (1 + dz * dz);
        float fgWeight = 1.0;
        if (hasFgMask) {
            float fg = fgMask.read(dCoord).r;
            fgWeight = (fg > 0.75) ? 1.0 : ((fg > 0.25) ? 0.55 : 0.20);
        }
        float similarity = 1.0;
        if (appearance == 0 || appearance == 2) {
            float observed = luma.sample(nearestClamp, uv).r;
            similarity = 1 - 0.65 * abs(point.w - observed);
            if (appearance == 2) {
                // Allow small color casts and cap the lighting penalty.
                float2 observedCbCr = chroma.sample(nearestClamp, uv).rg - 0.5;
                float delta = max(0.0, distance(colors[j], observedCbCr) - 0.04);
                similarity = max(0.35, similarity - min(0.30, 1.5 * delta));
            }
        }
        score += weight * fgWeight * similarity - (dz > 1.5 ? 0.25 : 0.0);
    }
    // Guided search mixes multiple seeds and views. Slightly prefer larger
    // projected surfaces over tiny, coincidentally well-aligned slivers.
    // The fourth root keeps area secondary to depth agreement.
    const float area = appearance == 3 ? sqrt(sqrt(max(1.0, float(count)) / 90.0)) : 1.0;
    float rank = score / max(10.0, float(count) * 0.1 + valid * 0.9) * area
               - 0.32 * length(center - seedAndRadius.xyz) / radius;

    // The host needs only the best offset per view and roll. Emit one winner
    // per SIMD group in lattice order, breaking ties in favor of the first.
    float best = simd_max(rank);
    uint winner = simd_min(rank == best ? lane : simdWidth);
    if (lane == winner) {
        uint stride = (offsets + simdWidth - 1) / simdWidth;
        results[(group.y * grid.z + group.z) * stride + k / simdWidth] = float4(center, rank);
    }
}

struct EdgeSample {
    float4 position; // centered CAD-local surface point at the silhouette
    float4 normal;   // image-plane inward normal (x, y, 0, 0) in base camera axes
};

struct EdgeExtractUniforms {
    float4x4 pose;   // T_cv_cam_from_centered_cad used for the base high-res render
    uint4 dims;      // x = outSize, y = sample capacity, z = include self-occlusion depth-step edges, w = 0
    float4 params;   // x = mesh radius (m), y = min depth-step (m), z = depth-step radius scale, w = 0
};

// Extract a fixed set of 3D silhouette contour samples from one high-resolution CAD render.
// The samples are stored in centered CAD-local coordinates so candidate poses can be scored
// continuously (sub-pixel projection + native RGB sampling) without re-rasterizing per candidate.
// Silhouette (mask-vs-background) samples are always extracted; sharp internal self-occlusion
// depth-step rims are added when enabled, with their own near-layer Sobel normal.
kernel void fp_extract_edge_samples(
    texture2d<float, access::read> renderXyzTex [[texture(0)]],
    device EdgeSample*             samples      [[buffer(0)]],
    device atomic_uint*            sampleCount  [[buffer(1)]],
    constant EdgeExtractUniforms&  u            [[buffer(2)]],
    uint2                          gid          [[thread_position_in_grid]]
) {
    const uint S = u.dims.x;
    if (gid.x >= S || gid.y >= S) { return; }
    float4 centerSample = renderXyzTex.read(gid);
    if (centerSample.z <= 0.01) { return; }

    bool boundary = false;
    bool depthStep = false;
    const int dxs[4] = {1, -1, 0, 0};
    const int dys[4] = {0, 0, 1, -1};
    const float jumpThreshold = max(u.params.y, u.params.z * u.params.x);
    for (int k = 0; k < 4; k++) {
        int nx = int(gid.x) + dxs[k];
        int ny = int(gid.y) + dys[k];
        if (nx < 0 || ny < 0 || nx >= int(S) || ny >= int(S)) { return; }
        float nz = renderXyzTex.read(uint2(nx, ny)).z;
        if (nz <= 0.01) {
            boundary = true;
        } else if (u.dims.z != 0u && (nz - centerSample.z) > jumpThreshold) {
            // This pixel is on the near (foreground) side of a sharp internal depth step.
            depthStep = true;
        }
    }
    if (!boundary && !depthStep) { return; }

    float mask[9];
    int mi = 0;
    for (int dy = -1; dy <= 1; dy++) {
        for (int dx = -1; dx <= 1; dx++) {
            uint cx = uint(clamp(int(gid.x) + dx, 0, int(S) - 1));
            uint cy = uint(clamp(int(gid.y) + dy, 0, int(S) - 1));
            float nz = renderXyzTex.read(uint2(cx, cy)).z;
            float m = (nz > 0.01) ? 1.0 : 0.0;
            if (!boundary && depthStep) {
                // Near-layer indicator: keep only the surface layer at the center depth.
                m = (nz > 0.01 && fabs(nz - centerSample.z) <= jumpThreshold) ? 1.0 : 0.0;
            }
            mask[mi++] = m;
        }
    }
    float nx = (-mask[0] - 2.0 * mask[3] - mask[6]
                + mask[2] + 2.0 * mask[5] + mask[8]) * 0.125;
    float ny = (-mask[0] - 2.0 * mask[1] - mask[2]
                + mask[6] + 2.0 * mask[7] + mask[8]) * 0.125;
    float nLen = sqrt(nx * nx + ny * ny);
    if (nLen <= 1e-4) { return; }
    uint idx = atomic_fetch_add_explicit(sampleCount, 1u, memory_order_relaxed);
    if (idx >= u.dims.y) { return; }

    float3x3 R = float3x3(u.pose[0].xyz, u.pose[1].xyz, u.pose[2].xyz);
    float3 t = u.pose[3].xyz;
    float3 d = centerSample.xyz - t;
    float3 local = float3(dot(R[0], d), dot(R[1], d), dot(R[2], d));
    EdgeSample s;
    s.position = float4(local, 1.0);
    s.normal = float4(nx / nLen, ny / nLen, 0.0, 0.0);
    samples[idx] = s;
}

struct EdgeScoreUniforms {
    float4x4 basePose; // base winner pose for relative normal rotation
    float4 K;          // fx, fy, cx, cy in native observation pixels
    float4 params;     // x = Gaussian derivative scale sigma, y = half render pixel in native px
    uint4 dims;        // x = candidate count, y = sample count, z = obsWidth, w = obsHeight
    uint4 depthDims;   // x = depthWidth, y = depthHeight, z/w = 0
};

// Score a batch of candidate poses against the fixed silhouette samples at native RGB
// resolution using a smooth 12-tap Gaussian derivative along the contour normal. All
// candidates evaluate the exact same fixed sample set, so silhouette length/occlusion
// changes cannot inflate the mean score. Output per candidate: [count, score sum * 1e4].
kernel void fp_score_edge_samples(
    device const EdgeSample*         samples     [[buffer(0)]],
    device const float4x4*           poses       [[buffer(1)]],
    device atomic_uint*              statsOut    [[buffer(2)]],
    constant EdgeScoreUniforms&      u           [[buffer(3)]],
    texture2d<float, access::sample> obsYTex     [[texture(0)]],
    texture2d<float, access::sample> obsCbCrTex  [[texture(1)]],
    texture2d<float, access::read>   obsDepthTex [[texture(2)]],
    uint2                            gid         [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint candidateCount = u.dims.x;
    const uint sampleCount = u.dims.y;
    const uint obsW = u.dims.z;
    const uint obsH = u.dims.w;
    const uint depthW = u.depthDims.x;
    const uint depthH = u.depthDims.y;
    const float sigma = max(u.params.x, 0.25);
    const float halfPixel = u.params.y;

    uint cCount = 0u;
    uint cScore = 0u;
    uint sampleIndex = gid.x;
    uint candidate = gid.y;
    if (sampleIndex < sampleCount && candidate < candidateCount) {
        cCount = 1u;
        EdgeSample sample = samples[sampleIndex];
        float4x4 pose = poses[candidate];
        float3x3 R = float3x3(pose[0].xyz, pose[1].xyz, pose[2].xyz);
        float3 t = pose[3].xyz;
        float3 cam = R * sample.position.xyz + t;
        if (cam.z > 0.01) {
            float3x3 baseR = float3x3(u.basePose[0].xyz, u.basePose[1].xyz, u.basePose[2].xyz);
            float3 baseNormal3 = float3(sample.normal.x, sample.normal.y, 0.0);
            // R_rel = R_candidate * R_base^T
            float3 rotated = R * float3(
                dot(baseR[0], baseNormal3), dot(baseR[1], baseNormal3), dot(baseR[2], baseNormal3)
            );
            float nLen = length(rotated.xy);
            float2 normal = nLen > 1e-4
                ? rotated.xy / nLen
                : normalize(sample.normal.xy + float2(1e-6, 0.0));
            float rz = cam.z;
            float uPx = u.K.x * cam.x / rz + u.K.z;
            float vPx = u.K.y * cam.y / rz + u.K.w;
            // Boundary foreground pixel centers sit ~half a render pixel inside the true edge.
            uPx -= normal.x * halfPixel;
            vPx -= normal.y * halfPixel;

            bool occluded = false;
            if (depthW > 1 && depthH > 1 && obsW > 0 && obsH > 0) {
                int du = int(floor(uPx * float(depthW) / float(obsW)));
                int dv = int(floor(vPx * float(depthH) / float(obsH)));
                if (du >= 1 && dv >= 1 && du < int(depthW) - 1 && dv < int(depthH) - 1) {
                    // Require the whole 3x3 LiDAR neighbourhood to sit clearly in front of
                    // the CAD silhouette: a single closer texel near a grazing silhouette is
                    // depth bleed / surface wrap, not a true occluder covering the edge.
                    int valid = 0;
                    int closer = 0;
                    for (int oy = -1; oy <= 1; oy++) {
                        for (int ox = -1; ox <= 1; ox++) {
                            float oz = obsDepthTex.read(uint2(uint(du + ox), uint(dv + oy))).r;
                            if (isfinite(oz) && oz >= 0.06 && oz < 4.5) {
                                valid++;
                                if (oz < rz - 0.025) { closer++; }
                            }
                        }
                    }
                    if (valid == 9 && closer == 9) { occluded = true; }
                }
            }
            if (!occluded) {
                constexpr sampler linearClamp(coord::normalized, address::clamp_to_edge, filter::linear);
                const float weights[6] = {0.11721, 0.19844, 0.22547, 0.20377, 0.15449, 0.10062};
                float dr = 0.0, dg = 0.0, db = 0.0;
                float lumaSum = 0.0;
                for (int j = 1; j <= 6; j++) {
                    float h = float(j) * sigma / 3.0;
                    float2 uvP = (float2(uPx, vPx) + normal * h) / float2(float(obsW), float(obsH));
                    float2 uvM = (float2(uPx, vPx) - normal * h) / float2(float(obsW), float(obsH));
                    float yP = obsYTex.sample(linearClamp, uvP).r;
                    float2 cP = obsCbCrTex.sample(linearClamp, uvP).rg - float2(0.5, 0.5);
                    float3 rgbP = clamp(float3(
                        yP + 1.402 * cP.y,
                        yP - 0.344136 * cP.x - 0.714136 * cP.y,
                        yP + 1.772 * cP.x
                    ), 0.0, 1.0);
                    float yM = obsYTex.sample(linearClamp, uvM).r;
                    float2 cM = obsCbCrTex.sample(linearClamp, uvM).rg - float2(0.5, 0.5);
                    float3 rgbM = clamp(float3(
                        yM + 1.402 * cM.y,
                        yM - 0.344136 * cM.x - 0.714136 * cM.y,
                        yM + 1.772 * cM.x
                    ), 0.0, 1.0);
                    float w = weights[j - 1];
                    float3 d = rgbP - rgbM;
                    dr += w * d.r;
                    dg += w * d.g;
                    db += w * d.b;
                    lumaSum += 0.299 * rgbP.r + 0.587 * rgbP.g + 0.114 * rgbP.b;
                }
                float mag = sqrt(0.299 * dr * dr + 0.587 * dg * dg + 0.114 * db * db);
                float meanLuma = lumaSum / 6.0;
                float exposureGain = clamp(0.42 / max(meanLuma, 0.22), 1.0, 1.8);
                float edge = tanh(mag * 2.5 * exposureGain);
                cScore = uint(edge * 10000.0 + 0.5);
            }
        }
    }

    uint2 sum = simd_sum(uint2(cCount, cScore));
    if (lane == 0 && candidate < candidateCount) {
        uint ob = candidate * 4;
        atomic_fetch_add_explicit(&statsOut[ob + 0], sum.x, memory_order_relaxed);
        atomic_fetch_add_explicit(&statsOut[ob + 1], sum.y, memory_order_relaxed);
    }
}

// ---------------------------------------------------------------------------
// Coupled 6-DoF RGB edge polish: 1D normal-line correspondence + exact 6x6
// normal-equation accumulation (Drummond-Cipolla / RAPiD style).
// ---------------------------------------------------------------------------

struct EdgeIrlsUniforms {
    float4x4 pose;          // current candidate pose (T_cv_cam_from_centered_cad)
    float4x4 referencePose; // pose at which sample normals were extracted
    float4 K;               // fx, fy, cx, cy in native observation pixels
    float4 params;          // x = Gaussian derivative sigma, y = half render pixel in native px,
                            // z = search radius px, w = 1D search step px
    float4 robust;          // x = Tukey residual scale px, y = min edge score, z = strong edge score,
                            // w = ambiguity guard distance px
    float4 scales;          // x = translation parameter scale (m), y = rotation parameter scale (rad), z/w = 0
    uint4 dims;             // x = sample count, y = obsWidth, z = obsHeight, w = search grid count
    uint4 depthDims;        // x = depthWidth, y = depthHeight, z/w = 0
};

// Directional RGB Gaussian-derivative response at one native image position along `normal`.
// Matches the exact 12-tap estimator used by `fp_score_edge_samples`; returns
// `mag * exposureGain` whose monotonic `tanh(2.5 * x)` is the scorer's edge value.
static inline float fp_edge_derivative_response(
    texture2d<float, access::sample> obsYTex,
    texture2d<float, access::sample> obsCbCrTex,
    float2 posPx,
    float2 normal,
    float sigma,
    float2 obsSize,
    float2 invObsSize
) {
    constexpr sampler linearClamp(coord::normalized, address::clamp_to_edge, filter::linear);
    const float weights[6] = {0.11721, 0.19844, 0.22547, 0.20377, 0.15449, 0.10062};
    float dr = 0.0, dg = 0.0, db = 0.0;
    float lumaSum = 0.0;
    for (int j = 1; j <= 6; j++) {
        float h = float(j) * sigma / 3.0;
        float2 uvP = (posPx + normal * h) * invObsSize;
        float2 uvM = (posPx - normal * h) * invObsSize;
        float yP = obsYTex.sample(linearClamp, uvP).r;
        float2 cP = obsCbCrTex.sample(linearClamp, uvP).rg - float2(0.5, 0.5);
        float3 rgbP = clamp(float3(
            yP + 1.402 * cP.y,
            yP - 0.344136 * cP.x - 0.714136 * cP.y,
            yP + 1.772 * cP.x
        ), 0.0, 1.0);
        float yM = obsYTex.sample(linearClamp, uvM).r;
        float2 cM = obsCbCrTex.sample(linearClamp, uvM).rg - float2(0.5, 0.5);
        float3 rgbM = clamp(float3(
            yM + 1.402 * cM.y,
            yM - 0.344136 * cM.x - 0.714136 * cM.y,
            yM + 1.772 * cM.x
        ), 0.0, 1.0);
        float w = weights[j - 1];
        float3 d = rgbP - rgbM;
        dr += w * d.r;
        dg += w * d.g;
        db += w * d.b;
        lumaSum += w * (0.299 * rgbP.r + 0.587 * rgbP.g + 0.114 * rgbP.b);
    }
    float mag = sqrt(0.299 * dr * dr + 0.587 * dg * dg + 0.114 * db * db);
    float meanLuma = lumaSum / 6.0;
    float exposureGain = clamp(0.42 / max(meanLuma, 0.22), 1.0, 1.8);
    return mag * exposureGain;
}

// For every fixed CAD-local edge sample, find the nearest sub-pixel RGB edge along its
// projected normal, build the exact 1x6 camera-frame left-perturbation Jacobian
// (delta p = delta t + delta w x p), weight by confidence / ambiguity / Tukey IRLS,
// and reduce the symmetric 6x6 H, 6-vector b and diagnostics per threadgroup.
// Swift sums the per-threadgroup partials in Double precision (no float atomics).
kernel void fp_edge_irls_accumulate(
    device const EdgeSample*        samples      [[buffer(0)]],
    device float*                   partials     [[buffer(1)]],
    constant EdgeIrlsUniforms&      u            [[buffer(2)]],
    texture2d<float, access::sample> obsYTex     [[texture(0)]],
    texture2d<float, access::sample> obsCbCrTex  [[texture(1)]],
    texture2d<float, access::read>   obsDepthTex [[texture(2)]],
    uint                            tid          [[thread_index_in_threadgroup]],
    uint                            group        [[threadgroup_position_in_grid]]
) {
    const uint sampleCount = u.dims.x;
    const uint obsW = u.dims.y;
    const uint obsH = u.dims.z;
    const uint gridCount = u.dims.w;
    const uint depthW = u.depthDims.x;
    const uint depthH = u.depthDims.y;
    const uint gid = group * 128u + tid;

    float H[21];
    float b[6];
    for (int i = 0; i < 21; i++) { H[i] = 0.0; }
    for (int i = 0; i < 6; i++) { b[i] = 0.0; }
    float wSum = 0.0;
    float inl = 0.0;
    float matched = 0.0;
    float wAbsRes = 0.0;

    if (gid < sampleCount) {
        EdgeSample sample = samples[gid];
        float3x3 R = float3x3(u.pose[0].xyz, u.pose[1].xyz, u.pose[2].xyz);
        float3 t = u.pose[3].xyz;
        float3 rotatedLocal = R * sample.position.xyz;
        float3 cam = rotatedLocal + t;
        if (cam.z > 0.05) {
            float3x3 refR = float3x3(u.referencePose[0].xyz, u.referencePose[1].xyz, u.referencePose[2].xyz);
            float3 refN = float3(sample.normal.x, sample.normal.y, 0.0);
            // Normal attached to CAD surface: R_candidate * R_reference^T * n_reference.
            float3 rotated = R * float3(
                dot(refR[0], refN), dot(refR[1], refN), dot(refR[2], refN)
            );
            float nLen = length(rotated.xy);
            float2 normal = nLen > 1e-4
                ? rotated.xy / nLen
                : normalize(sample.normal.xy + float2(1e-6, 0.0));

            float fx = u.K.x, fy = u.K.y, cx = u.K.z, cy = u.K.w;
            float2 proj = float2(fx * cam.x / cam.z + cx, fy * cam.y / cam.z + cy);
            // Boundary foreground pixel centers sit ~half a render pixel inside the true edge.
            proj -= normal * u.params.y;

            bool occluded = false;
            if (depthW > 1 && depthH > 1 && obsW > 0 && obsH > 0) {
                int du = int(floor(proj.x * float(depthW) / float(obsW)));
                int dv = int(floor(proj.y * float(depthH) / float(obsH)));
                if (du >= 1 && dv >= 1 && du < int(depthW) - 1 && dv < int(depthH) - 1) {
                    int valid = 0;
                    int closer = 0;
                    for (int oy = -1; oy <= 1; oy++) {
                        for (int ox = -1; ox <= 1; ox++) {
                            float oz = obsDepthTex.read(uint2(uint(du + ox), uint(dv + oy))).r;
                            if (isfinite(oz) && oz >= 0.06 && oz < 4.5) {
                                valid++;
                                if (oz < cam.z - 0.025) { closer++; }
                            }
                        }
                    }
                    if (valid == 9 && closer == 9) { occluded = true; }
                }
            }

            float sigma = max(u.params.x, 0.25);
            float stepPx = max(u.params.w, 0.05);
            float2 obsSize = float2(float(obsW), float(obsH));
            float2 invObsSize = float2(1.0 / max(float(obsW), 1.0), 1.0 / max(float(obsH), 1.0));
            if (!occluded && gridCount >= 3) {
                float prev2 = -1.0;
                float prev1 = -1.0;
                float bestVal = -1.0;
                float bestLeft = 0.0;
                float bestRight = 0.0;
                int bestIdx = -1;
                float lmVal0 = -1.0, lmVal1 = -1.0, lmVal2 = -1.0;
                int lmIdx0 = -1, lmIdx1 = -1, lmIdx2 = -1;
                float halfSpan = 0.5 * float(gridCount - 1);
                for (uint k = 0; k < gridCount; k++) {
                    float s = (float(k) - halfSpan) * stepPx;
                    float2 pos = proj + normal * s;
                    float f = 0.0;
                    if (pos.x >= 0.0 && pos.y >= 0.0 && pos.x < float(obsW) && pos.y < float(obsH)) {
                        f = fp_edge_derivative_response(obsYTex, obsCbCrTex, pos, normal, sigma, obsSize, invObsSize);
                    }
                    if (k >= 1 && bestIdx == int(k) - 1) { bestRight = f; }
                    if (k >= 2) {
                        if (prev1 >= prev2 && prev1 > f && prev1 > 0.0) {
                            if (prev1 > lmVal0) {
                                lmVal2 = lmVal1; lmIdx2 = lmIdx1;
                                lmVal1 = lmVal0; lmIdx1 = lmIdx0;
                                lmVal0 = prev1; lmIdx0 = int(k) - 1;
                            } else if (prev1 > lmVal1) {
                                lmVal2 = lmVal1; lmIdx2 = lmIdx1;
                                lmVal1 = prev1; lmIdx1 = int(k) - 1;
                            } else if (prev1 > lmVal2) {
                                lmVal2 = prev1; lmIdx2 = int(k) - 1;
                            }
                        }
                    }
                    if (f > bestVal) {
                        bestVal = f;
                        bestIdx = int(k);
                        bestLeft = prev1;
                        bestRight = 0.0;
                    }
                    prev2 = prev1;
                    prev1 = f;
                }

                float edgeScore = tanh(2.5 * max(bestVal, 0.0));
                float minEdge = u.robust.y;
                if (bestIdx > 0 && bestIdx < int(gridCount) - 1 && edgeScore >= minEdge) {
                    float denom = bestLeft - 2.0 * bestVal + bestRight;
                    if (denom < -1e-6 * max(bestVal, 1e-3)) {
                        float offset = clamp((bestLeft - bestRight) / (2.0 * denom), -0.5, 0.5);
                        float stiff = -denom / max(bestVal, 1e-4);
                        float sharp = clamp(stiff / 0.02, 0.0, 1.0);
                        float sStar = ((float(bestIdx) - halfSpan) + offset) * stepPx;

                        int guardSteps = max(1, int(ceil(u.robust.w / stepPx)));
                        float secondVal = 0.0;
                        if (lmIdx0 >= 0 && abs(lmIdx0 - bestIdx) > guardSteps) { secondVal = max(secondVal, lmVal0); }
                        if (lmIdx1 >= 0 && abs(lmIdx1 - bestIdx) > guardSteps) { secondVal = max(secondVal, lmVal1); }
                        if (lmIdx2 >= 0 && abs(lmIdx2 - bestIdx) > guardSteps) { secondVal = max(secondVal, lmVal2); }
                        float ratio = secondVal / max(bestVal, 1e-5);
                        float ambig = clamp((0.85 - ratio) / 0.30, 0.0, 1.0);

                        float minE = max(minEdge, 1e-4);
                        float strongE = max(u.robust.z, minE + 1e-4);
                        float conf = clamp((edgeScore - minE) / (strongE - minE), 0.0, 1.0);
                        float absRes = fabs(sStar);
                        float tRes = absRes / max(u.robust.x, 1e-3);
                        float robustW = (tRes < 1.0) ? (1.0 - tRes * tRes) * (1.0 - tRes * tRes) : 0.0;
                        float w = conf * ambig * sharp * robustW;
                        if (w > 1e-6) {
                            float invZ = 1.0 / cam.z;
                            float invZ2 = invZ * invZ;
                            float dux = fx * invZ;
                            float duz = -fx * cam.x * invZ2;
                            float dvy = fy * invZ;
                            float dvz = -fy * cam.y * invZ2;
                            float gx = normal.x * dux;
                            float gy = normal.y * dvy;
                            float gz = normal.x * duz + normal.y * dvz;
                            float crx = rotatedLocal.y * gz - rotatedLocal.z * gy;
                            float cry = rotatedLocal.z * gx - rotatedLocal.x * gz;
                            float crz = rotatedLocal.x * gy - rotatedLocal.y * gx;
                            float ts = u.scales.x;
                            float rs = u.scales.y;
                            float J[6] = {
                                gx * ts, gy * ts, gz * ts,
                                crx * rs, cry * rs, crz * rs
                            };
                            int hIdx = 0;
                            for (int a = 0; a < 6; a++) {
                                for (int bb = a; bb < 6; bb++) {
                                    H[hIdx++] = w * J[a] * J[bb];
                                }
                            }
                            for (int a = 0; a < 6; a++) {
                                b[a] = w * J[a] * sStar;
                            }
                            wSum = w;
                            inl = 1.0;
                            matched = 1.0;
                            wAbsRes = w * absRes;
                        } else if (w > -1.0) {
                            matched = 1.0;
                        }
                    }
                } else if (edgeScore >= minEdge) {
                    matched = 1.0;
                }
            }
        }
    }

    float vals[32];
    for (int i = 0; i < 21; i++) { vals[i] = H[i]; }
    for (int i = 0; i < 6; i++) { vals[21 + i] = b[i]; }
    vals[27] = wSum;
    vals[28] = inl;
    vals[29] = matched;
    vals[30] = wAbsRes;
    vals[31] = 0.0;

    const uint lane = tid & 31u;
    const uint simdGroup = tid >> 5;
    threadgroup float partial[32 * 4];
    for (uint k = 0; k < 32; k++) {
        float s = simd_sum(vals[k]);
        if (lane == 0) { partial[k * 4 + simdGroup] = s; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32) {
        partials[group * 32u + tid] = partial[tid * 4] + partial[tid * 4 + 1]
                                    + partial[tid * 4 + 2] + partial[tid * 4 + 3];
    }
}
