import Accelerate
import CoreVideo
import Foundation
import simd

extension DINOv2CadDetector {

    struct SeedExtraction {
        let seeds: [SIMD3<Float>]
        let primarySeeds: [SIMD3<Float>]
        let secondarySeeds: [SIMD3<Float>]
        let shiftSeeds: [SIMD3<Float>]
        let anyPartialOrClipped: Bool
        let primaryProjectedDiameterFraction: Float
        let isCloseUpView: Bool
        let votePatches: [Int]
        let primaryForegroundMask: ForegroundSegmentationResult?
        let maxScore: Float
    }

    /// Accumulate per-template-view squared top-5 similarity votes over `hotPatches`.
    /// Reuses the already-computed similarity matrices — no extra DINO/matmul.
    func computeViewpointVotes(
        fgSim: [Float],
        closeUpFgSim: [Float]? = nil,
        closeUpPatchWeights: [Float]? = nil,
        hotPatches: [Int]
    ) -> [Float] {
        let numViews = templateRotations.count
        guard numViews > 0, fgCount == fgViewIds.count, fgSim.count == patchCount * fgCount else {
            return []
        }
        var votes = [Float](repeating: 0, count: numViews)
        let kTop = min(5, fgCount)
        var topVal = [Float](repeating: -1, count: kTop)
        var topIdx = [Int](repeating: -1, count: kTop)
        for patch in hotPatches {
            for j in 0..<kTop { topVal[j] = -1.0; topIdx[j] = -1 }
            let rowStart = patch * fgCount
            for m in 0..<fgCount {
                let v = fgSim[rowStart + m]
                if v > topVal[kTop - 1] {
                    var pos = kTop - 1
                    while pos > 0 && v > topVal[pos - 1] {
                        topVal[pos] = topVal[pos - 1]
                        topIdx[pos] = topIdx[pos - 1]
                        pos -= 1
                    }
                    topVal[pos] = v
                    topIdx[pos] = m
                }
            }
            for j in 0..<kTop where topIdx[j] >= 0 && topVal[j] > 0 {
                votes[fgViewIds[topIdx[j]]] += topVal[j] * topVal[j]
            }
        }
        // Close-up ring votes from hot patches whose per-patch LiDAR gate weight is positive.
        if closeUpFgCount > 0, closeUpFgViewIds.count == closeUpFgCount,
           let cuSim = closeUpFgSim, cuSim.count == patchCount * closeUpFgCount,
           let weights = closeUpPatchWeights, weights.count == patchCount {
            let kCu = min(5, closeUpFgCount)
            var cuVal = [Float](repeating: -1, count: kCu)
            var cuIdx = [Int](repeating: -1, count: kCu)
            for patch in hotPatches {
                let w = min(max(weights[patch], 0), 1)
                guard w > 0 else { continue }
                for j in 0..<kCu { cuVal[j] = -1.0; cuIdx[j] = -1 }
                let rowStart = patch * closeUpFgCount
                for m in 0..<closeUpFgCount {
                    let v = cuSim[rowStart + m]
                    if v > cuVal[kCu - 1] {
                        var pos = kCu - 1
                        while pos > 0 && v > cuVal[pos - 1] {
                            cuVal[pos] = cuVal[pos - 1]
                            cuIdx[pos] = cuIdx[pos - 1]
                            pos -= 1
                        }
                        cuVal[pos] = v
                        cuIdx[pos] = m
                    }
                }
                for j in 0..<kCu where cuIdx[j] >= 0 && cuVal[j] > 0 {
                    let viewId = closeUpFgViewIds[cuIdx[j]]
                    if viewId >= 0 && viewId < numViews {
                        votes[viewId] += cuVal[j] * cuVal[j] * w
                    }
                }
            }
        }
        return votes
    }

    /// Vote template viewpoints with the core hot patches' top-5 FG matches (squared
    /// positive similarities) and return the top-K rotations converted to native sensor axes.
    /// Standard hot patches vote in the standard ring; close-up hot patches additionally
    /// vote into the close-up ring weighted by their LiDAR close-up gate weight. Reuses
    /// the already-computed similarity matrices — no extra DINO/matmul.
    func votedPriorRotations(
        fgSim: [Float],
        closeUpFgSim: [Float]? = nil,
        closeUpPatchWeights: [Float]? = nil,
        hotPatches: [Int],
        rotation90CW: UInt32,
        topK: Int = 4
    ) -> (rotations: [simd_float3x3], viewIds: [Int]) {
        let votes = computeViewpointVotes(
            fgSim: fgSim,
            closeUpFgSim: closeUpFgSim,
            closeUpPatchWeights: closeUpPatchWeights,
            hotPatches: hotPatches
        )
        guard !votes.isEmpty else { return ([], []) }
        let ranked = votes.enumerated().sorted { a, b in
            a.element != b.element ? a.element > b.element : a.offset < b.offset
        }
        let ids = ranked.prefix(max(topK, 1)).filter { $0.element > 0 }.map { $0.offset }
        let rots = ids.map {
            PoseMath.sensorPriorRotation(templateRotation: templateRotations[$0], rotation90CW: rotation90CW)
        }
        return (rots, ids)
    }

    /// True when the observed view is genuinely frame-clipped, oversized (`>= 0.90` of frame
    /// short side), or occluded by a closer foreground object — NOT merely because an unclipped
    /// blob has a smaller 3D extent than `objectDiameter` (which is also a smaller wrong-CAD signature).
    static func isViewClippedOrOccluded(
        touchesFrameBorder: Bool,
        projectedDiameterFraction: Float,
        hasForegroundOcclusion: Bool
    ) -> Bool {
        let clippedByFrame = touchesFrameBorder
            || (projectedDiameterFraction.isFinite && projectedDiameterFraction >= 0.90)
        return clippedByFrame || hasForegroundOcclusion
    }

    // MARK: - Peak Connected Components & 3D LiDAR Seeds

    /// Select the hot peak connected components and back-project valid LiDAR depth into
    /// 3D seeds, including bimodal foreground centres, foreground segmentation, and
    /// frame-clipping / occlusion shift seeds.
    func extractPeakSeedsAndForeground(
        heatmap: [Float],
        validPatch: [Bool],
        cropRect: SIMD4<Float>,
        depthPtr dPtr: UnsafePointer<Float>,
        dW: Int,
        dH: Int,
        dStride: Int,
        K: simd_float3x3,
        KDepth: simd_float3x3,
        gpuFrame: GPUFrameSnapshot,
        gravityUpInCvCam: SIMD3<Float>,
        rgbBuffer: CVPixelBuffer?,
        rotation90CW: UInt32,
        seedMaxDepth: Float
    ) -> SeedExtraction {
        // 4. Statistics & peak selection strictly on valid-depth patches
        var validScores: [Float] = []
        validScores.reserveCapacity(patchCount)
        for i in 0..<patchCount where validPatch[i] { validScores.append(heatmap[i]) }
        if validScores.isEmpty { validScores = heatmap }
        // The detector uses the upper middle sample even for an even count.
        // The peak is in the upper partition, whose order does not matter.
        let middle = validScores.count / 2
        let medScore = DepthSelection.sample(&validScores, at: middle)
        let maxScore = validScores[middle...].max() ?? medScore
        let hotThresh = medScore + 0.55 * (maxScore - medScore)

        var peakIndices: [Int] = []
        var used = validPatch.map { !$0 }
        for _ in 0..<2 {
            var bestIdx = -1
            var bestVal: Float = -9.0
            for i in 0..<patchCount where !used[i] && heatmap[i] > -8.0 {
                if heatmap[i] > bestVal {
                    bestVal = heatmap[i]
                    bestIdx = i
                }
            }
            guard bestIdx >= 0, bestVal > -8.0 else { break }
            if !peakIndices.isEmpty && (bestVal - medScore) < 0.75 * (maxScore - medScore) { break }
            peakIndices.append(bestIdx)
            let py0 = bestIdx / gridDim, px0 = bestIdx % gridDim
            for dy in -3...3 {
                for dx in -3...3 {
                    let ny = py0 + dy, nx = px0 + dx
                    if nx >= 0 && nx < gridDim && ny >= 0 && ny < gridDim {
                        used[ny * gridDim + nx] = true
                    }
                }
            }
        }

        let spanU = cropRect.z - cropRect.x
        let spanV = cropRect.w - cropRect.y
        var seeds: [SIMD3<Float>] = []
        var primarySeeds: [SIMD3<Float>] = []
        var secondarySeeds: [SIMD3<Float>] = []
        var shiftSeeds: [SIMD3<Float>] = []
        var anyPartialOrClipped = false
        var primaryProjectedDiameterFraction: Float = 0
        var isCloseUpView = false
        var votePatches: [Int] = []
        var primaryForegroundMask: ForegroundSegmentationResult? = nil

        for (peakRank, peakIdx) in peakIndices.enumerated() {
            let peakVal = heatmap[peakIdx]
            let thresh = peakRank == 0 ? hotThresh : max(hotThresh, medScore + 0.70 * (peakVal - medScore))
            var visited = [Bool](repeating: false, count: patchCount)
            var queue: [Int] = [peakIdx]
            visited[peakIdx] = true
            var comp: [Int] = []
            while !queue.isEmpty {
                let cur = queue.removeFirst()
                comp.append(cur)
                let cy = cur / gridDim, cx = cur % gridDim
                for dy in -1...1 {
                    for dx in -1...1 where !(dx == 0 && dy == 0) {
                        let ny = cy + dy, nx = cx + dx
                        if nx >= 0 && nx < gridDim && ny >= 0 && ny < gridDim {
                            let ni = ny * gridDim + nx
                            if !visited[ni] && validPatch[ni] && heatmap[ni] >= thresh {
                                visited[ni] = true
                                queue.append(ni)
                            }
                        }
                    }
                }
            }

            let coreThresh = medScore + 0.72 * (peakVal - medScore)
            if peakRank == 0 {
                let core = comp.filter { heatmap[$0] >= coreThresh }
                votePatches = core.isEmpty ? comp : core
            }
            var weightedU: Float = 0, weightedV: Float = 0, totalW: Float = 0
            var xs: [Float] = [], ys: [Float] = [], zs: [Float] = []
            var coreZs: [Float] = []
            var corePts: [(u: Float, v: Float, z: Float)] = []
            var minSU = dW, maxSU = -1, minSV = dH, maxSV = -1

            for pIdx in comp {
                let py = pIdx / gridDim
                let px = pIdx % gridDim
                let diff = max(heatmap[pIdx] - medScore, 0.01)
                let weight = diff * diff // Squared excess weight keeps centroid locked onto core CAD patches
                let dxN = cropRect.x + (Float(px) + 0.5) / Float(gridDim) * spanU
                let dyN = cropRect.y + (Float(py) + 0.5) / Float(gridDim) * spanV
                let (suNorm, svNorm) = Self.displayToSensorUV(dxN, dyN, rotation90CW: rotation90CW)
                let suCenter = suNorm * Float(dW - 1)
                let svCenter = svNorm * Float(dH - 1)
                weightedU += suCenter * weight
                weightedV += svCenter * weight
                totalW += weight

                let halfSpanU = max(Int(Float(dW) * spanU / Float(gridDim) * 0.42), 2)
                let halfSpanV = max(Int(Float(dH) * spanV / Float(gridDim) * 0.42), 2)
                let u0 = max(0, Int(suCenter) - halfSpanU), u1 = min(dW - 1, Int(suCenter) + halfSpanU)
                let v0 = max(0, Int(svCenter) - halfSpanV), v1 = min(dH - 1, Int(svCenter) + halfSpanV)
                minSU = min(minSU, u0); maxSU = max(maxSU, u1)
                minSV = min(minSV, v0); maxSV = max(maxSV, v1)
                let isCore = (pIdx == peakIdx) || (heatmap[pIdx] >= coreThresh)
                for vy in stride(from: v0, through: v1, by: 2) {
                    let row = dPtr.advanced(by: vy * dStride)
                    for ux in stride(from: u0, through: u1, by: 2) {
                        let z = row[ux]
                        if z.isFinite && z > 0.08 && z < seedMaxDepth {
                            if peakRank == 0 {
                                xs.append((Float(ux) - KDepth[2][0]) * z / KDepth[0][0])
                                ys.append((Float(vy) - KDepth[2][1]) * z / KDepth[1][1])
                            }
                            zs.append(z)
                            if isCore {
                                coreZs.append(z)
                                corePts.append((Float(ux), Float(vy), z))
                            }
                        }
                    }
                }
            }

            guard zs.count >= 8, totalW > 0 else { continue }
            // The core p30 resists desk bleed. Its lower partition is
            // reused below for the p08 foreground cluster on hollow parts.
            let coreP30 = Int(Float(coreZs.count) * 0.30)
            let medZ = coreZs.count >= 6
                ? DepthSelection.sample(&coreZs, at: coreP30)
                : DepthSelection.sample(&zs, at: zs.count / 2)
            let closeUpLarge: Bool
            if peakRank == 0 {
                primaryProjectedDiameterFraction = Self.projectedDiameterFraction(
                    objectDiameter: objectDiameter,
                    focalPx: 0.5 * (K[0][0] + K[1][1]),
                    depthMeters: medZ,
                    frameWidth: gpuFrame.obsWidth,
                    frameHeight: gpuFrame.obsHeight
                )
                closeUpLarge = Self.isCloseUpLargeObject(
                    projectedDiameterFraction: primaryProjectedDiameterFraction
                )
                isCloseUpView = closeUpLarge
                if closeUpLarge {
                    // The full CAD cannot fit in the frame: a local close-up view is not a
                    // frame-border shift of a small object, so bypass the full-object metric
                    // gate and avoid giant outward shift seeds.
                    anyPartialOrClipped = true
                }
            } else {
                closeUpLarge = false
            }
            let uc = weightedU / totalW
            let vc = weightedV / totalW
            let surfacePt = SIMD3<Float>(
                (uc - KDepth[2][0]) * medZ / KDepth[0][0],
                (vc - KDepth[2][1]) * medZ / KDepth[1][1],
                medZ
            )
            let viewDir = simd_normalize(surfacePt)
            let radius = objectDiameter * 0.5
            let baseSeed = surfacePt + viewDir * (0.28 * radius)
            seeds.append(baseSeed)
            if peakRank == 0 { primarySeeds.append(baseSeed) } else { secondarySeeds.append(baseSeed) }

            // Depth-aware RGB-D foreground segmentation on the primary peak (< 0.6 ms):
            // isolates the CAD from horizontal desk planes and touching clutter (e.g. a mouse),
            // providing a 256×192 mask for GPU orientation search and a clutter-free 3D seed.
            var pendingFgCenter: SIMD3<Float>? = nil
            if peakRank == 0 {
                var hotMask = [Bool](repeating: false, count: patchCount)
                var coreMask = [Bool](repeating: false, count: patchCount)
                for pIdx in comp {
                    hotMask[pIdx] = true
                    if pIdx == peakIdx || heatmap[pIdx] >= coreThresh {
                        coreMask[pIdx] = true
                    }
                }
                let seg = LiDARForegroundSegmenter.segment(
                    depthPtr: dPtr,
                    depthWidth: dW,
                    depthHeight: dH,
                    depthStride: dStride,
                    rgbBuffer: rgbBuffer,
                    KDepth: KDepth,
                    gravityUp: gravityUpInCvCam,
                    referenceSeed: baseSeed,
                    objectDiameter: objectDiameter,
                    hotPatchMask: hotMask,
                    corePatchMask: coreMask,
                    cropRectDisplay: cropRect,
                    rotation90CW: rotation90CW
                )
                primaryForegroundMask = seg
                if let fgCenter = seg.foregroundCenterCam {
                    let shift = simd_distance(fgCenter, baseSeed)
                    if shift > 0.015 && shift < objectDiameter * 0.42 {
                        pendingFgCenter = fgCenter
                    }
                }
            }

            // Hollow or thin parts over a deeper background can have >30% of core patch
            // depth samples land behind the part. When core depths are bimodal, add the
            // foreground depth cluster's 3D centroid as a candidate seed.
            if coreZs.count >= 10 {
                let fgZ = DepthSelection.sample(&coreZs, at: Int(Float(coreZs.count) * 0.08), prefix: coreP30)
                if medZ - fgZ > 0.04 {
                    var fgU: Float = 0, fgV: Float = 0, fgZSum: Float = 0
                    var fgN = 0
                    for pt in corePts where pt.z <= fgZ + 0.035 {
                        fgU += pt.u; fgV += pt.v; fgZSum += pt.z; fgN += 1
                    }
                    if fgN >= 3 {
                        let fu = fgU / Float(fgN)
                        let fv = fgV / Float(fgN)
                        let fz = fgZSum / Float(fgN)
                        let fgSurf = SIMD3<Float>(
                            (fu - KDepth[2][0]) * fz / KDepth[0][0],
                            (fv - KDepth[2][1]) * fz / KDepth[1][1],
                            fz
                        )
                        let fgDir = simd_normalize(fgSurf)
                        let fgSeed = fgSurf + fgDir * (0.28 * radius)
                        if simd_distance(fgSeed, baseSeed) > 0.03 {
                            seeds.append(fgSeed)
                            if peakRank == 0 { primarySeeds.append(fgSeed) } else { secondarySeeds.append(fgSeed) }
                        }
                    }
                }
            }

            // Only the primary peak can add a shift seed. Defer the three
            // percentile ranges until clipping, occlusion and distance are known.
            if peakRank == 0 {
                func hasPartialExtent() -> Bool {
                    let lo = Int(Float(zs.count) * 0.05)
                    let hi = min(zs.count - 1, Int(Float(zs.count) * 0.95))
                    let extent = SIMD3(
                        DepthSelection.span(&xs, low: lo, high: hi),
                        DepthSelection.span(&ys, low: lo, high: hi),
                        DepthSelection.span(&zs, low: lo, high: hi)
                    )
                    return simd_length(extent) < objectDiameter * 0.78
                }
                let touchesLeft = minSU <= 6
                let touchesRight = maxSU >= dW - 7
                let touchesTop = minSV <= 6
                let touchesBottom = maxSV >= dH - 7
                let clipped = touchesLeft || touchesRight || touchesTop || touchesBottom
                let isClippedByFrame = Self.isViewClippedOrOccluded(
                    touchesFrameBorder: clipped,
                    projectedDiameterFraction: primaryProjectedDiameterFraction,
                    hasForegroundOcclusion: false
                )

                if clipped {
                    anyPartialOrClipped = true
                    if !closeUpLarge {
                        var sx: Float = 0, sy: Float = 0
                        if touchesRight && !touchesLeft { sx = 1 } else if touchesLeft && !touchesRight { sx = -1 }
                        if touchesBottom && !touchesTop { sy = 1 } else if touchesTop && !touchesBottom { sy = -1 }
                        let sl = hypot(sx, sy)
                        if sl > 0.1 {
                            let dir = SIMD3<Float>(sx / sl, sy / sl, 0)
                            let s1 = baseSeed + dir * (0.30 * objectDiameter) + viewDir * (0.12 * radius)
                            let s2 = baseSeed + dir * (0.50 * objectDiameter) + viewDir * (0.18 * radius)
                            seeds.append(s1); shiftSeeds.append(s1)
                            seeds.append(s2); shiftSeeds.append(s2)
                        } else {
                            let s1 = surfacePt + viewDir * (0.62 * radius)
                            seeds.append(s1); shiftSeeds.append(s1)
                        }
                    }
                } else {
                    if isClippedByFrame {
                        anyPartialOrClipped = true
                    }
                    // General 3D ray-occlusion physics (works for any occluder & any CAD model):
                    // Probe 8 compass directions around the visible hot CAD blob in LiDAR depth.
                    // A true foreground occluder is strictly closer along camera rays (dz > 8 mm)
                    // AND not lying below the object on a slanted desk/floor plane (dh > -15 mm along gravity).
                    let projRU = KDepth[0][0] * radius / max(medZ, 0.12)
                    let projRV = KDepth[1][1] * radius / max(medZ, 0.12)
                    let boxRU = max(Float(maxSU - minSU) * 0.55, projRU * 0.55)
                    let boxRV = max(Float(maxSV - minSV) * 0.55, projRV * 0.55)
                    let upLen = simd_length(gravityUpInCvCam)
                    let upN: SIMD3<Float>? = upLen > 0.5 ? (gravityUpInCvCam / upLen) : nil

                    var ox: Float = 0, oy: Float = 0
                    for angIdx in 0..<8 {
                        let ang = Float(angIdx) * (Float.pi / 4.0)
                        let dx = cos(ang), dy = sin(ang)
                        for mult: Float in [0.85, 1.25] {
                            let pu = Int(round(uc + dx * boxRU * mult))
                            let pv = Int(round(vc + dy * boxRV * mult))
                            guard pu >= 2, pu < dW - 2, pv >= 2, pv < dH - 2 else { continue }
                            var vp: [Float] = []
                            vp.reserveCapacity(25)
                            for pyProbe in (pv - 2)...(pv + 2) {
                                let row = dPtr.advanced(by: pyProbe * dStride)
                                for pxProbe in (pu - 2)...(pu + 2) {
                                    let z = row[pxProbe]
                                    if z.isFinite && z > 0.08 && z < seedMaxDepth { vp.append(z) }
                                }
                            }
                            guard vp.count >= 4 else { continue }
                            vp.sort()
                            let zp = vp[Int(Float(vp.count) * 0.30)]
                            let dz = medZ - zp
                            if dz > 0.008 {
                                if let upN {
                                    let p3d = SIMD3<Float>(
                                        (Float(pu) - KDepth[2][0]) * zp / KDepth[0][0],
                                        (Float(pv) - KDepth[2][1]) * zp / KDepth[1][1],
                                        zp
                                    )
                                    let dh = simd_dot(p3d - surfacePt, upN)
                                    if dh < -0.015 { continue } // Ignore slanted desk/floor below object
                                }
                                let wOcc = min(1.5, dz / 0.045)
                                ox += dx * wOcc
                                oy += dy * wOcc
                            }
                        }
                    }

                    let oLen = hypot(ox, oy)
                    if oLen > 0.40 {
                        anyPartialOrClipped = true
                        if !closeUpLarge {
                            var occVec = SIMD3<Float>(ox / oLen, oy / oLen, 0)
                            if let upN {
                                let occH = occVec - simd_dot(occVec, upN) * upN
                                let hLen = simd_length(occH)
                                if hLen > 0.3 { occVec = occH / hLen }
                            }
                            let s1 = baseSeed + occVec * (0.28 * objectDiameter)
                            let s2 = baseSeed + occVec * (0.46 * objectDiameter)
                            seeds.append(s1); shiftSeeds.append(s1)
                            seeds.append(s2); shiftSeeds.append(s2)
                        }
                    } else if medZ < 0.40 || hasPartialExtent() {
                        // Emit a deeper center-push seed for thick head-on or close faces,
                        // WITHOUT setting `anyPartialOrClipped = true` on unclipped/unoccluded
                        // smaller blobs (which would bypass `passesPhysicalAndGlobalPreGate`).
                        if !closeUpLarge {
                            let s1 = surfacePt + viewDir * (0.62 * radius)
                            seeds.append(s1); shiftSeeds.append(s1)
                        }
                    }
                }
                // Only add the foreground-isolated seed on unclipped/unoccluded views where
                // touching clutter or desk bleed can shift baseSeed (skip occluded/clipped views
                // which already have dedicated occlusion/clip shift seeds).
                if let fgCenter = pendingFgCenter, !anyPartialOrClipped, seeds.count < 3 {
                    seeds.append(fgCenter)
                    primarySeeds.append(fgCenter)
                }
            }
        }

        return SeedExtraction(
            seeds: seeds,
            primarySeeds: primarySeeds,
            secondarySeeds: secondarySeeds,
            shiftSeeds: shiftSeeds,
            anyPartialOrClipped: anyPartialOrClipped,
            primaryProjectedDiameterFraction: primaryProjectedDiameterFraction,
            isCloseUpView: isCloseUpView,
            votePatches: votePatches,
            primaryForegroundMask: primaryForegroundMask,
            maxScore: maxScore
        )
    }

    // MARK: - Hinted Tap Fallback Seed & Foreground Completion

    /// For user-guided tap detection, always ensure the tapped LiDAR 3D point is included
    /// as a candidate seed (even on low-contrast/untextured parts) and run foreground
    /// segmentation around it if none was produced yet.
    func appendHintedFallbackIfNeeded(
        hintedSeedFallback: SIMD3<Float>?,
        hintedDisplayUV: (Float, Float)?,
        cropRect: SIMD4<Float>,
        validPatch: [Bool],
        depthPtr dPtr: UnsafePointer<Float>,
        dW: Int,
        dH: Int,
        dStride: Int,
        KDepth: simd_float3x3,
        gravityUpInCvCam: SIMD3<Float>,
        rgbBuffer: CVPixelBuffer?,
        rotation90CW: UInt32,
        seeds: inout [SIMD3<Float>],
        primarySeeds: inout [SIMD3<Float>],
        votePatches: inout [Int],
        primaryForegroundMask: inout ForegroundSegmentationResult?
    ) {
        if let hintSeed = hintedSeedFallback {
            if !seeds.contains(where: { simd_distance($0, hintSeed) < max(0.02, objectDiameter * 0.15) }) {
                seeds.insert(hintSeed, at: 0)
                primarySeeds.insert(hintSeed, at: 0)
            }
            if primaryForegroundMask == nil {
                var hotMask = [Bool](repeating: false, count: patchCount)
                var coreMask = [Bool](repeating: false, count: patchCount)
                if let (cxN, cyN) = hintedDisplayUV {
                    let tapPatchX = Int((((cxN - cropRect.x) / max(cropRect.z - cropRect.x, 1e-4)) * Float(gridDim)).rounded(.down))
                    let tapPatchY = Int((((cyN - cropRect.y) / max(cropRect.w - cropRect.y, 1e-4)) * Float(gridDim)).rounded(.down))
                    for dy in -2...2 {
                        for dx in -2...2 {
                            let px = tapPatchX + dx, py = tapPatchY + dy
                            if px >= 0, px < gridDim, py >= 0, py < gridDim {
                                let idx = py * gridDim + px
                                if validPatch[idx] {
                                    hotMask[idx] = true
                                    if abs(dx) <= 1 && abs(dy) <= 1 { coreMask[idx] = true }
                                }
                            }
                        }
                    }
                }
                let seg = LiDARForegroundSegmenter.segment(
                    depthPtr: dPtr,
                    depthWidth: dW,
                    depthHeight: dH,
                    depthStride: dStride,
                    rgbBuffer: rgbBuffer,
                    KDepth: KDepth,
                    gravityUp: gravityUpInCvCam,
                    referenceSeed: hintSeed,
                    objectDiameter: objectDiameter,
                    hotPatchMask: hotMask,
                    corePatchMask: coreMask,
                    cropRectDisplay: cropRect,
                    rotation90CW: rotation90CW
                )
                primaryForegroundMask = seg
                if let fgCenter = seg.foregroundCenterCam,
                   !seeds.contains(where: { simd_distance($0, fgCenter) < 0.015 }) {
                    seeds.insert(fgCenter, at: 0)
                    primarySeeds.insert(fgCenter, at: 0)
                }
            }
            if votePatches.isEmpty, let (cxN, cyN) = hintedDisplayUV {
                let tapPatchX = Int((((cxN - cropRect.x) / max(cropRect.z - cropRect.x, 1e-4)) * Float(gridDim)).rounded(.down))
                let tapPatchY = Int((((cyN - cropRect.y) / max(cropRect.w - cropRect.y, 1e-4)) * Float(gridDim)).rounded(.down))
                for dy in -2...2 {
                    for dx in -2...2 {
                        let px = tapPatchX + dx, py = tapPatchY + dy
                        if px >= 0, px < gridDim, py >= 0, py < gridDim {
                            let idx = py * gridDim + px
                            if validPatch[idx] { votePatches.append(idx) }
                        }
                    }
                }
            }
        }

    }
}
