import Accelerate
import CoreML
import Foundation
import simd

extension DINOv2CadDetector {

    struct HeatmapSelection {
        let cropRect: SIMD4<Float>
        let heatmap: [Float]
        let fgSim: [Float]
        let closeUpFgSim: [Float]?
        let activeCloseUpWeights: [Float]
        let globalClsSimilarity: Float
        let validPatch: [Bool]
        let hintedSeedFallback: SIMD3<Float>?
        let hintedDisplayUV: (Float, Float)?
    }

    func maximumGlobalClsSimilarity(
        for query: [Float],
        includeCloseUp: Bool = false
    ) -> Float {
        guard query.count == descriptorDimension, !templateClsTokens.isEmpty else { return -1 }
        var best: Float = -1
        for (index, token) in templateClsTokens.enumerated() where token.count == descriptorDimension {
            if !includeCloseUp,
               index < isCloseUpTemplateView.count,
               isCloseUpTemplateView[index] {
                continue
            }
            var similarity: Float = 0
            vDSP_dotpr(query, 1, token, 1, &similarity, vDSP_Length(descriptorDimension))
            if similarity.isFinite { best = max(best, similarity) }
        }
        return best
    }

    /// Full cosine-similarity matrix `[256, count]` for `[256, D] x [D, count]`.
    private func similarityMatrix(queryPtr: UnsafePointer<Float>, bankT: [Float], bankCount: Int) -> [Float] {
        var sim = [Float](repeating: 0, count: patchCount * bankCount)
        bankT.withUnsafeBufferPointer { bBuf in
            vDSP_mmul(
                queryPtr, 1,
                bBuf.baseAddress!, 1,
                &sim, 1,
                vDSP_Length(patchCount),
                vDSP_Length(bankCount),
                vDSP_Length(descriptorDimension)
            )
        }
        return sim
    }

    /// Top-5 mean per patch from a precomputed similarity matrix.
    private func top5MeanSimilarity(sim: [Float], bankCount: Int) -> [Float] {
        var out = [Float](repeating: 0, count: patchCount)
        let kTop = min(5, bankCount)
        var topBuf = [Float](repeating: -1, count: kTop)
        for p in 0..<patchCount {
            for j in 0..<kTop { topBuf[j] = -1.0 }
            let rowStart = p * bankCount
            for m in 0..<bankCount {
                let v = sim[rowStart + m]
                if v > topBuf[kTop - 1] {
                    var pos = kTop - 1
                    while pos > 0 && v > topBuf[pos - 1] {
                        topBuf[pos] = topBuf[pos - 1]
                        pos -= 1
                    }
                    topBuf[pos] = v
                }
            }
            var sum: Float = 0
            for j in 0..<kTop { sum += topBuf[j] }
            out[p] = sum / Float(kTop)
        }
        return out
    }

    /// Sample per-patch LiDAR depth over each 14x14 patch's sensor window. Returns the
    /// legacy validity flag (`>25%` samples within `0.08..<maxDepth`) plus a foreground-biased
    /// p30 depth per patch for LiDAR-distance gating.
    func patchLiDARDepthSummaries(
        dPtr: UnsafePointer<Float>,
        dW: Int,
        dH: Int,
        dStride: Int,
        cropRect: SIMD4<Float>,
        maxDepth: Float,
        rotation90CW: UInt32
    ) -> (valid: [Bool], depthMeters: [Float]) {
        var valid = [Bool](repeating: false, count: patchCount)
        var depthMeters = [Float](repeating: 0, count: patchCount)
        let spanU = cropRect.z - cropRect.x
        let spanV = cropRect.w - cropRect.y
        let radU = max(Int(Float(dW) * spanU / Float(gridDim) * 0.45), 2)
        let radV = max(Int(Float(dH) * spanV / Float(gridDim) * 0.45), 2)
        var samples: [Float] = []
        samples.reserveCapacity(64)
        for pIdx in 0..<patchCount {
            let py = pIdx / gridDim, px = pIdx % gridDim
            let dx = cropRect.x + (Float(px) + 0.5) / Float(gridDim) * spanU
            let dy = cropRect.y + (Float(py) + 0.5) / Float(gridDim) * spanV
            let (suN, svN) = Self.displayToSensorUV(dx, dy, rotation90CW: rotation90CW)
            let su = Int(min(max(suN * Float(dW - 1), 0), Float(dW - 1)))
            let sv = Int(min(max(svN * Float(dH - 1), 0), Float(dH - 1)))
            let u0 = max(0, su - radU), u1 = min(dW - 1, su + radU)
            let v0 = max(0, sv - radV), v1 = min(dH - 1, sv + radV)
            var ok = 0, tot = 0
            samples.removeAll(keepingCapacity: true)
            for vy in stride(from: v0, through: v1, by: 2) {
                let row = dPtr.advanced(by: vy * dStride)
                for ux in stride(from: u0, through: u1, by: 2) {
                    let z = row[ux]
                    if z.isFinite && z > 0.08 && z < maxDepth {
                        ok += 1
                        samples.append(z)
                    }
                    tot += 1
                }
            }
            valid[pIdx] = (tot > 0 && Float(ok) / Float(tot) > 0.25)
            if !samples.isEmpty {
                let index = min(samples.count - 1, Int(Float(samples.count) * 0.30))
                depthMeters[pIdx] = DepthSelection.sample(&samples, at: index)
            }
        }
        return (valid, depthMeters)
    }

    /// Per-patch close-up ring gate derived from LiDAR depth via `projectedDiameterFraction`.
    func patchCloseUpRingWeights(
        depthMeters: [Float],
        focalPx: Float,
        frameWidth: Int,
        frameHeight: Int
    ) -> [Float] {
        var weights = [Float](repeating: 0, count: patchCount)
        for pIdx in 0..<patchCount {
            let z = depthMeters[pIdx]
            guard z.isFinite, z > 0 else { continue }
            let fraction = Self.projectedDiameterFraction(
                objectDiameter: objectDiameter,
                focalPx: focalPx,
                depthMeters: z,
                frameWidth: frameWidth,
                frameHeight: frameHeight
            )
            weights[pIdx] = Self.closeUpRingWeight(projectedDiameterFraction: fraction)
        }
        return weights
    }

    /// Run one DINOv2-Reg4 pass on `cropRectDisplay` and return the contrastive
    /// `top5_fg - 0.75 * top5_bg` heatmap plus the standard FG similarity matrix, optional
    /// close-up FG similarity matrix (only when any patch weight is positive), and CLS token.
    func scoreContrastiveHeatmap(
        gpuFrame: GPUFrameSnapshot,
        renderer: MetalCropRenderer,
        rotation90CW: UInt32,
        cropRectDisplay: SIMD4<Float>,
        closeUpPatchWeights: [Float]? = nil
    ) throws -> (
        scores: [Float], fgSim: [Float], closeUpFgSim: [Float]?, clsToken: [Float]
    )? {
        guard renderer.sampleFrameForDINOv2(
            frame: gpuFrame,
            rotation90CW: rotation90CW,
            cropRectDisplay: cropRectDisplay,
            rgbDst: rgbInputArray.dataPointer
        ) else { return nil }
        let provider = try MLDictionaryFeatureProvider(dictionary: [
            "rgb": MLFeatureValue(multiArray: rgbInputArray),
        ])
        let out = try dinoModel.prediction(from: provider)
        guard let qArr = out.featureValue(for: "patch_tokens")?.multiArrayValue,
              qArr.count == patchCount * descriptorDimension else { return nil }
        guard let clsArr = out.featureValue(for: "cls_token")?.multiArrayValue,
              clsArr.count == descriptorDimension else { return nil }
        let qPtr = qArr.dataPointer.assumingMemoryBound(to: Float.self)
        let clsPtr = clsArr.dataPointer.assumingMemoryBound(to: Float.self)
        var clsToken = Array(UnsafeBufferPointer(start: clsPtr, count: descriptorDimension))
        guard Self.normalizeEmbedding(&clsToken) else { return nil }

        let fgSim = similarityMatrix(queryPtr: qPtr, bankT: fgBankT, bankCount: fgCount)
        let bgSim = similarityMatrix(queryPtr: qPtr, bankT: bgBankT, bankCount: bgCount)
        let fgTop5 = top5MeanSimilarity(sim: fgSim, bankCount: fgCount)
        let bgTop5 = top5MeanSimilarity(sim: bgSim, bankCount: bgCount)
        var scores = [Float](repeating: 0, count: patchCount)
        for i in 0..<patchCount {
            scores[i] = fgTop5[i] - 0.75 * bgTop5[i]
        }

        var closeUpFgSim: [Float]? = nil
        if closeUpFgCount > 0,
           let weights = closeUpPatchWeights,
           weights.count == patchCount,
           weights.contains(where: { $0 > 0 }) {
            let cuSim = similarityMatrix(
                queryPtr: qPtr, bankT: closeUpFgBankT, bankCount: closeUpFgCount
            )
            let cuTop5 = top5MeanSimilarity(sim: cuSim, bankCount: closeUpFgCount)
            for i in 0..<patchCount {
                let w = weights[i]
                guard w > 0 else { continue }
                let cuScore = cuTop5[i] - 0.75 * bgTop5[i]
                scores[i] = Self.blendCloseUpScore(
                    standard: scores[i], closeUp: cuScore, weight: w
                )
            }
            closeUpFgSim = cuSim
        }
        return (scores: scores, fgSim: fgSim, closeUpFgSim: closeUpFgSim, clsToken: clsToken)
    }

    static let closeUpProjectedDiameterFraction: Float = 1.0

    /// Smooth LiDAR-distance gate for the close-up template ring.
    /// Strictly zero below `0.80` (normal/distant frames are completely protected from
    /// close-up templates), ramps linearly to `1.0` at `1.05`.
    static func closeUpRingWeight(projectedDiameterFraction: Float) -> Float {
        guard projectedDiameterFraction.isFinite else { return 0 }
        let start: Float = 0.80
        let full: Float = 1.05
        if projectedDiameterFraction < start { return 0 }
        if projectedDiameterFraction >= full { return 1 }
        return min(max((projectedDiameterFraction - start) / (full - start), 0), 1)
    }

    /// Blend a standard-ring contrastive score with an optional close-up-ring score.
    /// At `weight == 0` it is bit-exact to the standard score.
    static func blendCloseUpScore(standard: Float, closeUp: Float, weight: Float) -> Float {
        guard weight.isFinite, weight > 0 else { return standard }
        let w = min(max(weight, 0), 1)
        return standard + w * max(0, closeUp - standard)
    }

    /// Dynamic upper LiDAR detection depth for a CAD object; parts `<= 0.88 m` keep
    /// the legacy `2.2 m` limit, larger CADs scale up to a `4.5 m` cap.
    static func maxLiDARDetectionDepth(objectDiameter: Float) -> Float {
        guard objectDiameter.isFinite, objectDiameter > 0 else { return 2.2 }
        return max(2.2, min(4.5, objectDiameter * 2.5))
    }

    /// Estimated full-CAD pixel diameter at the observed depth divided by the frame's
    /// short side. Pure geometry: `focalPx * objectDiameter / depth / shortSidePx`.
    static func projectedDiameterFraction(
        objectDiameter: Float,
        focalPx: Float,
        depthMeters: Float,
        frameWidth: Int,
        frameHeight: Int
    ) -> Float {
        guard objectDiameter.isFinite, objectDiameter > 0,
              focalPx.isFinite, focalPx > 0,
              depthMeters.isFinite, depthMeters > 0.01 else { return 0 }
        let shortSide = Float(min(frameWidth, frameHeight))
        guard shortSide > 0 else { return 0 }
        return (focalPx * objectDiameter / depthMeters) / shortSide
    }

    static func isCloseUpLargeObject(projectedDiameterFraction: Float) -> Bool {
        projectedDiameterFraction.isFinite
            && projectedDiameterFraction >= closeUpProjectedDiameterFraction
    }

    /// Conservative, pure pre-gate against only gross metric-size or global-appearance mismatches.
    static func passesPhysicalAndGlobalPreGate(
        objectDiameter: Float,
        foregroundExtentMeters: Float?,
        globalClsSimilarity: Float,
        isPartialOrClipped: Bool,
        hasSupportPlane: Bool,
        peakScore: Float
    ) -> Bool {
        // Partial/occluded observations have systematically underestimated metric extents.
        guard !isPartialOrClipped else { return true }
        guard objectDiameter.isFinite, objectDiameter > 0 else { return true }

        if hasSupportPlane, let extent = foregroundExtentMeters, extent.isFinite, extent > 0 {
            if extent < objectDiameter * 0.28 { return false }
            if extent > objectDiameter * 2.40 && peakScore < 0.48 { return false }
        }

        guard globalClsSimilarity.isFinite, globalClsSimilarity > -0.99 else { return true }
        if globalClsSimilarity < 0.14 && peakScore < 0.42 {
            return false
        }
        if let extent = foregroundExtentMeters, extent.isFinite,
           (extent < objectDiameter * 0.45 || extent > objectDiameter * 1.85),
           globalClsSimilarity < 0.22 {
            return false
        }
        return true
    }

    // MARK: - Heatmap Evaluation & Crop Selection

    /// Evaluate the DINOv2 contrastive heatmap and pick the active crop. Handles both the
    /// user-guided focused tap path (`hintSensorUV != nil`) and the standard 2-pass
    /// coarse-to-fine zoom path.
    func evaluateHeatmapAndSelectCrop(
        gpuFrame: GPUFrameSnapshot,
        depthPtr dPtr: UnsafePointer<Float>,
        dW: Int,
        dH: Int,
        dStride: Int,
        K: simd_float3x3,
        KDepth: simd_float3x3,
        focalPx: Float,
        maxDepth: Float,
        seedMaxDepth: Float,
        renderer: MetalCropRenderer,
        rotation90CW: UInt32,
        hintSensorUV: SIMD2<Float>?
    ) throws -> HeatmapSelection? {
        // Per-patch LiDAR validity + close-up ring gate for any cropRectDisplay
        func computeDepthGate(cropRect: SIMD4<Float>) -> (valid: [Bool], weights: [Float]) {
            let summary = patchLiDARDepthSummaries(
                dPtr: UnsafePointer(dPtr),
                dW: dW, dH: dH, dStride: dStride,
                cropRect: cropRect,
                maxDepth: maxDepth,
                rotation90CW: rotation90CW
            )
            let weights = patchCloseUpRingWeights(
                depthMeters: summary.depthMeters,
                focalPx: focalPx,
                frameWidth: gpuFrame.obsWidth,
                frameHeight: gpuFrame.obsHeight
            )
            return (summary.valid, weights)
        }

        var cropRect = SIMD4<Float>(0, 0, 1, 1)
        var heatmap: [Float]
        var fgSim: [Float]
        var closeUpFgSim: [Float]?
        var activeCloseUpWeights: [Float]
        var globalClsSimilarity: Float = -1
        var validPatch: [Bool]
        var hintedSeedFallback: SIMD3<Float>? = nil
        var hintedDisplayUV: (Float, Float)? = nil

        if let hintUV = Self.validHintSensorUV(hintSensorUV) {
            // User-guided Tap-to-Detect: sample LiDAR depth directly at the tapped pixel,
            // build a single focused crop around the tap, and skip global Pass-1 hunting.
            let (cxN, cyN) = Self.sensorToDisplayUV(hintUV.x, hintUV.y, rotation90CW: rotation90CW)
            hintedDisplayUV = (cxN, cyN)
            let du1 = Int(min(max(hintUV.x * Float(dW - 1), 0), Float(dW - 1)))
            let dv1 = Int(min(max(hintUV.y * Float(dH - 1), 0), Float(dH - 1)))
            var vz: [Float] = []
            for radiusPx in [8, 16] {
                vz.removeAll(keepingCapacity: true)
                for vy in max(0, dv1 - radiusPx)...min(dH - 1, dv1 + radiusPx) {
                    let row = dPtr.advanced(by: vy * dStride)
                    for ux in max(0, du1 - radiusPx)...min(dW - 1, du1 + radiusPx) {
                        let z = row[ux]
                        if z.isFinite && z > 0.08 && z < seedMaxDepth { vz.append(z) }
                    }
                }
                if vz.count >= 4 { break }
            }
            if vz.count >= 4 {
                let estZ = DepthSelection.sample(&vz, at: Int(Float(vz.count) * 0.30))
                let surfacePt = SIMD3<Float>(
                    (hintUV.x * Float(dW) - KDepth[2][0]) * estZ / KDepth[0][0],
                    (hintUV.y * Float(dH) - KDepth[2][1]) * estZ / KDepth[1][1],
                    estZ
                )
                let viewDir = simd_normalize(surfacePt)
                hintedSeedFallback = surfacePt + viewDir * (0.38 * objectDiameter * 0.5)

                let displayWidthSensor = (rotation90CW == 1 || rotation90CW == 3) ? Float(gpuFrame.obsHeight) : Float(gpuFrame.obsWidth)
                let displayFocal = (rotation90CW == 1 || rotation90CW == 3) ? K[1][1] : K[0][0]
                let projFrac = (displayFocal * objectDiameter / max(estZ, 0.1)) / max(displayWidthSensor, 1.0)
                if projFrac < 0.55 {
                    let winF = min(max(projFrac * 2.5, 0.28), 0.72)
                    let u0n = min(max(cxN - winF * 0.5, 0.0), 1.0 - winF)
                    let v0n = min(max(cyN - winF * 0.5, 0.0), 1.0 - winF)
                    cropRect = SIMD4<Float>(u0n, v0n, u0n + winF, v0n + winF)
                }
            } else {
                let winF: Float = 0.50
                let u0n = min(max(cxN - winF * 0.5, 0.0), 1.0 - winF)
                let v0n = min(max(cyN - winF * 0.5, 0.0), 1.0 - winF)
                cropRect = SIMD4<Float>(u0n, v0n, u0n + winF, v0n + winF)
            }
            let hintedDepth = computeDepthGate(cropRect: cropRect)
            guard let hintPass = try scoreContrastiveHeatmap(
                gpuFrame: gpuFrame, renderer: renderer, rotation90CW: rotation90CW,
                cropRectDisplay: cropRect, closeUpPatchWeights: hintedDepth.weights
            ) else { return nil }
            heatmap = hintPass.scores
            fgSim = hintPass.fgSim
            closeUpFgSim = hintPass.closeUpFgSim
            activeCloseUpWeights = hintedDepth.weights
            globalClsSimilarity = maximumGlobalClsSimilarity(
                for: hintPass.clsToken,
                includeCloseUp: hintedDepth.weights.contains(where: { $0 > 0 })
            )
            validPatch = hintedDepth.valid
            // Restrict peak search near the tapped point inside the crop so distant clutter
            // at the edge of the crop cannot hijack the user's explicit tap.
            let spanUHint = max(cropRect.z - cropRect.x, 1e-4)
            let spanVHint = max(cropRect.w - cropRect.y, 1e-4)
            let tapPatchX = ((cxN - cropRect.x) / spanUHint) * Float(gridDim) - 0.5
            let tapPatchY = ((cyN - cropRect.y) / spanVHint) * Float(gridDim) - 0.5
            let maxPatchRadius = max(Float(gridDim) * 0.38, 4.5)
            var gated = validPatch
            var keptCount = 0
            for i in 0..<patchCount where gated[i] {
                let px = Float(i % gridDim)
                let py = Float(i / gridDim)
                if hypot(px - tapPatchX, py - tapPatchY) > maxPatchRadius {
                    gated[i] = false
                } else {
                    keptCount += 1
                }
            }
            if keptCount >= 4 {
                validPatch = gated
            }
        } else {
            // 2. Pass 1: Full-frame contrastive DINOv2-Reg4 (~3.5 ms on ANE)
            let pass1Depth = computeDepthGate(cropRect: cropRect)
            guard let pass1 = try scoreContrastiveHeatmap(
                gpuFrame: gpuFrame, renderer: renderer, rotation90CW: rotation90CW,
                cropRectDisplay: cropRect, closeUpPatchWeights: pass1Depth.weights
            ) else { return nil }
            heatmap = pass1.scores
            fgSim = pass1.fgSim
            closeUpFgSim = pass1.closeUpFgSim
            activeCloseUpWeights = pass1Depth.weights
            validPatch = pass1Depth.valid

            // 3. Optional Pass 2 (+3.5 ms): Coarse-to-fine zoom if the CAD object is small/distant
            var p1Best = -1
            var p1Val: Float = -9.0
            for i in 0..<patchCount where validPatch[i] && heatmap[i] > p1Val {
                p1Val = heatmap[i]; p1Best = i
            }
            if p1Best >= 0 {
                let py1 = p1Best / gridDim, px1 = p1Best % gridDim
                let cxN = (Float(px1) + 0.5) / Float(gridDim)
                let cyN = (Float(py1) + 0.5) / Float(gridDim)
                let (suN, svN) = Self.displayToSensorUV(cxN, cyN, rotation90CW: rotation90CW)
                let du1 = Int(min(max(suN * Float(dW - 1), 0), Float(dW - 1)))
                let dv1 = Int(min(max(svN * Float(dH - 1), 0), Float(dH - 1)))
                var vz: [Float] = []
                for vy in max(0, dv1 - 6)...min(dH - 1, dv1 + 6) {
                    let row = dPtr.advanced(by: vy * dStride)
                    for ux in max(0, du1 - 8)...min(dW - 1, du1 + 8) {
                        let z = row[ux]
                        if z.isFinite && z > 0.08 && z < seedMaxDepth { vz.append(z) }
                    }
                }
                if vz.count >= 4 {
                    let estZ = DepthSelection.sample(&vz, at: Int(Float(vz.count) * 0.30))
                    // Effective focal length along display horizontal axis
                    let displayWidthSensor = (rotation90CW == 1 || rotation90CW == 3) ? Float(gpuFrame.obsHeight) : Float(gpuFrame.obsWidth)
                    let displayFocal = (rotation90CW == 1 || rotation90CW == 3) ? K[1][1] : K[0][0]
                    let projFrac = (displayFocal * objectDiameter / max(estZ, 0.1)) / max(displayWidthSensor, 1.0)
                    // A full-frame CLS embedding is useful whenever the target occupies a
                    // substantial fraction of the view (>= 0.30); smaller targets run a
                    // zoomed Pass 2 below, closing the former [0.30, 0.35) dead zone.
                    if projFrac >= 0.30 {
                        let includeCloseUp = Self.closeUpRingWeight(projectedDiameterFraction: projFrac) > 0
                        globalClsSimilarity = maximumGlobalClsSimilarity(
                            for: pass1.clsToken, includeCloseUp: includeCloseUp
                        )
                    }
                    if projFrac < 0.30 {
                        let winF = min(max(projFrac * 2.4, 0.28), 0.50)
                        let u0n = min(max(cxN - winF * 0.5, 0.0), 1.0 - winF)
                        let v0n = min(max(cyN - winF * 0.5, 0.0), 1.0 - winF)
                        let zoomRect = SIMD4<Float>(u0n, v0n, u0n + winF, v0n + winF)
                        let zoomDepth = computeDepthGate(cropRect: zoomRect)
                        if let zoomPass = try scoreContrastiveHeatmap(
                            gpuFrame: gpuFrame, renderer: renderer, rotation90CW: rotation90CW,
                            cropRectDisplay: zoomRect, closeUpPatchWeights: zoomDepth.weights
                        ) {
                            cropRect = zoomRect
                            heatmap = zoomPass.scores
                            fgSim = zoomPass.fgSim
                            closeUpFgSim = zoomPass.closeUpFgSim
                            activeCloseUpWeights = zoomDepth.weights
                            globalClsSimilarity = maximumGlobalClsSimilarity(
                                for: zoomPass.clsToken,
                                includeCloseUp: zoomDepth.weights.contains(where: { $0 > 0 })
                            )
                            validPatch = zoomDepth.valid
                        }
                    }
                }
            }
        }

        return HeatmapSelection(
            cropRect: cropRect,
            heatmap: heatmap,
            fgSim: fgSim,
            closeUpFgSim: closeUpFgSim,
            activeCloseUpWeights: activeCloseUpWeights,
            globalClsSimilarity: globalClsSimilarity,
            validPatch: validPatch,
            hintedSeedFallback: hintedSeedFallback,
            hintedDisplayUV: hintedDisplayUV
        )
    }
}
