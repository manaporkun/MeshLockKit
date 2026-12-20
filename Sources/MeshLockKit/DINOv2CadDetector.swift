import Accelerate
import CoreML
import CoreVideo
import Foundation
import simd

/// General, CAD-conditioned on-device object detector using DINOv2-Small-Reg4 (Apache-2.0) on ANE.
///
/// Zero class-specific or distractor-specific rules (no hand/bottle/mug/keyboard heuristics!):
/// 1. At CAD load time (~120 ms), renders 24 Fibonacci viewpoints of ANY CAD mesh on Metal GPU
///    over a black background and indexes both:
///    - Foreground CAD patch descriptors (`cov > 0.70`, `[D, fgCount]` pre-transposed for `vDSP_mmul`)
///    - Background patch descriptors (`cov < 0.01`, `[D, bgCount]`)
/// 2. On `Find & Align` (~3.5 ms), runs DINOv2-Reg4 on the upright frame and computes the
///    contrastive CAD heatmap `top5_fg - 0.75 * top5_bg`, gated to patches with valid LiDAR depth.
/// 3. If the Pass-1 peak corresponds to a small/distant object (`projWidth < 0.30` of frame), runs a
///    2nd coarse-to-fine zoomed DINOv2 pass (+3.5 ms) centered on the peak for 3x sharper localization.
/// 4. Back-projects the core hot component with squared excess weights and foreground `p30` depth
///    into 1–4 candidate 3D seeds (with outward edge-shift seeds when clipped by a frame border).
final class DINOv2CadDetector: @unchecked Sendable {
    struct DetectionResult {
        let seedCentersCam: [SIMD3<Float>]
        /// Primary heatmap peak centroid (plus bimodal foreground centroid when hollow/thin).
        let primarySeeds: [SIMD3<Float>]
        /// Secondary heatmap peak centroid (peak #2, plus bimodal foreground centroid if any).
        let secondarySeeds: [SIMD3<Float>]
        /// Synthetic outward shift seeds generated for clipped or occluded detections.
        let shiftSeeds: [SIMD3<Float>]
        let peakScore: Float
        let isPartialOrClipped: Bool
        /// Expected full-CAD diameter in pixels divided by the frame's short side at
        /// the observed LiDAR depth. Values >= 1 mean the full part cannot fit in view.
        let projectedDiameterFraction: Float
        let isCloseUpView: Bool
        let globalClsSimilarity: Float
        let foregroundExtentMeters: Float?
        /// Top-K viewpoint prior rotations in native sensor OpenCV camera axes
        /// (`R_cam_from_cad` view directions), voted by the core hot patches.
        let priorRotations: [simd_float3x3]
        let priorViewIds: [Int]
        /// Optional depth-aware RGB-D foreground mask isolating the CAD from desk plane & touching clutter.
        let foregroundMask: ForegroundSegmentationResult?
        let elapsedMs: Double

        /// A quarter turn can move the visible part of a clipped target onto
        /// stronger image patches. Widen the retry band only for plausible
        /// foreground objects at working distance. Every retry still has to
        /// clear the original, model-specific acceptance threshold.
        func shouldProbeOtherRotations(minimum: Float, objectDiameter: Float) -> Bool {
            guard peakScore.isFinite, peakScore < minimum else { return false }
            if peakScore >= minimum - 0.035 { return true }
            guard peakScore >= minimum - 0.070, isPartialOrClipped,
                  projectedDiameterFraction >= 0.30, !isCloseUpView,
                  globalClsSimilarity.isFinite, globalClsSimilarity >= 0.22,
                  foregroundMask?.supportPlaneHeight?.isFinite == true,
                  objectDiameter > 0, objectDiameter.isFinite,
                  let extent = foregroundExtentMeters else { return false }
            return extent >= 0.75 * objectDiameter && extent <= 1.25 * objectDiameter
        }
    }

    let dinoModel: MLModel
    /// CoreML bundle name (for example `DINOv2Small` or `DINOv3Base`) used to load this detector.
    let modelName: String
    /// Optional calibrated detection threshold embedded by `export_lora_coreml.py` in CoreML metadata.
    let recommendedMinimumDetectionScore: Float?
    /// Optional adapter identifier embedded in CoreML user-defined metadata (nil for stock DINOv2).
    let adapterIdentifier: String?
    let rgbInputArray: MLMultiArray
    /// Descriptor dimension `D` inspected from the Core ML model outputs (`patch_tokens [1, 256, D]`).
    let descriptorDimension: Int
    let gridDim = 16 // 224 / 14
    let patchCount = 256

    /// Pre-transposed `[D, count]` matrices for zero-warning `vDSP_mmul` (`[256, D] x [D, count]`).
    var fgBankT: [Float] = []
    var fgCount: Int = 0
    /// Dedicated close-up foreground ring bank, kept separate from the standard ring.
    var closeUpFgBankT: [Float] = []
    var closeUpFgCount: Int = 0
    var bgBankT: [Float] = []
    var bgCount: Int = 0
    /// Standard-ring template viewpoint (0..<24) each foreground token came from.
    var fgViewIds: [Int] = []
    /// Close-up-ring template viewpoint each close-up foreground token came from.
    var closeUpFgViewIds: [Int] = []
    /// Combined standard + close-up rendered template rotations (`R_cam_from_cad`, unrotated axes).
    var templateRotations: [simd_float3x3] = []
    /// L2-normalized CLS embeddings from every rendered CAD viewpoint (standard + close-up).
    var templateClsTokens: [[Float]] = []
    var templateMetadata: [TemplateViewMetadata] = []
    /// Per-template-view classification (`true` = close-up ring) from metadata + object diameter.
    var isCloseUpTemplateView: [Bool] = []
    var objectDiameter: Float

    var activeTemplateViewCount: Int { templateRotations.count }
    var activeFgTokenCount: Int { fgCount + closeUpFgCount }
    var activeCloseUpFgTokenCount: Int { closeUpFgCount }
    var activeBgTokenCount: Int { bgCount }
    var activeObjectDiameter: Float { objectDiameter }

    init(
        mesh: CADTrackingMesh,
        renderer: MetalCropRenderer,
        coreMLDirectory: URL? = nil,
        modelName: String = "DINOv2Small",
        templates: TemplateBankSource = .autoGenerated()
    ) throws {
        let normalizedName = modelName.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !normalizedName.isEmpty else {
            throw NSError(
                domain: "DINOv2CadDetector",
                code: 1,
                userInfo: [NSLocalizedDescriptionKey: "Detector model name cannot be empty"]
            )
        }
        self.objectDiameter = mesh.diameter
        self.modelName = normalizedName

        let cfg = MLModelConfiguration()
        cfg.computeUnits = .cpuAndNeuralEngine
        guard let model = try CoreMLModelLocator.loadModel(
            named: normalizedName, in: coreMLDirectory, configuration: cfg
        ) else {
            throw NSError(
                domain: "DINOv2CadDetector",
                code: 1,
                userInfo: [NSLocalizedDescriptionKey: "Missing \(normalizedName).mlmodelc or \(normalizedName).mlpackage. Pass MeshLockConfig.coreMLDirectory or stage it in the app bundle (export the CoreML bundles or pass MeshLockConfig.coreMLDirectory)."]
            )
        }
        let modelDescription = model.modelDescription
        let creatorMeta = modelDescription.metadata[.creatorDefinedKey] as? [String: Any]
        if let rawScore = creatorMeta?["meshlock_min_detection_score"] as? String,
           let parsed = Float(rawScore),
           parsed.isFinite && parsed > 0 && parsed < 1 {
            self.recommendedMinimumDetectionScore = parsed
        } else {
            self.recommendedMinimumDetectionScore = nil
        }
        self.adapterIdentifier = creatorMeta?["meshlock_adapter"] as? String
        guard let patchShape = modelDescription.outputDescriptionsByName["patch_tokens"]?
                .multiArrayConstraint?.shape.map({ $0.intValue }),
              let clsShape = modelDescription.outputDescriptionsByName["cls_token"]?
                .multiArrayConstraint?.shape.map({ $0.intValue }) else {
            throw NSError(
                domain: "DINOv2CadDetector",
                code: 5,
                userInfo: [NSLocalizedDescriptionKey: "DINOv2 model is missing required multi-array outputs patch_tokens and cls_token"]
            )
        }
        self.descriptorDimension = try Self.parseDescriptorDimension(
            patchTokensShape: patchShape,
            clsTokenShape: clsShape
        )
        self.dinoModel = model
        self.rgbInputArray = try MLMultiArray(shape: [1, 3, 224, 224], dataType: .float32)

        try applyTemplateBank(templates, mesh: mesh, renderer: renderer)
    }

    /// Parse and validate the detector's dynamic descriptor dimension from its output shapes.
    /// Requires `patch_tokens` of shape `[1, 256, D]` and `cls_token` of shape `[1, D]`
    /// with `D > 0` and the same `D` for both tensors.
    static func parseDescriptorDimension(
        patchTokensShape: [Int],
        clsTokenShape: [Int]
    ) throws -> Int {
        let expectedPatchCount = 256
        guard patchTokensShape.count == 3,
              patchTokensShape[0] == 1,
              patchTokensShape[1] == expectedPatchCount,
              patchTokensShape[2] > 0 else {
            throw NSError(
                domain: "DINOv2CadDetector",
                code: 5,
                userInfo: [NSLocalizedDescriptionKey: "DINOv2 patch_tokens shape \(patchTokensShape) is invalid; expected [1, \(expectedPatchCount), D] with D > 0"]
            )
        }
        let descriptorDim = patchTokensShape[2]
        guard clsTokenShape == [1, descriptorDim] else {
            throw NSError(
                domain: "DINOv2CadDetector",
                code: 5,
                userInfo: [NSLocalizedDescriptionKey: "DINOv2 cls_token shape \(clsTokenShape) does not match patch_tokens descriptor dimension \(descriptorDim); expected [1, \(descriptorDim)]"]
            )
        }
        return descriptorDim
    }

    /// Rebuild the 24-viewpoint CAD template bank on Metal+ANE (~120 ms) when switching CAD models,
    /// without reloading DINOv2 CoreML weights.
    func rebuildCADTemplateBank(mesh: CADTrackingMesh, renderer: MetalCropRenderer) throws {
        try applyTemplateBank(.autoGenerated(), mesh: mesh, renderer: renderer)
    }

    /// Soft centre-of-frame weighting for Auto-Lock presence: 1 at the image centre,
    /// tapering to 0.70 at the corners so off-centre background matches are less eager.
    static func centerPriorWeight(
        normalizedX: Float, normalizedY: Float, maxPenalty: Float = 0.30
    ) -> Float {
        let dx = normalizedX - 0.5
        let dy = normalizedY - 0.5
        let r2 = dx * dx + dy * dy
        let normalized = min(max(r2 / 0.5, 0), 1) // corners are r2 == 0.5
        return 1 - maxPenalty * normalized
    }

    /// Soft working-distance weighting from the CAD's expected projected diameter fraction:
    /// normal handheld framing is unpenalised; objects far too small (or impossibly large
    /// compared with the frame) taper smoothly rather than being hard-rejected.
    static func workingDistancePriorWeight(
        depthMeters: Float,
        objectDiameter: Float,
        focalPx: Float,
        frameWidth: Int,
        frameHeight: Int
    ) -> Float {
        let fraction = projectedDiameterFraction(
            objectDiameter: objectDiameter,
            focalPx: focalPx,
            depthMeters: depthMeters,
            frameWidth: frameWidth,
            frameHeight: frameHeight
        )
        guard fraction.isFinite, fraction > 0 else { return 0.70 }
        if fraction < 0.06 {
            return max(0.65, fraction / 0.06)
        }
        if fraction > 1.20 {
            return max(0.80, 1.0 - 0.05 * (fraction - 1.20))
        }
        return 1.0
    }

    /// Ultra-fast (~3.5 ms) single-pass contrastive DINOv2 presence check for hands-free Auto-Lock.
    /// Returns the peak contrastive CAD similarity over patches with valid LiDAR depth
    /// (`0.08m..maxLiDARDetectionDepth(objectDiameter)`),
    /// modulated by soft centre-of-frame and working-distance priors (both 1.0 for normal
    /// centred handheld framing, so the calibrated threshold is unchanged there).
    func quickPresenceCheck(
        gpuFrame: GPUFrameSnapshot,
        depthBuffer: CVPixelBuffer,
        renderer: MetalCropRenderer,
        rotation90CW: UInt32
    ) throws -> Float {
        guard CVPixelBufferLockBaseAddress(depthBuffer, .readOnly) == kCVReturnSuccess else { return 0 }
        defer { CVPixelBufferUnlockBaseAddress(depthBuffer, .readOnly) }
        let dW = CVPixelBufferGetWidth(depthBuffer)
        let dH = CVPixelBufferGetHeight(depthBuffer)
        guard let dBase = CVPixelBufferGetBaseAddress(depthBuffer) else { return 0 }
        let dStride = CVPixelBufferGetBytesPerRow(depthBuffer) / MemoryLayout<Float>.stride
        let dPtr = dBase.assumingMemoryBound(to: Float.self)

        let focalPx = 0.5 * (gpuFrame.K[0][0] + gpuFrame.K[1][1])
        let maxDepth = Self.maxLiDARDetectionDepth(objectDiameter: objectDiameter)
        let summaries = patchLiDARDepthSummaries(
            dPtr: UnsafePointer(dPtr),
            dW: dW, dH: dH, dStride: dStride,
            cropRect: SIMD4<Float>(0, 0, 1, 1),
            maxDepth: maxDepth,
            rotation90CW: rotation90CW
        )
        let closeUpWeights = patchCloseUpRingWeights(
            depthMeters: summaries.depthMeters,
            focalPx: focalPx,
            frameWidth: gpuFrame.obsWidth,
            frameHeight: gpuFrame.obsHeight
        )
        guard let heatmap = try scoreContrastiveHeatmap(
            gpuFrame: gpuFrame,
            renderer: renderer,
            rotation90CW: rotation90CW,
            cropRectDisplay: SIMD4<Float>(0, 0, 1, 1),
            closeUpPatchWeights: closeUpWeights
        )?.scores else { return 0 }

        var best: Float = -1.0
        for pIdx in 0..<patchCount {
            let v = heatmap[pIdx]
            if v <= -0.5 { continue }
            let py = pIdx / gridDim, px = pIdx % gridDim
            let nx = (Float(px) + 0.5) / Float(gridDim)
            let ny = (Float(py) + 0.5) / Float(gridDim)
            let (suN, svN) = Self.displayToSensorUV(nx, ny, rotation90CW: rotation90CW)
            let su = Int(min(max(suN * Float(dW - 1), 0), Float(dW - 1)))
            let sv = Int(min(max(svN * Float(dH - 1), 0), Float(dH - 1)))
            let z = dPtr[sv * dStride + su]
            guard z.isFinite && z > 0.08 && z < maxDepth else { continue }
            let weighted = v
                * Self.centerPriorWeight(normalizedX: nx, normalizedY: ny)
                * Self.workingDistancePriorWeight(
                    depthMeters: z,
                    objectDiameter: objectDiameter,
                    focalPx: focalPx,
                    frameWidth: gpuFrame.obsWidth,
                    frameHeight: gpuFrame.obsHeight
                )
            if weighted > best { best = weighted }
        }
        return best > -0.5 ? max(0, best) : 0
    }

    // MARK: - UV Rotation Helpers

    /// Map an upright display normalized coordinate -> native sensor normalized coordinate.
    static func displayToSensorUV(
        _ dx: Float,
        _ dy: Float,
        rotation90CW: UInt32
    ) -> (Float, Float) {
        switch rotation90CW {
        case 1:  return (dy, 1.0 - dx)       // Portrait
        case 2:  return (1.0 - dx, 1.0 - dy) // Landscape-left
        case 3:  return (1.0 - dy, dx)       // Portrait upside-down
        default: return (dx, dy)
        }
    }

    /// Normalize an optional user tap hint once at the API boundary. Invalid hints
    /// (NaN/Inf/out-of-range) become `nil` so they cannot disable detection gates.
    static func validHintSensorUV(_ hint: SIMD2<Float>?) -> SIMD2<Float>? {
        guard let hint,
              hint.x.isFinite, hint.y.isFinite,
              hint.x >= 0, hint.x <= 1,
              hint.y >= 0, hint.y <= 1 else { return nil }
        return hint
    }

    /// Inverse map: native sensor normalized coordinate -> upright display normalized coordinate.
    static func sensorToDisplayUV(
        _ su: Float,
        _ sv: Float,
        rotation90CW: UInt32
    ) -> (Float, Float) {
        switch rotation90CW {
        case 1:  return (1.0 - sv, su)
        case 2:  return (1.0 - su, 1.0 - sv)
        case 3:  return (sv, 1.0 - su)
        default: return (su, sv)
        }
    }

    // MARK: - Detection

    /// Detect the CAD model anywhere in the live camera frame using contrastive DINOv2-Reg4 + LiDAR depth.
    /// When `hintSensorUV` (normalized sensor `(0...1, 0...1)`) is provided from a user tap on the
    /// target object, detection focuses directly on a zoomed crop around the tap, skips full-frame
    /// background hunting, and anchors the primary 3D seed on the tapped LiDAR foreground cluster.
    func detect(
        gpuFrame: GPUFrameSnapshot,
        depthBuffer: CVPixelBuffer,
        rgbBuffer: CVPixelBuffer? = nil,
        K: simd_float3x3,
        gravityUpInCvCam: SIMD3<Float>,
        renderer: MetalCropRenderer,
        rotation90CW: UInt32,
        hintSensorUV: SIMD2<Float>? = nil
    ) throws -> DetectionResult? {
        let t0 = CFAbsoluteTimeGetCurrent()
        let validHint = Self.validHintSensorUV(hintSensorUV)

        // 1. Lock LiDAR depth once
        guard CVPixelBufferLockBaseAddress(depthBuffer, .readOnly) == kCVReturnSuccess else { return nil }
        defer { CVPixelBufferUnlockBaseAddress(depthBuffer, .readOnly) }
        let dW = CVPixelBufferGetWidth(depthBuffer)
        let dH = CVPixelBufferGetHeight(depthBuffer)
        guard let dBase = CVPixelBufferGetBaseAddress(depthBuffer) else { return nil }
        let dStride = CVPixelBufferGetBytesPerRow(depthBuffer) / MemoryLayout<Float>.stride
        let dPtr = dBase.assumingMemoryBound(to: Float.self)

        let scaleX = Float(dW) / Float(gpuFrame.obsWidth)
        let scaleY = Float(dH) / Float(gpuFrame.obsHeight)
        var KDepth = K
        KDepth[0][0] *= scaleX
        KDepth[2][0] *= scaleX
        KDepth[1][1] *= scaleY
        KDepth[2][1] *= scaleY

        let maxDepth = Self.maxLiDARDetectionDepth(objectDiameter: objectDiameter)
        let seedMaxDepth = maxDepth + 0.3
        let focalPx = 0.5 * (K[0][0] + K[1][1])

        guard let selection = try evaluateHeatmapAndSelectCrop(
            gpuFrame: gpuFrame,
            depthPtr: UnsafePointer(dPtr),
            dW: dW,
            dH: dH,
            dStride: dStride,
            K: K,
            KDepth: KDepth,
            focalPx: focalPx,
            maxDepth: maxDepth,
            seedMaxDepth: seedMaxDepth,
            renderer: renderer,
            rotation90CW: rotation90CW,
            hintSensorUV: validHint
        ) else { return nil }

        let extraction = extractPeakSeedsAndForeground(
            heatmap: selection.heatmap,
            validPatch: selection.validPatch,
            cropRect: selection.cropRect,
            depthPtr: UnsafePointer(dPtr),
            dW: dW,
            dH: dH,
            dStride: dStride,
            K: K,
            KDepth: KDepth,
            gpuFrame: gpuFrame,
            gravityUpInCvCam: gravityUpInCvCam,
            rgbBuffer: rgbBuffer,
            rotation90CW: rotation90CW,
            seedMaxDepth: seedMaxDepth
        )

        var seeds = extraction.seeds
        var primarySeeds = extraction.primarySeeds
        let secondarySeeds = extraction.secondarySeeds
        let shiftSeeds = extraction.shiftSeeds
        let anyPartialOrClipped = extraction.anyPartialOrClipped
        let primaryProjectedDiameterFraction = extraction.primaryProjectedDiameterFraction
        let isCloseUpView = extraction.isCloseUpView
        var votePatches = extraction.votePatches
        var primaryForegroundMask = extraction.primaryForegroundMask
        let maxScore = extraction.maxScore

        appendHintedFallbackIfNeeded(
            hintedSeedFallback: selection.hintedSeedFallback,
            hintedDisplayUV: selection.hintedDisplayUV,
            cropRect: selection.cropRect,
            validPatch: selection.validPatch,
            depthPtr: UnsafePointer(dPtr),
            dW: dW,
            dH: dH,
            dStride: dStride,
            KDepth: KDepth,
            gravityUpInCvCam: gravityUpInCvCam,
            rgbBuffer: rgbBuffer,
            rotation90CW: rotation90CW,
            seeds: &seeds,
            primarySeeds: &primarySeeds,
            votePatches: &votePatches,
            primaryForegroundMask: &primaryForegroundMask
        )

        let fgSim = selection.fgSim
        let closeUpFgSim = selection.closeUpFgSim
        let activeCloseUpWeights = selection.activeCloseUpWeights
        let globalClsSimilarity = selection.globalClsSimilarity

        guard !seeds.isEmpty else { return nil }
        let foregroundExtentMeters = primaryForegroundMask?.foregroundExtentMeters
        if validHint == nil {
            guard Self.passesPhysicalAndGlobalPreGate(
                objectDiameter: objectDiameter,
                foregroundExtentMeters: foregroundExtentMeters,
                globalClsSimilarity: globalClsSimilarity,
                isPartialOrClipped: anyPartialOrClipped,
                hasSupportPlane: primaryForegroundMask?.supportPlaneHeight != nil,
                peakScore: maxScore
            ) else { return nil }
        }
        let voted = votedPriorRotations(
            fgSim: fgSim,
            closeUpFgSim: closeUpFgSim,
            closeUpPatchWeights: activeCloseUpWeights,
            hotPatches: votePatches,
            rotation90CW: rotation90CW
        )
        return DetectionResult(
            seedCentersCam: Array(seeds.prefix(4)),
            primarySeeds: primarySeeds,
            secondarySeeds: secondarySeeds,
            shiftSeeds: shiftSeeds,
            peakScore: maxScore,
            isPartialOrClipped: anyPartialOrClipped,
            projectedDiameterFraction: primaryProjectedDiameterFraction,
            isCloseUpView: isCloseUpView,
            globalClsSimilarity: globalClsSimilarity,
            foregroundExtentMeters: foregroundExtentMeters,
            priorRotations: voted.rotations,
            priorViewIds: voted.viewIds,
            foregroundMask: primaryForegroundMask,
            elapsedMs: (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
        )
    }
}
