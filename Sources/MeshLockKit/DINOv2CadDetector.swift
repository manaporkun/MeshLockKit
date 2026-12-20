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

    private let dinoModel: MLModel
    /// CoreML bundle name (for example `DINOv2Small` or `DINOv3Base`) used to load this detector.
    let modelName: String
    /// Optional calibrated detection threshold embedded by `export_lora_coreml.py` in CoreML metadata.
    let recommendedMinimumDetectionScore: Float?
    /// Optional adapter identifier embedded in CoreML user-defined metadata (nil for stock DINOv2).
    let adapterIdentifier: String?
    private let rgbInputArray: MLMultiArray
    /// Descriptor dimension `D` inspected from the Core ML model outputs (`patch_tokens [1, 256, D]`).
    let descriptorDimension: Int
    private let gridDim = 16 // 224 / 14
    private let patchCount = 256

    /// Pre-transposed `[D, count]` matrices for zero-warning `vDSP_mmul` (`[256, D] x [D, count]`).
    private var fgBankT: [Float] = []
    private var fgCount: Int = 0
    /// Dedicated close-up foreground ring bank, kept separate from the standard ring.
    private var closeUpFgBankT: [Float] = []
    private var closeUpFgCount: Int = 0
    private var bgBankT: [Float] = []
    private var bgCount: Int = 0
    /// Standard-ring template viewpoint (0..<24) each foreground token came from.
    private var fgViewIds: [Int] = []
    /// Close-up-ring template viewpoint each close-up foreground token came from.
    private var closeUpFgViewIds: [Int] = []
    /// Combined standard + close-up rendered template rotations (`R_cam_from_cad`, unrotated axes).
    private var templateRotations: [simd_float3x3] = []
    /// L2-normalized CLS embeddings from every rendered CAD viewpoint (standard + close-up).
    private var templateClsTokens: [[Float]] = []
    private var templateMetadata: [TemplateViewMetadata] = []
    /// Per-template-view classification (`true` = close-up ring) from metadata + object diameter.
    private var isCloseUpTemplateView: [Bool] = []
    private var objectDiameter: Float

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
        guard let url = CoreMLModelLocator.locate(named: normalizedName, directory: coreMLDirectory) else {
            throw NSError(
                domain: "DINOv2CadDetector",
                code: 1,
                userInfo: [NSLocalizedDescriptionKey: "Missing \(normalizedName).mlmodelc or \(normalizedName).mlpackage. Pass MeshLockConfig.coreMLDirectory or stage it in the app bundle (export the CoreML bundles or pass MeshLockConfig.coreMLDirectory)."]
            )
        }
        let model = try MLModel(contentsOf: url, configuration: cfg)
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
        CVPixelBufferLockBaseAddress(depthBuffer, .readOnly)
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

        func displayToSensorUV(_ dx: Float, _ dy: Float) -> (Float, Float) {
            switch rotation90CW {
            case 1:  return (dy, 1.0 - dx)
            case 2:  return (1.0 - dx, 1.0 - dy)
            case 3:  return (1.0 - dy, dx)
            default: return (dx, dy)
            }
        }

        var best: Float = -1.0
        for pIdx in 0..<patchCount {
            let v = heatmap[pIdx]
            if v <= -0.5 { continue }
            let py = pIdx / gridDim, px = pIdx % gridDim
            let nx = (Float(px) + 0.5) / Float(gridDim)
            let ny = (Float(py) + 0.5) / Float(gridDim)
            let (suN, svN) = displayToSensorUV(nx, ny)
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

    /// Apply a template-bank source to the active detector state.
    /// `.autoGenerated` renders Metal views + DINO encodes them; `.snapshots` DINO encodes caller
    /// snapshots; `.precomputed` / `.precomputedBundle` do zero Metal rendering and zero CoreML calls.
    func applyTemplateBank(
        _ source: TemplateBankSource,
        mesh: CADTrackingMesh,
        renderer: MetalCropRenderer
    ) throws {
        switch source {
        case let .autoGenerated(viewCount, distanceScale, closeUpViewCount, closeUpDistanceScale):
            try applyAutoGeneratedTemplates(
                mesh: mesh,
                renderer: renderer,
                viewCount: viewCount,
                distanceScale: distanceScale,
                closeUpViewCount: closeUpViewCount,
                closeUpDistanceScale: closeUpDistanceScale
            )
        case let .snapshots(snapshots):
            try applySnapshotTemplates(snapshots, mesh: mesh)
        case let .precomputed(bank):
            try applyPrecomputedTemplateBank(bank, mesh: mesh)
        case let .precomputedBundle(url):
            let bank = try CADTemplateBank(contentsOf: url)
            try applyPrecomputedTemplateBank(bank, mesh: mesh)
        }
    }

    /// Render Fibonacci viewpoints of ANY CAD mesh and index foreground + background DINOv2-Reg4
    /// tokens. With `viewCount == 24`, `distanceScale == 1.45` the standard ring is bit-for-bit
    /// identical to the original built-in template generator. When `closeUpViewCount > 0`, an
    /// additional close-up ring is rendered at `max(diameter * closeUpDistanceScale, 0.12)` and
    /// encoded into a dedicated foreground bank gated by per-patch LiDAR distance.
    private func applyAutoGeneratedTemplates(
        mesh: CADTrackingMesh,
        renderer: MetalCropRenderer,
        viewCount: Int,
        distanceScale: Float,
        closeUpViewCount: Int,
        closeUpDistanceScale: Float
    ) throws {
        guard distanceScale.isFinite, distanceScale > 0 else {
            throw NSError(
                domain: "DINOv2CadDetector",
                code: 2,
                userInfo: [NSLocalizedDescriptionKey: "Distance scale must be finite and positive; got \(distanceScale)"]
            )
        }
        guard closeUpDistanceScale.isFinite, closeUpDistanceScale > 0 else {
            throw NSError(
                domain: "DINOv2CadDetector",
                code: 2,
                userInfo: [NSLocalizedDescriptionKey: "Close-up distance scale must be finite and positive; got \(closeUpDistanceScale)"]
            )
        }
        let numViews = max(viewCount, 1)
        let numCloseUpViews = max(closeUpViewCount, 0)
        let S: Float = 224.0
        let K = simd_float3x3(columns: (
            SIMD3<Float>(280, 0, 0),
            SIMD3<Float>(0, 280, 0),
            SIMD3<Float>(S * 0.5, S * 0.5, 1)
        ))
        let dist = max(mesh.diameter * distanceScale, 0.20)
        let golden: Float = Float.pi * (3.0 - sqrt(5.0))

        var fgRows: [Float] = []
        fgRows.reserveCapacity(1100 * descriptorDimension)
        var fgN = 0
        var viewIds: [Int] = []
        var tplRotations: [simd_float3x3] = []
        var tplMetadata: [TemplateViewMetadata] = []
        var clsTokens: [[Float]] = []
        clsTokens.reserveCapacity(numViews + numCloseUpViews)

        var bgRows: [Float] = []
        bgRows.reserveCapacity(2400 * descriptorDimension)
        var bgN = 0
        var bgSeen = 0

        for i in 0..<numViews {
            let y: Float = 1.0 - (Float(i) + 0.5) / Float(numViews) * 2.0
            let r: Float = sqrt(max(0.0, 1.0 - y * y))
            let th = golden * Float(i)
            let p = SIMD3<Float>(cos(th) * r, y, sin(th) * r)
            let zAxis = simd_normalize(-p)
            var xAxis = simd_cross(SIMD3<Float>(0, 0, 1), zAxis)
            if simd_length_squared(xAxis) < 1e-8 { xAxis = SIMD3<Float>(1, 0, 0) }
            else { xAxis = simd_normalize(xAxis) }
            let yAxis = simd_normalize(simd_cross(zAxis, xAxis))
            let rObInCam = simd_float3x3(columns: (xAxis, yAxis, zAxis)).transpose
            tplRotations.append(rObInCam)
            tplMetadata.append(TemplateViewMetadata(distanceMeters: dist, label: String(format: "auto_%02d", i)))
            let pose = simd_float4x4(columns: (
                SIMD4<Float>(rObInCam.columns.0, 0),
                SIMD4<Float>(rObInCam.columns.1, 0),
                SIMD4<Float>(rObInCam.columns.2, 0),
                SIMD4<Float>(0, 0, dist, 1)
            ))

            let fgMask = renderer.renderCADTemplate224(
                mesh: mesh,
                poseCentered: pose,
                K: K,
                rgbDst: rgbInputArray.dataPointer
            )
            try encodeTemplateView(
                fgMask: fgMask,
                viewIndex: i,
                fgRows: &fgRows,
                bgRows: &bgRows,
                fgN: &fgN,
                bgN: &bgN,
                bgSeen: &bgSeen,
                viewIds: &viewIds,
                clsTokens: &clsTokens
            )
        }

        // Optional close-up template ring. Background tokens stay anchored to the standard
        // ring's contrastive baseline unless the standard ring produced none.
        if numCloseUpViews > 0 {
            let closeUpDist = max(mesh.diameter * closeUpDistanceScale, 0.12)
            var cuFgRows: [Float] = []
            cuFgRows.reserveCapacity(1100 * descriptorDimension)
            var cuFgN = 0
            var cuViewIds: [Int] = []
            var cuRotations: [simd_float3x3] = []
            var cuMetadata: [TemplateViewMetadata] = []
            var cuClsTokens: [[Float]] = []
            cuClsTokens.reserveCapacity(numCloseUpViews)
            var cuBgRows: [Float] = []
            cuBgRows.reserveCapacity(1200 * descriptorDimension)
            var cuBgN = 0
            var cuBgSeen = 0

            for i in 0..<numCloseUpViews {
                let y: Float = 1.0 - (Float(i) + 0.5) / Float(numCloseUpViews) * 2.0
                let r: Float = sqrt(max(0.0, 1.0 - y * y))
                let th = golden * Float(i)
                let p = SIMD3<Float>(cos(th) * r, y, sin(th) * r)
                let zAxis = simd_normalize(-p)
                var xAxis = simd_cross(SIMD3<Float>(0, 0, 1), zAxis)
                if simd_length_squared(xAxis) < 1e-8 { xAxis = SIMD3<Float>(1, 0, 0) }
                else { xAxis = simd_normalize(xAxis) }
                let yAxis = simd_normalize(simd_cross(zAxis, xAxis))
                let rObInCam = simd_float3x3(columns: (xAxis, yAxis, zAxis)).transpose
                cuRotations.append(rObInCam)
                cuMetadata.append(TemplateViewMetadata(
                    distanceMeters: closeUpDist,
                    label: String(format: "closeup_%02d", i)
                ))
                let pose = simd_float4x4(columns: (
                    SIMD4<Float>(rObInCam.columns.0, 0),
                    SIMD4<Float>(rObInCam.columns.1, 0),
                    SIMD4<Float>(rObInCam.columns.2, 0),
                    SIMD4<Float>(0, 0, closeUpDist, 1)
                ))
                let fgMask = renderer.renderCADTemplate224(
                    mesh: mesh,
                    poseCentered: pose,
                    K: K,
                    rgbDst: rgbInputArray.dataPointer
                )
                try encodeTemplateView(
                    fgMask: fgMask,
                    viewIndex: numViews + i,
                    fgRows: &cuFgRows,
                    bgRows: &cuBgRows,
                    fgN: &cuFgN,
                    bgN: &cuBgN,
                    bgSeen: &cuBgSeen,
                    viewIds: &cuViewIds,
                    clsTokens: &cuClsTokens
                )
            }

            if cuFgN > 0, cuClsTokens.count == numCloseUpViews,
               cuViewIds.count == cuFgN, cuRotations.count == numCloseUpViews,
               cuMetadata.count == numCloseUpViews {
                fgRows.append(contentsOf: cuFgRows)
                fgN += cuFgN
                viewIds.append(contentsOf: cuViewIds)
                tplRotations.append(contentsOf: cuRotations)
                tplMetadata.append(contentsOf: cuMetadata)
                clsTokens.append(contentsOf: cuClsTokens)
                if bgN == 0, cuBgN > 0 {
                    bgRows = cuBgRows
                    bgN = cuBgN
                }
            }
        }

        // Fallback if an unusually thin mesh had zero patches > 0.70 coverage
        guard fgN > 0, bgN > 0, clsTokens.count == tplRotations.count,
              viewIds.count == fgN else {
            throw NSError(domain: "DINOv2CadDetector", code: 2, userInfo: [NSLocalizedDescriptionKey: "CAD template bank produced insufficient foreground/background patches"])
        }

        try installTemplateState(
            objectDiameter: mesh.diameter,
            classificationObjectDiameter: mesh.diameter,
            rotations: tplRotations,
            metadata: tplMetadata,
            clsTokens: clsTokens,
            fgRows: fgRows,
            fgViewIds: viewIds,
            bgRows: bgRows,
            bgCount: bgN
        )
    }

    /// Install a combined standard + close-up template state, partitioning foreground
    /// descriptor rows into the standard and close-up rings purely from view metadata.
    private func installTemplateState(
        objectDiameter: Float,
        classificationObjectDiameter: Float,
        rotations: [simd_float3x3],
        metadata: [TemplateViewMetadata],
        clsTokens: [[Float]],
        fgRows: [Float],
        fgViewIds allViewIds: [Int],
        bgRows: [Float],
        bgCount: Int
    ) throws {
        let dimension = descriptorDimension
        guard fgRows.count == allViewIds.count * dimension else {
            throw NSError(
                domain: "DINOv2CadDetector",
                code: 2,
                userInfo: [NSLocalizedDescriptionKey: "Template foreground descriptor count does not match view-id count"]
            )
        }
        let mask = metadata.map {
            CADTemplateBank.isCloseUpViewMetadata($0, objectDiameter: classificationObjectDiameter)
        }
        var stdRows: [Float] = []
        var stdIds: [Int] = []
        var cuRows: [Float] = []
        var cuIds: [Int] = []
        stdRows.reserveCapacity(fgRows.count)
        stdIds.reserveCapacity(allViewIds.count)
        for (rowIndex, viewId) in allViewIds.enumerated() {
            let start = rowIndex * dimension
            let isCloseUp = viewId >= 0 && viewId < mask.count && mask[viewId]
            if isCloseUp {
                cuRows.append(contentsOf: fgRows[start..<(start + dimension)])
                cuIds.append(viewId)
            } else {
                stdRows.append(contentsOf: fgRows[start..<(start + dimension)])
                stdIds.append(viewId)
            }
        }
        // A bank with only close-up-classified views keeps the legacy single-bank path.
        if stdIds.isEmpty && !cuIds.isEmpty {
            stdRows = fgRows
            stdIds = allViewIds
            cuRows = []
            cuIds = []
        }

        self.objectDiameter = objectDiameter
        self.templateRotations = rotations
        self.templateMetadata = metadata
        self.templateClsTokens = clsTokens
        self.isCloseUpTemplateView = mask
        self.fgCount = stdIds.count
        self.fgViewIds = stdIds
        self.fgBankT = Self.transposeMatrix(stdRows, rows: stdIds.count, cols: dimension)
        self.closeUpFgCount = cuIds.count
        self.closeUpFgViewIds = cuIds
        self.closeUpFgBankT = cuIds.isEmpty
            ? []
            : Self.transposeMatrix(cuRows, rows: cuIds.count, cols: dimension)
        self.bgCount = bgCount
        self.bgBankT = Self.transposeMatrix(bgRows, rows: bgCount, cols: dimension)
    }

    /// Run the active CoreML detector on the RGB already placed in `rgbInputArray` and append its
    /// CLS token + foreground/background patch descriptors using the shared coverage rules.
    private func encodeTemplateView(
        fgMask: [Float],
        viewIndex: Int,
        fgRows: inout [Float],
        bgRows: inout [Float],
        fgN: inout Int,
        bgN: inout Int,
        bgSeen: inout Int,
        viewIds: inout [Int],
        clsTokens: inout [[Float]]
    ) throws {
        let provider = try MLDictionaryFeatureProvider(dictionary: [
            "rgb": MLFeatureValue(multiArray: rgbInputArray),
        ])
        let out = try dinoModel.prediction(from: provider)
        guard let patchArr = out.featureValue(for: "patch_tokens")?.multiArrayValue else { return }
        guard patchArr.count == patchCount * descriptorDimension else {
            throw NSError(
                domain: "DINOv2CadDetector",
                code: 3,
                userInfo: [NSLocalizedDescriptionKey: "DINOv2 patch_tokens embedding has unexpected size \(patchArr.count); expected \(patchCount * descriptorDimension)"]
            )
        }
        let patchPtr = patchArr.dataPointer.assumingMemoryBound(to: Float.self)
        guard let clsArr = out.featureValue(for: "cls_token")?.multiArrayValue,
              clsArr.count == descriptorDimension else {
            throw NSError(
                domain: "DINOv2CadDetector",
                code: 3,
                userInfo: [NSLocalizedDescriptionKey: "DINOv2 output is missing a valid cls_token embedding"]
            )
        }
        let clsPtr = clsArr.dataPointer.assumingMemoryBound(to: Float.self)
        var clsToken = Array(UnsafeBufferPointer(start: clsPtr, count: descriptorDimension))
        guard Self.normalizeEmbedding(&clsToken) else {
            throw NSError(
                domain: "DINOv2CadDetector",
                code: 4,
                userInfo: [NSLocalizedDescriptionKey: "DINOv2 cls_token embedding has an invalid norm"]
            )
        }
        clsTokens.append(clsToken)

        for py in 0..<gridDim {
            for px in 0..<gridDim {
                var fgSum: Float = 0
                for dy in 0..<14 {
                    let row = (py * 14 + dy) * 224 + px * 14
                    for dx in 0..<14 { fgSum += fgMask[row + dx] }
                }
                let cov = fgSum / 196.0
                let pIdx = py * gridDim + px
                let base = pIdx * descriptorDimension
                if cov > 0.70 {
                    for d in 0..<descriptorDimension { fgRows.append(patchPtr[base + d]) }
                    viewIds.append(viewIndex)
                    fgN += 1
                } else if cov < 0.01 {
                    // Subsample background bank by 2x (~2300 tokens) for crisp <0.3 ms matmul
                    if bgSeen % 2 == 0 {
                        for d in 0..<descriptorDimension { bgRows.append(patchPtr[base + d]) }
                        bgN += 1
                    }
                    bgSeen += 1
                }
            }
        }
    }

    private func encodeSnapshots(_ snapshots: [CADViewpointSnapshot]) throws -> (
        fgRows: [Float],
        bgRows: [Float],
        fgCount: Int,
        bgCount: Int,
        viewIds: [Int],
        rotations: [simd_float3x3],
        clsTokens: [[Float]],
        metadata: [TemplateViewMetadata]
    ) {
        let rgbCount = 3 * CADViewpointSnapshot.imageSize * CADViewpointSnapshot.imageSize
        let maskCount = CADViewpointSnapshot.imageSize * CADViewpointSnapshot.imageSize
        guard !snapshots.isEmpty else {
            throw NSError(
                domain: "CADTemplateBank",
                code: 40,
                userInfo: [NSLocalizedDescriptionKey: "Cannot build a template bank from an empty snapshot array"]
            )
        }
        var fgRows: [Float] = []
        var bgRows: [Float] = []
        var fgN = 0
        var bgN = 0
        var bgSeen = 0
        var viewIds: [Int] = []
        var rotations: [simd_float3x3] = []
        var clsTokens: [[Float]] = []
        var metadata: [TemplateViewMetadata] = []
        rotations.reserveCapacity(snapshots.count)
        clsTokens.reserveCapacity(snapshots.count)
        metadata.reserveCapacity(snapshots.count)

        for (index, snapshot) in snapshots.enumerated() {
            guard snapshot.rgbPlanarCHW.count == rgbCount, snapshot.foregroundMask.count == maskCount else {
                throw NSError(
                    domain: "CADTemplateBank",
                    code: 41,
                    userInfo: [NSLocalizedDescriptionKey: "Snapshot[\(index)] has invalid RGB/mask lengths"]
                )
            }
            snapshot.rgbPlanarCHW.withUnsafeBufferPointer { source in
                if let base = source.baseAddress {
                    memcpy(rgbInputArray.dataPointer, base, rgbCount * MemoryLayout<Float>.stride)
                }
            }
            try encodeTemplateView(
                fgMask: snapshot.foregroundMask,
                viewIndex: index,
                fgRows: &fgRows,
                bgRows: &bgRows,
                fgN: &fgN,
                bgN: &bgN,
                bgSeen: &bgSeen,
                viewIds: &viewIds,
                clsTokens: &clsTokens
            )
            rotations.append(snapshot.rotationCamFromCAD)
            metadata.append(snapshot.metadata)
        }
        guard fgN > 0, bgN > 0, clsTokens.count == snapshots.count else {
            throw NSError(
                domain: "DINOv2CadDetector",
                code: 2,
                userInfo: [NSLocalizedDescriptionKey: "CAD template bank produced insufficient foreground/background patches"]
            )
        }
        return (fgRows, bgRows, fgN, bgN, viewIds, rotations, clsTokens, metadata)
    }

    /// Encode caller-supplied snapshots with the loaded detector without mutating active state.
    func buildTemplateBank(from snapshots: [CADViewpointSnapshot], objectDiameter: Float) throws -> CADTemplateBank {
        guard objectDiameter.isFinite, objectDiameter > 0 else {
            throw NSError(
                domain: "CADTemplateBank",
                code: 4,
                userInfo: [NSLocalizedDescriptionKey: "objectDiameter must be finite and positive; got \(objectDiameter)"]
            )
        }
        let encoded = try encodeSnapshots(snapshots)
        let bank = CADTemplateBank(
            formatVersion: CADTemplateBank.currentFormatVersion,
            detectorModelName: modelName,
            detectorAdapter: adapterIdentifier,
            descriptorDimension: descriptorDimension,
            objectDiameter: objectDiameter,
            templateRotations: encoded.rotations,
            templateMetadata: encoded.metadata,
            templateClsTokens: encoded.clsTokens,
            fgDescriptors: encoded.fgRows,
            fgCount: encoded.fgCount,
            fgViewIds: encoded.viewIds,
            bgDescriptors: encoded.bgRows,
            bgCount: encoded.bgCount
        )
        try bank.validate()
        return bank
    }

    private func applySnapshotTemplates(_ snapshots: [CADViewpointSnapshot], mesh: CADTrackingMesh) throws {
        let encoded = try encodeSnapshots(snapshots)
        try installTemplateState(
            objectDiameter: mesh.diameter,
            classificationObjectDiameter: mesh.diameter,
            rotations: encoded.rotations,
            metadata: encoded.metadata,
            clsTokens: encoded.clsTokens,
            fgRows: encoded.fgRows,
            fgViewIds: encoded.viewIds,
            bgRows: encoded.bgRows,
            bgCount: encoded.bgCount
        )
    }

    private func applyPrecomputedTemplateBank(_ bank: CADTemplateBank, mesh: CADTrackingMesh) throws {
        try bank.validate(expectedDescriptorDimension: descriptorDimension)
        guard mesh.diameter.isFinite, mesh.diameter > 0 else {
            throw NSError(
                domain: "CADTemplateBank",
                code: 4,
                userInfo: [NSLocalizedDescriptionKey: "Prepared mesh diameter must be finite and positive; got \(mesh.diameter)"]
            )
        }
        try installTemplateState(
            objectDiameter: mesh.diameter,
            classificationObjectDiameter: bank.objectDiameter,
            rotations: bank.templateRotations,
            metadata: bank.templateMetadata,
            clsTokens: bank.templateClsTokens,
            fgRows: bank.fgDescriptors,
            fgViewIds: bank.fgViewIds,
            bgRows: bank.bgDescriptors,
            bgCount: bank.bgCount
        )
    }

    /// Export the currently installed template bank for offline saving/caching.
    /// Standard and close-up ring descriptors are recombined into the single v1
    /// foreground descriptor table; metadata preserves the ring classification.
    func exportActiveTemplateBank() throws -> CADTemplateBank {
        let totalFgCount = fgCount + closeUpFgCount
        guard fgCount > 0, bgCount > 0, !templateRotations.isEmpty,
              fgViewIds.count == fgCount,
              closeUpFgViewIds.count == closeUpFgCount,
              templateClsTokens.count == templateRotations.count,
              fgBankT.count == descriptorDimension * fgCount,
              (closeUpFgCount == 0 || closeUpFgBankT.count == descriptorDimension * closeUpFgCount),
              bgBankT.count == descriptorDimension * bgCount else {
            throw NSError(
                domain: "DINOv2CadDetector",
                code: 2,
                userInfo: [NSLocalizedDescriptionKey: "No active CAD template bank is available to export"]
            )
        }
        let metadata: [TemplateViewMetadata]
        if templateMetadata.count == templateRotations.count {
            metadata = templateMetadata
        } else {
            metadata = Array(repeating: TemplateViewMetadata(), count: templateRotations.count)
        }
        var fgRows = Self.transposeMatrix(fgBankT, rows: descriptorDimension, cols: fgCount)
        var combinedViewIds = fgViewIds
        if closeUpFgCount > 0 {
            let cuRows = Self.transposeMatrix(
                closeUpFgBankT, rows: descriptorDimension, cols: closeUpFgCount
            )
            fgRows.append(contentsOf: cuRows)
            combinedViewIds.append(contentsOf: closeUpFgViewIds)
        }
        let bgRows = Self.transposeMatrix(bgBankT, rows: descriptorDimension, cols: bgCount)
        let bank = CADTemplateBank(
            formatVersion: CADTemplateBank.currentFormatVersion,
            detectorModelName: modelName,
            detectorAdapter: adapterIdentifier,
            descriptorDimension: descriptorDimension,
            objectDiameter: objectDiameter,
            templateRotations: templateRotations,
            templateMetadata: metadata,
            templateClsTokens: templateClsTokens,
            fgDescriptors: fgRows,
            fgCount: totalFgCount,
            fgViewIds: combinedViewIds,
            bgDescriptors: bgRows,
            bgCount: bgCount
        )
        try bank.validate()
        return bank
    }

    private static func transposeMatrix(_ src: [Float], rows: Int, cols: Int) -> [Float] {
        var dst = [Float](repeating: 0, count: rows * cols)
        vDSP_mtrans(src, 1, &dst, 1, vDSP_Length(cols), vDSP_Length(rows))
        return dst
    }

    /// L2-normalize an embedding in place, returning false for empty or non-finite vectors.
    private static func normalizeEmbedding(_ embedding: inout [Float]) -> Bool {
        guard !embedding.isEmpty, embedding.allSatisfy(\.isFinite) else { return false }
        var normSquared: Float = 0
        for value in embedding { normSquared += value * value }
        guard normSquared.isFinite, normSquared > 1e-12 else { return false }
        let inverseNorm = 1 / sqrt(normSquared)
        for index in embedding.indices { embedding[index] *= inverseNorm }
        return true
    }

    private func maximumGlobalClsSimilarity(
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
    private func patchLiDARDepthSummaries(
        dPtr: UnsafePointer<Float>,
        dW: Int,
        dH: Int,
        dStride: Int,
        cropRect: SIMD4<Float>,
        maxDepth: Float,
        rotation90CW: UInt32
    ) -> (valid: [Bool], depthMeters: [Float]) {
        func displayToSensorUV(_ dx: Float, _ dy: Float) -> (Float, Float) {
            switch rotation90CW {
            case 1:  return (dy, 1.0 - dx)
            case 2:  return (1.0 - dx, 1.0 - dy)
            case 3:  return (1.0 - dy, dx)
            default: return (dx, dy)
            }
        }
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
            let (suN, svN) = displayToSensorUV(dx, dy)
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
    private func patchCloseUpRingWeights(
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
    private func scoreContrastiveHeatmap(
        gpuFrame: GPUFrameSnapshot,
        renderer: MetalCropRenderer,
        rotation90CW: UInt32,
        cropRectDisplay: SIMD4<Float>,
        closeUpPatchWeights: [Float]? = nil
    ) throws -> (
        scores: [Float], fgSim: [Float], closeUpFgSim: [Float]?, clsToken: [Float]
    )? {
        renderer.sampleFrameForDINOv2(
            frame: gpuFrame,
            rotation90CW: rotation90CW,
            cropRectDisplay: cropRectDisplay,
            rgbDst: rgbInputArray.dataPointer
        )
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

    /// Vote template viewpoints with the core hot patches' top-5 FG matches (squared
    /// positive similarities) and return the top-K rotations converted to native sensor axes.
    /// Standard hot patches vote in the standard ring; close-up hot patches additionally
    /// vote into the close-up ring weighted by their LiDAR close-up gate weight. Reuses
    /// the already-computed similarity matrices — no extra DINO/matmul.
    private func votedPriorRotations(
        fgSim: [Float],
        closeUpFgSim: [Float]? = nil,
        closeUpPatchWeights: [Float]? = nil,
        hotPatches: [Int],
        rotation90CW: UInt32,
        topK: Int = 4
    ) -> (rotations: [simd_float3x3], viewIds: [Int]) {
        let numViews = templateRotations.count
        guard numViews > 0, fgCount == fgViewIds.count, fgSim.count == patchCount * fgCount else {
            return ([], [])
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
        let ranked = votes.enumerated().sorted { a, b in
            a.element != b.element ? a.element > b.element : a.offset < b.offset
        }
        let ids = ranked.prefix(max(topK, 1)).filter { $0.element > 0 }.map { $0.offset }
        let rots = ids.map {
            PoseMath.sensorPriorRotation(templateRotation: templateRotations[$0], rotation90CW: rotation90CW)
        }
        return (rots, ids)
    }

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

        // Map an upright display normalized coordinate -> native sensor normalized coordinate
        func displayToSensorUV(_ dx: Float, _ dy: Float) -> (Float, Float) {
            switch rotation90CW {
            case 1:  return (dy, 1.0 - dx)       // Portrait
            case 2:  return (1.0 - dx, 1.0 - dy) // Landscape-left
            case 3:  return (1.0 - dy, dx)       // Portrait upside-down
            default: return (dx, dy)
            }
        }

        // Inverse map: native sensor normalized coordinate -> upright display normalized coordinate
        func sensorToDisplayUV(_ su: Float, _ sv: Float) -> (Float, Float) {
            switch rotation90CW {
            case 1:  return (1.0 - sv, su)
            case 2:  return (1.0 - su, 1.0 - sv)
            case 3:  return (sv, 1.0 - su)
            default: return (su, sv)
            }
        }

        // 1. Lock LiDAR depth once
        CVPixelBufferLockBaseAddress(depthBuffer, .readOnly)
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

        if let hintUV = hintSensorUV,
           hintUV.x.isFinite, hintUV.y.isFinite,
           hintUV.x >= 0, hintUV.x <= 1, hintUV.y >= 0, hintUV.y <= 1 {
            // User-guided Tap-to-Detect: sample LiDAR depth directly at the tapped pixel,
            // build a single focused crop around the tap, and skip global Pass-1 hunting.
            let (cxN, cyN) = sensorToDisplayUV(hintUV.x, hintUV.y)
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
                let (suN, svN) = displayToSensorUV(cxN, cyN)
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
                    // A full-frame CLS embedding is useful only when the target occupies a
                    // substantial fraction of the view; otherwise the background dominates it.
                    if projFrac >= 0.35 {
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
                let (suNorm, svNorm) = displayToSensorUV(dxN, dyN)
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
                        anyPartialOrClipped = true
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

        // For user-guided tap detection, always ensure the tapped LiDAR 3D point is included
        // as a candidate seed (even on low-contrast/untextured parts) and run foreground
        // segmentation around it if none was produced yet.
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

        guard !seeds.isEmpty else { return nil }
        let foregroundExtentMeters = primaryForegroundMask?.foregroundExtentMeters
        if hintSensorUV == nil {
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
