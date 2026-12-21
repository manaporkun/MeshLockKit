import CoreML
import CoreVideo
import Foundation
import Metal
import simd

struct RegistrationResult {
    /// Original CAD frame pose in OpenCV camera coordinates (`T_cv_cam_from_cad`).
    let cvCamFromCAD: simd_float4x4
    let bestScore: Float
    let winnerComponents: RerankComponents
    let agreeingHypotheses: Int
    let hypothesesEvaluated: Int
    let seedCount: Int
    let priorCount: Int
    let acceptedFastShortlist: Bool
    let fastShortlistStop: FastShortlistStop?
    /// Mesh-centered finalist poses from the last refinement stage (pre single-view polish).
    let finalistPoses: [simd_float4x4]
    let finalistScores: [Float]
    let finalistComponents: [RerankComponents]
    let selectedIndex: Int
    let elapsedMs: Double
}

/// One view participating in the joint multi-view silhouette edge polish.
struct MultiViewPolishView {
    let frame: GPUFrameSnapshot
    /// `T_cvCamV_from_cvCam0` (rotation maps reference-camera vectors into this view).
    let relativeTransform: simd_float4x4
    let relativeRotation: simd_float3x3
    let baseComponents: RerankComponents
    let baseScore: Float
    let foregroundMask: ForegroundSegmentationResult?
}

/// Result of a joint multi-view edge polish that passed both the reference-view exact
/// rerank + ScoreNet guard and the supporting-view LiDAR/OOD sanity guard.
struct MultiViewEdgePolishOutcome {
    let poseCentered: simd_float4x4
    /// Final per-view score/compatibility aligned with the input `views` array.
    let viewScores: [Float]
    let viewComponents: [RerankComponents]
    let baseHighResEdge: Float
    let polishedHighResEdge: Float
    let moved: Bool
}

/// 100% on-device FoundationPose inference engine:
/// - Metal GPU batch rasterizer + compute crop packer (`<2 ms` for 16 poses, zero Swift pixel loops)
/// - ANE FP16 `FoundationPoseRefine_B16` (`~36 ms` per 16 poses) + `FoundationPoseRefine` (`2.3 ms` B=1 tracking)
/// - ANE FP16 `FoundationPoseScoreFeature` (`~30 ms` per 16 poses) + `FoundationPoseScoreCross` (`<0.5 ms`)
/// - Stage-1 hardware overlap: double-buffered Metal crops, ANE `Refine_B16` on chunk c+1, and a
///   dedicated `.cpuAndGPU` `FoundationPoseScoreFeature` on chunk c, with one full-batch ScoreCross
/// - Multi-seed close/cropped hypothesis expansion + 2-stage coarse-to-fine tournament (`~0.6–1.1 s` Fast)
final class FoundationPoseEngine: @unchecked Sendable {
    private let refineB1Model: MLModel
    let refineB16Model: MLModel
    let scoreFeatureModel: MLModel
    let scoreFeatureGPUModel: MLModel?
    let scoreCrossModel: MLModel
    let renderer: MetalCropRenderer
    private(set) var mesh: CADTrackingMesh
    let scoreGPUQueue = DispatchQueue(label: "MeshLockKit.FoundationPoseEngine.ScoreFeatureGPU")
    let scoreSlotSemaphores: [DispatchSemaphore]

    /// Swap the active CAD tracking mesh at runtime without reloading CoreML weights (0 ms ANE overhead).
    func setActiveMesh(_ newMesh: CADTrackingMesh) {
        self.mesh = newMesh
    }

    private let renderArrayB1: MLMultiArray
    private let obsArrayB1: MLMultiArray
    let renderArraysB16: [MLMultiArray]
    let obsArraysB16: [MLMultiArray]
    let scoreRenderArraysB16: [MLMultiArray]
    let scoreObsArraysB16: [MLMultiArray]

    let refineCropRatio: Float = 1.2
    let scoreCropRatio: Float = 1.1

    init(mesh: CADTrackingMesh, device: MTLDevice, coreMLDirectory: URL? = nil) throws {
        self.mesh = mesh

        let aneConfig = MLModelConfiguration()
        aneConfig.computeUnits = .cpuAndNeuralEngine

        guard let refineB1URL = CoreMLModelLocator.locate(named: "FoundationPoseRefine", directory: coreMLDirectory),
              let refineB1 = try CoreMLModelLocator.loadModel(
                  named: "FoundationPoseRefine", in: coreMLDirectory, configuration: aneConfig
              ),
              let scoreFeature = try CoreMLModelLocator.loadModel(
                  named: "FoundationPoseScoreFeature", in: coreMLDirectory, configuration: aneConfig
              ),
              let scoreCross = try CoreMLModelLocator.loadModel(
                  named: "FoundationPoseScoreCross", in: coreMLDirectory, configuration: aneConfig
              ) else {
            throw MeshLockError.coreMLModelMissing(
                "FoundationPoseRefine/FoundationPoseScoreFeature/FoundationPoseScoreCross"
            )
        }
        let refineB16: MLModel
        if let loadedB16 = try CoreMLModelLocator.loadModel(
            named: "FoundationPoseRefine_B16", in: coreMLDirectory, configuration: aneConfig
        ) {
            refineB16 = loadedB16
        } else {
            // Fallback to flexible model on GPU+ANE if B16 bundle isn't present
            let allCfg = MLModelConfiguration()
            allCfg.computeUnits = .all
            refineB16 = try MLModel(contentsOf: refineB1URL, configuration: allCfg)
        }
        // Optional second ScoreFeature instance on GPU for overlapping Stage-1 chunks.
        // A failure here degrades cleanly to the ANE double-buffered pipeline.
        let gpuConfig = MLModelConfiguration()
        gpuConfig.computeUnits = .cpuAndGPU
        let scoreFeatureGPU = try? CoreMLModelLocator.loadModel(
            named: "FoundationPoseScoreFeature", in: coreMLDirectory, configuration: gpuConfig
        )

        self.refineB1Model = refineB1
        self.refineB16Model = refineB16
        self.scoreFeatureModel = scoreFeature
        self.scoreFeatureGPUModel = scoreFeatureGPU
        self.scoreCrossModel = scoreCross

        let renderer = try MetalCropRenderer(
            device: device,
            size: 160,
            maxBatch: 16,
            cropBufferSlots: 2,
            allocateScoreSlots: scoreFeatureGPU != nil
        )
        self.renderer = renderer

        // B=1 and B=16 are views of the same Metal allocations. Each array
        // retains its backing buffer until Core ML releases the view.
        let renderBufs = renderer.renderBatchBuffers
        self.renderArrayB1 = try Self.cropArray(renderBufs[0], batch: 1)
        self.obsArrayB1 = try Self.cropArray(renderer.obsBatchBuffers[0], batch: 1)
        var renderViews: [MLMultiArray] = []
        var obsViews: [MLMultiArray] = []
        for slot in renderBufs.indices {
            renderViews.append(try Self.cropArray(renderer.renderBatchBuffers[slot], batch: 16))
            obsViews.append(try Self.cropArray(renderer.obsBatchBuffers[slot], batch: 16))
        }
        self.renderArraysB16 = renderViews
        self.obsArraysB16 = obsViews
        var scoreRenderViews: [MLMultiArray] = []
        var scoreObsViews: [MLMultiArray] = []
        for slot in renderer.scoreRenderBatchBuffers.indices {
            scoreRenderViews.append(try Self.cropArray(renderer.scoreRenderBatchBuffers[slot], batch: 16))
            scoreObsViews.append(try Self.cropArray(renderer.scoreObsBatchBuffers[slot], batch: 16))
        }
        self.scoreRenderArraysB16 = scoreRenderViews
        self.scoreObsArraysB16 = scoreObsViews
        self.scoreSlotSemaphores = (0..<renderer.scoreRenderBatchBuffers.count).map { _ in
            DispatchSemaphore(value: 1)
        }
        // Eagerly initialize the optional GPU ScoreFeature graph so the first real chunk
        // does not pay Core ML/MPS lazy graph compilation. Warmup is best-effort.
        if let scoreFeatureGPU {
            do {
                let zeroRender = try MLMultiArray(shape: [16, 6, 160, 160], dataType: .float32)
                let zeroObs = try MLMultiArray(shape: [16, 6, 160, 160], dataType: .float32)
                let provider = try MLDictionaryFeatureProvider(dictionary: [
                    "render_input": MLFeatureValue(multiArray: zeroRender),
                    "obs_input": MLFeatureValue(multiArray: zeroObs),
                ])
                _ = try? scoreFeatureGPU.prediction(from: provider)
            } catch {
                // Real predictions still propagate their errors to the caller.
            }
        }
    }

    static func cropArray(_ buffer: MTLBuffer, batch: Int) throws -> MLMultiArray {
        let plane = 160 * 160
        precondition(buffer.length >= batch * 6 * plane * MemoryLayout<Float>.stride)
        return try MLMultiArray(
            dataPointer: buffer.contents(),
            shape: [NSNumber(value: batch), 6, 160, 160],
            dataType: .float32,
            strides: [NSNumber(value: 6 * plane), NSNumber(value: plane), 160, 1],
            deallocator: { _ in _ = buffer }
        )
    }

    func makeFrameSnapshot(
        rgbBuffer: CVPixelBuffer,
        depthBuffer: CVPixelBuffer,
        K: simd_float3x3,
        arkitWorldFromCam: simd_float4x4,
        timestamp: TimeInterval,
        includeDepth: Bool = true
    ) -> GPUFrameSnapshot? {
        renderer.makeFrameSnapshot(
            rgbBuffer: rgbBuffer,
            depthBuffer: depthBuffer,
            K: K,
            arkitWorldFromCam: arkitWorldFromCam,
            timestamp: timestamp,
            includeDepth: includeDepth
        )
    }

    /// Ultra-fast single-pose GPU-packed refinement (`track_one`, ~5–6 ms total for 2 iters on ANE).
    func trackOne(
        frame: GPUFrameSnapshot,
        seedCvCamFromCAD: simd_float4x4,
        iterations: Int = 2,
        shouldCancel: (() -> Bool)? = nil
    ) throws -> TrackingResult {
        if shouldCancel?() == true { throw CancellationError() }
        let t0 = CFAbsoluteTimeGetCurrent()
        var pose = PoseMath.centeredPose(fromOriginal: seedCvCamFromCAD, modelCenter: mesh.modelCenter)
        for _ in 0..<max(1, iterations) {
            if shouldCancel?() == true { throw CancellationError() }
            pose = try refineSingleB1(frame: frame, poseCentered: pose)
        }
        let original = PoseMath.originalCADPose(fromCentered: pose, modelCenter: mesh.modelCenter)
        return TrackingResult(cvCamFromCAD: original, elapsedMs: (CFAbsoluteTimeGetCurrent() - t0) * 1000.0)
    }

    // MARK: - Hybrid Neural + 6-DoF GPU Edge Polish Tracking

    /// Tight frame-to-frame tracking bounds for the optional hybrid polish pass.
    /// Deliberately tighter than the one-shot alignment clamp in `SilhouetteEdgePolish`
    /// (6 mm / 3.5°) so a single tracking frame can never make a large discrete jump.
    static let hybridMaxTranslationMeters: Float = 0.0035
    static let hybridMaxRotationRadians: Float = 2.5 * Float.pi / 180.0
    static let hybridMinEdgeGainFloor: Float = 0.0015
    static let hybridMinEdgeRelativeGain: Float = 0.12
    static let hybridInlierTolerance: Float = 0.02
    static let hybridViolationTolerance: Float = 0.015
    static let hybridMinimumEdgeScore: Float = 0.10

    /// Pure acceptance gate for the hybrid live-tracking polish pass. The polished
    /// pose is accepted only when it moved within tight tracking bounds, meaningfully
    /// improved the high-resolution oriented RGB edge objective, and did not regress
    /// LiDAR inlier / free-space-violation support or drop below the edge floor.
    static func shouldAcceptHybridPolish(
        basePoseCentered: simd_float4x4,
        polishedPoseCentered: simd_float4x4,
        moved: Bool,
        highResBaseEdge: Float,
        highResPolishedEdge: Float,
        baseComp: RerankComponents,
        polishedComp: RerankComponents
    ) -> Bool {
        guard moved,
              SilhouetteEdgePolish.isFinite(basePoseCentered),
              SilhouetteEdgePolish.isFinite(polishedPoseCentered),
              highResBaseEdge.isFinite, highResPolishedEdge.isFinite,
              baseComp.inlierFraction.isFinite, polishedComp.inlierFraction.isFinite,
              baseComp.violationFraction.isFinite, polishedComp.violationFraction.isFinite,
              baseComp.edgeScore.isFinite, polishedComp.edgeScore.isFinite else { return false }
        guard SilhouetteEdgePolish.translationDistance(basePoseCentered, polishedPoseCentered)
                <= hybridMaxTranslationMeters + 1e-5,
              SilhouetteEdgePolish.rotationAngle(basePoseCentered, polishedPoseCentered)
                <= hybridMaxRotationRadians + 1e-4 else { return false }
        let requiredGain = max(hybridMinEdgeGainFloor, hybridMinEdgeRelativeGain * highResBaseEdge)
        guard highResPolishedEdge >= highResBaseEdge + requiredGain else { return false }
        guard polishedComp.inlierFraction >= baseComp.inlierFraction - hybridInlierTolerance,
              polishedComp.violationFraction <= baseComp.violationFraction + hybridViolationTolerance,
              polishedComp.edgeScore >= hybridMinimumEdgeScore else { return false }
        return true
    }

    /// Track one frame using RefineNet (`iterations`) followed by an optional fast bounded
    /// 6-DoF GPU Tukey-IRLS silhouette edge polish pass. No ScoreNet call is made: the
    /// polish is guarded by the high-res RGB edge gain plus LiDAR non-regression metrics
    /// from the exact standard rerank, keeping total latency ~10–12 ms (~60 Hz on M5).
    func trackHybrid(
        frame: GPUFrameSnapshot,
        seedCvCamFromCAD: simd_float4x4,
        refineIterations: Int = 1,
        polishEdges: Bool = true,
        shouldCancel: (() -> Bool)? = nil
    ) throws -> TrackingResult {
        if shouldCancel?() == true { throw CancellationError() }
        let t0 = CFAbsoluteTimeGetCurrent()
        let refined = try trackOne(
            frame: frame,
            seedCvCamFromCAD: seedCvCamFromCAD,
            iterations: refineIterations,
            shouldCancel: shouldCancel
        )
        var finalPose = refined.cvCamFromCAD
        if polishEdges {
            if shouldCancel?() == true { throw CancellationError() }
            let baseCentered = PoseMath.centeredPose(
                fromOriginal: refined.cvCamFromCAD, modelCenter: mesh.modelCenter
            )
            if let search = try? renderer.polishPoseEdges(
                mesh: mesh, frame: frame, basePoseCentered: baseCentered
            ),
               search.moved {
                let candidate = SilhouetteEdgePolish.clamp(
                    base: baseCentered, candidate: search.poseCentered
                )
                if let comps = try? rescorePosePairRerankOnly(
                    frame: frame, posesCentered: [baseCentered, candidate]
                ),
                   comps.count == 2,
                   Self.shouldAcceptHybridPolish(
                       basePoseCentered: baseCentered,
                       polishedPoseCentered: candidate,
                       moved: search.moved,
                       highResBaseEdge: search.baseEdgeScore,
                       highResPolishedEdge: search.polishedEdgeScore,
                       baseComp: comps[0],
                       polishedComp: comps[1]
                   ) {
                    finalPose = PoseMath.originalCADPose(
                        fromCentered: candidate, modelCenter: mesh.modelCenter
                    )
                }
            }
        }
        return TrackingResult(
            cvCamFromCAD: finalPose,
            elapsedMs: (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
        )
    }

    /// Re-lock near the last tracked pose with one B=16 refinement and scoring
    /// batch. This intentionally skips DINOv2 and all global search paths.
    func recoverLocal(
        frame: GPUFrameSnapshot,
        lastCvCamFromCAD: simd_float4x4,
        lidarCentroid: SIMD3<Float>?,
        shouldCancel: (() -> Bool)? = nil
    ) throws -> RegistrationResult {
        if shouldCancel?() == true { throw CancellationError() }
        let start = CFAbsoluteTimeGetCurrent()
        let centered = PoseMath.centeredPose(fromOriginal: lastCvCamFromCAD, modelCenter: mesh.modelCenter)
        let hypotheses = Self.generateLocalRecoveryHypotheses(
            around: centered, lidarCentroid: lidarCentroid, meshRadius: mesh.radius
        )
        let refined = try refineBatchedB16(
            frame: frame, poses: hypotheses, iterations: 1, shouldCancel: shouldCancel
        )
        let (scores, components) = try scorePosesBatched(
            frame: frame, poses: refined, rerank: true, shouldCancel: shouldCancel
        )
        if shouldCancel?() == true { throw CancellationError() }
        return registrationResult(
            frame: frame,
            finalists: refined,
            scores: scores,
            components: components,
            support: refined,
            evaluated: refined.count,
            seeds: 1,
            priors: 0,
            start: start
        )
    }

    /// Rotate about the mesh's bounding-box center. Right multiplication
    /// changes the local CAD axes while preserving the camera-space center.
    static let localHalfTurns: [simd_float4x4] = (0..<3).map { axis in
        var signs = SIMD4<Float>(-1, -1, -1, 1)
        signs[axis] = 1
        return simd_float4x4(diagonal: signs)
    }

    static let uprightYaws = 40
    static let uprightFinalists = 3
    static let escalatedFullPoseLimit = 96

    static func winnerIndex(_ fused: [Float]) -> Int {
        var bestIdx: Int?
        var bestFused = -Float.greatestFiniteMagnitude
        for (i, s) in fused.enumerated() where s.isFinite && (bestIdx == nil || s > bestFused) {
            bestFused = s
            bestIdx = i
        }
        return bestIdx ?? 0
    }

    func registrationResult(
        frame: GPUFrameSnapshot,
        finalists: [simd_float4x4], scores: [Float], components: [RerankComponents],
        support: [simd_float4x4], evaluated: Int, seeds: Int, priors: Int, start: CFAbsoluteTime,
        selectedIndex: Int? = nil, acceptedFastShortlist: Bool = false,
        fastShortlistStop: FastShortlistStop? = nil, applyEdgePolish: Bool = true
    ) -> RegistrationResult {
        func fallbackResult(selectedIndex: Int) -> RegistrationResult {
            RegistrationResult(
                cvCamFromCAD: PoseMath.originalCADPose(
                    fromCentered: matrix_identity_float4x4, modelCenter: mesh.modelCenter
                ),
                bestScore: -Float.greatestFiniteMagnitude,
                winnerComponents: RerankComponents(
                    depthScore: 0, edgeScore: 0,
                    inlierFraction: 0, violationFraction: 0,
                    validFraction: 0, tz: 0
                ),
                agreeingHypotheses: 0,
                hypothesesEvaluated: evaluated,
                seedCount: seeds,
                priorCount: priors,
                acceptedFastShortlist: acceptedFastShortlist,
                fastShortlistStop: fastShortlistStop,
                finalistPoses: finalists,
                finalistScores: scores,
                finalistComponents: components,
                selectedIndex: max(selectedIndex, 0),
                elapsedMs: (CFAbsoluteTimeGetCurrent() - start) * 1000.0
            )
        }
        guard !finalists.isEmpty else { return fallbackResult(selectedIndex: 0) }

        // The spherical search already selected and checked its winner.
        var bestIdx = selectedIndex ?? Self.winnerIndex(Self.rerankFuse(logits: scores, comps: components))
        if !finalists.indices.contains(bestIdx) || !SilhouetteEdgePolish.isFinite(finalists[bestIdx]) {
            bestIdx = finalists.firstIndex(where: { SilhouetteEdgePolish.isFinite($0) }) ?? 0
        }
        guard finalists.indices.contains(bestIdx), SilhouetteEdgePolish.isFinite(finalists[bestIdx]) else {
            return fallbackResult(selectedIndex: bestIdx)
        }
        let bestScore = scores.indices.contains(bestIdx) ? scores[bestIdx] : -Float.greatestFiniteMagnitude

        let winner = finalists[bestIdx]
        let winnerComp = components.indices.contains(bestIdx)
            ? components[bestIdx]
            : RerankComponents(
                depthScore: 0, edgeScore: 0,
                inlierFraction: 0, violationFraction: 0,
                validFraction: 0, tz: winner.columns.3.z
            )
        var resolvedPose = winner
        var resolvedComp = winnerComp
        if applyEdgePolish, let polished = polishWinner(
            frame: frame, winnerCentered: winner, winnerComp: winnerComp, winnerScore: bestScore
        ) {
            resolvedPose = polished.poseCentered
            resolvedComp = polished.components
        }
        let original = PoseMath.originalCADPose(fromCentered: resolvedPose, modelCenter: mesh.modelCenter)
        // If ScoreCross flags an out-of-distribution visual mismatch (score > 6), do not
        // authorize automatic consensus handoff on a flat-surface geometric scrape.
        let agreeing = Self.passesPrecisionNeuralGate(bestScore)
            ? Self.supportCount(for: resolvedPose, among: support)
            : 1
        return RegistrationResult(
            cvCamFromCAD: original,
            bestScore: bestScore,
            winnerComponents: resolvedComp,
            agreeingHypotheses: agreeing,
            hypothesesEvaluated: evaluated,
            seedCount: seeds,
            priorCount: priors,
            acceptedFastShortlist: acceptedFastShortlist,
            fastShortlistStop: fastShortlistStop,
            finalistPoses: finalists,
            finalistScores: scores,
            finalistComponents: components,
            selectedIndex: bestIdx,
            elapsedMs: (CFAbsoluteTimeGetCurrent() - start) * 1000.0
        )
    }

    static func rotationCosine(_ a: simd_float4x4, _ b: simd_float4x4) -> Float {
        let relative = b.transpose * a
        let trace = relative[0][0] + relative[1][1] + relative[2][2]
        return (trace - 1) * 0.5
    }

    static func agrees(_ candidate: simd_float4x4, with winner: simd_float4x4) -> Bool {
        simd_distance(candidate.columns.3, winner.columns.3) < 0.015
            && rotationCosine(candidate, winner) > cos(12 * Float.pi / 180)
    }

    /// Count distinct finalists (including the winner, excluding batch padding)
    /// that converge within the handoff tolerance in the mesh-centered frame.
    static func supportCount(for winner: simd_float4x4, among poses: [simd_float4x4]) -> Int {
        poses.reduce(into: 0) { count, candidate in
            if agrees(candidate, with: winner) { count += 1 }
        }
    }

    func refineSingleB1(frame: GPUFrameSnapshot, poseCentered: simd_float4x4) throws -> simd_float4x4 {
        try renderer.renderAndPackBatch(
            mesh: mesh,
            frame: frame,
            posesCentered: [poseCentered],
            cropRatio: refineCropRatio,
            zInvalidThreshold: 0.001
        )
        let provider = try MLDictionaryFeatureProvider(dictionary: [
            "render_input": MLFeatureValue(multiArray: renderArrayB1),
            "obs_input": MLFeatureValue(multiArray: obsArrayB1),
        ])
        let out = try refineB1Model.prediction(from: provider)
        guard let transArr = out.featureValue(for: "trans")?.multiArrayValue,
              let rotArr = out.featureValue(for: "rot")?.multiArrayValue else {
            throw NSError(domain: "FoundationPoseEngine", code: 4, userInfo: [NSLocalizedDescriptionKey: "Missing RefineNet B1 outputs"])
        }
        let tp = transArr.dataPointer.assumingMemoryBound(to: Float.self)
        let rp = rotArr.dataPointer.assumingMemoryBound(to: Float.self)
        return PoseMath.applyRefineDelta(
            poseCentered: poseCentered,
            transOut: SIMD3<Float>(tp[0], tp[1], tp[2]),
            rotOut: SIMD3<Float>(rp[0], rp[1], rp[2]),
            meshDiameter: mesh.diameter
        )
    }

    private struct EdgePolishOutcome {
        let poseCentered: simd_float4x4
        let components: RerankComponents
    }

    func rescoreSinglePose(
        frame: GPUFrameSnapshot,
        poseCentered: simd_float4x4
    ) throws -> RerankComponents {
        return try renderer.renderAndPackBatchFusedRerank(
            mesh: mesh, frame: frame, posesCentered: [poseCentered],
            cropRatio: scoreCropRatio, zInvalidThreshold: 0.1,
            rerankPoses: [poseCentered], rerankCropRatio: scoreCropRatio
        )[0]
    }

    /// Exact standard score-crop rerank for a small same-batch pose set WITHOUT ScoreNet.
    /// Used by the live hybrid tracker so the polish guard costs only ~1–2 ms of Metal
    /// rasterization/rerank instead of a ~10–15 ms ScoreFeature/ScoreCross pass.
    private func rescorePosePairRerankOnly(
        frame: GPUFrameSnapshot,
        posesCentered: [simd_float4x4]
    ) throws -> [RerankComponents] {
        guard !posesCentered.isEmpty else { return [] }
        return try renderer.renderAndPackBatchFusedRerank(
            mesh: mesh, frame: frame, posesCentered: posesCentered,
            cropRatio: scoreCropRatio, zInvalidThreshold: 0.1,
            rerankPoses: posesCentered, rerankCropRatio: scoreCropRatio
        )
    }

    /// Exact standard score-crop rerank + ScoreFeature/ScoreCross evaluation for a small
    /// same-batch pair (used to compare base and polished poses without context bias).
    func rescorePosePair(
        frame: GPUFrameSnapshot,
        posesCentered: [simd_float4x4]
    ) throws -> (scores: [Float], components: [RerankComponents]) {
        let n = posesCentered.count
        let components = try renderer.renderAndPackBatchFusedRerank(
            mesh: mesh, frame: frame, posesCentered: posesCentered,
            cropRatio: scoreCropRatio, zInvalidThreshold: 0.1,
            rerankPoses: posesCentered, rerankCropRatio: scoreCropRatio
        )
        let render = try Self.cropArray(renderer.renderBatchBuffer, batch: n)
        let observed = try Self.cropArray(renderer.obsBatchBuffer, batch: n)
        let provider = try MLDictionaryFeatureProvider(dictionary: [
            "render_input": MLFeatureValue(multiArray: render),
            "obs_input": MLFeatureValue(multiArray: observed),
        ])
        let out = try scoreFeatureModel.prediction(from: provider)
        guard let featOut = out.featureValue(for: "feat")?.multiArrayValue else {
            throw NSError(domain: "FoundationPoseEngine", code: 6, userInfo: [NSLocalizedDescriptionKey: "Missing ScoreFeature output"])
        }
        let featsArray = try MLMultiArray(shape: [1, NSNumber(value: n), 512], dataType: .float32)
        try Self.copyScoreFeatures(
            featOut,
            count: n,
            to: featsArray.dataPointer.assumingMemoryBound(to: Float.self)
        )
        let crossProvider = try MLDictionaryFeatureProvider(dictionary: [
            "feats": MLFeatureValue(multiArray: featsArray),
        ])
        let crossOut = try scoreCrossModel.prediction(from: crossProvider)
        let logitsArr = crossOut.featureValue(for: "score_logit")?.multiArrayValue
        let scores = try Self.copyScoreLogits(logitsArr, count: n)
        return (scores, components)
    }

    /// Validate and copy ScoreCross `score_logit` respecting dtype/rank/shape/strides.
    static func copyScoreLogits(_ output: MLMultiArray?, count: Int) throws -> [Float] {
        let invalid = NSError(
            domain: "FoundationPoseEngine",
            code: 7,
            userInfo: [NSLocalizedDescriptionKey: "Missing or invalid ScoreCross output"]
        )
        guard let logits = output, logits.dataType == .float32, count > 0 else { throw invalid }
        let shape = logits.shape.map { $0.intValue }
        let strides = logits.strides.map { $0.intValue }
        let stride: Int
        if shape.count == 1 {
            guard shape[0] >= count, strides.count == 1, strides[0] >= 1 else { throw invalid }
            stride = strides[0]
        } else if shape.count == 2 {
            guard shape[0] == 1, shape[1] >= count,
                  strides.count == 2, strides[1] == 1, strides[0] >= shape[1] else {
                throw invalid
            }
            stride = 1
        } else {
            throw invalid
        }
        let source = logits.dataPointer.assumingMemoryBound(to: Float.self)
        var scores = [Float](repeating: -Float.greatestFiniteMagnitude, count: count)
        for i in 0..<count { scores[i] = source[i * stride] }
        return scores
    }

    /// Bounded post-refine RGB silhouette edge polish on the single winning pose.
    /// Returns nil (keeping the RefineNet winner untouched) unless all strict guards pass.
    private func polishWinner(
        frame: GPUFrameSnapshot,
        winnerCentered: simd_float4x4,
        winnerComp: RerankComponents,
        winnerScore: Float
    ) -> EdgePolishOutcome? {
        guard SilhouetteEdgePolish.isPlausible(
            score: winnerScore, comp: winnerComp, poseCentered: winnerCentered
        ) else { return nil }
        do {
            let search = try renderer.polishPoseEdges(
                mesh: mesh, frame: frame, basePoseCentered: winnerCentered
            )
            guard search.moved else { return nil }
            let candidate = SilhouetteEdgePolish.clamp(base: winnerCentered, candidate: search.poseCentered)
            guard SilhouetteEdgePolish.translationDistance(winnerCentered, candidate)
                    <= SilhouetteEdgePolish.maxTranslationMeters + 1e-5,
                  SilhouetteEdgePolish.rotationAngle(winnerCentered, candidate)
                    <= SilhouetteEdgePolish.maxRotationRadians + 1e-4 else { return nil }

            // Cheap guard first: exact standard rerank on the polished pose only.
            // Skips ScoreNet (~10-15 ms) for candidates already rejected by the high-res
            // margin, edge, inlier, violation or coverage limits.
            let preComp = try rescoreSinglePose(frame: frame, poseCentered: candidate)
            guard SilhouetteEdgePolish.shouldAccept(
                highResBase: search.baseEdgeScore,
                highResPolished: search.polishedEdgeScore,
                baseComp: winnerComp,
                polishedComp: preComp
            ) else { return nil }

            // Re-evaluate base + polished with the exact standard rerank kernel and ScoreNet
            // in one same-batch pass so ScoreCross context is identical for the comparison.
            let pair = try rescorePosePair(frame: frame, posesCentered: [winnerCentered, candidate])
            guard pair.components.count == 2, pair.scores.count == 2 else { return nil }
            let polishedComp = pair.components[1]
            guard SilhouetteEdgePolish.shouldAccept(
                highResBase: search.baseEdgeScore,
                highResPolished: search.polishedEdgeScore,
                baseComp: winnerComp,
                polishedComp: polishedComp,
                baseScore: pair.scores[0],
                polishedScore: pair.scores[1]
            ) else { return nil }
            return EdgePolishOutcome(poseCentered: candidate, components: polishedComp)
        } catch {
            return nil
        }
    }

    // MARK: - Multi-view scoring, refinement and joint 6-DoF edge polish

    /// Score a batch of mesh-centered candidate poses on one view (B=16 rerank + ScoreNet).
    func scoreMultiViewPoses(
        frame: GPUFrameSnapshot,
        posesCentered: [simd_float4x4],
        shouldCancel: (() -> Bool)? = nil
    ) throws -> (scores: [Float], components: [RerankComponents]) {
        try scorePosesBatched(
            frame: frame,
            poses: posesCentered,
            rerank: true,
            shouldCancel: shouldCancel
        )
    }

    /// Refine newly added multi-view verification candidates on the reference view.
    func refineMultiViewPoses(
        frame: GPUFrameSnapshot,
        posesCentered: [simd_float4x4],
        iterations: Int,
        shouldCancel: (() -> Bool)? = nil
    ) throws -> [simd_float4x4] {
        guard !posesCentered.isEmpty else { return [] }
        return try refineBatchedB16(
            frame: frame,
            poses: posesCentered,
            iterations: iterations,
            shouldCancel: shouldCancel
        )
    }
}
