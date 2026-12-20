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
    private let refineB16Model: MLModel
    private let scoreFeatureModel: MLModel
    private let scoreFeatureGPUModel: MLModel?
    private let scoreCrossModel: MLModel
    let renderer: MetalCropRenderer
    private(set) var mesh: CADTrackingMesh
    private let scoreGPUQueue = DispatchQueue(label: "MeshLockKit.FoundationPoseEngine.ScoreFeatureGPU")
    private let scoreSlotSemaphores: [DispatchSemaphore]

    /// Swap the active CAD tracking mesh at runtime without reloading CoreML weights (0 ms ANE overhead).
    func setActiveMesh(_ newMesh: CADTrackingMesh) {
        self.mesh = newMesh
    }

    private let renderArrayB1: MLMultiArray
    private let obsArrayB1: MLMultiArray
    private let renderArraysB16: [MLMultiArray]
    private let obsArraysB16: [MLMultiArray]
    private let scoreRenderArraysB16: [MLMultiArray]
    private let scoreObsArraysB16: [MLMultiArray]

    private let refineCropRatio: Float = 1.2
    private let scoreCropRatio: Float = 1.1

    init(mesh: CADTrackingMesh, device: MTLDevice, coreMLDirectory: URL? = nil) throws {
        self.mesh = mesh

        let aneConfig = MLModelConfiguration()
        aneConfig.computeUnits = .cpuAndNeuralEngine

        guard let refineB1URL = CoreMLModelLocator.locate(named: "FoundationPoseRefine", directory: coreMLDirectory),
              let scoreFeatURL = CoreMLModelLocator.locate(named: "FoundationPoseScoreFeature", directory: coreMLDirectory),
              let scoreCrossURL = CoreMLModelLocator.locate(named: "FoundationPoseScoreCross", directory: coreMLDirectory) else {
            throw NSError(
                domain: "FoundationPoseEngine",
                code: 1,
                userInfo: [NSLocalizedDescriptionKey: "CoreML models not found. Pass MeshLockConfig.coreMLDirectory or stage them in the app bundle (export the CoreML bundles or pass MeshLockConfig.coreMLDirectory)."]
            )
        }

        let refineB1 = try MLModel(contentsOf: refineB1URL, configuration: aneConfig)
        let refineB16: MLModel
        if let refineB16URL = CoreMLModelLocator.locate(named: "FoundationPoseRefine_B16", directory: coreMLDirectory) {
            refineB16 = try MLModel(contentsOf: refineB16URL, configuration: aneConfig)
        } else {
            // Fallback to flexible model on GPU+ANE if B16 bundle isn't present
            let allCfg = MLModelConfiguration()
            allCfg.computeUnits = .all
            refineB16 = try MLModel(contentsOf: refineB1URL, configuration: allCfg)
        }
        let scoreFeature = try MLModel(contentsOf: scoreFeatURL, configuration: aneConfig)
        // Optional second ScoreFeature instance on GPU for overlapping Stage-1 chunks.
        // A failure here degrades cleanly to the ANE double-buffered pipeline.
        let gpuConfig = MLModelConfiguration()
        gpuConfig.computeUnits = .cpuAndGPU
        let scoreFeatureGPU = try? MLModel(contentsOf: scoreFeatURL, configuration: gpuConfig)
        let scoreCross = try MLModel(contentsOf: scoreCrossURL, configuration: aneConfig)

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
        timestamp: TimeInterval
    ) -> GPUFrameSnapshot? {
        renderer.makeFrameSnapshot(
            rgbBuffer: rgbBuffer,
            depthBuffer: depthBuffer,
            K: K,
            arkitWorldFromCam: arkitWorldFromCam,
            timestamp: timestamp
        )
    }

    /// Ultra-fast single-pose GPU-packed refinement (`track_one`, ~5–6 ms total for 2 iters on ANE).
    func trackOne(
        frame: GPUFrameSnapshot,
        seedCvCamFromCAD: simd_float4x4,
        iterations: Int = 2
    ) throws -> TrackingResult {
        let t0 = CFAbsoluteTimeGetCurrent()
        var pose = PoseMath.centeredPose(fromOriginal: seedCvCamFromCAD, modelCenter: mesh.modelCenter)
        for _ in 0..<max(1, iterations) {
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
        polishEdges: Bool = true
    ) throws -> TrackingResult {
        let t0 = CFAbsoluteTimeGetCurrent()
        let refined = try trackOne(
            frame: frame, seedCvCamFromCAD: seedCvCamFromCAD, iterations: refineIterations
        )
        var finalPose = refined.cvCamFromCAD
        if polishEdges {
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

    /// Deterministic local search bank for a recent tracking pose. All rotations
    /// are composed in the CAD-local frame; the final three starts either move
    /// halfway toward a nearby LiDAR centroid or add diagonal rotation probes.
    static func generateLocalRecoveryHypotheses(
        around lastCenteredPose: simd_float4x4,
        lidarCentroid: SIMD3<Float>?,
        meshRadius: Float
    ) -> [simd_float4x4] {
        let baseRotation = simd_float3x3(
            SIMD3(lastCenteredPose.columns.0.x, lastCenteredPose.columns.0.y, lastCenteredPose.columns.0.z),
            SIMD3(lastCenteredPose.columns.1.x, lastCenteredPose.columns.1.y, lastCenteredPose.columns.1.z),
            SIMD3(lastCenteredPose.columns.2.x, lastCenteredPose.columns.2.y, lastCenteredPose.columns.2.z)
        )
        let baseTranslation = SIMD3(
            lastCenteredPose.columns.3.x,
            lastCenteredPose.columns.3.y,
            lastCenteredPose.columns.3.z
        )
        let axes: [SIMD3<Float>] = [
            SIMD3(1, 0, 0), SIMD3(0, 1, 0), SIMD3(0, 0, 1),
        ]
        func pose(rotation: simd_float3x3, translation: SIMD3<Float>) -> simd_float4x4 {
            simd_float4x4(columns: (
                SIMD4<Float>(rotation.columns.0, 0),
                SIMD4<Float>(rotation.columns.1, 0),
                SIMD4<Float>(rotation.columns.2, 0),
                SIMD4<Float>(translation, 1)
            ))
        }
        func localRotation(_ axis: SIMD3<Float>, degrees: Float) -> simd_float3x3 {
            baseRotation * simd_float3x3(
                simd_quatf(angle: degrees * Float.pi / 180, axis: axis)
            )
        }

        var hypotheses = [lastCenteredPose]
        hypotheses.reserveCapacity(16)
        for angle: Float in [18, -18] {
            for axis in axes {
                hypotheses.append(pose(
                    rotation: localRotation(axis, degrees: angle),
                    translation: baseTranslation
                ))
            }
        }
        for angle: Float in [38, -38] {
            for axis in axes {
                hypotheses.append(pose(
                    rotation: localRotation(axis, degrees: angle),
                    translation: baseTranslation
                ))
            }
        }

        let centroidLimit = max(meshRadius * 2.5, 0.25)
        if let lidarCentroid,
           lidarCentroid.x.isFinite, lidarCentroid.y.isFinite, lidarCentroid.z.isFinite,
           simd_distance(baseTranslation, lidarCentroid) <= centroidLimit {
            let shifted = simd_mix(baseTranslation, lidarCentroid, SIMD3<Float>(repeating: 0.5))
            for roll: Float in [0, 25, -25] {
                hypotheses.append(pose(
                    rotation: localRotation(SIMD3(0, 0, 1), degrees: roll),
                    translation: shifted
                ))
            }
        } else {
            let diagonalAxes = [
                simd_normalize(SIMD3<Float>(1, 1, 1)),
                simd_normalize(SIMD3<Float>(1, 1, 1)),
                simd_normalize(SIMD3<Float>(1, -1, 1)),
            ]
            for (index, axis) in diagonalAxes.enumerated() {
                let angle: Float = index == 1 ? -25 : 25
                hypotheses.append(pose(
                    rotation: localRotation(axis, degrees: angle),
                    translation: baseTranslation
                ))
            }
        }
        return hypotheses
    }

    /// Re-lock near the last tracked pose with one B=16 refinement and scoring
    /// batch. This intentionally skips DINOv2 and all global search paths.
    func recoverLocal(
        frame: GPUFrameSnapshot,
        lastCvCamFromCAD: simd_float4x4,
        lidarCentroid: SIMD3<Float>?
    ) throws -> RegistrationResult {
        let start = CFAbsoluteTimeGetCurrent()
        let centered = PoseMath.centeredPose(fromOriginal: lastCvCamFromCAD, modelCenter: mesh.modelCenter)
        let hypotheses = Self.generateLocalRecoveryHypotheses(
            around: centered, lidarCentroid: lidarCentroid, meshRadius: mesh.radius
        )
        let refined = try refineBatchedB16(frame: frame, poses: hypotheses, iterations: 1)
        let (scores, components) = try scorePosesBatched(frame: frame, poses: refined, rerank: true)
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

    /// Upright and Any Pose first try a sparse GPU search at the primary seed.
    /// On uncertainty, continue through the standard two-stage Fast budget.
    /// Budgets mirror `virtual_bench/run_coreml_bench.py:rotation_schedule`:
    /// - With DINOv2 viewpoint priors: Fast ~48 poses (1 seed) / ~24 per seed,
    ///   Full ~128 (1 seed) — priors + fewer upright/sphere fillers.
    /// - Without priors: Fast 64 (1 seed) / 32 per seed, Full 192 across seeds.
    func register(
        frame: GPUFrameSnapshot,
        seedCentersCam: [SIMD3<Float>],
        gravityUpInCvCam: SIMD3<Float>,
        speed: RegistrationSpeed,
        priorRotations: [simd_float3x3] = [],
        fastPoseCulling: FastPoseCulling = .disabled,
        optimizeFastFallback: Bool = true,
        applyEdgePolish: Bool = true,
        escalatedFull: Bool = false,
        progress: ((Float) -> Void)? = nil
    ) throws -> RegistrationResult {
        let t0 = CFAbsoluteTimeGetCurrent()
        let seeds = seedCentersCam.isEmpty ? [SIMD3<Float>(0, 0, 0.5)] : seedCentersCam
        let numSeeds = seeds.count
        let priors = Array(priorRotations.prefix(4))
        let hasPrior = !priors.isEmpty

        var evaluated = 0
        if speed == .precision {
            return try registerPrecision(
                frame: frame,
                seeds: seeds,
                gravityUpInCvCam: gravityUpInCvCam,
                priors: Array(priorRotations.prefix(6)),
                start: t0,
                applyEdgePolish: applyEdgePolish,
                progress: progress
            )
        }
        let fastMode = speed != .full
        var shortlistStop: FastShortlistStop?
        let culling = speed == .fast ? fastPoseCulling : .disabled
        let sphere = speed == .anyOrientation || culling == .depth || culling == .depthAndRGB
        let gravityLength = simd_length_squared(gravityUpInCvCam)
        let hasGravity = gravityLength.isFinite && gravityLength > 0.25
        if sphere || speed == .upright, let seed = seedCentersCam.first,
           sphere || hasGravity,
           renderer.supportsTranslationSearch() {
            var ranked = try rankOrientationsScored(
                frame: frame, seed: seed, gravity: gravityUpInCvCam, sphere: sphere, culling: culling
            )
            // Include the gravity-aligned ring without assuming the part is upright.
            if culling != .disabled, hasGravity {
                ranked += try rankOrientationsScored(
                    frame: frame, seed: seed, gravity: gravityUpInCvCam, sphere: false, culling: culling
                )
                ranked.sort { $0.rank > $1.rank }
            }
            evaluated += ranked.count
            let result: RegistrationResult?
            if sphere {
                let shortlist = culling != .disabled ? Self.cullingShortlist(ranked) : nil
                if shortlist?.count == 16 { evaluated += 3 } // Extra half turns in the batch.
                result = try registerAnyOrientation(
                    frame: frame, ranked: ranked, shortlist: shortlist, evaluated: evaluated, start: t0,
                    optimizeFallback: optimizeFastFallback, applyEdgePolish: applyEdgePolish,
                    stop: &shortlistStop
                )
            } else {
                result = try registerUpright(frame: frame, ranked: ranked.map(\.pose), start: t0)
            }
            if let result {
                progress?(1)
                return result
            }
        }

        let sched: (upright: Int, sphere: Int, inplane: Int, priorTwists: Int)
        if fastMode {
            if hasPrior {
                sched = numSeeds == 1 ? (12, 8, 3, 3) : (8, 4, 2, 2)
            } else {
                sched = numSeeds == 1 ? (16, 16, 3, 3) : (16, 8, 2, 2)
            }
        } else if hasPrior {
            if numSeeds == 1 { sched = (16, 22, 4, 6) }
            else if numSeeds <= 3 { sched = (12, 8, 3, 3) }
            else { sched = (8, 8, 2, 2) }
        } else {
            if numSeeds == 1 { sched = (24, 28, 6, 3) }
            else if numSeeds <= 3 { sched = (16, 16, 3, 3) }
            else { sched = (16, 16, 2, 2) }
        }
        var rotationsPerSeed = PoseMath.makeHybridRotationGrid(
            gravityUpInCvCam: gravityUpInCvCam,
            uprightYaws: sched.upright,
            sphereViews: sched.sphere,
            inplaneSteps: sched.inplane,
            priorRotations: priors,
            priorInplaneSteps: sched.priorTwists
        )
        // Escalated Full keeps the exact same hybrid grid and 2 coarse iterations, but
        // trims the dense pool uniformly to 96 poses (6 B=16 batches) instead of the full
        // ~107–126 pose schedule. Uniform subsampling preserves global prior/upright/sphere
        // coverage while saving Stage-1 refine + ScoreNet batches.
        if escalatedFull, speed == .full {
            rotationsPerSeed = Self.evenlySubsample(
                rotationsPerSeed, limit: Self.escalatedFullPoseLimit
            )
        }

        var poses: [simd_float4x4] = []
        poses.reserveCapacity(seeds.count * rotationsPerSeed.count)
        for center in seeds {
            for r in rotationsPerSeed {
                poses.append(simd_float4x4(columns: (
                    SIMD4<Float>(r.columns.0, 0),
                    SIMD4<Float>(r.columns.1, 0),
                    SIMD4<Float>(r.columns.2, 0),
                    SIMD4<Float>(center, 1)
                )))
            }
        }

        if culling == .guided, poses.count > 32, renderer.supportsTranslationSearch() {
            var ranking: [(pose: simd_float4x4, rank: Float)] = []
            for (i, center) in seeds.prefix(2).enumerated() {
                if i > 0 && simd_distance(center, seeds[0]) < 0.25 * mesh.radius { continue }
                var views = try rankOrientationsScored(
                    frame: frame, seed: center, gravity: gravityUpInCvCam, sphere: true, culling: .guided
                )
                if hasGravity {
                    views += try rankOrientationsScored(
                        frame: frame, seed: center, gravity: gravityUpInCvCam, sphere: false, culling: .guided
                    )
                    views.sort { $0.rank > $1.rank }
                }
                evaluated += views.count
                // Keep the primary seed ahead in near ties. Only the leading
                // views from each seed compete for the 16 guided slots.
                let penalty: Float = i == 0 ? 0 : 0.05
                ranking += views.prefix(128).map { ($0.pose, $0.rank - penalty) }
            }
            poses = Self.guidedFastStarts(
                ranking, original: poses, perSeed: rotationsPerSeed.count, meshRadius: mesh.radius
            )
        }

        // Stage 1: Coarse batched refine (1 iter Fast / 2 iters Full at B=16 on ANE) + full scoring
        // Virtual bench verified 16/16 strict <5mm/5° lock with s1=1 + s2=4 (~25% faster on ANE).
        let coarseIters = fastMode ? 1 : 2
        let stage1Scores: [Float]
        if scoreFeatureGPUModel != nil {
            let stage1 = try refineAndScoreStage1Overlapped(
                frame: frame,
                poses: poses,
                iterations: coarseIters,
                rerank: false,
                progress: { frac in progress?(0.68 * frac) }
            )
            poses = stage1.poses
            stage1Scores = stage1.scores
        } else {
            poses = try refineBatchedB16(frame: frame, poses: poses, iterations: coarseIters) { frac in
                progress?(0.42 * frac)
            }
            let (scores, _) = try scorePosesBatched(frame: frame, poses: poses) { frac in
                progress?(0.42 + 0.26 * frac)
            }
            stage1Scores = scores
        }

        // Stage 2: Take Top-16 winners -> 4 precision refine iters + final score!
        let rankedIndices = stage1Scores.enumerated().sorted { $0.element > $1.element }.map { $0.offset }
        let topCount = min(16, rankedIndices.count)
        var topPoses = rankedIndices.prefix(topCount).map { poses[$0] }

        let polishIters = 4
        topPoses = try refineBatchedB16(frame: frame, poses: topPoses, iterations: polishIters) { frac in
            progress?(0.68 + 0.24 * frac)
        }
        let (finalScores, comps) = try scorePosesBatched(frame: frame, poses: topPoses, rerank: true) { frac in
            progress?(0.92 + 0.06 * frac)
        }

        let finalists = try verifyHalfTurns(
            frame: frame, poses: topPoses, scores: finalScores, components: comps, evaluated: &evaluated
        )
        progress?(1.0)
        return registrationResult(
            frame: frame,
            finalists: finalists.poses, scores: finalists.scores, components: finalists.components,
            support: finalists.poses,
            evaluated: evaluated + poses.count, seeds: seeds.count, priors: priors.count, start: t0,
            selectedIndex: finalists.winner,
            fastShortlistStop: shortlistStop, applyEdgePolish: applyEdgePolish
        )
    }

    /// Rotate about the mesh's bounding-box center. Right multiplication
    /// changes the local CAD axes while preserving the camera-space center.
    static let localHalfTurns: [simd_float4x4] = (0..<3).map { axis in
        var signs = SIMD4<Float>(-1, -1, -1, 1)
        signs[axis] = 1
        return simd_float4x4(diagonal: signs)
    }

    /// On nearly symmetric objects the wrong face can have excellent inlier
    /// counts. Compare the surface detail in a common crop before spending
    /// additional RefineNet or ScoreNet passes on a competing orientation.
    private func verifyHalfTurns(
        frame: GPUFrameSnapshot, poses: [simd_float4x4], scores: [Float],
        components: [RerankComponents], evaluated: inout Int
    ) throws -> (poses: [simd_float4x4], scores: [Float], components: [RerankComponents], winner: Int) {
        let fused = Self.rerankFuse(logits: scores, comps: components)
        let winner = Self.winnerIndex(fused)
        let original = (poses, scores, components, winner)
        guard poses.count == 16, scores.count == poses.count, components.count == poses.count,
              scores[winner].isFinite else { return original }
        let fit = components[winner]
        guard fit.inlierFraction >= 0.50, fit.validFraction >= 0.35,
              fit.violationFraction <= 0.20, fit.edgeScore >= 0.12,
              fit.foregroundCoverage < 0 || fit.foregroundCoverage >= 0.25 else { return original }

        let base = poses[winner]
        let alternatives = Self.localHalfTurns.map { base * $0 }
        try renderer.renderAndPackBatch(
            mesh: mesh, frame: frame, posesCentered: [base] + alternatives,
            cropRatio: scoreCropRatio, zInvalidThreshold: 0.1
        )
        evaluated += alternatives.count
        let profiles = renderer.halfTurnScores(radius: mesh.radius)
        guard let baseline = profiles[0], baseline >= 0.35 else { return original }
        // A small translation error can depress a correct half turn's initial
        // score. Allow close alternatives to refine, best observed fit first.
        let axes = alternatives.indices.compactMap { axis -> (axis: Int, score: Float)? in
            guard let score = profiles[axis + 1], score >= max(0.50, baseline - 0.04) else { return nil }
            return (axis, score)
        }.sorted { $0.score > $1.score }
        for (axis, initial) in axes {
            var challenger = alternatives[axis]
            for _ in 0..<3 {
                challenger = try refineSingleB1(frame: frame, poseCentered: challenger)
            }
            guard Self.agrees(challenger, with: alternatives[axis]) else { continue }
            // Repeat in reverse at the refined center to disambiguate a
            // better translation from an actual improvement in orientation.
            try renderer.renderAndPackBatch(
                mesh: mesh, frame: frame,
                posesCentered: [challenger, challenger * Self.localHalfTurns[axis]],
                cropRatio: scoreCropRatio, zInvalidThreshold: 0.1
            )
            guard let verified = renderer.confirmedHalfTurnScore(radius: mesh.radius),
                  verified >= max(0.55, baseline - 0.025),
                  max(verified, initial) >= baseline + HalfTurnDepth.minimumGain else { continue }

            // Compare both poses in one ScoreCross context. Replacing an
            // existing match prevents counting a refined pose twice.
            let match = poses.indices.first { Self.agrees(poses[$0], with: challenger) }
            guard let slot = match ?? fused.indices.filter({ $0 != winner }).min(by: { fused[$0] < fused[$1] })
            else { return original }
            var trial = poses
            trial[slot] = challenger
            let (logits, parts) = try scorePosesBatched(frame: frame, poses: trial, rerank: true)
            let c = parts[slot]
            guard Self.passesPrecisionNeuralGate(logits[slot]), logits[slot] >= logits[winner] + 0.10,
                  c.inlierFraction >= 0.60, c.validFraction >= 0.35,
                  c.violationFraction <= 0.16, c.edgeScore >= 0.12,
                  c.foregroundCoverage < 0 || c.foregroundCoverage >= 0.25 else { continue }
            return (trial, logits, parts, slot)
        }
        return original
    }

    private static let uprightYaws = 40
    private static let uprightFinalists = 3
    static let escalatedFullPoseLimit = 96

    /// Deterministically keep at most `limit` entries spread evenly across the whole
    /// sequence (used to trim the dense Full rotation grid without dropping a region).
    static func evenlySubsample<T>(_ values: [T], limit: Int) -> [T] {
        guard limit > 0 else { return [] }
        if values.count <= limit { return values }
        return (0..<limit).map { values[$0 * values.count / limit] }
    }

    /// Keep a full batch from the original rotation grid. It supplies viewpoints
    /// that a sparse depth projection can miss with occlusion or thin surfaces.
    static func guidedFastStarts(
        _ ranked: [(pose: simd_float4x4, rank: Float)],
        original: [simd_float4x4], perSeed: Int, meshRadius: Float
    ) -> [simd_float4x4] {
        guard original.count > 32, perSeed > 0, original.count.isMultiple(of: perSeed) else {
            return original
        }
        let supported = ranked.filter { $0.rank.isFinite && $0.rank > 0 }.sorted { $0.rank > $1.rank }
        let guided = diverseGPURankedStarts(supported, limit: 16, meshRadius: meshRadius, rotationDegrees: 16)
        guard guided.count == 16 else { return original }
        let primary = perSeed == original.count ? 16 : 8
        let lead = evenlySubsample(Array(original.prefix(perSeed)), limit: primary)
        let other = evenlySubsample(Array(original.dropFirst(perSeed)), limit: 16 - primary)
        guard lead.count + other.count == 16 else { return original }
        return guided + lead + other
    }

    /// A smaller search needs particularly strong surface AND silhouette evidence.
    /// No distance relaxation here. Ambiguous results go through the normal search.
    static func passesUprightGate(_ c: RerankComponents, agreement: Int) -> Bool {
        agreement >= 3 && c.validFraction >= 0.25 && c.inlierFraction >= 0.70
            && c.violationFraction <= 0.10 && c.edgeScore >= 0.18
    }

    /// Reuse one render for all camera rolls of a view. Keep only the best
    /// translation per rotation so nearby offsets cannot inflate consensus.
    private func rankOrientationsScored(
        frame: GPUFrameSnapshot, seed: SIMD3<Float>, gravity: SIMD3<Float>, sphere: Bool,
        culling: FastPoseCulling = .disabled
    ) throws -> [(pose: simd_float4x4, rank: Float)] {
        let rotations = PoseMath.makeHybridRotationGrid(
            gravityUpInCvCam: sphere ? SIMD3(0, 0, 1) : gravity,
            uprightYaws: sphere ? 0 : Self.uprightYaws, sphereViews: sphere ? 64 : 0, inplaneSteps: 1
        )
        let views = rotations.map { r in
            simd_float4x4(columns: (
                SIMD4(r.columns.0, 0), SIMD4(r.columns.1, 0), SIMD4(r.columns.2, 0), SIMD4(seed, 1)
            ))
        }
        let rollCount = sphere ? MetalCropRenderer.sphereRolls : 1
        let rolls = (0..<rollCount).map { i in
            simd_float4x4(simd_quatf(angle: 2 * Float.pi * Float(i) / Float(rollCount), axis: SIMD3(0, 0, 1)))
        }
        var ranked = [(pose: simd_float4x4, rank: Float)]()
        ranked.reserveCapacity(views.count * rollCount)
        for i in stride(from: 0, to: views.count, by: renderer.maxBatch) {
            let batch = Array(views[i..<min(i + renderer.maxBatch, views.count)])
            let matches = try renderer.renderAndSearchTranslations(
                mesh: mesh, frame: frame, poses: batch, cropRatio: scoreCropRatio,
                seed: seed, sphere: sphere, culling: culling
            )
            for (j, match) in matches.enumerated() {
                var pose = rolls[j % rollCount] * batch[j / rollCount]
                pose.columns.3 = SIMD4(match.x, match.y, match.z, 1)
                ranked.append((pose, match.w))
            }
        }
        ranked.sort { $0.rank > $1.rank }
        return ranked
    }

    /// Only predict a fallback if every start lacks foreground or contour
    /// support. Missing segmentation is inconclusive. The full search still runs.
    static func shouldStopAfterFirstRefinement(_ components: [RerankComponents]) -> Bool {
        !components.isEmpty && components.allSatisfy { c in
            c.foregroundCoverage >= 0 && (c.foregroundCoverage < 0.25 || c.edgeScore < 0.10)
        }
    }

    /// The best case for an unknown logit is the strong neural branch. If
    /// even that cannot pass for any candidate, ScoreNet cannot change the exit.
    static func canPassCulledGate(_ c: RerankComponents, score: Float = -12) -> Bool {
        guard c.validFraction >= 0.50, score.isFinite, score <= 0,
              c.foregroundCoverage < 0 || c.foregroundCoverage >= 0.25 else { return false }
        return hasStrongSurface(c) || (score <= -12 && passesPrecisionBasinProbe(score: score, comp: c))
    }

    private static func hasStrongSurface(_ c: RerankComponents) -> Bool {
        c.inlierFraction >= 0.75 && c.violationFraction <= 0.16 && c.edgeScore >= 0.18
    }

    /// Check both ScoreNet and depth/edge fusion against the strongest
    /// disagreeing pose. Symmetric shapes can have a convincing flipped fit.
    static func passesOrientationGate(
        _ c: RerankComponents, winner: Int, poses: [simd_float4x4], scores: [Float], fused: [Float],
        culled: Bool = false
    ) -> Bool {
        guard c.validFraction >= 0.50,
              scores.allSatisfy(\.isFinite), fused.allSatisfy(\.isFinite) else { return false }
        if culled {
            guard canPassCulledGate(c, score: scores[winner]) else { return false }
        } else if !hasStrongSurface(c) { return false }
        var supportingScore = -Float.infinity
        var opposingScore = -Float.infinity
        var opposingFused = -Float.infinity
        for i in poses.indices {
            if agrees(poses[i], with: poses[winner]) {
                supportingScore = max(supportingScore, scores[i])
            } else {
                opposingScore = max(opposingScore, scores[i])
                opposingFused = max(opposingFused, fused[i])
            }
        }
        return supportingScore - opposingScore >= 0.10 && fused[winner] - opposingFused >= 1
    }

    /// Keep a single batch of distinct starts. Explicitly challenge the leading
    /// projection with all three local half turns even if they ranked poorly.
    static func cullingShortlist(_ ranked: [(pose: simd_float4x4, rank: Float)]) -> [simd_float4x4] {
        guard let first = ranked.first, first.rank.isFinite, first.rank > 0 else { return [] }
        var batch = [first.pose] + localHalfTurns.map { first.pose * $0 }
        for candidate in ranked.dropFirst() {
            guard candidate.rank.isFinite, candidate.rank > 0 else { break }
            if !hasSimilarRotation(candidate.pose, in: batch) {
                batch.append(candidate.pose)
                if batch.count == 16 { break }
            }
        }
        return batch
    }

    private static func hasSimilarRotation(_ pose: simd_float4x4, in starts: [simd_float4x4]) -> Bool {
        starts.contains { rotationCosine($0, pose) > cos(8 * Float.pi / 180) }
    }

    private func registerAnyOrientation(
        frame: GPUFrameSnapshot, ranked: [(pose: simd_float4x4, rank: Float)],
        shortlist: [simd_float4x4]?, evaluated: Int, start: CFAbsoluteTime,
        optimizeFallback: Bool, applyEdgePolish: Bool = true, stop: inout FastShortlistStop?
    ) throws -> RegistrationResult? {
        let starts = shortlist ?? ranked.prefix(16).map(\.pose)
        guard starts.count == 16 else { return nil }
        let checkFallback = optimizeFallback && shortlist != nil
        var refined = starts
        if shortlist != nil {
            refined = try refineBatchedB16(frame: frame, poses: starts, iterations: 1)
            if checkFallback {
                let initial = try renderer.renderAndPackBatchFusedRerank(
                    mesh: mesh, frame: frame, posesCentered: refined,
                    cropRatio: scoreCropRatio, zInvalidThreshold: 0.1,
                    rerankPoses: refined, rerankCropRatio: scoreCropRatio
                )
                if Self.shouldStopAfterFirstRefinement(initial) {
                    stop = .afterFirstRefinement
                    return nil
                }
            }
        }
        refined = try refineBatchedB16(frame: frame, poses: refined, iterations: 2)
        let (scores, components) = try scorePosesBatched(
            frame: frame, poses: refined, rerank: true, skipImpossibleShortlist: checkFallback
        )
        guard !scores.isEmpty else {
            stop = .beforeScoring
            return nil
        }
        let fused = Self.rerankFuse(logits: scores, comps: components)
        let best = Self.winnerIndex(fused)
        guard Self.passesOrientationGate(components[best], winner: best, poses: refined,
                                         scores: scores, fused: fused, culled: shortlist != nil) else { return nil }

        // If the top batch lacks consensus, try up to five unused starts
        // 15–40° away. Each has its own independently estimated translation.
        let winner = refined[best]
        var support = refined
        var agreement = Self.supportCount(for: winner, among: support)
        var probes: [simd_float4x4] = []
        for (pose, rank) in ranked.dropFirst(shortlist == nil ? refined.count : 0) {
            if agreement >= 3 || support.count == refined.count + 5 { break }
            let cosine = Self.rotationCosine(pose, winner)
            guard cosine > cos(40 * Float.pi / 180), cosine < cos(15 * Float.pi / 180),
                  simd_distance(winner.columns.3, pose.columns.3) < mesh.radius * 0.4 else { continue }
            if let shortlist {
                guard rank.isFinite, rank > 0,
                      !Self.hasSimilarRotation(pose, in: shortlist),
                      !Self.hasSimilarRotation(pose, in: probes) else { continue }
                probes.append(pose)
            }
            let first = try refineSingleB1(frame: frame, poseCentered: pose)
            let second = try refineSingleB1(frame: frame, poseCentered: first)
            support.append(second)
            if Self.agrees(second, with: winner) { agreement += 1 }
        }
        guard agreement >= 3 else { return nil }
        return registrationResult(
            frame: frame,
            finalists: refined, scores: scores, components: components, support: support,
            evaluated: evaluated, seeds: 1, priors: 0, start: start, selectedIndex: best,
            acceptedFastShortlist: shortlist != nil, applyEdgePolish: applyEdgePolish
        )
    }

    /// FoundationPose ScoreCross outputs strongly positive out-of-distribution mismatch
    /// logits (+15..+50) when no pose in a 16-pose batch visually matches the loaded CAD.
    /// Precision refuses automatic consensus handoff when the winning batch is OOD.
    static func passesPrecisionNeuralGate(_ score: Float) -> Bool {
        score.isFinite && score <= 6.0
    }

    /// Strict local-basin agreement for Fast consensus probes. Tighter than the general
    /// 15 mm / 12° handoff tolerance so drifting or flat-surface basins cannot be counted
    /// as independent local consensus around a wrong pose.
    static func agreesLocally(_ candidate: simd_float4x4, with winner: simd_float4x4) -> Bool {
        simd_distance(candidate.columns.3, winner.columns.3) < 0.008
            && rotationCosine(candidate, winner) > cos(6 * Float.pi / 180)
    }

    /// Eligibility for the bounded local basin-consensus rescue before paying for a dense
    /// Full escalation. Every depth, surface, edge and neural gate must already be met and
    /// replacing the consensus count with `3` must evaluate to `.trackerReady`: consensus
    /// must be the sole reason the Fast winner is not already Ready. No Ready threshold is
    /// loosened here.
    static func shouldRunFastConsensusRescue(
        quality: LockQualityMetrics,
        bestScore: Float,
        foregroundCoverage: Float
    ) -> Bool {
        guard quality.evaluateGrade() != .trackerReady else { return false }
        guard (quality.agreeingHypotheses ?? 0) < 3 else { return false }
        guard passesPrecisionNeuralGate(bestScore), bestScore <= 4.0 else { return false }
        guard foregroundCoverage < 0 || foregroundCoverage >= 0.25 else { return false }
        guard quality.validDepthFraction >= 0.30,
              quality.visibleInlierFraction >= 0.60,
              quality.freeSpaceViolationFraction <= 0.16,
              quality.visibleEdgeScore >= 0.16 else { return false }
        let hypothetical = LockQualityMetrics(
            scoreNetLogit: quality.scoreNetLogit,
            dinoPeakScore: quality.dinoPeakScore,
            visibleInlierFraction: quality.visibleInlierFraction,
            freeSpaceViolationFraction: quality.freeSpaceViolationFraction,
            visibleEdgeScore: quality.visibleEdgeScore,
            validDepthFraction: quality.validDepthFraction,
            distanceMeters: quality.distanceMeters,
            agreeingHypotheses: 3,
            burstAcceptedFrames: quality.burstAcceptedFrames,
            burstTotalFrames: quality.burstTotalFrames,
            burstMaxJitterMm: quality.burstMaxJitterMm
        )
        return hypothetical.evaluateGrade() == .trackerReady
    }

    /// Perturb the Fast winner along four distinct well-separated axes (±24°, ±12 mm),
    /// refine each probe with three B=1 tracking iterations, and stop early once local
    /// consensus reaches 3. A probe counts only when it converges inside the strict
    /// 8 mm / 6° local basin around the winner.
    func probeLocalBasinConsensus(
        frame: GPUFrameSnapshot,
        winnerCentered: simd_float4x4,
        initialAgreement: Int
    ) throws -> Int {
        var agreement = initialAgreement
        guard agreement < 3 else { return agreement }
        let probeAxes: [(axis: SIMD3<Float>, translation: SIMD3<Float>)] = [
            (simd_normalize(SIMD3(1, 0.35, 0.2)),  simd_normalize(SIMD3( 1.0,  0.55,  0.30))),
            (simd_normalize(SIMD3(0, 1, 0.35)),  simd_normalize(SIMD3(-0.8,  0.45, -0.40))),
            (simd_normalize(SIMD3(0.35, 0, 1)),  simd_normalize(SIMD3( 0.45, -0.90,  0.50))),
            (simd_normalize(SIMD3(-1, 1, 0.25)), simd_normalize(SIMD3(-0.55, -0.80, -0.30))),
        ]
        let baseRotation = simd_float3x3(
            SIMD3(winnerCentered.columns.0.x, winnerCentered.columns.0.y, winnerCentered.columns.0.z),
            SIMD3(winnerCentered.columns.1.x, winnerCentered.columns.1.y, winnerCentered.columns.1.z),
            SIMD3(winnerCentered.columns.2.x, winnerCentered.columns.2.y, winnerCentered.columns.2.z)
        )
        for (index, probe) in probeAxes.enumerated() {
            if agreement >= 3 { break }
            let angle: Float = (index % 2 == 0 ? 24 : -24) * Float.pi / 180
            let rotated = baseRotation * simd_float3x3(simd_quatf(angle: angle, axis: probe.axis))
            var pose = simd_float4x4(columns: (
                SIMD4<Float>(rotated.columns.0, 0),
                SIMD4<Float>(rotated.columns.1, 0),
                SIMD4<Float>(rotated.columns.2, 0),
                winnerCentered.columns.3 + SIMD4<Float>(probe.translation * 0.012, 0)
            ))
            for _ in 0..<3 {
                pose = try refineSingleB1(frame: frame, poseCentered: pose)
            }
            if Self.agreesLocally(pose, with: winnerCentered) {
                agreement += 1
            }
        }
        return agreement
    }

    /// Pick up to `limit` diverse starts from a GPU sphere ranking. A start is a duplicate
    /// when it is both within `rotationDegrees` in rotation and within
    /// `translationRadiusFactor * meshRadius` in translation of an already picked start.
    static func diverseGPURankedStarts(
        _ ranked: [(pose: simd_float4x4, rank: Float)],
        limit: Int,
        meshRadius: Float,
        rotationDegrees: Float = 18,
        translationRadiusFactor: Float = 0.30
    ) -> [simd_float4x4] {
        guard limit > 0 else { return [] }
        let radius = max(meshRadius, 1e-4)
        let maxAngleCosine = cos(rotationDegrees * Float.pi / 180)
        let maxTranslation = radius * translationRadiusFactor
        func isFinitePose(_ pose: simd_float4x4) -> Bool {
            for c in 0..<4 {
                for r in 0..<4 where !pose[c][r].isFinite { return false }
            }
            return true
        }
        var picked: [simd_float4x4] = []
        picked.reserveCapacity(limit)
        for item in ranked where item.rank.isFinite && isFinitePose(item.pose) {
            if picked.count >= limit { break }
            let candidate = item.pose
            let duplicate = picked.contains { existing in
                simd_distance(existing.columns.3, candidate.columns.3) < maxTranslation
                    && rotationCosine(existing, candidate) > maxAngleCosine
            }
            if !duplicate { picked.append(candidate) }
        }
        return picked
    }

    /// Build the 64-pose (4 x B=16) GPU-guided compact Full escalation pool: up to
    /// `gpuBudget` diverse starts ranked on the GPU sphere plus complementary DINOv2 prior,
    /// upright and SO(3) sphere starts, all deduplicated by the 18° / 0.30 * radius rule.
    static func compactFullPosePool(
        gpuRanked: [(pose: simd_float4x4, rank: Float)],
        seed: SIMD3<Float>,
        gravityUpInCvCam: SIMD3<Float>,
        priorRotations: [simd_float3x3],
        meshRadius: Float,
        gpuBudget: Int = 32,
        complementBudget: Int = 32
    ) -> [simd_float4x4] {
        let radius = max(meshRadius, 1e-4)
        let maxAngleCosine = cos(18 * Float.pi / 180)
        let maxTranslation = radius * 0.30
        func isFinitePose(_ pose: simd_float4x4) -> Bool {
            for c in 0..<4 {
                for r in 0..<4 where !pose[c][r].isFinite { return false }
            }
            return true
        }
        func isDuplicate(_ pose: simd_float4x4, in poses: [simd_float4x4]) -> Bool {
            poses.contains { existing in
                simd_distance(existing.columns.3, pose.columns.3) < maxTranslation
                    && rotationCosine(existing, pose) > maxAngleCosine
            }
        }
        let totalBudget = gpuBudget + complementBudget
        var pool: [simd_float4x4] = []
        pool.reserveCapacity(totalBudget)
        // 1. Diverse GPU-ranked starts keep their GPU-estimated translation.
        for item in gpuRanked where item.rank.isFinite && isFinitePose(item.pose) {
            if pool.count >= gpuBudget { break }
            if !isDuplicate(item.pose, in: pool) { pool.append(item.pose) }
        }
        func atSeed(_ rotation: simd_float3x3) -> simd_float4x4 {
            simd_float4x4(columns: (
                SIMD4<Float>(rotation.columns.0, 0),
                SIMD4<Float>(rotation.columns.1, 0),
                SIMD4<Float>(rotation.columns.2, 0),
                SIMD4<Float>(seed, 1)
            ))
        }
        // 2. Balanced complementary prior, upright and sphere starts at the primary
        // detection seed. Each source is sampled uniformly across its full rotation
        // sequence (not just its first entries) so sphere coverage spans all latitudes.
        let priorPool = PoseMath.expandViewpointPriors(priorRotations, inplaneSteps: 6)
        let uprightPool = PoseMath.makeHybridRotationGrid(
            gravityUpInCvCam: gravityUpInCvCam,
            uprightYaws: 16,
            sphereViews: 0,
            inplaneSteps: 1
        )
        let spherePool = PoseMath.makeHybridRotationGrid(
            gravityUpInCvCam: gravityUpInCvCam,
            uprightYaws: 0,
            sphereViews: 22,
            inplaneSteps: 4
        )
        func stridedRotations(_ rotations: [simd_float3x3], count: Int) -> [simd_float3x3] {
            guard count > 0, !rotations.isEmpty else { return [] }
            if rotations.count <= count { return rotations }
            return (0..<count).map { rotations[$0 * rotations.count / count] }
        }
        let boundedPriorCount = min(16, max(priorPool.count, priorPool.count * 2))
        let candidateOrders: [[simd_float3x3]] = [
            stridedRotations(priorPool, count: boundedPriorCount),
            stridedRotations(uprightPool, count: uprightPool.count),
            stridedRotations(spherePool, count: 32),
        ]
        let quotas = [8, 8, 16]
        var cursors = [Int](repeating: 0, count: candidateOrders.count)
        var addedBySource = [Int](repeating: 0, count: candidateOrders.count)
        var madeProgress = true
        while pool.count < totalBudget && madeProgress {
            madeProgress = false
            for source in candidateOrders.indices {
                while addedBySource[source] < quotas[source],
                      cursors[source] < candidateOrders[source].count {
                    let rotation = candidateOrders[source][cursors[source]]
                    cursors[source] += 1
                    let pose = atSeed(rotation)
                    if !isDuplicate(pose, in: pool) {
                        pool.append(pose)
                        addedBySource[source] += 1
                        madeProgress = true
                        break
                    }
                }
                if pool.count >= totalBudget { break }
            }
        }
        // 3. Fill any remaining slots from unused balanced candidates, then a denser
        // deterministic grid, so the pool stays a full 64 even after heavy dedup.
        for source in candidateOrders.indices {
            while cursors[source] < candidateOrders[source].count && pool.count < totalBudget {
                let rotation = candidateOrders[source][cursors[source]]
                cursors[source] += 1
                let pose = atSeed(rotation)
                if !isDuplicate(pose, in: pool) { pool.append(pose) }
            }
        }
        if pool.count < totalBudget {
            let fallbackGrid = PoseMath.makeHybridRotationGrid(
                gravityUpInCvCam: gravityUpInCvCam,
                uprightYaws: 40,
                sphereViews: 48,
                inplaneSteps: 4,
                priorRotations: priorRotations,
                priorInplaneSteps: 2
            )
            for rotation in fallbackGrid {
                if pool.count >= totalBudget { break }
                let pose = atSeed(rotation)
                if !isDuplicate(pose, in: pool) { pool.append(pose) }
            }
        }
        return pool
    }

    /// Precision fusion that excludes zero-support or buried-behind-surface poses
    /// from poisoning batch z-scores. Silhouette edge strength, visible foreground
    /// coverage, Depth and ScoreNet stay in the same balanced regime as Fast/Full:
    /// high LiDAR inliers from a compact pose that leaves the visible outline and
    /// foreground unexplained must not outrank the true full-silhouette pose.
    static func precisionFuse(
        logits: [Float],
        comps: [RerankComponents],
        logitFloorStd: Float = 0.5,
        depthWeight: Float = 0.85,
        edgeWeight: Float = 0.70,
        edgeCap: Float = 1.0,
        coverageWeight: Float = 0.45
    ) -> [Float] {
        let n = min(logits.count, comps.count)
        guard n > 0 else { return logits }
        let active = (0..<n).filter {
            logits[$0].isFinite && comps[$0].validFraction >= 0.15 && comps[$0].inlierFraction >= 0.08
        }
        let pool = active.isEmpty ? Array(0..<n) : active
        func zscore(_ values: [Float], floorStd: Float) -> [Float] {
            let mean = values.reduce(0, +) / Float(values.count)
            let variance = values.reduce(0) { $0 + ($1 - mean) * ($1 - mean) } / Float(values.count)
            let denom = max(sqrt(variance), floorStd)
            return values.map { ($0 - mean) / denom }
        }
        let sortedTz = pool.map { comps[$0].tz }.sorted()
        let medZ = sortedTz.count % 2 == 0
            ? (sortedTz[sortedTz.count / 2 - 1] + sortedTz[sortedTz.count / 2]) * 0.5
            : sortedTz[sortedTz.count / 2]
        let meanValid = pool.reduce(0) { $0 + comps[$1].validFraction } / Float(pool.count)
        let distGate = min(max((1.05 - medZ) / 0.65, 0.15), 1.0)
        let validGate = min(max(meanValid * 1.6, 0.25), 1.0)
        let gate = distGate * validGate

        let zLogit = zscore(pool.map { logits[$0] }, floorStd: logitFloorStd)
        let zDepth = zscore(pool.map { comps[$0].depthScore }, floorStd: 0.05)
        let zEdge = zscore(pool.map { min(comps[$0].edgeScore, edgeCap) }, floorStd: 0.04)
        let hasCoverage = pool.contains { comps[$0].foregroundCoverage >= 0 }
        let zCoverage = hasCoverage
            ? zscore(pool.map { max(comps[$0].foregroundCoverage, 0) }, floorStd: 0.08)
            : [Float](repeating: 0, count: pool.count)

        var out = [Float](repeating: -Float.greatestFiniteMagnitude, count: logits.count)
        for (k, idx) in pool.enumerated() {
            // Penalize near-zero silhouette edge poses (e.g. a flat desk or dark phone screen
            // that produces deceptive LiDAR inliers without matching the CAD's visible outline).
            let lowEdgePenalty: Float = comps[idx].edgeScore < 0.095
                ? ((0.095 - comps[idx].edgeScore) / 0.03) * 1.4
                : 0.0
            let coverageTerm = hasCoverage ? coverageWeight * gate * zCoverage[k] : 0.0
            out[idx] = zLogit[k] + depthWeight * gate * zDepth[k] + edgeWeight * gate * zEdge[k]
                + coverageTerm - lowEdgePenalty
        }
        return out
    }

    /// Gate for the Precision basin stability probe. RefineNet pulling perturbed
    /// starts back into the same compact wrong basin is not independent consensus:
    /// require strong silhouette evidence (or a very confident in-batch neural
    /// match paired with real edge support) plus foreground coverage before probes
    /// can promote a winner from 1-2 agreeing hypotheses to tracker handoff.
    static func passesPrecisionBasinProbe(
        score: Float, comp: RerankComponents
    ) -> Bool {
        guard passesPrecisionNeuralGate(score), score < 4.0,
              comp.validFraction >= 0.35,
              comp.inlierFraction >= 0.65,
              comp.violationFraction <= 0.14 else { return false }
        if comp.foregroundCoverage >= 0 && comp.foregroundCoverage < 0.25 {
            return false
        }
        let strongEdge = comp.edgeScore >= 0.24
        let deepNeuralMatch = score <= -12.0 && comp.edgeScore >= 0.17
        return strongEdge || deepNeuralMatch
    }

    private func registerPrecision(
        frame: GPUFrameSnapshot,
        seeds: [SIMD3<Float>],
        gravityUpInCvCam: SIMD3<Float>,
        priors: [simd_float3x3],
        start: CFAbsoluteTime,
        applyEdgePolish: Bool = true,
        progress: ((Float) -> Void)?
    ) throws -> RegistrationResult {
        var evaluated = 0
        let activeSeeds = Array(seeds.prefix(4))
        var perSeedGPU: [[(pose: simd_float4x4, rank: Float)]] = []

        // Stage 0: Multi-seed GPU 3D orientation + translation search (1,536 poses/seed).
        // Keep diverse top GPU poses from every active seed so a flat desk or distractor
        // can never starve the true object seed.
        if renderer.supportsTranslationSearch() {
            let perSeedCap = activeSeeds.count == 1 ? 64 : (activeSeeds.count == 2 ? 32 : 20)
            for seed in activeSeeds {
                let ranked = try rankOrientationsScored(
                    frame: frame, seed: seed, gravity: SIMD3(0, 0, 1), sphere: true
                )
                evaluated += ranked.count
                var picked: [(pose: simd_float4x4, rank: Float)] = []
                for item in ranked {
                    let dup = picked.contains { existing in
                        simd_distance(existing.pose.columns.3, item.pose.columns.3) < mesh.radius * 0.35
                            && Self.rotationCosine(existing.pose, item.pose) > cos(20 * Float.pi / 180)
                    }
                    if !dup {
                        picked.append(item)
                        if picked.count >= perSeedCap { break }
                    }
                }
                perSeedGPU.append(picked)
            }
        }
        progress?(0.06)

        // Stage 1 unified 192-pose pool (12 B=16 batches):
        // Round-robin GPU-ranked starts plus dense SO(3) sphere + DINOv2 priors per seed.
        let targetPool = 192
        var stage1Poses: [simd_float4x4] = []
        stage1Poses.reserveCapacity(targetPool)

        let gpuTotalBudget = min(64, perSeedGPU.reduce(0) { $0 + $1.count })
        var cursor = [Int](repeating: 0, count: perSeedGPU.count)
        while stage1Poses.count < gpuTotalBudget {
            var addedAny = false
            for s in 0..<perSeedGPU.count where stage1Poses.count < gpuTotalBudget {
                while cursor[s] < perSeedGPU[s].count {
                    let cand = perSeedGPU[s][cursor[s]].pose
                    cursor[s] += 1
                    let dup = stage1Poses.contains { existing in
                        simd_distance(existing.columns.3, cand.columns.3) < mesh.radius * 0.30
                            && Self.rotationCosine(existing, cand) > cos(18 * Float.pi / 180)
                    }
                    if !dup {
                        stage1Poses.append(cand)
                        addedAny = true
                        break
                    }
                }
            }
            if !addedAny { break }
        }

        let remaining = max(targetPool - stage1Poses.count, 16)
        let perSeedBudgets: [Int]
        switch activeSeeds.count {
        case 1:  perSeedBudgets = [remaining]
        case 2:
            let b0 = Int(Float(remaining) * 0.56)
            perSeedBudgets = [b0, remaining - b0]
        case 3:
            let b0 = Int(Float(remaining) * 0.40)
            let b1 = Int(Float(remaining) * 0.32)
            perSeedBudgets = [b0, b1, remaining - b0 - b1]
        default:
            let b0 = Int(Float(remaining) * 0.30)
            let b1 = Int(Float(remaining) * 0.25)
            let b2 = Int(Float(remaining) * 0.23)
            perSeedBudgets = [b0, b1, b2, remaining - b0 - b1 - b2]
        }

        for (i, center) in activeSeeds.enumerated() {
            let budget = perSeedBudgets[i]
            let usePriors = (i < 2) ? priors : Array(priors.prefix(2))
            let priorTwists = budget >= 56 ? 4 : 3
            let uprightYaws = budget >= 80 ? 12 : (budget >= 40 ? 8 : 4)
            let inplane = budget >= 44 ? 4 : 3
            let sphereBudget = max(budget - uprightYaws - usePriors.count * priorTwists, 12)
            let sphereViews = max(sphereBudget / inplane, 4)
            let rots = PoseMath.makeHybridRotationGrid(
                gravityUpInCvCam: gravityUpInCvCam,
                uprightYaws: uprightYaws,
                sphereViews: sphereViews,
                inplaneSteps: inplane,
                priorRotations: usePriors,
                priorInplaneSteps: priorTwists
            )
            for r in rots.prefix(budget) {
                stage1Poses.append(simd_float4x4(columns: (
                    SIMD4<Float>(r.columns.0, 0),
                    SIMD4<Float>(r.columns.1, 0),
                    SIMD4<Float>(r.columns.2, 0),
                    SIMD4<Float>(center, 1)
                )))
                if stage1Poses.count >= targetPool { break }
            }
            if stage1Poses.count >= targetPool { break }
        }

        // Stage 1: 2 coarse RefineNet iterations + ScoreNet with physics reranking
        let s1Scores: [Float]
        let s1Comps: [RerankComponents]
        if scoreFeatureGPUModel != nil {
            let stage1 = try refineAndScoreStage1Overlapped(
                frame: frame,
                poses: stage1Poses,
                iterations: 2,
                rerank: true,
                progress: { frac in progress?(0.06 + 0.60 * frac) }
            )
            stage1Poses = stage1.poses
            s1Scores = stage1.scores
            s1Comps = stage1.components
        } else {
            stage1Poses = try refineBatchedB16(frame: frame, poses: stage1Poses, iterations: 2) { frac in
                progress?(0.06 + 0.42 * frac)
            }
            let scored = try scorePosesBatched(frame: frame, poses: stage1Poses, rerank: true) { frac in
                progress?(0.48 + 0.18 * frac)
            }
            s1Scores = scored.0
            s1Comps = scored.1
        }
        let s1Fused = Self.precisionFuse(logits: s1Scores, comps: s1Comps)

        // Stage 2: Select Top-32 finalists (mix of physics-fused + raw ScoreNet leaders) -> 4 refine iters
        let fusedOrder = s1Fused.indices.sorted { s1Fused[$0] > s1Fused[$1] }
        let rawOrder = s1Scores.indices.sorted { s1Scores[$0] > s1Scores[$1] }
        var finalistIdx: [Int] = []
        finalistIdx.reserveCapacity(32)
        var pickedSet = Set<Int>()
        for idx in fusedOrder where finalistIdx.count < 24 {
            finalistIdx.append(idx); pickedSet.insert(idx)
        }
        for idx in rawOrder where finalistIdx.count < 32 {
            if s1Comps[idx].validFraction >= 0.15 && pickedSet.insert(idx).inserted {
                finalistIdx.append(idx)
            }
        }
        for idx in fusedOrder where finalistIdx.count < 32 {
            if pickedSet.insert(idx).inserted { finalistIdx.append(idx) }
        }
        var topPoses = finalistIdx.map { stage1Poses[$0] }
        topPoses = try refineBatchedB16(frame: frame, poses: topPoses, iterations: 4) { frac in
            progress?(0.66 + 0.16 * frac)
        }
        let (s2Scores, s2Comps) = try scorePosesBatched(frame: frame, poses: topPoses, rerank: true) { frac in
            progress?(0.82 + 0.05 * frac)
        }
        let s2Fused = Self.precisionFuse(logits: s2Scores, comps: s2Comps)
        let s2Order = s2Fused.indices.sorted { s2Fused[$0] > s2Fused[$1] }

        // Stage 3: Head-to-head symmetry & cluster verification (1 B=16 batch × 4 refine iters).
        // Put the top distinct Stage-2 clusters plus the 3 principal-axis 180° flips of the
        // top 2 clusters into one cross-attention batch to break near-symmetries cleanly.
        var headToHead: [simd_float4x4] = []
        for idx in s2Order {
            if headToHead.count >= 6 { break }
            let cand = topPoses[idx]
            if !headToHead.contains(where: { Self.agrees(cand, with: $0) }) {
                headToHead.append(cand)
            }
        }
        let flipAxes: [SIMD3<Float>] = [SIMD3(1, 0, 0), SIMD3(0, 1, 0), SIMD3(0, 0, 1)]
        for cIdx in 0..<min(2, headToHead.count) {
            let base = headToHead[cIdx]
            let rBase = simd_float3x3(
                SIMD3(base.columns.0.x, base.columns.0.y, base.columns.0.z),
                SIMD3(base.columns.1.x, base.columns.1.y, base.columns.1.z),
                SIMD3(base.columns.2.x, base.columns.2.y, base.columns.2.z)
            )
            for axis in flipAxes where headToHead.count < 16 {
                let rFlip = rBase * simd_float3x3(simd_quatf(angle: .pi, axis: axis))
                let flipped = simd_float4x4(columns: (
                    SIMD4<Float>(rFlip.columns.0, 0),
                    SIMD4<Float>(rFlip.columns.1, 0),
                    SIMD4<Float>(rFlip.columns.2, 0),
                    base.columns.3
                ))
                if !headToHead.contains(where: { Self.agrees(flipped, with: $0) }) {
                    headToHead.append(flipped)
                }
            }
        }
        for idx in s2Order where headToHead.count < 16 {
            headToHead.append(topPoses[idx])
        }

        let polished = try refineBatchedB16(frame: frame, poses: headToHead, iterations: 4) { frac in
            progress?(0.87 + 0.09 * frac)
        }
        let (s3Scores, s3Comps) = try scorePosesBatched(frame: frame, poses: polished, rerank: true) { frac in
            progress?(0.96 + 0.04 * frac)
        }
        let s3Fused = Self.precisionFuse(logits: s3Scores, comps: s3Comps)
        let s3Best = Self.winnerIndex(s3Fused)
        let winner = polished[s3Best]
        let winComp = s3Comps[s3Best]
        let winScore = s3Scores[s3Best]

        // Consensus on the same 16-finalist scale as Fast/Full (top 16 of Stage 2).
        // If ScoreCross flags an out-of-distribution visual mismatch (score > 6), do not
        // authorize automatic consensus handoff on a flat-surface geometric scrape.
        var support: [simd_float4x4] = Self.passesPrecisionNeuralGate(winScore)
            ? Array(s2Order.prefix(16).map { topPoses[$0] })
            : [winner]
        var agreement = Self.supportCount(for: winner, among: support)

        // When a strong neural + physical match has < 3 agreeing Stage-2 finalists (e.g.
        // multi-seed splitting left few initial starts in its basin, or a 180° flip won
        // Stage 3), verify basin stability from up to 4 distant (±28°, ±15 mm) starts.
        if Self.passesPrecisionBasinProbe(score: winScore, comp: winComp),
           agreement < 3 {
            let probeAxes: [(SIMD3<Float>, SIMD3<Float>)] = [
                (simd_normalize(SIMD3(1, 0.3, 0)),  SIMD3( 0.012,  0.008,  0.006)),
                (simd_normalize(SIMD3(0, 1, 0.3)),  SIMD3(-0.012,  0.006, -0.008)),
                (simd_normalize(SIMD3(0.3, 0, 1)),  SIMD3( 0.006, -0.012,  0.008)),
                (simd_normalize(SIMD3(-1, 1, 0.2)), SIMD3(-0.008, -0.010, -0.006)),
            ]
            let rWin = simd_float3x3(
                SIMD3(winner.columns.0.x, winner.columns.0.y, winner.columns.0.z),
                SIMD3(winner.columns.1.x, winner.columns.1.y, winner.columns.1.z),
                SIMD3(winner.columns.2.x, winner.columns.2.y, winner.columns.2.z)
            )
            for (k, (ax, dt)) in probeAxes.enumerated() {
                if agreement >= 4 { break }
                let ang: Float = (k % 2 == 0 ? 28 : -28) * Float.pi / 180
                let rPert = rWin * simd_float3x3(simd_quatf(angle: ang, axis: ax))
                var pert = simd_float4x4(columns: (
                    SIMD4<Float>(rPert.columns.0, 0),
                    SIMD4<Float>(rPert.columns.1, 0),
                    SIMD4<Float>(rPert.columns.2, 0),
                    winner.columns.3 + SIMD4<Float>(dt, 0)
                ))
                pert = try refineSingleB1(frame: frame, poseCentered: pert)
                pert = try refineSingleB1(frame: frame, poseCentered: pert)
                pert = try refineSingleB1(frame: frame, poseCentered: pert)
                support.append(pert)
                if Self.agrees(pert, with: winner) { agreement += 1 }
            }
        }

        progress?(1.0)
        return registrationResult(
            frame: frame,
            finalists: polished,
            scores: s3Scores,
            components: s3Comps,
            support: support,
            evaluated: evaluated + stage1Poses.count + headToHead.count,
            seeds: activeSeeds.count,
            priors: priors.count,
            start: start,
            selectedIndex: s3Best,
            applyEdgePolish: applyEdgePolish
        )
    }

    private func registerUpright(
        frame: GPUFrameSnapshot, ranked: [simd_float4x4], start: CFAbsoluteTime
    ) throws -> RegistrationResult? {
        // Refine six distinct yaws once using the existing tracking model.
        let refined = try ranked.prefix(6).map { try refineSingleB1(frame: frame, poseCentered: $0) }
        let components = try renderer.renderAndPackBatchFusedRerank(
            mesh: mesh, frame: frame, posesCentered: refined,
            cropRatio: scoreCropRatio, zInvalidThreshold: 0.1,
            rerankPoses: refined, rerankCropRatio: scoreCropRatio
        )
        let quality = components.map { $0.depthScore + $0.edgeScore }
        let top = quality.indices.sorted { quality[$0] > quality[$1] }.prefix(Self.uprightFinalists)
        func eligible(_ i: Int) -> Bool {
            Self.passesUprightGate(components[i], agreement: Self.supportCount(for: refined[i], among: refined))
        }
        guard top.contains(where: eligible) else { return nil }

        // Keep all three competitors for cross-attention, even if only one
        // could pass the gate. Never promote a runner-up if the winner fails.
        let finalists = top.map { refined[$0] }
        let (scores, _) = try scorePosesBatched(frame: frame, poses: finalists)
        guard scores.allSatisfy(\.isFinite) else { return nil }
        let result = registrationResult(
            frame: frame,
            finalists: finalists, scores: scores, components: top.map { components[$0] },
            support: refined, evaluated: ranked.count, seeds: 1, priors: 0, start: start
        )
        return Self.passesUprightGate(result.winnerComponents, agreement: result.agreeingHypotheses) ? result : nil
    }

    private static func winnerIndex(_ fused: [Float]) -> Int {
        var bestIdx = 0
        var bestFused = -Float.greatestFiniteMagnitude
        for (i, s) in fused.enumerated() where s.isFinite && s > bestFused {
            bestFused = s
            bestIdx = i
        }
        return bestIdx
    }

    private func registrationResult(
        frame: GPUFrameSnapshot,
        finalists: [simd_float4x4], scores: [Float], components: [RerankComponents],
        support: [simd_float4x4], evaluated: Int, seeds: Int, priors: Int, start: CFAbsoluteTime,
        selectedIndex: Int? = nil, acceptedFastShortlist: Bool = false,
        fastShortlistStop: FastShortlistStop? = nil, applyEdgePolish: Bool = true
    ) -> RegistrationResult {
        // The spherical search already selected and checked its winner.
        let bestIdx = selectedIndex ?? Self.winnerIndex(Self.rerankFuse(logits: scores, comps: components))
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

    private static func rotationCosine(_ a: simd_float4x4, _ b: simd_float4x4) -> Float {
        let relative = b.transpose * a
        let trace = relative[0][0] + relative[1][1] + relative[2][2]
        return (trace - 1) * 0.5
    }

    private static func agrees(_ candidate: simd_float4x4, with winner: simd_float4x4) -> Bool {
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

    /// Floor-standardized fusion identical to the virtual bench: ScoreNet logit term plus
    /// reliability-gated depth/edge terms (gate shrinks with distance and sparse LiDAR coverage).
    static func rerankFuse(logits: [Float], comps: [RerankComponents]) -> [Float] {
        let n = min(logits.count, comps.count)
        guard n > 0 else { return logits }
        func zscore(_ xs: [Float], floorStd: Float) -> [Float] {
            let mean = xs.reduce(0, +) / Float(xs.count)
            let variance = xs.reduce(0) { $0 + ($1 - mean) * ($1 - mean) } / Float(xs.count)
            let denom = max(sqrt(variance), floorStd)
            return xs.map { ($0 - mean) / denom }
        }
        let sortedTz = comps.prefix(n).map { $0.tz }.sorted()
        let medZ = sortedTz.count % 2 == 0
            ? (sortedTz[sortedTz.count / 2 - 1] + sortedTz[sortedTz.count / 2]) * 0.5
            : sortedTz[sortedTz.count / 2]
        let meanValid = comps.prefix(n).reduce(0) { $0 + $1.validFraction } / Float(n)
        let distGate = min(max((1.05 - medZ) / 0.65, 0.15), 1.0)
        let validGate = min(max(meanValid * 1.6, 0.25), 1.0)
        let gate = distGate * validGate
        let zLogit = zscore(Array(logits.prefix(n)), floorStd: 0.5)
        let zDepth = zscore(comps.prefix(n).map { $0.depthScore }, floorStd: 0.05)
        let zEdge = zscore(comps.prefix(n).map { $0.edgeScore }, floorStd: 0.04)
        var out = logits
        for i in 0..<n {
            out[i] = zLogit[i] + 0.85 * gate * zDepth[i] + 0.70 * gate * zEdge[i]
        }
        return out
    }

    private func refineSingleB1(frame: GPUFrameSnapshot, poseCentered: simd_float4x4) throws -> simd_float4x4 {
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

    private func refineBatchedB16(
        frame: GPUFrameSnapshot,
        poses inputPoses: [simd_float4x4],
        iterations: Int,
        progress: ((Float) -> Void)? = nil
    ) throws -> [simd_float4x4] {
        var poses = inputPoses
        let n = poses.count
        guard n > 0 else { return poses }
        let numBatches = (n + 15) / 16
        let totalSteps = max(numBatches * iterations, 1)
        var doneSteps = 0
        let slots = renderer.renderBatchBuffers.count
        let canPrefetch = slots >= 2

        for _ in 0..<iterations {
            var idx = 0
            var batchCount = min(16, n)
            let firstPoses = paddedPoses(poses, start: 0, count: batchCount, batchSize: 16)
            var handle = try renderer.startPackBatch(
                mesh: mesh, frame: frame, posesCentered: firstPoses,
                cropRatio: refineCropRatio, zInvalidThreshold: 0.001,
                bufferSet: .refine, slot: 0
            )
            try renderer.waitForPackBatch(handle)

            while true {
                let slot = handle.slot
                var next: (handle: MetalCropRenderer.PackedBatchHandle, idx: Int, count: Int)?
                if canPrefetch && idx + batchCount < n {
                    let nextIdx = idx + batchCount
                    let nextCount = min(16, n - nextIdx)
                    let nextPoses = paddedPoses(poses, start: nextIdx, count: nextCount, batchSize: 16)
                    let nextHandle = try renderer.startPackBatch(
                        mesh: mesh, frame: frame, posesCentered: nextPoses,
                        cropRatio: refineCropRatio, zInvalidThreshold: 0.001,
                        bufferSet: .refine, slot: 1 - slot
                    )
                    next = (nextHandle, nextIdx, nextCount)
                }
                do {
                    let provider = try MLDictionaryFeatureProvider(dictionary: [
                        "render_input": MLFeatureValue(multiArray: renderArraysB16[slot]),
                        "obs_input": MLFeatureValue(multiArray: obsArraysB16[slot]),
                    ])
                    let out = try refineB16Model.prediction(from: provider)
                    guard let transArr = out.featureValue(for: "trans")?.multiArrayValue,
                          let rotArr = out.featureValue(for: "rot")?.multiArrayValue else {
                        throw NSError(domain: "FoundationPoseEngine", code: 5, userInfo: [NSLocalizedDescriptionKey: "Missing RefineNet B16 outputs"])
                    }
                    let tp = transArr.dataPointer.assumingMemoryBound(to: Float.self)
                    let rp = rotArr.dataPointer.assumingMemoryBound(to: Float.self)
                    for b in 0..<batchCount {
                        let tOut = SIMD3<Float>(tp[b * 3], tp[b * 3 + 1], tp[b * 3 + 2])
                        let rOut = SIMD3<Float>(rp[b * 3], rp[b * 3 + 1], rp[b * 3 + 2])
                        poses[idx + b] = PoseMath.applyRefineDelta(
                            poseCentered: poses[idx + b],
                            transOut: tOut, rotOut: rOut,
                            meshDiameter: mesh.diameter
                        )
                    }
                } catch {
                    if let next { try? renderer.waitForPackBatch(next.handle) }
                    throw error
                }
                doneSteps += 1
                progress?(Float(doneSteps) / Float(totalSteps))
                if let next {
                    try renderer.waitForPackBatch(next.handle)
                    handle = next.handle
                    idx = next.idx
                    batchCount = next.count
                } else if idx + batchCount < n {
                    idx += batchCount
                    batchCount = min(16, n - idx)
                    let nextPoses = paddedPoses(poses, start: idx, count: batchCount, batchSize: 16)
                    handle = try renderer.startPackBatch(
                        mesh: mesh, frame: frame, posesCentered: nextPoses,
                        cropRatio: refineCropRatio, zInvalidThreshold: 0.001,
                        bufferSet: .refine, slot: 0
                    )
                    try renderer.waitForPackBatch(handle)
                } else {
                    break
                }
            }
        }
        return poses
    }

    private func paddedPoses(
        _ poses: [simd_float4x4], start: Int, count: Int, batchSize: Int
    ) -> [simd_float4x4] {
        var batchPoses = [simd_float4x4]()
        batchPoses.reserveCapacity(batchSize)
        for b in 0..<batchSize {
            batchPoses.append(poses[start + min(b, count - 1)])
        }
        return batchPoses
    }

    private struct EdgePolishOutcome {
        let poseCentered: simd_float4x4
        let components: RerankComponents
    }

    private func rescoreSinglePose(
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
    private func rescorePosePair(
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
        memcpy(featsArray.dataPointer, featOut.dataPointer, n * 512 * MemoryLayout<Float>.stride)
        let crossProvider = try MLDictionaryFeatureProvider(dictionary: [
            "feats": MLFeatureValue(multiArray: featsArray),
        ])
        let crossOut = try scoreCrossModel.prediction(from: crossProvider)
        guard let logitsArr = crossOut.featureValue(for: "score_logit")?.multiArrayValue else {
            throw NSError(domain: "FoundationPoseEngine", code: 7, userInfo: [NSLocalizedDescriptionKey: "Missing ScoreCross output"])
        }
        let ptr = logitsArr.dataPointer.assumingMemoryBound(to: Float.self)
        var scores = [Float](repeating: -Float.greatestFiniteMagnitude, count: n)
        for i in 0..<n { scores[i] = ptr[i] }
        return (scores, components)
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

    private func scorePosesBatched(
        frame: GPUFrameSnapshot,
        poses: [simd_float4x4],
        rerank: Bool = false,
        skipImpossibleShortlist: Bool = false,
        progress: ((Float) -> Void)? = nil
    ) throws -> ([Float], [RerankComponents]) {
        var components: [RerankComponents] = []
        let n = poses.count
        guard n > 0 else { return ([], []) }
        let slots = renderer.renderBatchBuffers.count
        let canPrefetch = slots >= 2
        var renderViews = renderArraysB16
        var obsViews = obsArraysB16
        var batchSize = 16
        // The small upright shortlist can use the flexible ScoreFeature model
        // directly. Preserve B=16 padding for fixed-shape exports.
        if n == Self.uprightFinalists {
            let smallRender = try Self.cropArray(renderer.renderBatchBuffers[0], batch: n)
            let smallObs = try Self.cropArray(renderer.obsBatchBuffers[0], batch: n)
            let inputs = scoreFeatureModel.modelDescription.inputDescriptionsByName
            if inputs["render_input"]?.isAllowedValue(MLFeatureValue(multiArray: smallRender)) == true,
               inputs["obs_input"]?.isAllowedValue(MLFeatureValue(multiArray: smallObs)) == true {
                var smallRenders: [MLMultiArray] = []
                var smallObsList: [MLMultiArray] = []
                for slot in 0..<slots {
                    smallRenders.append(try Self.cropArray(renderer.renderBatchBuffers[slot], batch: n))
                    smallObsList.append(try Self.cropArray(renderer.obsBatchBuffers[slot], batch: n))
                }
                renderViews = smallRenders
                obsViews = smallObsList
                batchSize = n
            }
        }

        let featsArray = try MLMultiArray(shape: [1, NSNumber(value: n), 512], dataType: .float32)
        let featsPtr = featsArray.dataPointer.assumingMemoryBound(to: Float.self)

        var idx = 0
        var batchCount = min(batchSize, n)
        let firstPoses = paddedPoses(poses, start: 0, count: batchCount, batchSize: batchSize)
        let firstRerank: [simd_float4x4]? = rerank ? Array(firstPoses.prefix(batchCount)) : nil
        var handle = try renderer.startPackBatch(
            mesh: mesh, frame: frame, posesCentered: firstPoses,
            cropRatio: scoreCropRatio, zInvalidThreshold: 0.1,
            bufferSet: .refine, slot: 0,
            rerankPoses: firstRerank, rerankCropRatio: scoreCropRatio
        )
        try renderer.waitForPackBatch(handle)

        while true {
            let slot = handle.slot
            if rerank {
                components += renderer.decodeRerankComponents(handle, mesh: mesh, frame: frame)
                // The shortlist is one complete batch. Never prune individual
                // starts, since ScoreCross uses all 16 for its relative scores.
                if skipImpossibleShortlist && batchCount == n &&
                    !components.contains(where: { Self.canPassCulledGate($0) }) {
                    return ([], components)
                }
            }
            var next: (handle: MetalCropRenderer.PackedBatchHandle, idx: Int, count: Int)?
            if canPrefetch && idx + batchCount < n {
                let nextIdx = idx + batchCount
                let nextCount = min(batchSize, n - nextIdx)
                let nextPoses = paddedPoses(poses, start: nextIdx, count: nextCount, batchSize: batchSize)
                let nextRerank: [simd_float4x4]? = rerank ? Array(nextPoses.prefix(nextCount)) : nil
                let nextHandle = try renderer.startPackBatch(
                    mesh: mesh, frame: frame, posesCentered: nextPoses,
                    cropRatio: scoreCropRatio, zInvalidThreshold: 0.1,
                    bufferSet: .refine, slot: 1 - slot,
                    rerankPoses: nextRerank, rerankCropRatio: scoreCropRatio
                )
                next = (nextHandle, nextIdx, nextCount)
            }
            do {
                try Self.writeFeatures(
                    model: scoreFeatureModel, render: renderViews[slot], observation: obsViews[slot],
                    count: batchCount, to: featsPtr.advanced(by: idx * 512)
                )
            } catch {
                if let next { try? renderer.waitForPackBatch(next.handle) }
                throw error
            }
            idx += batchCount
            progress?(0.9 * Float(idx) / Float(n))
            if let next {
                try renderer.waitForPackBatch(next.handle)
                handle = next.handle
                idx = next.idx
                batchCount = next.count
            } else if idx < n {
                batchCount = min(batchSize, n - idx)
                let nextPoses = paddedPoses(poses, start: idx, count: batchCount, batchSize: batchSize)
                let nextRerank: [simd_float4x4]? = rerank ? Array(nextPoses.prefix(batchCount)) : nil
                handle = try renderer.startPackBatch(
                    mesh: mesh, frame: frame, posesCentered: nextPoses,
                    cropRatio: scoreCropRatio, zInvalidThreshold: 0.1,
                    bufferSet: .refine, slot: 0,
                    rerankPoses: nextRerank, rerankCropRatio: scoreCropRatio
                )
                try renderer.waitForPackBatch(handle)
            } else {
                break
            }
        }

        let crossProvider = try MLDictionaryFeatureProvider(dictionary: [
            "feats": MLFeatureValue(multiArray: featsArray),
        ])
        let crossOut = try scoreCrossModel.prediction(from: crossProvider)
        guard let logitsArr = crossOut.featureValue(for: "score_logit")?.multiArrayValue else {
            throw NSError(domain: "FoundationPoseEngine", code: 3, userInfo: [NSLocalizedDescriptionKey: "Missing ScoreCross output"])
        }
        let logitsPtr = logitsArr.dataPointer.assumingMemoryBound(to: Float.self)
        var scores = [Float](repeating: -Float.greatestFiniteMagnitude, count: n)
        for i in 0..<n { scores[i] = logitsPtr[i] }
        progress?(1.0)
        return (scores, components)
    }

    /// ScoreFeature is per pose. Copy only real rows of the padded model
    /// output, so the subsequent attention pass sees the original pool.
    private static func writeFeatures(
        model: MLModel, render: MLMultiArray, observation: MLMultiArray,
        count: Int, to destination: UnsafeMutablePointer<Float>
    ) throws {
        let provider = try MLDictionaryFeatureProvider(dictionary: [
            "render_input": MLFeatureValue(multiArray: render),
            "obs_input": MLFeatureValue(multiArray: observation),
        ])
        let out = try model.prediction(from: provider)
        try copyScoreFeatures(out.featureValue(for: "feat")?.multiArrayValue, count: count, to: destination)
    }

    static func copyScoreFeatures(
        _ output: MLMultiArray?, count: Int, to destination: UnsafeMutablePointer<Float>
    ) throws {
        guard let features = output, features.dataType == .float32, count > 0,
              features.shape.count == 2, features.shape[0].intValue >= count,
              features.shape[1].intValue == 512, features.strides[1].intValue == 1,
              features.strides[0].intValue >= 512 else {
            throw NSError(domain: "FoundationPoseEngine", code: 2,
                          userInfo: [NSLocalizedDescriptionKey: "Missing or invalid ScoreFeature output"])
        }
        let stride = features.strides[0].intValue
        let bytes = 512 * MemoryLayout<Float>.stride
        if stride == 512 {
            memcpy(destination, features.dataPointer, count * bytes)
        } else {
            let source = features.dataPointer.assumingMemoryBound(to: Float.self)
            for i in 0..<count {
                memcpy(destination + i * 512, source + i * stride, bytes)
            }
        }
    }

    private func copyFeatures(_ feats: [Float], into base: UnsafeMutablePointer<Float>, offset: Int) {
        feats.withUnsafeBufferPointer { src in
            guard let address = src.baseAddress, !feats.isEmpty else { return }
            memcpy(base.advanced(by: offset), address, feats.count * MemoryLayout<Float>.stride)
        }
    }

    private func launchScoreFeatureGPU(
        slot: Int,
        destinationCount: Int
    ) throws -> GPUFeatureJob {
        guard let model = scoreFeatureGPUModel else {
            throw NSError(
                domain: "FoundationPoseEngine", code: 9,
                userInfo: [NSLocalizedDescriptionKey: "Misconfigured GPU ScoreFeature model"]
            )
        }
        let job = GPUFeatureJob()
        let slotSemaphore = scoreSlotSemaphores[slot]
        let renderArray = scoreRenderArraysB16[slot]
        let obsArray = scoreObsArraysB16[slot]
        scoreGPUQueue.async {
            defer { slotSemaphore.signal() }
            do {
                var feats = [Float](repeating: 0, count: destinationCount * 512)
                try feats.withUnsafeMutableBufferPointer { dst in
                    guard let address = dst.baseAddress else { return }
                    try Self.writeFeatures(
                        model: model, render: renderArray, observation: obsArray,
                        count: destinationCount, to: address
                    )
                }
                job.complete(.success(feats))
            } catch {
                job.complete(.failure(error))
            }
        }
        return job
    }

    /// Split `count` poses into ordered B=16 chunks (last chunk may be partial).
    static func stage1ChunkRanges(count: Int, batchSize: Int = 16) -> [(offset: Int, count: Int)] {
        guard count > 0, batchSize > 0 else { return [] }
        var ranges: [(offset: Int, count: Int)] = []
        ranges.reserveCapacity((count + batchSize - 1) / batchSize)
        var offset = 0
        while offset < count {
            let length = min(batchSize, count - offset)
            ranges.append((offset, length))
            offset += length
        }
        return ranges
    }

    /// Stage-1 chunk-major pipeline: refine one B=16 chunk on ANE, then launch its
    /// `.cpuAndGPU` ScoreFeature prediction while the next chunk refines on ANE.
    /// Score the final chunk on the freed ANE. Collect every chunk in original
    /// order into a `[1, N, 512]` buffer for one ScoreCross invocation.
    private func refineAndScoreStage1Overlapped(
        frame: GPUFrameSnapshot,
        poses inputPoses: [simd_float4x4],
        iterations: Int,
        rerank: Bool,
        progress: ((Float) -> Void)?
    ) throws -> (poses: [simd_float4x4], scores: [Float], components: [RerankComponents]) {
        var poses = inputPoses
        let n = poses.count
        guard n > 0 else { return ([], [], []) }
        let chunks = Self.stage1ChunkRanges(count: n)
        let featsArray = try MLMultiArray(shape: [1, NSNumber(value: n), 512], dataType: .float32)
        let featsPtr = featsArray.dataPointer.assumingMemoryBound(to: Float.self)
        var components: [RerankComponents] = []
        var pending: (job: GPUFeatureJob, offset: Int)?
        var completed = 0
        let total = chunks.count * (iterations + 1)
        func advance() {
            completed += 1
            progress?(0.9 * Float(completed) / Float(total))
        }
        func finishGPUJob() throws {
            guard let current = pending else { return }
            pending = nil
            let feats = try current.job.waitOnce()
            copyFeatures(feats, into: featsPtr, offset: current.offset * 512)
        }

        do {
            for (chunkIndex, range) in chunks.enumerated() {
                let idx = range.offset
                let batchCount = range.count
                for _ in 0..<iterations {
                    let batchPoses = paddedPoses(poses, start: idx, count: batchCount, batchSize: 16)
                    let handle = try renderer.startPackBatch(
                        mesh: mesh, frame: frame, posesCentered: batchPoses,
                        cropRatio: refineCropRatio, zInvalidThreshold: 0.001,
                        bufferSet: .refine, slot: 0
                    )
                    try renderer.waitForPackBatch(handle)
                    let provider = try MLDictionaryFeatureProvider(dictionary: [
                        "render_input": MLFeatureValue(multiArray: renderArraysB16[0]),
                        "obs_input": MLFeatureValue(multiArray: obsArraysB16[0]),
                    ])
                    let out = try refineB16Model.prediction(from: provider)
                    guard let transArr = out.featureValue(for: "trans")?.multiArrayValue,
                          let rotArr = out.featureValue(for: "rot")?.multiArrayValue else {
                        throw NSError(domain: "FoundationPoseEngine", code: 5, userInfo: [NSLocalizedDescriptionKey: "Missing RefineNet B16 outputs"])
                    }
                    let tp = transArr.dataPointer.assumingMemoryBound(to: Float.self)
                    let rp = rotArr.dataPointer.assumingMemoryBound(to: Float.self)
                    for b in 0..<batchCount {
                        let tOut = SIMD3<Float>(tp[b * 3], tp[b * 3 + 1], tp[b * 3 + 2])
                        let rOut = SIMD3<Float>(rp[b * 3], rp[b * 3 + 1], rp[b * 3 + 2])
                        poses[idx + b] = PoseMath.applyRefineDelta(
                            poseCentered: poses[idx + b],
                            transOut: tOut, rotOut: rOut,
                            meshDiameter: mesh.diameter
                        )
                    }
                    advance()
                }

                // No subsequent refinement needs the Neural Engine on the
                // last chunk. Score it there while the previous GPU job
                // finishes in the other slot, then join before ScoreCross.
                let last = chunkIndex == chunks.count - 1
                if !last { try finishGPUJob() }
                let scoreSlot = chunkIndex % 2
                let scorePoses = paddedPoses(poses, start: idx, count: batchCount, batchSize: 16)
                let rerankPoses: [simd_float4x4]? = rerank ? Array(scorePoses.prefix(batchCount)) : nil
                scoreSlotSemaphores[scoreSlot].wait()
                var launched = false
                do {
                    defer { if !launched { scoreSlotSemaphores[scoreSlot].signal() } }
                    let handle = try renderer.startPackBatch(
                        mesh: mesh, frame: frame, posesCentered: scorePoses,
                        cropRatio: scoreCropRatio, zInvalidThreshold: 0.1,
                        bufferSet: .score, slot: scoreSlot,
                        rerankPoses: rerankPoses, rerankCropRatio: scoreCropRatio
                    )
                    try renderer.waitForPackBatch(handle)
                    if rerank {
                        components += renderer.decodeRerankComponents(handle, mesh: mesh, frame: frame)
                    }
                    if last {
                        try Self.writeFeatures(
                            model: scoreFeatureModel, render: scoreRenderArraysB16[scoreSlot],
                            observation: scoreObsArraysB16[scoreSlot], count: batchCount,
                            to: featsPtr.advanced(by: idx * 512)
                        )
                    } else {
                        let job = try launchScoreFeatureGPU(slot: scoreSlot, destinationCount: batchCount)
                        pending = (job, idx)
                        launched = true
                    }
                    advance()
                }
            }
            try finishGPUJob()
        } catch {
            if let current = pending {
                _ = try? current.job.waitOnce()
            }
            throw error
        }

        let crossProvider = try MLDictionaryFeatureProvider(dictionary: [
            "feats": MLFeatureValue(multiArray: featsArray),
        ])
        let crossOut = try scoreCrossModel.prediction(from: crossProvider)
        guard let logitsArr = crossOut.featureValue(for: "score_logit")?.multiArrayValue else {
            throw NSError(domain: "FoundationPoseEngine", code: 3, userInfo: [NSLocalizedDescriptionKey: "Missing ScoreCross output"])
        }
        let logitsPtr = logitsArr.dataPointer.assumingMemoryBound(to: Float.self)
        var scores = [Float](repeating: -Float.greatestFiniteMagnitude, count: n)
        for i in 0..<n { scores[i] = logitsPtr[i] }
        progress?(1.0)
        return (poses, scores, components)
    }

    // MARK: - Multi-view scoring, refinement and joint 6-DoF edge polish

    /// Score a batch of mesh-centered candidate poses on one view (B=16 rerank + ScoreNet).
    func scoreMultiViewPoses(
        frame: GPUFrameSnapshot,
        posesCentered: [simd_float4x4]
    ) throws -> (scores: [Float], components: [RerankComponents]) {
        try scorePosesBatched(frame: frame, poses: posesCentered, rerank: true)
    }

    /// Refine newly added multi-view verification candidates on the reference view.
    func refineMultiViewPoses(
        frame: GPUFrameSnapshot,
        posesCentered: [simd_float4x4],
        iterations: Int
    ) throws -> [simd_float4x4] {
        guard !posesCentered.isEmpty else { return [] }
        return try refineBatchedB16(frame: frame, poses: posesCentered, iterations: iterations)
    }

    private struct MultiViewPolishState {
        let viewSlot: Int
        let view: MultiViewPolishView
        let tzBase: Float
        var referencePose: simd_float4x4
        var halfPixelNative: Float
        var samples: [EdgeSample]
        var reextracted: Bool
    }

    private func extractMultiViewEdgeSamples(
        frame: GPUFrameSnapshot,
        poseCentered: simd_float4x4,
        crop: CropWindow
    ) throws -> [EdgeSample] {
        let S = SilhouetteEdgePolish.renderSize
        guard let cmd = renderer.commandQueue.makeCommandBuffer() else {
            throw NSError(domain: "FoundationPoseEngine", code: 8, userInfo: [
                NSLocalizedDescriptionKey: "Multi-view edge extraction command buffer unavailable"
            ])
        }
        let countPtr = renderer.edgeSampleCountBuffer.contents().assumingMemoryBound(to: UInt32.self)
        countPtr.pointee = 0

        let rp = MTLRenderPassDescriptor()
        rp.colorAttachments[0].texture = renderer.polishColorTexture
        rp.colorAttachments[0].loadAction = .clear
        rp.colorAttachments[0].storeAction = .store
        rp.colorAttachments[0].clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 0)
        rp.colorAttachments[1].texture = renderer.polishXyzTexture
        rp.colorAttachments[1].loadAction = .clear
        rp.colorAttachments[1].storeAction = .store
        rp.colorAttachments[1].clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 0)
        rp.depthAttachment.texture = renderer.polishDepthTexture
        rp.depthAttachment.loadAction = .clear
        rp.depthAttachment.storeAction = .dontCare
        rp.depthAttachment.clearDepth = 1.0

        var rUniforms = RenderUniforms(
            pose: poseCentered,
            K: frame.K,
            cropBBox: crop.renderBBox,
            outSize: SIMD2<Float>(Float(S), Float(S)),
            zNear: 0.01,
            zFar: 10.0
        )
        guard let rEnc = cmd.makeRenderCommandEncoder(descriptor: rp) else {
            throw NSError(domain: "FoundationPoseEngine", code: 8, userInfo: [
                NSLocalizedDescriptionKey: "Multi-view edge extraction render encoder failed"
            ])
        }
        rEnc.setRenderPipelineState(renderer.renderPipeline)
        rEnc.setDepthStencilState(renderer.depthStencilState)
        rEnc.setCullMode(.none)
        rEnc.setVertexBuffer(mesh.vertexBuffer, offset: 0, index: 0)
        rEnc.setVertexBytes(&rUniforms, length: MemoryLayout<RenderUniforms>.stride, index: 1)
        rEnc.drawIndexedPrimitives(
            type: .triangle,
            indexCount: mesh.indexCount,
            indexType: .uint32,
            indexBuffer: mesh.indexBuffer,
            indexBufferOffset: 0
        )
        rEnc.endEncoding()

        var u = EdgeExtractUniforms(
            pose: poseCentered,
            dims: SIMD4<UInt32>(
                UInt32(S), UInt32(SilhouetteEdgePolish.sampleCapacity),
                SilhouetteEdgePolish.includeSelfOcclusionEdges ? 1 : 0, 0
            ),
            params: SIMD4<Float>(
                mesh.radius,
                SilhouetteEdgePolish.selfOcclusionMinJumpMeters,
                SilhouetteEdgePolish.selfOcclusionRadiusJumpScale, 0
            )
        )
        guard let cEnc = cmd.makeComputeCommandEncoder() else {
            throw NSError(domain: "FoundationPoseEngine", code: 8, userInfo: [
                NSLocalizedDescriptionKey: "Multi-view edge extraction compute encoder failed"
            ])
        }
        let tgSize = MTLSize(width: 16, height: 16, depth: 1)
        let tgCount = MTLSize(width: (S + 15) / 16, height: (S + 15) / 16, depth: 1)
        cEnc.setComputePipelineState(renderer.edgeExtractPipeline)
        cEnc.setTexture(renderer.polishXyzTexture, index: 0)
        cEnc.setBuffer(renderer.edgeSampleBuffer, offset: 0, index: 0)
        cEnc.setBuffer(renderer.edgeSampleCountBuffer, offset: 0, index: 1)
        cEnc.setBytes(&u, length: MemoryLayout<EdgeExtractUniforms>.stride, index: 2)
        cEnc.dispatchThreadgroups(tgCount, threadsPerThreadgroup: tgSize)
        cEnc.endEncoding()

        cmd.commit()
        cmd.waitUntilCompleted()
        guard cmd.status == .completed else {
            throw cmd.error ?? NSError(domain: "FoundationPoseEngine", code: 8, userInfo: [
                NSLocalizedDescriptionKey: "Multi-view edge extraction command failed"
            ])
        }
        let count = min(Int(countPtr.pointee), SilhouetteEdgePolish.sampleCapacity)
        let ptr = renderer.edgeSampleBuffer.contents().assumingMemoryBound(to: EdgeSample.self)
        var samples: [EdgeSample] = []
        samples.reserveCapacity(count)
        for i in 0..<count { samples.append(ptr[i]) }
        return samples
    }

    private func installMultiViewEdgeSamples(_ samples: [EdgeSample]) {
        guard !samples.isEmpty else { return }
        let ptr = renderer.edgeSampleBuffer.contents().assumingMemoryBound(to: EdgeSample.self)
        samples.withUnsafeBufferPointer { buffer in
            if let base = buffer.baseAddress {
                memcpy(ptr, base, samples.count * MemoryLayout<EdgeSample>.stride)
            }
        }
        renderer.edgeSampleCountBuffer.contents()
            .assumingMemoryBound(to: UInt32.self).pointee = UInt32(samples.count)
    }

    private func meanMultiViewEdgeScore(
        states: [MultiViewPolishState],
        pose0: simd_float4x4,
        sigmas: [Float]
    ) throws -> Float {
        var total: Float = 0
        for (i, state) in states.enumerated() {
            installMultiViewEdgeSamples(state.samples)
            let poseV = state.view.relativeTransform * pose0
            let score = try renderer.edgePolishScores(
                frame: state.view.frame,
                basePoseCentered: state.referencePose,
                posesCentered: [poseV],
                sampleCount: state.samples.count,
                sigma: sigmas[i],
                halfPixelNative: state.halfPixelNative
            )[0].edgeScore
            total += score
        }
        return states.isEmpty ? 0 : total / Float(states.count)
    }

    /// Joint multi-view 6-DoF Tukey-IRLS RGB silhouette edge polish. Each coarse-to-fine LM
    /// iteration accumulates the exact per-view `EdgeNormalSystem`, transforms it into the
    /// reference camera parameterization via `SilhouetteEdgePolish.transformNormalSystem`
    /// (`H_ref = Q^T H_v Q`, `b_ref = Q^T b_v`), sums the systems, and solves one shared 6x6
    /// LM step around the reference base pose. Accepts only after the reference-view exact
    /// rerank + ScoreNet guard and every supporting view's LiDAR/OOD sanity guard pass.
    func polishMultiViewEdges(
        views: [MultiViewPolishView],
        basePoseCentered: simd_float4x4
    ) throws -> MultiViewEdgePolishOutcome? {
        guard let referenceView = views.first,
              SilhouetteEdgePolish.isPlausible(
                  score: referenceView.baseScore,
                  comp: referenceView.baseComponents,
                  poseCentered: basePoseCentered
              ) else { return nil }
        defer { renderer.setForegroundMask(nil) }
        let S = SilhouetteEdgePolish.renderSize

        var states: [MultiViewPolishState] = []
        for (slot, view) in views.enumerated() {
            if slot > 0 && view.baseComponents.validFraction < 0.15 { continue }
            let basePoseV = view.relativeTransform * basePoseCentered
            let crop = PoseMath.computeCropWindow(
                poseCentered: basePoseV, K: view.frame.K, meshDiameter: mesh.diameter,
                cropRatio: SilhouetteEdgePolish.cropRatio, outSize: S
            )
            let samples = try extractMultiViewEdgeSamples(
                frame: view.frame, poseCentered: basePoseV, crop: crop
            )
            guard samples.count >= 16 else {
                if slot == 0 { return nil }
                continue
            }
            states.append(MultiViewPolishState(
                viewSlot: slot,
                view: view,
                tzBase: max(basePoseV.columns.3.z, 0.05),
                referencePose: basePoseV,
                halfPixelNative: 0.5 * (crop.right - crop.left) / Float(S),
                samples: samples,
                reextracted: false
            ))
        }
        guard states.first?.viewSlot == 0 else { return nil }

        var current0 = basePoseCentered
        var moved = false

        for (stageIndex, stage) in SilhouetteEdgePolish.stages.enumerated() {
            let configs = states.map { state in
                SilhouetteEdgePolish.stageConfiguration(
                    stageIndex: stageIndex, meshRadius: mesh.radius,
                    K: state.view.frame.K, tz: state.tzBase
                )
            }
            let sigmas = configs.map(\.sigma)
            var currentScore = try meanMultiViewEdgeScore(
                states: states, pose0: current0, sigmas: sigmas
            )
            var lambda = SilhouetteEdgePolish.initialLambda

            for _ in 0..<stage.maxIterations {
                var transformedSystems: [EdgeNormalSystem] = []
                for (i, state) in states.enumerated() {
                    installMultiViewEdgeSamples(state.samples)
                    let poseV = state.view.relativeTransform * current0
                    let config = configs[i]
                    let system = try renderer.edgeIrlsSystem(
                        frame: state.view.frame,
                        poseCentered: poseV,
                        referencePose: state.referencePose,
                        sampleCount: state.samples.count,
                        sigma: config.sigma,
                        halfPixelNative: state.halfPixelNative,
                        radiusPx: config.radiusPx,
                        stepPx: config.stepPx,
                        gridCount: config.gridCount,
                        residualScalePx: config.residualScalePx,
                        ambiguityGuardPx: config.ambiguityGuardPx
                    )
                    if system.inlierCount >= SilhouetteEdgePolish.minInliers,
                       system.weightSum > 1e-6 {
                        transformedSystems.append(SilhouetteEdgePolish.transformNormalSystem(
                            system, byRelativeRotation: state.view.relativeRotation
                        ))
                    }
                }
                guard !transformedSystems.isEmpty else { break }
                let totalSystem = SilhouetteEdgePolish.sumNormalSystems(transformedSystems)
                let rotationFraction = SilhouetteEdgePolish.rotationAngle(
                    basePoseCentered, current0
                ) / SilhouetteEdgePolish.maxRotationRadians
                var accepted = false
                var trialLambda = lambda
                for _ in 0..<SilhouetteEdgePolish.maxBacktracks {
                    guard let step = SilhouetteEdgePolish.levMarStep(
                        system: totalSystem, lambda: trialLambda,
                        rotationFraction: rotationFraction
                    ) else {
                        trialLambda = min(
                            trialLambda * SilhouetteEdgePolish.lambdaIncrease,
                            SilhouetteEdgePolish.maxLambda
                        )
                        continue
                    }
                    var stepNorm = 0.0
                    for value in step { stepNorm += value * value }
                    stepNorm = sqrt(stepNorm)
                    if stepNorm < SilhouetteEdgePolish.minScaledStepNorm { break }
                    guard let candidate0 = SilhouetteEdgePolish.candidatePose(
                        base: basePoseCentered, current: current0, scaledStep: step
                    ) else {
                        trialLambda = min(
                            trialLambda * SilhouetteEdgePolish.lambdaIncrease,
                            SilhouetteEdgePolish.maxLambda
                        )
                        continue
                    }
                    if SilhouetteEdgePolish.translationDistance(current0, candidate0) < 1e-7,
                       SilhouetteEdgePolish.rotationAngle(current0, candidate0) < 1e-7 {
                        trialLambda = min(
                            trialLambda * SilhouetteEdgePolish.lambdaIncrease,
                            SilhouetteEdgePolish.maxLambda
                        )
                        continue
                    }
                    let candidateScore = try meanMultiViewEdgeScore(
                        states: states, pose0: candidate0, sigmas: sigmas
                    )
                    if candidateScore > currentScore + SilhouetteEdgePolish.minScoreImprovement {
                        current0 = candidate0
                        currentScore = candidateScore
                        moved = true
                        accepted = true
                        lambda = max(
                            trialLambda * SilhouetteEdgePolish.lambdaDecrease,
                            SilhouetteEdgePolish.minLambda
                        )
                        break
                    }
                    trialLambda = min(
                        trialLambda * SilhouetteEdgePolish.lambdaIncrease,
                        SilhouetteEdgePolish.maxLambda
                    )
                    if trialLambda >= SilhouetteEdgePolish.maxLambda { break }
                }
                if !accepted { break }
            }

            // Refresh each view's high-resolution contour once if rotation moved > 1.5°.
            for i in states.indices where !states[i].reextracted {
                let poseV = states[i].view.relativeTransform * current0
                if SilhouetteEdgePolish.rotationAngle(states[i].referencePose, poseV)
                    > SilhouetteEdgePolish.reextractRotationRadians {
                    states[i].reextracted = true
                    let newCrop = PoseMath.computeCropWindow(
                        poseCentered: poseV, K: states[i].view.frame.K,
                        meshDiameter: mesh.diameter,
                        cropRatio: SilhouetteEdgePolish.cropRatio, outSize: S
                    )
                    let newSamples = try extractMultiViewEdgeSamples(
                        frame: states[i].view.frame, poseCentered: poseV, crop: newCrop
                    )
                    if newSamples.count >= 16 {
                        states[i].referencePose = poseV
                        states[i].samples = newSamples
                        states[i].halfPixelNative =
                            0.5 * (newCrop.right - newCrop.left) / Float(S)
                    }
                }
            }
        }

        let movedFinal = moved && (
            SilhouetteEdgePolish.translationDistance(basePoseCentered, current0) > 1e-6
                || SilhouetteEdgePolish.rotationAngle(basePoseCentered, current0) > 1e-5
        )
        guard movedFinal else { return nil }

        // Symmetric fine verification on each view's fixed sample set; mean across views.
        var polishedMeanAccum: Float = 0
        var baseMeanAccum: Float = 0
        for state in states {
            installMultiViewEdgeSamples(state.samples)
            let verifySigma = SilhouetteEdgePolish.verifySigma(
                K: state.view.frame.K, tz: state.tzBase
            )
            let baseV = state.view.relativeTransform * basePoseCentered
            let currentV = state.view.relativeTransform * current0
            let verify = try renderer.edgePolishScores(
                frame: state.view.frame,
                basePoseCentered: state.referencePose,
                posesCentered: [baseV, currentV],
                sampleCount: state.samples.count,
                sigma: verifySigma,
                halfPixelNative: state.halfPixelNative
            )
            baseMeanAccum += verify[0].edgeScore
            polishedMeanAccum += verify[1].edgeScore
        }
        let baseMean = states.isEmpty ? 0 : baseMeanAccum / Float(states.count)
        let polishedMean = states.isEmpty ? 0 : polishedMeanAccum / Float(states.count)

        // Exact reference-view rerank + same-batch ScoreNet guard.
        renderer.setForegroundMask(referenceView.foregroundMask)
        let preComp = try rescoreSinglePose(frame: referenceView.frame, poseCentered: current0)
        guard SilhouetteEdgePolish.shouldAccept(
            highResBase: baseMean, highResPolished: polishedMean,
            baseComp: referenceView.baseComponents, polishedComp: preComp
        ) else { return nil }
        let refPair = try rescorePosePair(
            frame: referenceView.frame,
            posesCentered: [basePoseCentered, current0]
        )
        guard refPair.components.count == 2, refPair.scores.count == 2,
              SilhouetteEdgePolish.shouldAccept(
                  highResBase: baseMean, highResPolished: polishedMean,
                  baseComp: refPair.components[0], polishedComp: refPair.components[1],
                  baseScore: refPair.scores[0], polishedScore: refPair.scores[1]
              ) else { return nil }

        var outScores = views.map(\.baseScore)
        var outComponents = views.map(\.baseComponents)
        outScores[0] = refPair.scores[1]
        outComponents[0] = refPair.components[1]

        // Supporting-view sanity: no LiDAR violation regression > 0.02 and no OOD drop.
        for state in states where state.viewSlot > 0 {
            let view = views[state.viewSlot]
            renderer.setForegroundMask(view.foregroundMask)
            let baseV = state.view.relativeTransform * basePoseCentered
            let currentV = state.view.relativeTransform * current0
            let pair = try rescorePosePair(
                frame: view.frame, posesCentered: [baseV, currentV]
            )
            guard pair.components.count == 2, pair.scores.count == 2,
                  FoundationPoseEngine.passesPrecisionNeuralGate(pair.scores[1]),
                  pair.components[1].violationFraction
                    <= pair.components[0].violationFraction + 0.02 else { return nil }
            outScores[state.viewSlot] = pair.scores[1]
            outComponents[state.viewSlot] = pair.components[1]
        }

        return MultiViewEdgePolishOutcome(
            poseCentered: current0,
            viewScores: outScores,
            viewComponents: outComponents,
            baseHighResEdge: baseMean,
            polishedHighResEdge: polishedMean,
            moved: true
        )
    }
}

/// Completion handle for one asynchronous GPU ScoreFeature prediction.
/// `waitOnce` is idempotent and always releases its semaphore, even when the
/// prediction threw, so cleanup paths can drain a pending job without deadlock.
final class GPUFeatureJob: @unchecked Sendable {
    private let semaphore = DispatchSemaphore(value: 0)
    private let lock = NSLock()
    private var stored: Result<[Float], Error>?
    private var consumed = false

    func complete(_ result: Result<[Float], Error>) {
        lock.lock()
        stored = result
        lock.unlock()
        semaphore.signal()
    }

    func waitOnce() throws -> [Float] {
        lock.lock()
        if consumed, let stored {
            lock.unlock()
            return try stored.get()
        }
        lock.unlock()
        semaphore.wait()
        lock.lock()
        consumed = true
        let result = stored ?? .failure(NSError(
            domain: "FoundationPoseEngine", code: 99,
            userInfo: [NSLocalizedDescriptionKey: "GPU feature job completed without a result"]
        ))
        lock.unlock()
        return try result.get()
    }
}
