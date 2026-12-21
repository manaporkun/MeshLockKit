import Foundation
import simd

extension FoundationPoseEngine {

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
        progress: ((Float) -> Void)? = nil,
        shouldCancel: (() -> Bool)? = nil
    ) throws -> RegistrationResult {
        if shouldCancel?() == true { throw CancellationError() }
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
                progress: progress,
                shouldCancel: shouldCancel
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
            if shouldCancel?() == true { throw CancellationError() }
            var ranked = try rankOrientationsScored(
                frame: frame, seed: seed, gravity: gravityUpInCvCam, sphere: sphere,
                culling: culling, shouldCancel: shouldCancel
            )
            // Include the gravity-aligned ring without assuming the part is upright.
            if culling != .disabled, hasGravity {
                if shouldCancel?() == true { throw CancellationError() }
                ranked += try rankOrientationsScored(
                    frame: frame, seed: seed, gravity: gravityUpInCvCam, sphere: false,
                    culling: culling, shouldCancel: shouldCancel
                )
                ranked.sort { $0.rank > $1.rank }
            }
            evaluated += ranked.count
            if shouldCancel?() == true { throw CancellationError() }
            let result: RegistrationResult?
            if sphere {
                let shortlist = culling != .disabled ? Self.cullingShortlist(ranked) : nil
                if shortlist?.count == 16 { evaluated += 3 } // Extra half turns in the batch.
                result = try registerAnyOrientation(
                    frame: frame, ranked: ranked, shortlist: shortlist, evaluated: evaluated, start: t0,
                    optimizeFallback: optimizeFastFallback, applyEdgePolish: applyEdgePolish,
                    stop: &shortlistStop, shouldCancel: shouldCancel
                )
            } else {
                let uprightRanked = ranked.filter { $0.rank.isFinite }.map(\.pose)
                result = try registerUpright(
                    frame: frame,
                    ranked: uprightRanked,
                    start: t0,
                    applyEdgePolish: applyEdgePolish,
                    shouldCancel: shouldCancel
                )
            }
            if let result {
                progress?(1)
                return result
            }
        }
        if shouldCancel?() == true { throw CancellationError() }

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
                if shouldCancel?() == true { throw CancellationError() }
                if i > 0 && simd_distance(center, seeds[0]) < 0.25 * mesh.radius { continue }
                var views = try rankOrientationsScored(
                    frame: frame, seed: center, gravity: gravityUpInCvCam, sphere: true,
                    culling: .guided, shouldCancel: shouldCancel
                )
                if hasGravity {
                    views += try rankOrientationsScored(
                        frame: frame, seed: center, gravity: gravityUpInCvCam, sphere: false,
                        culling: .guided, shouldCancel: shouldCancel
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
        if shouldCancel?() == true { throw CancellationError() }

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
                progress: { frac in progress?(0.68 * frac) },
                shouldCancel: shouldCancel
            )
            poses = stage1.poses
            stage1Scores = stage1.scores
        } else {
            poses = try refineBatchedB16(
                frame: frame, poses: poses, iterations: coarseIters,
                progress: { frac in progress?(0.42 * frac) },
                shouldCancel: shouldCancel
            )
            let (scores, _) = try scorePosesBatched(
                frame: frame, poses: poses,
                progress: { frac in progress?(0.42 + 0.26 * frac) },
                shouldCancel: shouldCancel
            )
            stage1Scores = scores
        }
        if shouldCancel?() == true { throw CancellationError() }

        // Stage 2: Take Top-16 winners -> 4 precision refine iters + final score!
        let rankedIndices = stage1Scores.enumerated().sorted { $0.element > $1.element }.map { $0.offset }
        let topCount = min(16, rankedIndices.count)
        var topPoses = rankedIndices.prefix(topCount).map { poses[$0] }

        let polishIters = 4
        topPoses = try refineBatchedB16(
            frame: frame, poses: topPoses, iterations: polishIters,
            progress: { frac in progress?(0.68 + 0.24 * frac) },
            shouldCancel: shouldCancel
        )
        let (finalScores, comps) = try scorePosesBatched(
            frame: frame, poses: topPoses, rerank: true,
            progress: { frac in progress?(0.92 + 0.06 * frac) },
            shouldCancel: shouldCancel
        )
        if shouldCancel?() == true { throw CancellationError() }

        let finalists = try verifyHalfTurns(
            frame: frame, poses: topPoses, scores: finalScores, components: comps, evaluated: &evaluated,
            shouldCancel: shouldCancel
        )
        if shouldCancel?() == true { throw CancellationError() }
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

    /// On nearly symmetric objects the wrong face can have excellent inlier
    /// counts. Compare the surface detail in a common crop before spending
    /// additional RefineNet or ScoreNet passes on a competing orientation.
    private func verifyHalfTurns(
        frame: GPUFrameSnapshot, poses: [simd_float4x4], scores: [Float],
        components: [RerankComponents], evaluated: inout Int,
        shouldCancel: (() -> Bool)? = nil
    ) throws -> (poses: [simd_float4x4], scores: [Float], components: [RerankComponents], winner: Int) {
        if shouldCancel?() == true { throw CancellationError() }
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
            if shouldCancel?() == true { throw CancellationError() }
            var challenger = alternatives[axis]
            for _ in 0..<3 {
                if shouldCancel?() == true { throw CancellationError() }
                challenger = try refineSingleB1(frame: frame, poseCentered: challenger)
            }
            guard Self.agrees(challenger, with: alternatives[axis]) else { continue }
            // Repeat in reverse at the refined center to disambiguate a
            // better translation from an actual improvement in orientation.
            if shouldCancel?() == true { throw CancellationError() }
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
            let (logits, parts) = try scorePosesBatched(
                frame: frame, poses: trial, rerank: true, shouldCancel: shouldCancel
            )
            let c = parts[slot]
            guard Self.passesPrecisionNeuralGate(logits[slot]), logits[slot] >= logits[winner] + 0.10,
                  c.inlierFraction >= 0.60, c.validFraction >= 0.35,
                  c.violationFraction <= 0.16, c.edgeScore >= 0.12,
                  c.foregroundCoverage < 0 || c.foregroundCoverage >= 0.25 else { continue }
            return (trial, logits, parts, slot)
        }
        return original
    }

    private func registerPrecision(
        frame: GPUFrameSnapshot,
        seeds: [SIMD3<Float>],
        gravityUpInCvCam: SIMD3<Float>,
        priors: [simd_float3x3],
        start: CFAbsoluteTime,
        applyEdgePolish: Bool = true,
        progress: ((Float) -> Void)?,
        shouldCancel: (() -> Bool)? = nil
    ) throws -> RegistrationResult {
        if shouldCancel?() == true { throw CancellationError() }
        var evaluated = 0
        let activeSeeds = Array(seeds.prefix(4))
        var perSeedGPU: [[(pose: simd_float4x4, rank: Float)]] = []

        // Stage 0: Multi-seed GPU 3D orientation + translation search (1,536 poses/seed).
        // Keep diverse top GPU poses from every active seed so a flat desk or distractor
        // can never starve the true object seed.
        if renderer.supportsTranslationSearch() {
            let perSeedCap = activeSeeds.count == 1 ? 64 : (activeSeeds.count == 2 ? 32 : 20)
            for seed in activeSeeds {
                if shouldCancel?() == true { throw CancellationError() }
                let ranked = try rankOrientationsScored(
                    frame: frame, seed: seed, gravity: SIMD3(0, 0, 1), sphere: true,
                    shouldCancel: shouldCancel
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

        if shouldCancel?() == true { throw CancellationError() }

        // Stage 1: 2 coarse RefineNet iterations + ScoreNet with physics reranking
        let s1Scores: [Float]
        let s1Comps: [RerankComponents]
        if scoreFeatureGPUModel != nil {
            let stage1 = try refineAndScoreStage1Overlapped(
                frame: frame,
                poses: stage1Poses,
                iterations: 2,
                rerank: true,
                progress: { frac in progress?(0.06 + 0.60 * frac) },
                shouldCancel: shouldCancel
            )
            stage1Poses = stage1.poses
            s1Scores = stage1.scores
            s1Comps = stage1.components
        } else {
            stage1Poses = try refineBatchedB16(
                frame: frame, poses: stage1Poses, iterations: 2,
                progress: { frac in progress?(0.06 + 0.42 * frac) },
                shouldCancel: shouldCancel
            )
            let scored = try scorePosesBatched(
                frame: frame, poses: stage1Poses, rerank: true,
                progress: { frac in progress?(0.48 + 0.18 * frac) },
                shouldCancel: shouldCancel
            )
            s1Scores = scored.0
            s1Comps = scored.1
        }
        if shouldCancel?() == true { throw CancellationError() }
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
        if shouldCancel?() == true { throw CancellationError() }
        topPoses = try refineBatchedB16(
            frame: frame, poses: topPoses, iterations: 4,
            progress: { frac in progress?(0.66 + 0.16 * frac) },
            shouldCancel: shouldCancel
        )
        let (s2Scores, s2Comps) = try scorePosesBatched(
            frame: frame, poses: topPoses, rerank: true,
            progress: { frac in progress?(0.82 + 0.05 * frac) },
            shouldCancel: shouldCancel
        )
        if shouldCancel?() == true { throw CancellationError() }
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

        if shouldCancel?() == true { throw CancellationError() }
        let polished = try refineBatchedB16(
            frame: frame, poses: headToHead, iterations: 4,
            progress: { frac in progress?(0.87 + 0.09 * frac) },
            shouldCancel: shouldCancel
        )
        let (s3Scores, s3Comps) = try scorePosesBatched(
            frame: frame, poses: polished, rerank: true,
            progress: { frac in progress?(0.96 + 0.04 * frac) },
            shouldCancel: shouldCancel
        )
        if shouldCancel?() == true { throw CancellationError() }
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
                if shouldCancel?() == true { throw CancellationError() }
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
                if shouldCancel?() == true { throw CancellationError() }
                pert = try refineSingleB1(frame: frame, poseCentered: pert)
                if shouldCancel?() == true { throw CancellationError() }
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
}
