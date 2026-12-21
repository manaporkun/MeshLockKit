import Foundation
import simd

extension FoundationPoseEngine {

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

    /// Calibrated early-exit gate for `.upright` mode with distance relaxation
    /// aligned with `TrackerHandoff.evaluateGrade()`, OOD neural logit rejection,
    /// and opposing-cluster separation. Ambiguous results fall back to Fast.
    static func passesUprightGate(
        _ c: RerankComponents,
        agreement: Int,
        score: Float? = nil,
        opposingFusedMargin: Float? = nil
    ) -> Bool {
        guard agreement >= 3,
              c.validFraction >= 0.25,
              c.inlierFraction.isFinite,
              c.violationFraction.isFinite,
              c.edgeScore.isFinite else { return false }
        if let score {
            guard passesPrecisionNeuralGate(score) else { return false }
        }
        if let opposingFusedMargin {
            guard !opposingFusedMargin.isNaN, opposingFusedMargin >= 0.5 else { return false }
        }
        let farRelax: Float = c.tz > 0.75 ? 0.08 : 0.0
        let strongDepth = c.inlierFraction >= (0.70 - farRelax * 1.5)
            && c.violationFraction <= (0.12 + farRelax)
            && c.edgeScore >= 0.12
        let balancedSurface = c.inlierFraction >= (0.62 - farRelax * 1.5)
            && c.violationFraction <= (0.15 + farRelax)
            && c.edgeScore >= 0.16
        return strongDepth || balancedSurface
    }

    /// Margin between the winner's fused score and the strongest disagreeing pose cluster.
    /// Returns `nil` when all refined hypotheses agree with the winner (no opposing cluster).
    static func opposingClusterFusedMargin(
        winner: Int,
        poses: [simd_float4x4],
        fused: [Float]
    ) -> Float? {
        guard poses.indices.contains(winner), fused.indices.contains(winner),
              fused[winner].isFinite else { return .nan }
        var opposingFused = -Float.infinity
        var foundOpposing = false
        for i in poses.indices where i < fused.count {
            if !agrees(poses[i], with: poses[winner]) {
                guard fused[i].isFinite else { return .nan }
                opposingFused = max(opposingFused, fused[i])
                foundOpposing = true
            }
        }
        guard foundOpposing else { return nil }
        return fused[winner] - opposingFused
    }

    /// Build a single B=16 upright shortlist from Stage-0 ranked poses:
    /// - Up to 8 rotationally distinct yaws (>= 18° separation), always ensuring the
    ///   180°-flipped yaw around the #1 yaw is included to test front/back symmetry.
    /// - Remaining slots up to 16 filled with ±6° pitch/roll tilt probes around the
    ///   top-2 yaws to handle realistic handheld/workbench gravity tilt.
    static func uprightShortlist(_ ranked: [simd_float4x4]) -> [simd_float4x4] {
        func isFinitePose(_ pose: simd_float4x4) -> Bool {
            for c in 0..<4 {
                for r in 0..<4 where !pose[c][r].isFinite { return false }
            }
            return true
        }
        let finite = ranked.filter(isFinitePose)
        guard let lead = finite.first else { return [] }

        let distinctCos = cos(18 * Float.pi / 180)
        var yaws: [simd_float4x4] = [lead]
        yaws.reserveCapacity(8)
        for pose in finite.dropFirst() {
            if yaws.count == 8 { break }
            let duplicate = yaws.contains { rotationCosine($0, pose) > distinctCos }
            if !duplicate {
                yaws.append(pose)
            }
        }

        // Explicitly challenge the #1 yaw with its 180° local-Z half turn (front/back symmetry).
        let flippedLead = lead * localHalfTurns[2]
        let flipCoverCos = cos(10 * Float.pi / 180)
        let hasFlippedLead = yaws.contains { rotationCosine($0, flippedLead) > flipCoverCos }
        if !hasFlippedLead {
            let basePrefix = yaws.count < 8 ? yaws : Array(yaws.prefix(7))
            let rankedFlip = finite
                .filter { candidate in
                    rotationCosine(candidate, flippedLead) > flipCoverCos
                        && !basePrefix.contains { rotationCosine($0, candidate) > distinctCos }
                }
                .max { rotationCosine($0, flippedLead) < rotationCosine($1, flippedLead) }
            let flipPose = rankedFlip ?? flippedLead
            if yaws.count < 8 {
                yaws.append(flipPose)
            } else {
                yaws[7] = flipPose
            }
        }

        let tiltAxes: [(axis: SIMD3<Float>, degrees: Float)] = [
            (SIMD3<Float>(1, 0, 0),  6),
            (SIMD3<Float>(1, 0, 0), -6),
            (SIMD3<Float>(0, 1, 0),  6),
            (SIMD3<Float>(0, 1, 0), -6),
        ]
        func applyLocalTilt(_ pose: simd_float4x4, axis: SIMD3<Float>, degrees: Float) -> simd_float4x4 {
            let q = simd_quatf(angle: degrees * Float.pi / 180, axis: simd_normalize(axis))
            return pose * simd_float4x4(q)
        }

        var batch = yaws
        batch.reserveCapacity(16)
        for base in yaws.prefix(2) {
            for probe in tiltAxes {
                if batch.count == 16 { break }
                batch.append(applyLocalTilt(base, axis: probe.axis, degrees: probe.degrees))
            }
            if batch.count == 16 { break }
        }

        if batch.count < 16 {
            let diagonalTilts: [(axis: SIMD3<Float>, degrees: Float)] = [
                (SIMD3<Float>(1,  1, 0),  6),
                (SIMD3<Float>(1,  1, 0), -6),
                (SIMD3<Float>(1, -1, 0),  6),
                (SIMD3<Float>(1, -1, 0), -6),
            ]
            for base in yaws {
                for probe in diagonalTilts {
                    if batch.count == 16 { break }
                    batch.append(applyLocalTilt(base, axis: probe.axis, degrees: probe.degrees))
                }
                if batch.count == 16 { break }
            }
        }
        return batch
    }

    /// Reuse one tiled Stage 0 render pass per batch for all camera rolls of a view.
    /// Keep only the best translation per rotation so nearby offsets cannot inflate consensus.
    func rankOrientationsScored(
        frame: GPUFrameSnapshot, seed: SIMD3<Float>, gravity: SIMD3<Float>, sphere: Bool,
        culling: FastPoseCulling = .disabled,
        shouldCancel: (() -> Bool)? = nil
    ) throws -> [(pose: simd_float4x4, rank: Float)] {
        if shouldCancel?() == true { throw CancellationError() }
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
            if shouldCancel?() == true { throw CancellationError() }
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

    func registerAnyOrientation(
        frame: GPUFrameSnapshot, ranked: [(pose: simd_float4x4, rank: Float)],
        shortlist: [simd_float4x4]?, evaluated: Int, start: CFAbsoluteTime,
        optimizeFallback: Bool, applyEdgePolish: Bool = true, stop: inout FastShortlistStop?,
        shouldCancel: (() -> Bool)? = nil
    ) throws -> RegistrationResult? {
        if shouldCancel?() == true { throw CancellationError() }
        let starts = shortlist ?? ranked.prefix(16).map(\.pose)
        guard starts.count == 16 else { return nil }
        let checkFallback = optimizeFallback && shortlist != nil
        var refined = starts
        if shortlist != nil {
            refined = try refineBatchedB16(
                frame: frame, poses: starts, iterations: 1, shouldCancel: shouldCancel
            )
            if checkFallback {
                if shouldCancel?() == true { throw CancellationError() }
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
        refined = try refineBatchedB16(
            frame: frame, poses: refined, iterations: 2, shouldCancel: shouldCancel
        )
        let (scores, components) = try scorePosesBatched(
            frame: frame, poses: refined, rerank: true, skipImpossibleShortlist: checkFallback,
            shouldCancel: shouldCancel
        )
        if shouldCancel?() == true { throw CancellationError() }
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
            if shouldCancel?() == true { throw CancellationError() }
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
        initialAgreement: Int,
        shouldCancel: (() -> Bool)? = nil
    ) throws -> Int {
        if shouldCancel?() == true { throw CancellationError() }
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
            if shouldCancel?() == true { throw CancellationError() }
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
                if shouldCancel?() == true { throw CancellationError() }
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

    func registerUpright(
        frame: GPUFrameSnapshot,
        ranked: [simd_float4x4],
        start: CFAbsoluteTime,
        applyEdgePolish: Bool = true,
        shouldCancel: (() -> Bool)? = nil
    ) throws -> RegistrationResult? {
        if shouldCancel?() == true { throw CancellationError() }
        let starts = Self.uprightShortlist(ranked)
        guard starts.count == 16 else { return nil }

        // Single B=16 batch x 3 RefineNet iterations (~108 ms on ANE) + one batched
        // ScoreFeature/ScoreCross + fused GPU rerank pass (~30 ms).
        let refined = try refineBatchedB16(
            frame: frame, poses: starts, iterations: 3, shouldCancel: shouldCancel
        )
        let (scores, components) = try scorePosesBatched(
            frame: frame, poses: refined, rerank: true, shouldCancel: shouldCancel
        )
        if shouldCancel?() == true { throw CancellationError() }
        guard scores.count == refined.count,
              components.count == refined.count,
              scores.allSatisfy(\.isFinite) else { return nil }

        let fused = Self.rerankFuse(logits: scores, comps: components)
        let best = Self.winnerIndex(fused)
        let winner = refined[best]
        let winComp = components[best]
        let winScore = scores[best]
        let opposingMargin = Self.opposingClusterFusedMargin(
            winner: best, poses: refined, fused: fused
        )

        var support = refined
        var agreement = Self.supportCount(for: winner, among: support)

        // If consensus < 3 is the sole failing gate on an otherwise strong winner,
        // run the bounded local basin-consensus probe before falling back to Fast.
        if agreement < 3,
           Self.passesUprightGate(
               winComp, agreement: 3, score: winScore, opposingFusedMargin: opposingMargin
           ) {
            let probedAgreement = try probeLocalBasinConsensus(
                frame: frame,
                winnerCentered: winner,
                initialAgreement: agreement,
                shouldCancel: shouldCancel
            )
            if probedAgreement > agreement {
                support.append(contentsOf: repeatElement(winner, count: probedAgreement - agreement))
                agreement = probedAgreement
            }
        }
        if shouldCancel?() == true { throw CancellationError() }

        guard Self.passesUprightGate(
            winComp, agreement: agreement, score: winScore, opposingFusedMargin: opposingMargin
        ) else { return nil }

        let result = registrationResult(
            frame: frame,
            finalists: refined,
            scores: scores,
            components: components,
            support: support,
            evaluated: ranked.count,
            seeds: 1,
            priors: 0,
            start: start,
            selectedIndex: best,
            acceptedFastShortlist: true,
            applyEdgePolish: applyEdgePolish
        )
        return Self.passesUprightGate(
            result.winnerComponents,
            agreement: result.agreeingHypotheses,
            score: result.bestScore,
            opposingFusedMargin: opposingMargin
        ) ? result : nil
    }
}
