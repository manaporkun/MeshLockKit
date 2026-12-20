import CoreML
import XCTest
import simd
@testable import MeshLockKit

final class FastSpeedupTests: XCTestCase {
    func testScoreFeatureCopyIgnoresBatchAndRowPadding() throws {
        for stride in [512, 520] {
            let src = UnsafeMutablePointer<Float>.allocate(capacity: 3 * stride)
            for i in 0..<(3 * stride) { src[i] = Float(i) }
            let features = try MLMultiArray(
                dataPointer: src, shape: [3, 512], dataType: .float32, strides: [NSNumber(value: stride), 1],
                deallocator: { $0.deallocate() }
            )
            var output = Array(repeating: Float(-1), count: 2 * 512 + 1)
            try output.withUnsafeMutableBufferPointer { buffer in
                let dst = try XCTUnwrap(buffer.baseAddress)
                try FoundationPoseEngine.copyScoreFeatures(features, count: 2, to: dst)
                XCTAssertThrowsError(try FoundationPoseEngine.copyScoreFeatures(nil, count: 1, to: dst))
                XCTAssertThrowsError(try FoundationPoseEngine.copyScoreFeatures(features, count: 4, to: dst))
            }
            XCTAssertEqual(output[511], 511)
            XCTAssertEqual(output[512], Float(stride))
            XCTAssertEqual(output[1023], Float(stride + 511))
            XCTAssertEqual(output[1024], -1)
        }
    }

    private func metrics(
        score: Float = -8.0,
        inlier: Float = 0.80,
        violation: Float = 0.05,
        edge: Float = 0.20,
        valid: Float = 0.80,
        distance: Float = 0.5,
        agreement: Int? = 1,
        burstAccepted: Int = 0,
        burstTotal: Int = 0,
        burstJitter: Float = 0
    ) -> LockQualityMetrics {
        LockQualityMetrics(
            scoreNetLogit: score,
            dinoPeakScore: 0.3,
            visibleInlierFraction: inlier,
            freeSpaceViolationFraction: violation,
            visibleEdgeScore: edge,
            validDepthFraction: valid,
            distanceMeters: distance,
            agreeingHypotheses: agreement,
            burstAcceptedFrames: burstAccepted,
            burstTotalFrames: burstTotal,
            burstMaxJitterMm: burstJitter
        )
    }

    // MARK: - Step 1: Fast local basin-consensus rescue eligibility

    func testConsensusRescueRunsForConsensusOnlyFastWinner() {
        let soleConsensus = metrics(agreement: 1)
        XCTAssertEqual(soleConsensus.evaluateGrade(), .marginal)
        XCTAssertTrue(FoundationPoseEngine.shouldRunFastConsensusRescue(
            quality: soleConsensus, bestScore: -8.0, foregroundCoverage: -1
        ))
        XCTAssertTrue(FoundationPoseEngine.shouldRunFastConsensusRescue(
            quality: soleConsensus, bestScore: 4.0, foregroundCoverage: 0.25
        ))
        XCTAssertTrue(FoundationPoseEngine.shouldRunFastConsensusRescue(
            quality: soleConsensus, bestScore: -18.0, foregroundCoverage: 0.90
        ))
        // Missing agreement metadata (legacy recordings) evaluates Ready already, so the
        // rescue path is not entered.
        XCTAssertFalse(FoundationPoseEngine.shouldRunFastConsensusRescue(
            quality: metrics(agreement: nil), bestScore: -8.0, foregroundCoverage: -1
        ))
        // Two agreeing hypotheses still need the bounded rescue.
        XCTAssertTrue(FoundationPoseEngine.shouldRunFastConsensusRescue(
            quality: metrics(agreement: 2), bestScore: -8.0, foregroundCoverage: -1
        ))
    }

    func testConsensusRescueNeverRunsWhenAlreadyReadyOrConsensusAlreadyPresent() {
        let ready = metrics(agreement: 3)
        XCTAssertEqual(ready.evaluateGrade(), .trackerReady)
        XCTAssertFalse(FoundationPoseEngine.shouldRunFastConsensusRescue(
            quality: ready, bestScore: -8.0, foregroundCoverage: -1
        ))
        // Consensus is already present but an explicit burst failure keeps the grade
        // marginal: rescue must not run as a grade loophole.
        let consensusPresent = metrics(agreement: 4, burstAccepted: 0, burstTotal: 3)
        XCTAssertEqual(consensusPresent.evaluateGrade(), .marginal)
        XCTAssertFalse(FoundationPoseEngine.shouldRunFastConsensusRescue(
            quality: consensusPresent, bestScore: -8.0, foregroundCoverage: 0.8
        ))
    }

    func testConsensusRescueVetoesOODAndWeakNeuralScores() {
        let q = metrics(score: -8.0, agreement: 1)
        for score: Float in [4.01, 5.0, 6.0, 6.5, 20.0, .nan, .infinity, -.infinity] {
            XCTAssertFalse(FoundationPoseEngine.shouldRunFastConsensusRescue(
                quality: q, bestScore: score, foregroundCoverage: -1
            ), "score \(score) must veto rescue")
        }
        // Quality logit is part of the hypothetical Ready evaluation; OOD positive values
        // alone do not relax any bar because the rescue guard still requires score <= 4.
        XCTAssertFalse(FoundationPoseEngine.shouldRunFastConsensusRescue(
            quality: metrics(score: 12.0, agreement: 1), bestScore: 7.0, foregroundCoverage: -1
        ))
    }

    func testConsensusRescueRequiresRealForegroundCoverageWhenMaskExists() {
        let q = metrics(agreement: 1)
        XCTAssertFalse(FoundationPoseEngine.shouldRunFastConsensusRescue(
            quality: q, bestScore: -8.0, foregroundCoverage: 0.24
        ))
        XCTAssertFalse(FoundationPoseEngine.shouldRunFastConsensusRescue(
            quality: q, bestScore: -8.0, foregroundCoverage: 0.0
        ))
        XCTAssertFalse(FoundationPoseEngine.shouldRunFastConsensusRescue(
            quality: q, bestScore: -8.0, foregroundCoverage: .nan
        ))
        XCTAssertTrue(FoundationPoseEngine.shouldRunFastConsensusRescue(
            quality: q, bestScore: -8.0, foregroundCoverage: 0.25
        ))
        XCTAssertTrue(FoundationPoseEngine.shouldRunFastConsensusRescue(
            quality: q, bestScore: -8.0, foregroundCoverage: -0.5
        ))
    }

    func testConsensusRescueHoldsEveryGeometryDepthAndEdgeFloor() {
        let q = metrics(agreement: 1)
        // All hard floors hold at the boundary and one tick below fails.
        let cases: [(LockQualityMetrics, Bool)] = [
            (metrics(valid: 0.30, agreement: 1), true),
            (metrics(valid: 0.299, agreement: 1), false),
            (metrics(inlier: 0.60, agreement: 1), true),
            (metrics(inlier: 0.599, agreement: 1), false),
            (metrics(violation: 0.16, agreement: 1), true),
            (metrics(violation: 0.161, agreement: 1), false),
            (metrics(edge: 0.16, agreement: 1), true),
            (metrics(edge: 0.159, agreement: 1), false),
        ]
        for (candidate, expected) in cases {
            XCTAssertEqual(
                FoundationPoseEngine.shouldRunFastConsensusRescue(
                    quality: candidate, bestScore: -8.0, foregroundCoverage: -1
                ),
                expected
            )
        }
        XCTAssertEqual(q.evaluateGrade(), .marginal)
    }

    func testConsensusRescueRejectsBorderlineViolationAndNonConsensusFailures() {
        // A borderline-violation candidate can pass evaluateGrade only when consensus >= 3,
        // so a Fast winner at agreement 1 is marginal; rescue still refuses because the
        // fixed 0.16 violation floor is exceeded (even at far distance where grade relaxes).
        let borderlineNear = metrics(
            score: -18.0, inlier: 0.65, violation: 0.165, edge: 0.30, agreement: 1
        )
        XCTAssertEqual(borderlineNear.evaluateGrade(), .marginal)
        XCTAssertFalse(FoundationPoseEngine.shouldRunFastConsensusRescue(
            quality: borderlineNear, bestScore: -18.0, foregroundCoverage: -1
        ))
        let borderlineFar = metrics(
            score: -18.0, inlier: 0.65, violation: 0.17, edge: 0.30,
            distance: 0.90, agreement: 1
        )
        XCTAssertFalse(FoundationPoseEngine.shouldRunFastConsensusRescue(
            quality: borderlineFar, bestScore: -18.0, foregroundCoverage: -1
        ))

        // Non-consensus failures must never trigger the probe path: too few inliers, an
        // unsteady burst, or any geometry failure keeps the hypothetical at non-Ready.
        let lowInlier = metrics(inlier: 0.55, agreement: 1)
        XCTAssertEqual(lowInlier.evaluateGrade(), .marginal)
        XCTAssertFalse(FoundationPoseEngine.shouldRunFastConsensusRescue(
            quality: lowInlier, bestScore: -8.0, foregroundCoverage: -1
        ))
        let unstableBurst = metrics(agreement: 1, burstAccepted: 0, burstTotal: 3, burstJitter: 0)
        XCTAssertEqual(unstableBurst.evaluateGrade(), .marginal)
        XCTAssertFalse(FoundationPoseEngine.shouldRunFastConsensusRescue(
            quality: unstableBurst, bestScore: -8.0, foregroundCoverage: -1
        ))
        let rejectedViolation = metrics(violation: 0.40, agreement: 1)
        XCTAssertEqual(rejectedViolation.evaluateGrade(), .rejected)
        XCTAssertFalse(FoundationPoseEngine.shouldRunFastConsensusRescue(
            quality: rejectedViolation, bestScore: -8.0, foregroundCoverage: -1
        ))
    }

    // MARK: - Strict local 8 mm / 6° probe agreement

    private func centeredPose(translationMm: Float, rotationDegrees: Float) -> simd_float4x4 {
        let r = simd_float3x3(simd_quatf(
            angle: rotationDegrees * Float.pi / 180, axis: SIMD3<Float>(0, 0, 1)
        ))
        let t = SIMD3<Float>(0.05, -0.02, 0.5) + SIMD3<Float>(translationMm / 1000, 0, 0)
        return simd_float4x4(columns: (
            SIMD4<Float>(r.columns.0, 0),
            SIMD4<Float>(r.columns.1, 0),
            SIMD4<Float>(r.columns.2, 0),
            SIMD4<Float>(t, 1)
        ))
    }

    func testLocalBasinAgreementIsStrictly8mmAnd6Degrees() {
        let winner = centeredPose(translationMm: 0, rotationDegrees: 0)
        XCTAssertTrue(FoundationPoseEngine.agreesLocally(winner, with: winner))
        XCTAssertTrue(FoundationPoseEngine.agreesLocally(
            centeredPose(translationMm: 7.5, rotationDegrees: 0), with: winner
        ))
        XCTAssertTrue(FoundationPoseEngine.agreesLocally(
            centeredPose(translationMm: 0, rotationDegrees: 5.5), with: winner
        ))
        XCTAssertFalse(FoundationPoseEngine.agreesLocally(
            centeredPose(translationMm: 8.5, rotationDegrees: 0), with: winner
        ))
        XCTAssertFalse(FoundationPoseEngine.agreesLocally(
            centeredPose(translationMm: 0, rotationDegrees: 6.5), with: winner
        ))
        // The general handoff tolerance (15 mm / 12°) would accept these; local probes must not.
        let general = centeredPose(translationMm: 14.0, rotationDegrees: 11.0)
        XCTAssertEqual(
            FoundationPoseEngine.supportCount(for: winner, among: [winner, general]), 2
        )
        XCTAssertFalse(FoundationPoseEngine.agreesLocally(general, with: winner))
    }

    // MARK: - GPU-guided compact Full pose pool

    private func pose(rotationDegrees: Float, translation: SIMD3<Float>) -> simd_float4x4 {
        let r = simd_float3x3(simd_quatf(
            angle: rotationDegrees * Float.pi / 180, axis: simd_normalize(SIMD3<Float>(1, 0.5, -0.3))
        ))
        return simd_float4x4(columns: (
            SIMD4<Float>(r.columns.0, 0),
            SIMD4<Float>(r.columns.1, 0),
            SIMD4<Float>(r.columns.2, 0),
            SIMD4<Float>(translation, 1)
        ))
    }

    func testDiverseGPURankedStartsDeduplicatesByRotationAndTranslation() {
        let radius: Float = 0.10 // 0.30 * radius = 0.03 m
        let origin = pose(rotationDegrees: 0, translation: SIMD3(0, 0, 0.5))
        let nearSame = pose(rotationDegrees: 10, translation: SIMD3(0.02, 0, 0.5))
        let farSameRotation = pose(rotationDegrees: 0, translation: SIMD3(0.05, 0, 0.5))
        let farRotationSameTranslation = pose(rotationDegrees: 25, translation: SIMD3(0, 0, 0.5))
        let ranked: [(pose: simd_float4x4, rank: Float)] = [
            (origin, 10),
            (nearSame, 9),                  // duplicate of origin (10° and 2 cm)
            (farSameRotation, 8),           // kept: translation is > 0.30 * radius
            (farRotationSameTranslation, 7),// kept: rotation is > 18°
            (pose(rotationDegrees: 15, translation: SIMD3(0.02, 0, 0.5)), 6), // dup of nearSame/origin
        ]
        let picked = FoundationPoseEngine.diverseGPURankedStarts(
            ranked, limit: 10, meshRadius: radius
        )
        XCTAssertEqual(picked.count, 3)
        XCTAssertEqual(picked[0].columns.3, origin.columns.3)
        XCTAssertEqual(picked[1].columns.3, farSameRotation.columns.3)
        XCTAssertEqual(picked[2].columns.3, farRotationSameTranslation.columns.3)
        XCTAssertTrue(FoundationPoseEngine.diverseGPURankedStarts([], limit: 10, meshRadius: radius).isEmpty)
        XCTAssertTrue(FoundationPoseEngine.diverseGPURankedStarts(ranked, limit: 0, meshRadius: radius).isEmpty)
        // Non-finite GPS rankings or poses are ignored.
        XCTAssertTrue(FoundationPoseEngine.diverseGPURankedStarts(
            [(origin, .nan), (origin, .infinity)], limit: 10, meshRadius: radius
        ).isEmpty)
        var badPose = origin
        badPose.columns.3.x = .nan
        XCTAssertTrue(FoundationPoseEngine.diverseGPURankedStarts(
            [(badPose, 1)], limit: 10, meshRadius: radius
        ).isEmpty)
    }

    func testCompactFullPosePoolBuilds64DedupedGPUPlusComplementPoses() {
        let radius: Float = 0.10
        let seed = SIMD3<Float>(0, 0, 0.5)
        let prior = simd_float3x3(simd_quatf(
            angle: 0.4, axis: simd_normalize(SIMD3<Float>(0.2, 1, 0.1))
        ))
        // 40 distinct GPU starts separated by more than 0.30 * radius in translation.
        let gpuRanked: [(pose: simd_float4x4, rank: Float)] = (0..<40).map { i in
            let t = SIMD3<Float>(Float(i) * 0.04, 0, 0.5)
            return (pose(rotationDegrees: 0, translation: t), Float(40 - i))
        }
        let pool = FoundationPoseEngine.compactFullPosePool(
            gpuRanked: gpuRanked,
            seed: seed,
            gravityUpInCvCam: SIMD3(0, -0.9, -0.4),
            priorRotations: [prior],
            meshRadius: radius
        )
        XCTAssertEqual(pool.count, 64)
        // First 32 slots preserve the top GPU-ranked starts and their GPU translations.
        for i in 0..<32 {
            XCTAssertEqual(pool[i].columns.3, gpuRanked[i].pose.columns.3)
        }
        // Slots 32..<64 come from the complementary grid at the primary seed.
        for i in 32..<64 {
            XCTAssertEqual(pool[i].columns.3.x, seed.x, accuracy: 1e-6)
            XCTAssertEqual(pool[i].columns.3.y, seed.y, accuracy: 1e-6)
            XCTAssertEqual(pool[i].columns.3.z, seed.z, accuracy: 1e-6)
        }
        // Every pair in the pool is distinct under the exact 18° / 0.30 * radius rule.
        for i in 0..<pool.count {
            for j in 0..<i {
                let duplicate = simd_distance(pool[i].columns.3, pool[j].columns.3) < radius * 0.30
                    && FoundationPoseEngine.rotationCosineForTests(pool[i], pool[j])
                        > cos(18 * Float.pi / 180)
                XCTAssertFalse(duplicate, "duplicate pool poses \(i) and \(j)")
            }
        }
    }

    func testCompactFullPosePoolFillsDedupGapsAndIncludesPriors() {
        let radius: Float = 0.10
        let seed = SIMD3<Float>(0.02, -0.01, 0.55)
        let prior = simd_float3x3(simd_quatf(
            angle: 0.7, axis: simd_normalize(SIMD3<Float>(0.3, 0.4, 1))
        ))
        // Duplicate-heavy GPU ranking plus non-finite entries must still leave a full
        // 64-pose pool after complement dedup/fill.
        let duplicate = pose(rotationDegrees: 0, translation: SIMD3(0, 0, 0.5))
        var bad = duplicate
        bad.columns.3.y = .nan
        let ranked: [(pose: simd_float4x4, rank: Float)] = [
            (duplicate, 5), (duplicate, 4), (bad, 3), (duplicate, 2), (duplicate, 1),
        ]
        let pool = FoundationPoseEngine.compactFullPosePool(
            gpuRanked: ranked,
            seed: seed,
            gravityUpInCvCam: SIMD3(0, 0, -1),
            priorRotations: [prior],
            meshRadius: radius
        )
        XCTAssertEqual(pool.count, 64)
        XCTAssertEqual(pool.filter { simd_distance($0.columns.3, duplicate.columns.3) < 1e-6 }.count, 1)

        // Without GPU starts, the first complementary pose is the untwisted DINOv2 prior
        // at the primary seed, so prior guidance survives the dedup fill.
        let complementOnly = FoundationPoseEngine.compactFullPosePool(
            gpuRanked: [],
            seed: seed,
            gravityUpInCvCam: SIMD3(0, 0, -1),
            priorRotations: [prior],
            meshRadius: radius
        )
        XCTAssertEqual(complementOnly.count, 64)
        XCTAssertGreaterThan(
            FoundationPoseEngine.rotationCosineForTests(complementOnly[0], atSeed(prior, seed: seed)),
            cos(1 * Float.pi / 180)
        )
        XCTAssertEqual(complementOnly[0].columns.3.z, seed.z, accuracy: 1e-6)
    }

    private func atSeed(_ rotation: simd_float3x3, seed: SIMD3<Float>) -> simd_float4x4 {
        simd_float4x4(columns: (
            SIMD4<Float>(rotation.columns.0, 0),
            SIMD4<Float>(rotation.columns.1, 0),
            SIMD4<Float>(rotation.columns.2, 0),
            SIMD4<Float>(seed, 1)
        ))
    }

    // MARK: - Dense Full grid trimming

    func testEvenlySubsampleKeepsUniformGlobalCoverage() {
        let values = Array(0..<107)
        let trimmed = FoundationPoseEngine.evenlySubsample(values, limit: 96)
        XCTAssertEqual(trimmed.count, 96)
        XCTAssertEqual(trimmed.first, 0)
        XCTAssertEqual(trimmed.last, 105)
        XCTAssertEqual(trimmed, trimmed.sorted())
        // Uniformly spread gaps: no region loses more than one entry relative to any other.
        let gaps = zip(trimmed.dropFirst(), trimmed).map { $0 - $1 }
        XCTAssertLessThanOrEqual(gaps.max() ?? 0, 2)
        XCTAssertGreaterThanOrEqual(gaps.min() ?? 0, 1)
        // Smaller inputs pass through untouched; invalid limits stay empty.
        XCTAssertEqual(FoundationPoseEngine.evenlySubsample(Array(0..<20), limit: 96), Array(0..<20))
        XCTAssertTrue(FoundationPoseEngine.evenlySubsample(values, limit: 0).isEmpty)
        XCTAssertTrue(FoundationPoseEngine.evenlySubsample(values, limit: -1).isEmpty)
        XCTAssertEqual(FoundationPoseEngine.escalatedFullPoseLimit, 96)
    }
}

private extension FoundationPoseEngine {
    /// Test-only access to the internal rotation cosine used by the dedup helpers.
    static func rotationCosineForTests(_ a: simd_float4x4, _ b: simd_float4x4) -> Float {
        let relative = b.transpose * a
        let trace = relative[0][0] + relative[1][1] + relative[2][2]
        return (trace - 1) * 0.5
    }
}
