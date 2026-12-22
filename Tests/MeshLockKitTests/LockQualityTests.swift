import simd
import XCTest
@testable import MeshLockKit

final class LockQualityTests: XCTestCase {
    private func metrics(
        score: Float = 2.0, dino: Float = 0.3,
        inlier: Float = 0.8, violation: Float = 0.03,
        edge: Float = 0.4, validDepth: Float = 0.9,
        distance: Float = 0.5, agreement: Int? = nil,
        burstAccepted: Int = 0, burstTotal: Int = 0, burstJitter: Float = 0
    ) -> LockQualityMetrics {
        LockQualityMetrics(
            scoreNetLogit: score, dinoPeakScore: dino,
            visibleInlierFraction: inlier, freeSpaceViolationFraction: violation,
            visibleEdgeScore: edge, validDepthFraction: validDepth,
            distanceMeters: distance, agreeingHypotheses: agreement,
            burstAcceptedFrames: burstAccepted, burstTotalFrames: burstTotal,
            burstMaxJitterMm: burstJitter
        )
    }

    func testCleanLockIsTrackerReady() {
        XCTAssertEqual(metrics().evaluateGrade(), .trackerReady)
    }

    func testSevereFreeSpaceViolationIsRejected() {
        XCTAssertEqual(metrics(violation: 0.50).evaluateGrade(), .rejected)
    }

    func testNearZeroSurfaceSupportWithNegativeScoreIsRejected() {
        XCTAssertEqual(metrics(score: -1.0, inlier: 0.05).evaluateGrade(), .rejected)
    }

    func testModerateViolationIsMarginal() {
        // Above the ready violation bound (0.16) but below hard reject (0.32).
        XCTAssertEqual(metrics(violation: 0.22).evaluateGrade(), .marginal)
    }

    func testWeakEdgesAndInliersAreMarginal() {
        XCTAssertEqual(metrics(inlier: 0.85, edge: 0.05).evaluateGrade(), .marginal)
        XCTAssertEqual(metrics(inlier: 0.52, edge: 0.25).evaluateGrade(), .marginal)
    }

    func testFinalistsMustAgreeInBothTranslationAndRotation() {
        var winner = matrix_identity_float4x4
        winner.columns.3.z = 0.5
        var nearby = winner
        nearby.columns.3.x = 0.014
        var distant = winner
        distant.columns.3.x = 0.016
        var flipped = winner
        flipped.columns.0.x = -1
        flipped.columns.1.y = -1
        let support = FoundationPoseEngine.supportCount(for: winner, among: [winner, nearby, distant, flipped])
        XCTAssertEqual(support, 2)
        XCTAssertEqual(metrics(agreement: support).evaluateGrade(), .marginal)
        XCTAssertEqual(metrics(agreement: 3).evaluateGrade(), .trackerReady)
    }

    func testDistantLiDARRelaxation() {
        // At 0.5 m, violation 0.20 exceeds the ready bound 0.16 -> marginal.
        XCTAssertEqual(metrics(inlier: 0.50, violation: 0.20, distance: 0.5).evaluateGrade(), .marginal)
        // At 1.2 m the bound relaxes to 0.24 and min inlier to 0.48 -> tracker ready.
        XCTAssertEqual(metrics(inlier: 0.50, violation: 0.20, distance: 1.2).evaluateGrade(), .trackerReady)
        // Distant hard-reject bound also relaxes (0.40): 0.36 is marginal, not rejected.
        XCTAssertEqual(metrics(violation: 0.36, distance: 1.2).evaluateGrade(), .marginal)
        XCTAssertEqual(metrics(violation: 0.36, distance: 0.5).evaluateGrade(), .rejected)
    }

    func testSparseDepthCannotAuthorizeHandoff() {
        for fraction: Float in [0, 0.05, 0.149, .nan] {
            XCTAssertEqual(metrics(validDepth: fraction).evaluateGrade(), .marginal)
        }
        XCTAssertEqual(metrics(validDepth: 0.15).evaluateGrade(), .trackerReady)
    }

    func testBurstInstabilityDowngradesToMarginal() {
        let unstable = metrics(burstAccepted: 0, burstTotal: 3, burstJitter: 0)
        XCTAssertEqual(unstable.evaluateGrade(), .marginal)
        let stable = metrics(burstAccepted: 3, burstTotal: 3, burstJitter: 4)
        XCTAssertEqual(stable.evaluateGrade(), .trackerReady)
        let jittery = metrics(burstAccepted: 3, burstTotal: 3, burstJitter: 40)
        XCTAssertEqual(jittery.evaluateGrade(), .marginal)
    }

    func testCompactSummaryFormat() {
        let base = metrics(inlier: 0.82, violation: 0.03, edge: 0.41).compactSummary
        XCTAssertEqual(base, "inl 82% · viol 3% · edge 0.41")
        let withConsensus = metrics(inlier: 0.82, violation: 0.03, edge: 0.41, agreement: 6).compactSummary
        XCTAssertEqual(withConsensus, "inl 82% · viol 3% · edge 0.41 · fit 6")
    }

    func testGradeRawValues() {
        XCTAssertEqual(LockConfidenceGrade.trackerReady.rawValue, "Tracker Ready")
        XCTAssertEqual(LockConfidenceGrade.marginal.rawValue, "Check Fit")
        XCTAssertEqual(LockConfidenceGrade.rejected.rawValue, "Low Conf")
    }

    func testEscalationComparisonUsesPhysicsNotCrossBatchLogitBias() {
        // Simulates a failed Fast pass with a high positive ScoreCross mismatch logit (+44)
        // vs an accurate Full pass whose self-competing batch logit is negative (-50).
        let badFast = metrics(score: 44.3, inlier: 0.05, violation: 0.12, edge: 0.04, agreement: 1)
        let goodFull = metrics(score: -50.2, inlier: 0.81, violation: 0.12, edge: 0.08, agreement: 4)
        XCTAssertTrue(MeshLockAligner.isBetterCandidate(goodFull, than: badFast))
        XCTAssertFalse(MeshLockAligner.isBetterCandidate(badFast, than: goodFull))

        // Higher LockConfidenceGrade always wins.
        let marginal = metrics(score: -60.0, inlier: 0.85, violation: 0.05, edge: 0.09, agreement: 6)
        let ready = metrics(score: -25.0, inlier: 0.78, violation: 0.10, edge: 0.16, agreement: 4)
        XCTAssertTrue(MeshLockAligner.isBetterCandidate(ready, than: marginal))
    }

    func testEscalatedHandoffGuardRejectsBorderlineFlatMatches() {
        // Wrong-CAD flat-slab scrape (61% inliers, weak 0.14 edge at close range) must not promote.
        let borderlineFlat = metrics(score: 34.0, inlier: 0.61, violation: 0.0, edge: 0.14, distance: 0.25, agreement: 7)
        XCTAssertFalse(MeshLockAligner.passesEscalatedHandoffConfidence(borderlineFlat))

        // Strong surface support or crisp silhouette edges pass promotion.
        let strongSurface = metrics(score: -28.0, inlier: 0.79, violation: 0.10, edge: 0.14, distance: 0.45, agreement: 4)
        let strongEdge = metrics(score: -20.0, inlier: 0.62, violation: 0.08, edge: 0.24, distance: 0.45, agreement: 4)
        let farGood = metrics(score: -22.0, inlier: 0.60, violation: 0.14, edge: 0.14, distance: 0.95, agreement: 4)
        XCTAssertTrue(MeshLockAligner.passesEscalatedHandoffConfidence(strongSurface))
        XCTAssertTrue(MeshLockAligner.passesEscalatedHandoffConfidence(strongEdge))
        XCTAssertTrue(MeshLockAligner.passesEscalatedHandoffConfidence(farGood))
    }

    func testPrecisionNeuralGateRejectsOODPositiveLogits() {
        XCTAssertTrue(FoundationPoseEngine.passesPrecisionNeuralGate(-42.0))
        XCTAssertTrue(FoundationPoseEngine.passesPrecisionNeuralGate(6.0))
        XCTAssertFalse(FoundationPoseEngine.passesPrecisionNeuralGate(11.7))
        XCTAssertFalse(FoundationPoseEngine.passesPrecisionNeuralGate(17.6))
        XCTAssertFalse(FoundationPoseEngine.passesPrecisionNeuralGate(.nan))
        XCTAssertFalse(FoundationPoseEngine.passesPrecisionNeuralGate(.infinity))
    }

    func testPrecisionFuseStrongEdgeAndCoverageBeatCompactHighInlierPose() {
        // A compact sideways pose tucked inside the object has higher LiDAR inliers and
        // lower free-space violation but weak RGB silhouette edge and poor foreground
        // coverage. The true full-silhouette pose has stronger edge/coverage and a better
        // in-batch ScoreNet logit. The old aggressive edgeCap (0.20) + depth overweighting
        // selected the compact pose; the balanced precision fusion must not.
        let compactWrong = RerankComponents(
            depthScore: 0.72, edgeScore: 0.155, inlierFraction: 0.84,
            violationFraction: 0.035, validFraction: 0.97, tz: 0.55,
            foregroundCoverage: 0.35
        )
        let fullSilhouette = RerankComponents(
            depthScore: 0.39, edgeScore: 0.325, inlierFraction: 0.59,
            violationFraction: 0.12, validFraction: 0.92, tz: 0.55,
            foregroundCoverage: 0.85
        )
        let oldBiased = FoundationPoseEngine.precisionFuse(
            logits: [-6.8, -6.6],
            comps: [compactWrong, fullSilhouette],
            logitFloorStd: 0.25,
            depthWeight: 1.05,
            edgeWeight: 0.35,
            edgeCap: 0.20,
            coverageWeight: 0
        )
        XCTAssertGreaterThan(oldBiased[0], oldBiased[1])

        let balanced = FoundationPoseEngine.precisionFuse(
            logits: [-6.8, -6.6],
            comps: [compactWrong, fullSilhouette]
        )
        XCTAssertGreaterThan(balanced[1], balanced[0])
    }

    func testPrecisionBasinProbeRejectsWeakEdgeAndLowScorePoses() {
        let compactWrong = RerankComponents(
            depthScore: 0.73, edgeScore: 0.165, inlierFraction: 0.82,
            violationFraction: 0.023, validFraction: 0.98, tz: 0.5,
            foregroundCoverage: 0.45
        )
        // Stable local basin around a low-edge compact pose must not be promoted to consensus.
        XCTAssertFalse(FoundationPoseEngine.passesPrecisionBasinProbe(score: -10.38, comp: compactWrong))
        XCTAssertFalse(FoundationPoseEngine.passesPrecisionBasinProbe(score: -2.19, comp: compactWrong))

        let fullSilhouette = RerankComponents(
            depthScore: 0.60, edgeScore: 0.30, inlierFraction: 0.72,
            violationFraction: 0.08, validFraction: 0.90, tz: 0.5,
            foregroundCoverage: 0.75
        )
        XCTAssertTrue(FoundationPoseEngine.passesPrecisionBasinProbe(score: -8.0, comp: fullSilhouette))

        // A deeply negative in-batch neural match can still probe with moderate edge support,
        // but not with low coverage or mediocre ScoreNet confidence.
        var deepMatch = fullSilhouette
        deepMatch.edgeScore = 0.17
        XCTAssertTrue(FoundationPoseEngine.passesPrecisionBasinProbe(score: -18.0, comp: deepMatch))
        XCTAssertFalse(FoundationPoseEngine.passesPrecisionBasinProbe(score: -5.0, comp: deepMatch))

        var lowCoverage = fullSilhouette
        lowCoverage.foregroundCoverage = 0.15
        XCTAssertFalse(FoundationPoseEngine.passesPrecisionBasinProbe(score: -8.0, comp: lowCoverage))
    }

    func testBorderlineViolationHonorsStrongEvidenceAndHardRejection() {
        // Near-identical full-silhouette pose 0.05% over the ready violation bound:
        // strong RGB edge + inlier support + consensus must not be downgraded below a
        // worse-edge pose with slightly lower violation.
        XCTAssertEqual(
            metrics(score: -19.14, inlier: 0.647, violation: 0.1605, edge: 0.251, agreement: 8).evaluateGrade(),
            .trackerReady
        )
        XCTAssertEqual(
            metrics(score: -19.58, inlier: 0.650, violation: 0.150, edge: 0.242, agreement: 6).evaluateGrade(),
            .trackerReady
        )

        // The trade-off is tightly bounded and only applies with all independent evidence.
        XCTAssertEqual(metrics(score: -20, inlier: 0.70, violation: 0.175, edge: 0.30, agreement: 6).evaluateGrade(), .marginal)
        XCTAssertEqual(metrics(score: -20, inlier: 0.70, violation: 0.165, edge: 0.18, agreement: 6).evaluateGrade(), .marginal)
        XCTAssertEqual(metrics(score: -20, inlier: 0.55, violation: 0.165, edge: 0.30, agreement: 6).evaluateGrade(), .marginal)
        XCTAssertEqual(metrics(score: -20, inlier: 0.70, violation: 0.165, edge: 0.30, agreement: 2).evaluateGrade(), .marginal)
        XCTAssertEqual(metrics(score: -20, inlier: 0.70, violation: 0.165, edge: 0.30, agreement: nil).evaluateGrade(), .marginal)
        // Out-of-distribution positive ScoreNet logits never use the borderline allowance.
        XCTAssertEqual(metrics(score: 25.0, inlier: 0.70, violation: 0.165, edge: 0.30, agreement: 6).evaluateGrade(), .marginal)

        // Hard safety gates are unchanged.
        XCTAssertEqual(metrics(score: -20, inlier: 0.90, violation: 0.50, edge: 0.40, agreement: 8).evaluateGrade(), .rejected)
        XCTAssertEqual(metrics(score: -20, inlier: 0.10, violation: 0.165, edge: 0.30, agreement: 6).evaluateGrade(), .rejected)
    }

    func testSilhouetteErosionFallbackNeverHidesThinGeometryViolations() {
        let full = MetalCropRenderer.RerankViolationCounts(
            rawValid: 1000, rawViolation: 300,
            inner1Valid: 800, inner1Violation: 120,
            inner2Valid: 600, inner2Violation: 30
        )
        // Radius 2 uses the interior counts when the interior sample is large enough.
        XCTAssertEqual(
            MetalCropRenderer.erodedViolationFraction(full, primaryRadius: 2), 0.05, accuracy: 1e-6
        )
        // Radius 1 uses the 1-px counts.
        XCTAssertEqual(
            MetalCropRenderer.erodedViolationFraction(full, primaryRadius: 1), 0.15, accuracy: 1e-6
        )

        // Thin geometry: radius-2 interior < max(24, rawValid / 4) -> fall back to 1 px.
        let thin = MetalCropRenderer.RerankViolationCounts(
            rawValid: 1000, rawViolation: 500,
            inner1Valid: 700, inner1Violation: 140,
            inner2Valid: 200, inner2Violation: 0
        )
        XCTAssertEqual(
            MetalCropRenderer.erodedViolationFraction(thin, primaryRadius: 2), 0.20, accuracy: 1e-6
        )

        // Ultra-thin / grazing: both eroded samples too small -> raw count is preserved.
        let wire = MetalCropRenderer.RerankViolationCounts(
            rawValid: 80, rawViolation: 80,
            inner1Valid: 20, inner1Violation: 0,
            inner2Valid: 4, inner2Violation: 0
        )
        XCTAssertEqual(
            MetalCropRenderer.erodedViolationFraction(wire, primaryRadius: 2), 1.0, accuracy: 1e-6
        )

        // A primary radius chosen from the LiDAR texel footprint stays within 1...2 px.
        XCTAssertEqual(
            MetalCropRenderer.erosionRadiusPx(
                outSize: 160, cropWidth: 900, cropHeight: 900,
                obsWidth: 1920, obsHeight: 1440, depthWidth: 256, depthHeight: 192
            ), 2
        )
        XCTAssertEqual(
            MetalCropRenderer.erosionRadiusPx(
                outSize: 160, cropWidth: 1600, cropHeight: 1600,
                obsWidth: 1920, obsHeight: 1440, depthWidth: 256, depthHeight: 192
            ), 1
        )
    }

    func testTrackerHandoffPayloadMakeIfReadyRespectsGradeOverride() {
        let readyQuality = metrics(score: -20.0, inlier: 0.80, violation: 0.05, edge: 0.30, agreement: 3)
        XCTAssertEqual(readyQuality.evaluateGrade(), .trackerReady)
        let cvPose = SilhouetteEdgePolish.makePose(
            rotation: matrix_identity_float3x3, translation: SIMD3(0, 0, 0.5)
        )
        let worldFromCam = SilhouetteEdgePolish.makePose(
            rotation: matrix_identity_float3x3, translation: SIMD3(0.1, 0.2, 0.3)
        )
        let intrinsics = simd_float3x3(diagonal: SIMD3<Float>(500, 500, 1))

        func makeAlignment(gradeOverride: LockConfidenceGrade?) -> AlignmentResult {
            AlignmentResult(
                cvCamFromCAD: cvPose,
                bestScore: readyQuality.scoreNetLogit,
                dinoPeakScore: readyQuality.dinoPeakScore,
                quality: readyQuality,
                hypothesesEvaluated: 16,
                seedCount: 1,
                priorCount: 0,
                isPartialOrClipped: false,
                elapsedMs: 1.0,
                gradeOverride: gradeOverride
            )
        }

        let ready = makeAlignment(gradeOverride: nil)
        XCTAssertEqual(ready.grade, .trackerReady)
        let payload = TrackerHandoffPayload.makeIfReady(
            from: ready,
            modelID: "part-9627559",
            arkitWorldFromCam: worldFromCam,
            intrinsics: intrinsics,
            timestamp: 12.5
        )
        XCTAssertNotNil(payload)
        XCTAssertEqual(payload?.modelID, "part-9627559")
        XCTAssertEqual(payload?.grade, .trackerReady)
        XCTAssertEqual(payload?.timestamp, 12.5)
        XCTAssertEqual(payload?.quality, readyQuality)
        let expectedWorld = PoseMath.arkitWorldFromCAD(
            arkitWorldFromCam: worldFromCam, cvCamFromCAD: cvPose
        )
        for col in 0..<4 {
            for row in 0..<4 {
                XCTAssertEqual(payload?.arkitWorldFromCAD[col][row], expectedWorld[col][row])
                XCTAssertEqual(payload?.cvCamFromCAD[col][row], cvPose[col][row])
            }
        }
        for col in 0..<3 {
            for row in 0..<3 {
                XCTAssertEqual(payload?.intrinsics[col][row], intrinsics[col][row])
            }
        }

        // Explicit gradeOverride vetoes must never emit a payload even though raw
        // quality metrics alone evaluate to `.trackerReady`.
        for override: LockConfidenceGrade in [.marginal, .rejected] {
            let vetoed = makeAlignment(gradeOverride: override)
            XCTAssertEqual(vetoed.quality.evaluateGrade(), .trackerReady)
            XCTAssertEqual(vetoed.grade, override)
            XCTAssertNil(TrackerHandoffPayload.makeIfReady(
                from: vetoed,
                modelID: "part-9627559",
                arkitWorldFromCam: worldFromCam,
                intrinsics: intrinsics,
                timestamp: 12.5
            ))
        }
    }

    func testErodedMetricsStillRejectOODFloatingAndBuriedPoses() {
        // Compact/wrong pose with eroded violation but honest low inlier support must stay withheld.
        XCTAssertEqual(
            metrics(score: -4.0, inlier: 0.55, violation: 0.09, edge: 0.30, agreement: 8).evaluateGrade(),
            .marginal
        )
        // OOD positive ScoreNet logits cannot use borderline slack even with clean eroded metrics.
        XCTAssertEqual(
            metrics(score: 24.0, inlier: 0.72, violation: 0.165, edge: 0.30, agreement: 8).evaluateGrade(),
            .marginal
        )
        // Buried pose with almost no visible surface support is rejected.
        XCTAssertEqual(
            metrics(score: -5.0, inlier: 0.05, violation: 0.12, edge: 0.20, validDepth: 0.8, agreement: 2).evaluateGrade(),
            .rejected
        )
        // Floating pose with broad interior empty space remains rejected.
        XCTAssertEqual(
            metrics(score: -20.0, inlier: 0.75, violation: 0.36, edge: 0.35, agreement: 8).evaluateGrade(),
            .rejected
        )
        // Thin valid-depth support cannot authorize handoff.
        XCTAssertEqual(
            metrics(score: -20.0, inlier: 0.80, violation: 0.02, edge: 0.30, validDepth: 0.10, agreement: 8).evaluateGrade(),
            .marginal
        )
    }

    func testDiagnosticReasonsEmitExpectedPrefixTokensPerGateAndEmptyWhenReady() {
        // Ready locks (including borderline-violation ready) emit no diagnostic reasons.
        let cleanReady = metrics(agreement: 5, burstAccepted: 3, burstTotal: 3, burstJitter: 2.0)
        XCTAssertEqual(cleanReady.evaluateGrade(), .trackerReady)
        XCTAssertTrue(cleanReady.diagnosticReasons.isEmpty)

        let borderlineReady = metrics(
            score: -19.14, inlier: 0.647, violation: 0.1605, edge: 0.251, agreement: 8
        )
        XCTAssertEqual(borderlineReady.evaluateGrade(), .trackerReady)
        XCTAssertTrue(borderlineReady.diagnosticReasons.isEmpty)

        // Each failing gate emits its documented prefix token.
        let validDepthReasons = metrics(validDepth: 0.10).diagnosticReasons
        XCTAssertEqual(validDepthReasons.count, 1)
        XCTAssertTrue(validDepthReasons[0].hasPrefix("valid_depth "))

        let violRejectReasons = metrics(violation: 0.40).diagnosticReasons
        XCTAssertEqual(violRejectReasons.count, 1)
        XCTAssertTrue(violRejectReasons[0].hasPrefix("viol "))
        XCTAssertTrue(violRejectReasons[0].contains("(reject)"))

        let violMarginalReasons = metrics(violation: 0.22).diagnosticReasons
        XCTAssertEqual(violMarginalReasons.count, 1)
        XCTAssertTrue(violMarginalReasons[0].hasPrefix("viol "))
        XCTAssertFalse(violMarginalReasons[0].contains("(reject)"))

        let inlierReasons = metrics(inlier: 0.45).diagnosticReasons
        XCTAssertEqual(inlierReasons.count, 1)
        XCTAssertTrue(inlierReasons[0].hasPrefix("inlier "))

        let edgeReasons = metrics(edge: 0.05).diagnosticReasons
        XCTAssertEqual(edgeReasons.count, 1)
        XCTAssertTrue(edgeReasons[0].hasPrefix("edge "))

        let fitReasons = metrics(agreement: 2).diagnosticReasons
        XCTAssertEqual(fitReasons.count, 1)
        XCTAssertTrue(fitReasons[0].hasPrefix("fit "))

        let burstReasons = metrics(burstAccepted: 1, burstTotal: 3, burstJitter: 20.0).diagnosticReasons
        XCTAssertEqual(burstReasons.count, 1)
        XCTAssertTrue(burstReasons[0].hasPrefix("burst "))
    }

    func testWrongCADAndCatastrophicMismatchProfilesAreRejected() {
        // Unconditional low-inlier reject (< 0.16) even when ScoreNet logit is non-negative / OOD.
        XCTAssertEqual(
            metrics(score: 1.0, inlier: 0.05, violation: 0.02, edge: 0.40, agreement: 4).evaluateGrade(),
            .rejected
        )
        XCTAssertEqual(
            metrics(score: 12.0, inlier: 0.01, violation: 0.07, edge: 0.05, distance: 1.91, agreement: 1).evaluateGrade(),
            .rejected
        )

        // Empirical wrong-CAD false-positive profiles from SyntheticRepro Suite 2 must all reject.
        let wrongCADCases: [LockQualityMetrics] = [
            metrics(score: 45.56, inlier: 0.24, violation: 0.07, edge: 0.07, distance: 0.50, agreement: 1),
            metrics(score: 38.81, inlier: 0.25, violation: 0.06, edge: 0.06, distance: 0.50, agreement: 1),
            metrics(score: 43.69, inlier: 0.33, violation: 0.09, edge: 0.04, distance: 0.75, agreement: 1),
            metrics(score: 37.97, inlier: 0.24, violation: 0.03, edge: 0.03, distance: 0.75, agreement: 1),
            metrics(score: 40.62, inlier: 0.28, violation: 0.02, edge: 0.14, distance: 0.60, agreement: 1),
            metrics(score: 2.53, inlier: 0.44, violation: 0.02, edge: 0.20, distance: 0.60, agreement: 3),
            metrics(score: 8.45, inlier: 0.23, violation: 0.02, edge: 0.11, distance: 0.60, agreement: 1),
        ]
        for wrong in wrongCADCases {
            XCTAssertEqual(wrong.evaluateGrade(), .rejected, "Expected .rejected for \(wrong.compactSummary), logit=\(wrong.scoreNetLogit)")
            XCTAssertTrue(
                wrong.diagnosticReasons.contains(where: { $0.contains("(reject)") }),
                "Expected rejection diagnostic tag for \(wrong.compactSummary), got \(wrong.diagnosticReasons)"
            )
        }

        // OOD positive ScoreNet logit (> 6.0) + failed Ready physics (beyond borderline slack) rejects.
        XCTAssertEqual(
            metrics(score: 15.0, inlier: 0.50, violation: 0.05, edge: 0.30, agreement: 4).evaluateGrade(),
            .rejected
        )
        XCTAssertEqual(
            metrics(score: 15.0, inlier: 0.75, violation: 0.18, edge: 0.30, agreement: 4).evaluateGrade(),
            .rejected
        )
        XCTAssertEqual(
            metrics(score: 15.0, inlier: 0.75, violation: 0.05, edge: 0.10, agreement: 4).evaluateGrade(),
            .rejected
        )

        // Multi-cue weak geometry rejects even with negative logit.
        XCTAssertEqual(
            metrics(score: -5.0, inlier: 0.30, violation: 0.05, edge: 0.08, agreement: 4).evaluateGrade(),
            .rejected
        )
        XCTAssertEqual(
            metrics(score: -5.0, inlier: 0.30, violation: 0.22, edge: 0.25, agreement: 4).evaluateGrade(),
            .rejected
        )

        // Zero-consensus weak fit rejects when finalist agreement <= 1.
        XCTAssertEqual(
            metrics(score: -5.0, inlier: 0.42, violation: 0.05, edge: 0.11, agreement: 1).evaluateGrade(),
            .rejected
        )
        // Same metrics with strong consensus stay marginal (not rejected).
        XCTAssertEqual(
            metrics(score: -5.0, inlier: 0.42, violation: 0.05, edge: 0.11, agreement: 4).evaluateGrade(),
            .marginal
        )

        // Real iPad Pro sessions and legitimate distant Check Fit poses suffer zero regressions.
        let ipad01 = metrics(score: -39.0, inlier: 0.80, violation: 0.06, edge: 0.22, distance: 0.55, agreement: 8)
        let ipad02 = metrics(score: -12.66, inlier: 0.654, violation: 0.07, edge: 0.284, distance: 0.65, agreement: 4)
        XCTAssertEqual(ipad01.evaluateGrade(), .trackerReady)
        XCTAssertTrue(ipad01.diagnosticReasons.isEmpty)
        XCTAssertEqual(ipad02.evaluateGrade(), .trackerReady)
        XCTAssertTrue(ipad02.diagnosticReasons.isEmpty)

        let distantPartialFit = metrics(score: -20.0, inlier: 0.40, violation: 0.20, edge: 0.22, distance: 2.39, agreement: 4)
        XCTAssertEqual(distantPartialFit.evaluateGrade(), .marginal)
    }

    func testCatastrophicMismatchRejectsEvenWithSparseDepth() {
        // Real Phase-1 wrong-CAD leak: Buggy scene vs Rover CAD had validDepth 0.10,
        // inlier 0.053, violation 0.291 and previously graded Check Fit instead of rejected.
        let sparseWrongCAD = metrics(
            score: 41.8, inlier: 0.053, violation: 0.291, edge: 0.213,
            validDepth: 0.10, distance: 1.34, agreement: 1
        )
        XCTAssertEqual(sparseWrongCAD.evaluateGrade(), .rejected)
        XCTAssertTrue(sparseWrongCAD.diagnosticReasons.contains { $0.contains("(reject)") })

        // Severe free-space violation with sparse depth also rejects.
        let sparseFloating = metrics(
            score: -10.0, inlier: 0.70, violation: 0.50, edge: 0.30,
            validDepth: 0.10, distance: 0.80, agreement: 4
        )
        XCTAssertEqual(sparseFloating.evaluateGrade(), .rejected)
        XCTAssertTrue(sparseFloating.diagnosticReasons.contains { $0.contains("(reject)") })

        // Truly absent depth (< 0.05) remains marginal rather than claiming physical rejection.
        let absentDepth = metrics(
            score: -10.0, inlier: 0.05, violation: 0.50, edge: 0.30,
            validDepth: 0.04, distance: 0.80, agreement: 4
        )
        XCTAssertEqual(absentDepth.evaluateGrade(), .marginal)
        XCTAssertFalse(absentDepth.diagnosticReasons.contains { $0.contains("(reject)") })
        // The existing sparse-depth contract for otherwise clean metrics is unchanged.
        XCTAssertEqual(metrics(inlier: 0.80, violation: 0.03, validDepth: 0.10).evaluateGrade(), .marginal)
    }
}
