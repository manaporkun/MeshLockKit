import CoreVideo
import Metal
import simd
import XCTest
@testable import MeshLockKit

final class MultiViewAlignmentTests: XCTestCase {
    // MARK: - Helpers

    private func rotationExp(_ w: SIMD3<Float>) -> simd_float3x3 {
        PoseMath.so3ExpMap(w)
    }

    private func makePose(rotation: simd_float3x3, translation: SIMD3<Float>) -> simd_float4x4 {
        SilhouetteEdgePolish.makePose(rotation: rotation, translation: translation)
    }

    private func dummyFrame() -> RGBDInputFrame {
        var rgb: CVPixelBuffer?
        var depth: CVPixelBuffer?
        CVPixelBufferCreate(nil, 4, 4, kCVPixelFormatType_420YpCbCr8BiPlanarFullRange, nil, &rgb)
        CVPixelBufferCreate(nil, 4, 4, kCVPixelFormatType_DepthFloat32, nil, &depth)
        return RGBDInputFrame(
            rgbBuffer: rgb!, depthBuffer: depth!,
            intrinsics: simd_float3x3(diagonal: SIMD3<Float>(1, 1, 1)),
            gravityUpInCvCam: SIMD3<Float>(0, -1, 0),
            rotation90CW: 0,
            timestamp: 0
        )
    }

    private func positioned(_ worldFromCam: simd_float4x4) -> PositionedRGBDFrame {
        PositionedRGBDFrame(
            frame: dummyFrame(), arkitWorldFromCam: worldFromCam, timestamp: 0
        )
    }

    private func metrics(
        score: Float = -20,
        inlier: Float = 0.80,
        violation: Float = 0.05,
        edge: Float = 0.40,
        valid: Float = 0.90,
        distance: Float = 0.50,
        agreement: Int? = 3
    ) -> LockQualityMetrics {
        LockQualityMetrics(
            scoreNetLogit: score, dinoPeakScore: 0.3,
            visibleInlierFraction: inlier, freeSpaceViolationFraction: violation,
            visibleEdgeScore: edge, validDepthFraction: valid,
            distanceMeters: distance, agreeingHypotheses: agreement
        )
    }

    private func supporting(
        viewIndex: Int = 1,
        baseline: Float = 0.10,
        orbit: Float = 10,
        score: Float = -5,
        inlier: Float = 0.75,
        violation: Float = 0.05,
        edge: Float = 0.30,
        valid: Float = 0.55,
        distance: Float = 0.50
    ) -> MultiViewLogic.SupportingEvidence {
        MultiViewLogic.SupportingEvidence(
            viewIndex: viewIndex,
            baselineMetersFromRef: baseline,
            orbitDegreesFromRef: orbit,
            scoreNetLogit: score,
            visibleInlierFraction: inlier,
            freeSpaceViolationFraction: violation,
            visibleEdgeScore: edge,
            validDepthFraction: valid,
            distanceMeters: distance
        )
    }

    // MARK: - Exact multi-view geometry

    func testRelativeOpenCVCamTransformIdentity() throws {
        let worldFromCam0 = makePose(
            rotation: rotationExp(SIMD3<Float>(0.31, -0.42, 0.57)),
            translation: SIMD3<Float>(0.12, -0.24, 0.35)
        )
        let worldFromCamV = makePose(
            rotation: rotationExp(SIMD3<Float>(-0.25, 0.66, 0.14)),
            translation: SIMD3<Float>(-0.18, 0.09, 0.52)
        )
        let worldFromCAD = makePose(
            rotation: rotationExp(SIMD3<Float>(0.87, -0.19, 0.44)),
            translation: SIMD3<Float>(0.04, 0.15, 1.22)
        )
        let relative = MultiViewGeometry.relativeOpenCVCamTransform(
            referenceWorldFromCam: worldFromCam0,
            otherWorldFromCam: worldFromCamV
        )
        let cam0FromCAD = PoseMath.cvCamFromCAD(
            arkitWorldFromCam: worldFromCam0, arkitWorldFromCAD: worldFromCAD
        )
        let camVFromCAD = PoseMath.cvCamFromCAD(
            arkitWorldFromCam: worldFromCamV, arkitWorldFromCAD: worldFromCAD
        )
        let composed = relative * cam0FromCAD
        for column in 0..<4 {
            for row in 0..<4 {
                XCTAssertEqual(composed[column][row], camVFromCAD[column][row], accuracy: 1e-5)
            }
        }
        // Translation and orbit helpers use the ARKit world-from-camera poses.
        XCTAssertEqual(
            MultiViewGeometry.baselineMeters(worldFromCam0, worldFromCamV),
            simd_distance(worldFromCam0.columns.3, worldFromCamV.columns.3),
            accuracy: 1e-5
        )
        let orbit = MultiViewGeometry.orbitDegrees(worldFromCam0, worldFromCamV)
        XCTAssertGreaterThan(orbit, 0.01)
    }

    func testBaselineAndOrbitKnownValues() {
        let identity = matrix_identity_float4x4
        let shifted = makePose(rotation: matrix_identity_float3x3, translation: SIMD3(0.04, 0, 0))
        XCTAssertEqual(MultiViewGeometry.baselineMeters(identity, shifted), 0.04, accuracy: 1e-6)
        XCTAssertEqual(MultiViewGeometry.orbitDegrees(identity, shifted), 0, accuracy: 1e-4)

        let rotated = makePose(
            rotation: rotationExp(SIMD3<Float>(0, 5.0 * Float.pi / 180, 0)),
            translation: .zero
        )
        XCTAssertEqual(MultiViewGeometry.baselineMeters(identity, rotated), 0, accuracy: 1e-6)
        XCTAssertEqual(MultiViewGeometry.orbitDegrees(identity, rotated), 5.0, accuracy: 1e-3)
    }

    // MARK: - Exact adjoint normal-system transform

    func testTransformNormalSystemAdjointIdentitiesAndSolverEquivalence() throws {
        let rotation = rotationExp(SIMD3<Float>(0.42, -0.31, 0.58))
        // Exact Double SO(3) version of the Float rotation (Gram-Schmidt on columns).
        func normalized(_ v: [Double]) -> [Double] {
            let len = sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
            return v.map { $0 / len }
        }
        func dot3(_ a: [Double], _ b: [Double]) -> Double {
            a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
        }
        let col0 = normalized([Double(rotation.columns.0.x), Double(rotation.columns.0.y), Double(rotation.columns.0.z)])
        let raw1 = [Double(rotation.columns.1.x), Double(rotation.columns.1.y), Double(rotation.columns.1.z)]
        let proj = dot3(raw1, col0)
        let col1 = normalized([raw1[0] - proj * col0[0], raw1[1] - proj * col0[1], raw1[2] - proj * col0[2]])
        let col2Raw = [Double(rotation.columns.2.x), Double(rotation.columns.2.y), Double(rotation.columns.2.z)]
        var col2 = [
            col0[1] * col1[2] - col0[2] * col1[1],
            col0[2] * col1[0] - col0[0] * col1[2],
            col0[0] * col1[1] - col0[1] * col1[0],
        ]
        if dot3(col2, col2Raw) < 0 { col2 = col2.map { -$0 } }
        let r = (0..<3).map { row in [col0[row], col1[row], col2[row]] }
        // Build random-ish Full(6,6) via a deterministic residual Jacobian J (rows) and weights.
        var h = [Double](repeating: 0, count: 36)
        var b = [Double](repeating: 0, count: 6)
        for sample in 0..<80 {
            var jRow = [Double](repeating: 0, count: 6)
            for k in 0..<6 {
                jRow[k] = sin(Double((sample + 1) * (k + 2)) * 0.37 + 0.11 * Double(k))
            }
            let residual = cos(Double(sample) * 0.53)
            let weight = 0.5 + 0.5 * abs(sin(Double(sample) * 0.91))
            for i in 0..<6 {
                for j in 0..<6 {
                    h[i * 6 + j] += weight * jRow[i] * jRow[j]
                }
                b[i] += weight * jRow[i] * residual
            }
        }
        for i in 0..<6 { h[i * 6 + i] += 8.0 }
        let system = EdgeNormalSystem(
            h: h, b: b, weightSum: 12.5, inlierCount: 80,
            matchedCount: 76, weightedResidual: 3.25
        )
        let transformed = SilhouetteEdgePolish.transformNormalSystem(
            system, byRelativeRotation: rotation
        )
        XCTAssertEqual(transformed.weightSum, system.weightSum)
        XCTAssertEqual(transformed.inlierCount, system.inlierCount)
        XCTAssertEqual(transformed.matchedCount, system.matchedCount)
        XCTAssertEqual(transformed.weightedResidual, system.weightedResidual)

        // Build the 6x6 Q = blockdiag(R, R) in row-major Double.
        var q = [Double](repeating: 0, count: 36)
        for block in 0..<2 {
            for i in 0..<3 {
                for j in 0..<3 {
                    q[(block * 3 + i) * 6 + (block * 3 + j)] = r[i][j]
                }
            }
        }
        func matVec(_ m: [Double], _ v: [Double]) -> [Double] {
            var out = [Double](repeating: 0, count: 6)
            for i in 0..<6 {
                var sum = 0.0
                for j in 0..<6 { sum += m[i * 6 + j] * v[j] }
                out[i] = sum
            }
            return out
        }
        func dot(_ a: [Double], _ b: [Double]) -> Double {
            var sum = 0.0
            for i in 0..<a.count { sum += a[i] * b[i] }
            return sum
        }
        let x = [0.31, -0.22, 0.47, -0.18, 0.35, -0.29]
        let qx = matVec(q, x)
        let lhs = dot(x, matVec(transformed.h, x))
        let rhs = dot(qx, matVec(system.h, qx))
        XCTAssertEqual(lhs, rhs, accuracy: 1e-12)
        XCTAssertEqual(dot(transformed.b, x), dot(system.b, qx), accuracy: 1e-12)

        // solve(H_ref, b_ref) == Q^T * solve(H_v, b_v).
        let solvedV = try XCTUnwrap(SilhouetteEdgePolish.solveSymmetric6x6(system.h, system.b))
        let solvedRef = try XCTUnwrap(SilhouetteEdgePolish.solveSymmetric6x6(
            transformed.h, transformed.b
        ))
        var qTranspose = [Double](repeating: 0, count: 36)
        for i in 0..<6 {
            for j in 0..<6 { qTranspose[i * 6 + j] = q[j * 6 + i] }
        }
        let expected = matVec(qTranspose, solvedV)
        for i in 0..<6 {
            XCTAssertEqual(solvedRef[i], expected[i], accuracy: 1e-10)
        }
    }

    func testSumNormalSystemsAddsFieldsAndEmptyIsZero() {
        XCTAssertEqual(SilhouetteEdgePolish.sumNormalSystems([]).weightSum, 0)
        XCTAssertEqual(SilhouetteEdgePolish.sumNormalSystems([]).inlierCount, 0)
        var a = EdgeNormalSystem.empty
        a.h = (0..<36).map { Double($0) }
        a.b = [1, 0, -1, 2, 0, 3]
        a.weightSum = 2.5
        a.inlierCount = 10
        a.matchedCount = 12
        a.weightedResidual = 1.25
        var b = EdgeNormalSystem.empty
        b.h = (0..<36).map { Double(70 - $0) }
        b.b = [0, 2, 1, -2, 4, 0]
        b.weightSum = 1.5
        b.inlierCount = 5
        b.matchedCount = 6
        b.weightedResidual = 0.75
        let sum = SilhouetteEdgePolish.sumNormalSystems([a, b])
        XCTAssertEqual(sum.h[7], 7.0 + (70 - 7), accuracy: 1e-12)
        XCTAssertEqual(sum.b[1], 2.0, accuracy: 1e-12)
        XCTAssertEqual(sum.weightSum, 4.0, accuracy: 1e-12)
        XCTAssertEqual(sum.inlierCount, 15)
        XCTAssertEqual(sum.matchedCount, 18)
        XCTAssertEqual(sum.weightedResidual, 2.0, accuracy: 1e-12)
    }

    // MARK: - Selection and static-object guard

    func testBaselineSelectorSelectsWellSeparatedViewsAndRejectsInsufficientBaseline() {
        let ref = matrix_identity_float4x4
        let baselineView = makePose(
            rotation: matrix_identity_float3x3, translation: SIMD3(0.10, 0, 0)
        )
        let duplicate = matrix_identity_float4x4
        // A rotated + translated supporting view qualifies via real camera-center baseline.
        let orbitView = makePose(
            rotation: rotationExp(SIMD3<Float>(0, 10.0 * .pi / 180, 0)),
            translation: SIMD3(0, 0.08, 0)
        )
        let frames = [
            positioned(baselineView),
            positioned(duplicate),
            positioned(orbitView),
            positioned(ref),
        ]
        let selected = MultiViewLogic.selectSupportingViewIndices(
            frames: frames, minBaselineMeters: 0.04, minOrbitDegrees: 5, maxViews: 3
        )
        XCTAssertEqual(Set(selected), Set([0, 2]))
        XCTAssertEqual(selected.count, 2)

        // With maxViews 2 only the widest single parallax view is kept.
        let single = MultiViewLogic.selectSupportingViewIndices(
            frames: frames, minBaselineMeters: 0.04, minOrbitDegrees: 5, maxViews: 2
        )
        XCTAssertEqual(single.count, 1)
        XCTAssertTrue([0, 2].contains(single[0]))

        // All frames at the same pose: insufficient baseline.
        let same = (0..<4).map { _ in positioned(ref) }
        XCTAssertTrue(MultiViewLogic.selectSupportingViewIndices(
            frames: same, minBaselineMeters: 0.04, minOrbitDegrees: 5, maxViews: 3
        ).isEmpty)
    }

    func testZeroBaselineInPlaceRollIsRejectedBySelectionAndTrueParallaxHelper() {
        let ref = matrix_identity_float4x4
        // Pure in-place 15° camera roll: zero translation produces zero geometric parallax.
        let rollOnly = makePose(
            rotation: rotationExp(SIMD3<Float>(0, 15.0 * .pi / 180, 0)),
            translation: .zero
        )
        let frames = [positioned(rollOnly), positioned(ref)]
        XCTAssertTrue(MultiViewLogic.selectSupportingViewIndices(
            frames: frames, minBaselineMeters: 0.04, minOrbitDegrees: 5, maxViews: 3
        ).isEmpty)

        let target = SIMD3<Float>(0, 0, 0.5)
        XCTAssertEqual(
            MultiViewGeometry.viewingRayParallaxDegrees(
                camAWorldFromCam: ref,
                camBWorldFromCam: rollOnly,
                targetWorldPoint: target
            ),
            0,
            accuracy: 1e-5
        )
        XCTAssertFalse(MultiViewLogic.hasQualifiedParallax(
            camAWorldFromCam: ref,
            camBWorldFromCam: rollOnly,
            targetWorldPoint: target,
            minBaselineMeters: 0.04,
            minOrbitDegrees: 5
        ))

        // Lateral 8 cm at 0.5 m viewing distance gives atan(0.08 / 0.5) ≈ 9.09° of true ray parallax.
        let lateral = makePose(rotation: matrix_identity_float3x3, translation: SIMD3(0.08, 0, 0))
        let rayParallax = MultiViewGeometry.viewingRayParallaxDegrees(
            camAWorldFromCam: ref,
            camBWorldFromCam: lateral,
            targetWorldPoint: target
        )
        XCTAssertEqual(rayParallax, 9.09, accuracy: 0.05)
        XCTAssertTrue(MultiViewLogic.hasQualifiedParallax(
            camAWorldFromCam: ref,
            camBWorldFromCam: lateral,
            targetWorldPoint: target,
            minBaselineMeters: 0.04,
            minOrbitDegrees: 5
        ))
        // Non-trivial baseline below minBaseline can qualify only via true ray parallax.
        let smallLateral = makePose(rotation: matrix_identity_float3x3, translation: SIMD3(0.03, 0, 0))
        XCTAssertTrue(MultiViewLogic.hasQualifiedParallax(
            camAWorldFromCam: ref,
            camBWorldFromCam: smallLateral,
            targetWorldPoint: SIMD3<Float>(0, 0, 0.25),
            minBaselineMeters: 0.04,
            minOrbitDegrees: 5
        ))
    }

    func testStaticObjectGuardDropsOutliersAndRejectsMovedObject() {
        let refSeed = SIMD3<Float>(0, 0, 1.0)
        let staticResult = MultiViewLogic.evaluateStaticObjectGuard(
            referenceSeedWorld: refSeed,
            supportingViewIndices: [1, 2, 3],
            supportingSeedsWorld: [
                SIMD3<Float>(0, 0, 1.0),
                SIMD3<Float>(0.05, 0, 1.0),
                nil,
            ],
            toleranceMeters: 0.10
        )
        XCTAssertNil(staticResult.fallbackReason)
        XCTAssertEqual(staticResult.keptViewIndices, [1, 2])

        // One disagreeing view is dropped while the consistent view survives.
        let partial = MultiViewLogic.evaluateStaticObjectGuard(
            referenceSeedWorld: refSeed,
            supportingViewIndices: [1, 2],
            supportingSeedsWorld: [
                SIMD3<Float>(0.35, 0, 1.0),
                SIMD3<Float>(0.02, 0, 1.0),
            ],
            toleranceMeters: 0.10
        )
        XCTAssertNil(partial.fallbackReason)
        XCTAssertEqual(partial.keptViewIndices, [2])

        // Every valid supporting view disagrees: object moved in hand.
        let moved = MultiViewLogic.evaluateStaticObjectGuard(
            referenceSeedWorld: refSeed,
            supportingViewIndices: [1, 2],
            supportingSeedsWorld: [
                SIMD3<Float>(0.35, 0, 1.0),
                SIMD3<Float>(0, 0.40, 1.0),
            ],
            toleranceMeters: 0.10
        )
        XCTAssertEqual(moved.keptViewIndices, [])
        XCTAssertEqual(moved.fallbackReason, "object_moved")

        // No supporting detection survived.
        let none = MultiViewLogic.evaluateStaticObjectGuard(
            referenceSeedWorld: refSeed,
            supportingViewIndices: [1, 2],
            supportingSeedsWorld: [nil, nil],
            toleranceMeters: 0.10
        )
        XCTAssertEqual(none.keptViewIndices, [])
        XCTAssertEqual(none.fallbackReason, "no_supporting_detection")
    }

    // MARK: - World-space prior fusion

    func testWorldPriorFusionPromotesCrossViewMatchesAndAppliesRefFromViewRotation() {
        let a = rotationExp(SIMD3<Float>(0, 30.0 * .pi / 180, 0))
        // View 1's prior differs in view-1 frame so that after refFromView rotation it matches A.
        let refFromView1 = rotationExp(SIMD3<Float>(0, 0, 40.0 * .pi / 180))
        let priorView1 = refFromView1.transpose * a
        let unmatched = rotationExp(SIMD3<Float>(60.0 * .pi / 180, 0, 0))
        let other1 = rotationExp(SIMD3<Float>(-50.0 * .pi / 180, 0, 0))
        let fused = MultiViewLogic.fuseWorldPriors(
            perViewPriors: [[a, unmatched], [priorView1, other1]],
            refFromViewRotations: [matrix_identity_float3x3, refFromView1]
        )
        XCTAssertFalse(fused.isEmpty)
        XCTAssertLessThanOrEqual(fused.count, 6)
        // Promoted cross-view match is at the front and matches A in the reference frame.
        XCTAssertLessThan(MultiViewGeometry.rotationAngleDegrees(fused[0], a), 1e-3)
        // Deduped: A appears once even though it matched across two views.
        let duplicates = fused.filter {
            MultiViewGeometry.rotationAngleDegrees($0, a) < 8.0
        }
        XCTAssertEqual(duplicates.count, 1)
        XCTAssertEqual(fused.count, 3)
    }

    // MARK: - Verification batch plan and scoring

    func testVerificationBatchIncludesFlipsAndDeduplicates() {
        var poses: [simd_float4x4] = []
        var scores: [Float] = []
        var comps: [RerankComponents] = []
        let winner = makePose(rotation: matrix_identity_float3x3, translation: SIMD3(0, 0, 0.5))
        poses.append(winner)
        scores.append(-30)
        comps.append(RerankComponents(
            depthScore: 0.8, edgeScore: 0.4, inlierFraction: 0.8,
            violationFraction: 0.02, validFraction: 0.9, tz: 0.5
        ))
        // 4 distinct clusters (20° apart about Y) plus near-duplicates of the winner.
        for k in 1...4 {
            let angle = Float(k) * 20.0 * .pi / 180
            poses.append(makePose(
                rotation: rotationExp(SIMD3<Float>(0, angle, 0)),
                translation: SIMD3(0, 0, 0.5)
            ))
            scores.append(-25 + Float(k))
            comps.append(RerankComponents(
                depthScore: 0.7, edgeScore: 0.3, inlierFraction: 0.7,
                violationFraction: 0.03, validFraction: 0.85, tz: 0.5
            ))
        }
        for _ in 0..<4 {
            poses.append(makePose(
                rotation: rotationExp(SIMD3<Float>(0.001, 0.002, 0)),
                translation: SIMD3(0.002, 0, 0.5)
            ))
            scores.append(-10)
            comps.append(RerankComponents(
                depthScore: 0.7, edgeScore: 0.3, inlierFraction: 0.7,
                violationFraction: 0.03, validFraction: 0.85, tz: 0.5
            ))
        }
        let plan = MultiViewLogic.proposalClusterAndFlipPlan(
            finalistPoses: poses, scores: scores, components: comps, winnerIndex: 0
        )
        XCTAssertEqual(plan.clusters.count, 5)
        XCTAssertEqual(plan.flips.count, 6) // 3 principal-axis flips × top 2 clusters
        let batch = MultiViewLogic.assembleVerificationBatch(
            clusters: plan.clusters, refinedFlips: plan.flips,
            remainingFinalists: plan.rankedFinalists, maxPoses: 16
        )
        XCTAssertLessThanOrEqual(batch.count, 16)
        XCTAssertEqual(batch.first?.columns.3.z, winner.columns.3.z)
        // Winner included, flips present, and no two poses within 15 mm / 12°.
        XCTAssertTrue(batch.contains { MultiViewLogic.posesAgree($0, winner) })
        let flipMatches = plan.flips.filter { flip in
            batch.contains { MultiViewLogic.posesAgree($0, flip) }
        }
        XCTAssertEqual(flipMatches.count, plan.flips.count)
        for i in 0..<batch.count {
            for j in (i + 1)..<batch.count {
                XCTAssertFalse(MultiViewLogic.posesAgree(batch[i], batch[j]))
            }
        }
    }

    func testCombineVerificationScoresAppliesWeightAndContradictionPenalties() {
        let comp = RerankComponents(
            depthScore: 0.5, edgeScore: 0.3, inlierFraction: 0.8,
            violationFraction: 0.05, validFraction: 0.8, tz: 0.5
        )
        var lowViol = comp; lowViol.violationFraction = 0.25
        var highViol = comp; highViol.violationFraction = 0.30
        var invalidDepth = comp; invalidDepth.validFraction = 0.10; invalidDepth.violationFraction = 0.8
        let view = MultiViewLogic.ViewScoreBatch(
            logits: [-20, -20, 6.5, -20, -20],
            components: [comp, highViol, comp, invalidDepth, lowViol],
            fused: [1, 1, 1, 1, 1]
        )
        let combined = MultiViewLogic.combineVerificationScores(
            referenceFused: [0, 0, 0, 0, 0],
            supporting: [view],
            verifyWeight: 2.0
        )
        XCTAssertEqual(combined[0], 2.0, accuracy: 1e-6) // weight × fused
        XCTAssertEqual(combined[1], 2.0 - 1.5, accuracy: 1e-6) // violation penalty
        XCTAssertEqual(combined[2], 2.0 - 3.0, accuracy: 1e-6) // OOD penalty (6.5 > 6)
        XCTAssertEqual(combined[3], 0.0, accuracy: 1e-6) // validFraction < 0.15 ignored
        XCTAssertEqual(combined[4], 2.0, accuracy: 1e-6) // 0.25 is not > 0.25
    }

    // MARK: - Conservative multi-view grading

    func testContradictionVetoPreventsTrackerReadyAndSurfacesViolation() {
        let ready = metrics(agreement: 4)
        XCTAssertEqual(ready.evaluateGrade(), .trackerReady)

        // Supporting view violation contradiction: surfaces max violation and vetoes Ready.
        let violationVeto = MultiViewLogic.adjustQualityForMultiView(
            reference: ready,
            supporting: [supporting(violation: 0.30, valid: 0.30)]
        )
        XCTAssertTrue(violationVeto.vetoed)
        XCTAssertEqual(violationVeto.quality.freeSpaceViolationFraction, 0.30, accuracy: 1e-6)
        let violationGrade = violationVeto.gradeOverride ?? violationVeto.quality.evaluateGrade()
        XCTAssertNotEqual(violationGrade, .trackerReady)

        // OOD supporting view logit vetoes Ready even with healthy LiDAR metrics.
        let oodVeto = MultiViewLogic.adjustQualityForMultiView(
            reference: ready,
            supporting: [supporting(score: 8.0, violation: 0.04, valid: 0.30)]
        )
        XCTAssertTrue(oodVeto.vetoed)
        XCTAssertEqual(oodVeto.gradeOverride, .marginal)
        XCTAssertNotEqual(
            oodVeto.gradeOverride ?? oodVeto.quality.evaluateGrade(), .trackerReady
        )

        // A sparse supporting view (validDepth < 0.25) does not trigger the veto.
        let sparse = MultiViewLogic.adjustQualityForMultiView(
            reference: ready,
            supporting: [supporting(violation: 0.60, valid: 0.20)]
        )
        XCTAssertFalse(sparse.vetoed)
        XCTAssertNil(sparse.gradeOverride)
        XCTAssertEqual(sparse.quality.evaluateGrade(), .trackerReady)
    }

    func testConsensusCreditRequiresBorderlineAgreementOnlyAndAllSupportingConfirm() {
        let borderline = metrics(agreement: 2)
        XCTAssertEqual(borderline.evaluateGrade(), .marginal)

        let credited = MultiViewLogic.adjustQualityForMultiView(
            reference: borderline,
            supporting: [
                supporting(viewIndex: 1),
                supporting(viewIndex: 2, baseline: 0.20, orbit: 20, score: -8, edge: 0.25),
            ]
        )
        XCTAssertFalse(credited.vetoed)
        XCTAssertTrue(credited.consensusCredited)
        XCTAssertEqual(credited.quality.agreeingHypotheses, 4)
        XCTAssertNil(credited.gradeOverride)
        XCTAssertEqual(credited.quality.evaluateGrade(), .trackerReady)

        // Agreement 1 also qualifies.
        let one = MultiViewLogic.adjustQualityForMultiView(
            reference: metrics(agreement: 1), supporting: [supporting()]
        )
        XCTAssertTrue(one.consensusCredited)
        XCTAssertEqual(one.quality.agreeingHypotheses, 3)

        // Reference already Ready at agreement 3: not "strictly borderline only on agreement".
        let alreadyReady = MultiViewLogic.adjustQualityForMultiView(
            reference: metrics(agreement: 3), supporting: [supporting()]
        )
        XCTAssertFalse(alreadyReady.consensusCredited)
        XCTAssertEqual(alreadyReady.quality.agreeingHypotheses, 3)

        // Reference also fails another gate (weak edges): credit cannot rescue it.
        let otherGate = MultiViewLogic.adjustQualityForMultiView(
            reference: metrics(edge: 0.05, agreement: 2), supporting: [supporting()]
        )
        XCTAssertFalse(otherGate.consensusCredited)
        XCTAssertEqual(otherGate.quality.agreeingHypotheses, 2)
        XCTAssertNotEqual(otherGate.quality.evaluateGrade(), .trackerReady)

        // Every active supporting view must confirm: one weak view blocks credit.
        let partialConfirm = MultiViewLogic.adjustQualityForMultiView(
            reference: borderline,
            supporting: [
                supporting(viewIndex: 1),
                supporting(viewIndex: 2, edge: 0.10),
            ]
        )
        XCTAssertFalse(partialConfirm.consensusCredited)
        XCTAssertEqual(partialConfirm.quality.agreeingHypotheses, 2)

        // Threshold edge cases: score > 0, low validFraction, high violation, low inlier, low edge.
        for weak in [
            supporting(score: 0.5),
            supporting(valid: 0.30),
            supporting(violation: 0.15),
            supporting(inlier: 0.60),
            supporting(edge: 0.15),
        ] {
            let result = MultiViewLogic.adjustQualityForMultiView(
                reference: borderline, supporting: [weak]
            )
            XCTAssertFalse(result.consensusCredited)
        }
        // Unsupported (no active supporting views) never gets credited.
        XCTAssertFalse(MultiViewLogic.adjustQualityForMultiView(
            reference: borderline, supporting: []
        ).consensusCredited)
    }

    func testOODReferenceScoreNetVetoBlocksConsensusAndReady() {
        // Exact Codex counterexample: high positive (+40) OOD reference logit with
        // agreeingHypotheses = 1 and a strong supporting view must never be credited +2
        // or reach trackerReady.
        let oodReference = metrics(score: 40.0, agreement: 1)
        let strongSupport = supporting(
            viewIndex: 1, baseline: 0.05, orbit: 5, score: -10.0,
            inlier: 0.80, violation: 0.05, edge: 0.25, valid: 0.60
        )
        let result = MultiViewLogic.adjustQualityForMultiView(
            reference: oodReference, supporting: [strongSupport]
        )
        XCTAssertTrue(result.vetoed)
        XCTAssertFalse(result.consensusCredited)
        XCTAssertEqual(result.quality.agreeingHypotheses, 1)
        let effectiveGrade = result.gradeOverride ?? result.quality.evaluateGrade()
        XCTAssertNotEqual(effectiveGrade, .trackerReady)

        // Even a reference that would independently grade Ready is explicitly demoted.
        let wouldBeReady = metrics(score: 40.0, agreement: 3)
        XCTAssertEqual(wouldBeReady.evaluateGrade(), .trackerReady)
        let vetoedReady = MultiViewLogic.adjustQualityForMultiView(
            reference: wouldBeReady, supporting: [strongSupport]
        )
        XCTAssertTrue(vetoedReady.vetoed)
        XCTAssertEqual(vetoedReady.gradeOverride, .marginal)
        XCTAssertFalse(vetoedReady.consensusCredited)

        // NaN / ±inf reference logits behave identically.
        for nonFinite: Float in [.nan, .infinity, -.infinity] {
            let ref = metrics(score: nonFinite, agreement: 1)
            let adjusted = MultiViewLogic.adjustQualityForMultiView(
                reference: ref, supporting: [strongSupport]
            )
            XCTAssertTrue(adjusted.vetoed, "score \(nonFinite)")
            XCTAssertFalse(adjusted.consensusCredited, "score \(nonFinite)")
            XCTAssertEqual(adjusted.quality.agreeingHypotheses, 1)
            XCTAssertNotEqual(
                adjusted.gradeOverride ?? adjusted.quality.evaluateGrade(),
                .trackerReady
            )

            let readyRef = metrics(score: nonFinite, agreement: 3)
            let demoted = MultiViewLogic.adjustQualityForMultiView(
                reference: readyRef, supporting: [strongSupport]
            )
            XCTAssertTrue(demoted.vetoed)
            XCTAssertEqual(demoted.gradeOverride, .marginal, "score \(nonFinite)")
        }
    }

    func testZeroBaselineRollCannotEarnMultiViewConsensusCredit() {
        let borderline = metrics(score: -12.0, agreement: 2)
        XCTAssertEqual(borderline.evaluateGrade(), .marginal)
        let rollOnly = supporting(
            viewIndex: 1, baseline: 0.0, orbit: 15.0, score: -10.0,
            inlier: 0.80, violation: 0.05, edge: 0.25, valid: 0.60
        )
        let result = MultiViewLogic.adjustQualityForMultiView(
            reference: borderline, supporting: [rollOnly]
        )
        XCTAssertFalse(result.consensusCredited)
        XCTAssertEqual(result.quality.agreeingHypotheses, 2)
        XCTAssertNil(result.gradeOverride)
        XCTAssertNotEqual(result.quality.evaluateGrade(), .trackerReady)

        // Valid positive case: in-distribution reference, true 6 cm baseline, strong support.
        let validReference = metrics(score: -12.0, agreement: 1)
        let validSupport = supporting(
            viewIndex: 1, baseline: 0.06, orbit: 5.0, score: -10.0,
            inlier: 0.80, violation: 0.05, edge: 0.25, valid: 0.60
        )
        let credited = MultiViewLogic.adjustQualityForMultiView(
            reference: validReference, supporting: [validSupport]
        )
        XCTAssertFalse(credited.vetoed)
        XCTAssertTrue(credited.consensusCredited)
        XCTAssertEqual(credited.quality.agreeingHypotheses, 3)
        XCTAssertNil(credited.gradeOverride)
        XCTAssertEqual(credited.quality.evaluateGrade(), .trackerReady)
    }

    func testEscalationAdoptionRequiresStrictMultiViewQualityImprovement() {
        let marginal = metrics(inlier: 0.70, edge: 0.30, agreement: 2)
        let ready = metrics(inlier: 0.70, edge: 0.30, agreement: 4)
        XCTAssertTrue(MultiViewLogic.isBetterMultiViewCandidate(
            effectiveGradeA: .trackerReady, qualityA: ready,
            effectiveGradeB: .marginal, qualityB: marginal
        ))
        XCTAssertFalse(MultiViewLogic.isBetterMultiViewCandidate(
            effectiveGradeA: .marginal, qualityA: marginal,
            effectiveGradeB: .trackerReady, qualityB: ready
        ))
        let betterSameGrade = metrics(inlier: 0.80, edge: 0.30, agreement: 2)
        XCTAssertTrue(MultiViewLogic.isBetterMultiViewCandidate(
            effectiveGradeA: .marginal, qualityA: betterSameGrade,
            effectiveGradeB: .marginal, qualityB: marginal
        ))
        XCTAssertFalse(MultiViewLogic.isBetterMultiViewCandidate(
            effectiveGradeA: .marginal, qualityA: marginal,
            effectiveGradeB: .marginal, qualityB: marginal
        ))
    }

    // MARK: - Live CoreML multi-view smoke test (optional models + fixture)

    private func repoRoot() -> URL {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
    }

    private func stagedCoreMLDirectory() throws -> URL {
        let fm = FileManager.default
        let root = repoRoot()
        var candidates: [URL] = []
        if let env = ProcessInfo.processInfo.environment["MESHLOCK_TEST_COREML_DIR"], !env.isEmpty {
            candidates.append(URL(fileURLWithPath: env, isDirectory: true))
        }
        candidates.append(root.appendingPathComponent("examples/ios-demo/Resources/CoreML"))
        candidates.append(root.appendingPathComponent(".fp-cache/coreml"))
        let required = [
            "DINOv2Small", "FoundationPoseRefine",
            "FoundationPoseScoreFeature", "FoundationPoseScoreCross",
        ]
        for directory in candidates {
            var isDir: ObjCBool = false
            guard fm.fileExists(atPath: directory.path, isDirectory: &isDir), isDir.boolValue else {
                continue
            }
            let ok = required.allSatisfy { name in
                fm.fileExists(atPath: directory.appendingPathComponent("\(name).mlmodelc").path)
                    || fm.fileExists(atPath: directory.appendingPathComponent("\(name).mlpackage").path)
            }
            if ok { return directory }
        }
        throw XCTSkip("Optional local CoreML models not found")
    }

    private func makePixelBuffer(
        bytes: Data, width: Int, height: Int, format: OSType
    ) throws -> CVPixelBuffer {
        var result: CVPixelBuffer?
        guard CVPixelBufferCreate(nil, width, height, format, nil, &result) == kCVReturnSuccess,
              let buffer = result,
              CVPixelBufferLockBaseAddress(buffer, []) == kCVReturnSuccess else {
            throw CocoaError(.fileReadCorruptFile)
        }
        defer { CVPixelBufferUnlockBaseAddress(buffer, []) }
        try bytes.withUnsafeBytes { raw in
            var offset = 0
            func copy(_ dst: UnsafeMutableRawPointer?, _ stride: Int, _ rows: Int, _ count: Int) throws {
                guard let dst, let base = raw.baseAddress,
                      count <= stride, offset + rows * count <= raw.count else {
                    throw CocoaError(.fileReadCorruptFile)
                }
                for y in 0..<rows {
                    memcpy(dst + y * stride, base + offset, count)
                    offset += count
                }
            }
            if CVPixelBufferIsPlanar(buffer) {
                for plane in 0..<2 {
                    try copy(
                        CVPixelBufferGetBaseAddressOfPlane(buffer, plane),
                        CVPixelBufferGetBytesPerRowOfPlane(buffer, plane),
                        CVPixelBufferGetHeightOfPlane(buffer, plane), width
                    )
                }
            } else {
                try copy(
                    CVPixelBufferGetBaseAddress(buffer),
                    CVPixelBufferGetBytesPerRow(buffer), height, width * 4
                )
            }
            guard offset == raw.count else { throw CocoaError(.fileReadCorruptFile) }
        }
        return buffer
    }

    func testLiveMultiViewSmokeTestIfModelsAndFixturePresent() throws {
        guard MTLCreateSystemDefaultDevice() != nil else {
            throw XCTSkip("Metal device unavailable on this system")
        }
        let coreMLDir = try stagedCoreMLDirectory()
        guard let meshPath = ProcessInfo.processInfo.environment["MESHLOCK_TEST_MULTIVIEW_MESH"],
              let clipPath = ProcessInfo.processInfo.environment["MESHLOCK_TEST_MULTIVIEW_CLIP"] else {
            throw XCTSkip("Optional local multi-view fixture not set via MESHLOCK_TEST_MULTIVIEW_MESH / MESHLOCK_TEST_MULTIVIEW_CLIP")
        }
        let meshURL = URL(fileURLWithPath: meshPath)
        let clipDir = URL(fileURLWithPath: clipPath, isDirectory: true)
        let manifestURL = clipDir.appendingPathComponent("manifest.json")
        guard FileManager.default.fileExists(atPath: meshURL.path),
              FileManager.default.fileExists(atPath: manifestURL.path) else {
            throw XCTSkip("Optional local multi-view fixture not found")
        }
        let manifest = try XCTUnwrap(
            try JSONSerialization.jsonObject(with: Data(contentsOf: manifestURL)) as? [String: Any]
        )
        let rawFrames = try XCTUnwrap(manifest["frames"] as? [[String: Any]])
        XCTAssertGreaterThanOrEqual(rawFrames.count, 2)

        func loadPositionedFrame(_ raw: [String: Any]) throws -> PositionedRGBDFrame {
            func numbers(_ value: Any?) -> [Float]? {
                guard let entries = value as? [Any] else { return nil }
                var out: [Float] = []
                out.reserveCapacity(entries.count)
                for entry in entries {
                    guard let number = entry as? NSNumber else { return nil }
                    out.append(number.floatValue)
                }
                return out
            }
            func rows(_ value: Any?) -> [[Float]]? {
                guard let outer = value as? [[Any]] else { return nil }
                var out: [[Float]] = []
                for row in outer {
                    guard let parsed = numbers(row) else { return nil }
                    out.append(parsed)
                }
                return out
            }
            let rgbRel = try XCTUnwrap(raw["rgb_nv12"] as? String)
            let depthRel = try XCTUnwrap(raw["depth_f32"] as? String)
            let rgbSize = try XCTUnwrap(numbers(raw["rgb_size"]))
            let depthSize = try XCTUnwrap(numbers(raw["depth_size"]))
            let rgbBytes = try Data(contentsOf: clipDir.appendingPathComponent(rgbRel))
            let depthBytes = try Data(contentsOf: clipDir.appendingPathComponent(depthRel))
            let rgb = try makePixelBuffer(
                bytes: rgbBytes, width: Int(rgbSize[0]), height: Int(rgbSize[1]),
                format: kCVPixelFormatType_420YpCbCr8BiPlanarFullRange
            )
            let depth = try makePixelBuffer(
                bytes: depthBytes, width: Int(depthSize[0]), height: Int(depthSize[1]),
                format: kCVPixelFormatType_DepthFloat32
            )
            let kRows = try XCTUnwrap(rows(raw["K"]))
            let k = simd_float3x3(rows: kRows.map { SIMD3<Float>($0[0], $0[1], $0[2]) })
            let gravityValues = try XCTUnwrap(numbers(raw["gravity_up_cv"]))
            let gravity = SIMD3<Float>(gravityValues[0], gravityValues[1], gravityValues[2])
            let rotationTurns = UInt32(min(3, max(0, (raw["rotation90CW"] as? NSNumber)?.intValue ?? 0)))
            let timestamp = (raw["timestamp"] as? NSNumber)?.doubleValue ?? 0
            let poseRows = try XCTUnwrap(rows(raw["T_arkit_world_from_cam"]))
            let worldFromCam = simd_float4x4(rows: poseRows.map {
                SIMD4<Float>($0[0], $0[1], $0[2], $0[3])
            })
            let input = RGBDInputFrame(
                rgbBuffer: rgb, depthBuffer: depth, intrinsics: k,
                gravityUpInCvCam: gravity, rotation90CW: rotationTurns, timestamp: timestamp
            )
            return PositionedRGBDFrame(
                frame: input, arkitWorldFromCam: worldFromCam, timestamp: timestamp
            )
        }

        let refRaw = rawFrames[rawFrames.count - 1]
        let supportRaw = rawFrames[rawFrames.count - 2]
        let ref = try loadPositionedFrame(refRaw)
        let support = try loadPositionedFrame(supportRaw)

        let aligner = try MeshLockAligner(configuration: MeshLockConfig(
            coreMLDirectory: coreMLDir, preset: .pro
        ))
        _ = try aligner.loadCAD(from: meshURL, unitMode: .auto, upAxisMode: .auto)
        let config = MultiViewAlignmentConfig(
            maxViews: 2,
            allowFallbackEscalation: false,
            enableMultiViewEdgePolish: true
        )
        let result = try XCTUnwrap(
            try aligner.alignMultiView(frames: [support, ref], config: config)
        )
        XCTAssertEqual(result.viewsSelected, 2)
        XCTAssertFalse(result.fellBackToSingleFrame)
        XCTAssertTrue(result.usedMultiViewVerification)
        XCTAssertEqual(result.perViewMetrics.count, 2)
        XCTAssertEqual(result.perViewMetrics[0].viewIndex, 1)
        XCTAssertEqual(result.perViewMetrics[1].viewIndex, 0)
        XCTAssertGreaterThan(result.maxBaselineMeters, 0.01)
        for column in 0..<4 {
            for row in 0..<4 {
                XCTAssertTrue(result.arkitWorldFromCAD[column][row].isFinite)
                XCTAssertTrue(result.alignment.cvCamFromCAD[column][row].isFinite)
            }
        }
        XCTAssertFalse(result.usedMultiViewEdgePolish && result.polishMs <= 0)

        // Same camera pose twice: baseline guard falls back cleanly to single-frame align.
        let fallback = try XCTUnwrap(
            try aligner.alignMultiView(frames: [ref, ref], config: config)
        )
        XCTAssertTrue(fallback.fellBackToSingleFrame)
        XCTAssertEqual(fallback.fallbackReason, "insufficient_baseline")
        XCTAssertEqual(fallback.viewsSelected, 1)
        XCTAssertFalse(fallback.usedMultiViewVerification)
        XCTAssertFalse(fallback.usedMultiViewEdgePolish)
    }
}
