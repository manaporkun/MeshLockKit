import Metal
import simd
import XCTest
@testable import MeshLockKit

final class SilhouetteEdgePolishTests: XCTestCase {
    private func comp(
        edge: Float = 0.30,
        inlier: Float = 0.80,
        violation: Float = 0.05,
        valid: Float = 0.90,
        tz: Float = 0.5,
        coverage: Float = 0.70
    ) -> RerankComponents {
        RerankComponents(
            depthScore: inlier - 1.6 * violation, edgeScore: edge,
            inlierFraction: inlier, violationFraction: violation,
            validFraction: valid, tz: tz, foregroundCoverage: coverage
        )
    }

    private func pose(tx: Float = 0, ty: Float = 0, tz: Float = 0.5, yawDeg: Float = 0) -> simd_float4x4 {
        let r = simd_float3x3(simd_quatf(angle: yawDeg * .pi / 180, axis: SIMD3(0, 1, 0)))
        return SilhouetteEdgePolish.makePose(rotation: r, translation: SIMD3(tx, ty, tz))
    }

    func testDisplacementClampBoundsTranslationAndRotation() {
        let base = pose()
        let wild = SilhouetteEdgePolish.applyingDelta(
            to: base,
            translationDelta: SIMD3(0.04, -0.03, 0.02),
            rotationDelta: SIMD3(0.5, -0.4, 0.3)
        )
        let clamped = SilhouetteEdgePolish.clamp(base: base, candidate: wild)
        XCTAssertLessThanOrEqual(
            SilhouetteEdgePolish.translationDistance(base, clamped),
            SilhouetteEdgePolish.maxTranslationMeters + 1e-5
        )
        XCTAssertLessThanOrEqual(
            SilhouetteEdgePolish.rotationAngle(base, clamped),
            SilhouetteEdgePolish.maxRotationRadians + 1e-4
        )
        XCTAssertEqual(SilhouetteEdgePolish.translationDistance(base, clamped), 0.006, accuracy: 1e-4)
        XCTAssertEqual(SilhouetteEdgePolish.rotationAngle(base, clamped), SilhouetteEdgePolish.maxRotationRadians, accuracy: 1e-3)

        // A small in-bounds perturbation is preserved unchanged.
        let small = SilhouetteEdgePolish.applyingDelta(
            to: base,
            translationDelta: SIMD3(0.002, -0.001, 0.0005),
            rotationDelta: SIMD3(0.01, -0.02, 0.015)
        )
        let preserved = SilhouetteEdgePolish.clamp(base: base, candidate: small)
        XCTAssertLessThan(SilhouetteEdgePolish.translationDistance(small, preserved), 1e-5)
        XCTAssertLessThan(SilhouetteEdgePolish.rotationAngle(small, preserved), 1e-4)
    }

    func testSymmetricSixBySixSolverRecoversKnownSPDSystem() throws {
        // Build a deterministic SPD 6x6 matrix H = A^T A + diag and a known solution x.
        var a = [Double](repeating: 0, count: 36)
        for i in 0..<6 {
            for j in 0..<6 {
                a[i * 6 + j] = sin(Double((i + 1) * (j + 2)) * 0.37) + (i == j ? 2.0 : 0.0)
            }
        }
        var h = [Double](repeating: 0, count: 36)
        for i in 0..<6 {
            for j in 0..<6 {
                var sum = 0.0
                for k in 0..<6 { sum += a[k * 6 + i] * a[k * 6 + j] }
                h[i * 6 + j] = sum + (i == j ? 1.0 : 0.0)
            }
        }
        let expected = [0.02, -0.015, 0.004, -0.3, 0.25, 0.4]
        var b = [Double](repeating: 0, count: 6)
        for i in 0..<6 {
            var sum = 0.0
            for j in 0..<6 { sum += h[i * 6 + j] * expected[j] }
            b[i] = sum
        }
        let solved = try XCTUnwrap(SilhouetteEdgePolish.solveSymmetric6x6(h, b))
        for i in 0..<6 {
            XCTAssertEqual(solved[i], expected[i], accuracy: 1e-10)
        }
    }

    func testSingularSystemRejectedAndDampedFallbackRescues() throws {
        let zeroH = [Double](repeating: 0, count: 36)
        let zeroB = [Double](repeating: 0, count: 6)
        XCTAssertNil(SilhouetteEdgePolish.solveSymmetric6x6(zeroH, zeroB))

        // Rank-deficient matrix (duplicated rows/columns) is rejected undamped.
        var singular = [Double](repeating: 0, count: 36)
        for i in 0..<6 { singular[i * 6 + i] = (i < 3) ? Double(i + 1) : 0.0 }
        var rhs = [Double](repeating: 0, count: 6)
        rhs[0] = 2.0; rhs[1] = -4.0
        XCTAssertNil(SilhouetteEdgePolish.solveSymmetric6x6(singular, rhs))

        // Damped solve regularizes the null directions and remains finite/zero there.
        let damped = try XCTUnwrap(
            SilhouetteEdgePolish.solveDampedNormalEquations(
                h: singular, b: rhs, lambda: 1e-3,
                priorWeights: [1, 1, 2, 1, 1, 1]
            )
        )
        XCTAssertTrue(damped.allSatisfy(\.isFinite))
        XCTAssertEqual(damped[3], 0.0, accuracy: 1e-12)
        XCTAssertEqual(damped[4], 0.0, accuracy: 1e-12)
        XCTAssertEqual(damped[5], 0.0, accuracy: 1e-12)
        // The well-determined first two axes keep the right sign / magnitude.
        XCTAssertGreaterThan(damped[0], 0)
        XCTAssertLessThan(damped[1], 0)

        // Non-finite entries are rejected.
        var bad = singular
        bad[7] = .nan
        XCTAssertNil(SilhouetteEdgePolish.solveSymmetric6x6(bad, rhs))

        // LM step helper exposes the same damped solve.
        var system = EdgeNormalSystem.empty
        system.h = singular
        system.b = rhs
        let step = try XCTUnwrap(
            SilhouetteEdgePolish.levMarStep(system: system, lambda: 1e-3, rotationFraction: 0)
        )
        XCTAssertTrue(step.allSatisfy(\.isFinite))
    }

    /// Double-precision Rodrigues exponential + pose application used only to verify the
    /// analytical Jacobian against central finite differences to below 1e-4.
    private func expMapDouble(_ w: SIMD3<Double>) -> simd_double3x3 {
        let theta = simd_length(w)
        if theta < 1e-12 {
            return simd_double3x3(columns: (
                SIMD3(1, w.z, -w.y), SIMD3(-w.z, 1, w.x), SIMD3(w.y, -w.x, 1)
            ))
        }
        let k = w / theta
        let c = cos(theta), s = sin(theta), t = 1 - c
        let col0 = SIMD3<Double>(t*k.x*k.x + c, t*k.x*k.y + s*k.z, t*k.x*k.z - s*k.y)
        let col1 = SIMD3<Double>(t*k.x*k.y - s*k.z, t*k.y*k.y + c, t*k.y*k.z + s*k.x)
        let col2 = SIMD3<Double>(t*k.x*k.z + s*k.y, t*k.y*k.z - s*k.x, t*k.z*k.z + c)
        return simd_double3x3(columns: (col0, col1, col2))
    }

    private func poseDouble(_ pose: simd_float4x4) -> (r: simd_double3x3, t: SIMD3<Double>) {
        let r = SilhouetteEdgePolish.rotationMatrix(pose)
        let t = SilhouetteEdgePolish.translation(pose)
        let rd = simd_double3x3(columns: (
            SIMD3(Double(r.columns.0.x), Double(r.columns.0.y), Double(r.columns.0.z)),
            SIMD3(Double(r.columns.1.x), Double(r.columns.1.y), Double(r.columns.1.z)),
            SIMD3(Double(r.columns.2.x), Double(r.columns.2.y), Double(r.columns.2.z))
        ))
        return (rd, SIMD3(Double(t.x), Double(t.y), Double(t.z)))
    }

    private func applyDeltaDouble(
        pose: (r: simd_double3x3, t: SIMD3<Double>),
        local: SIMD3<Double>,
        translation: SIMD3<Double>,
        rotation: SIMD3<Double>
    ) -> SIMD3<Double> {
        let newR = expMapDouble(rotation) * pose.r
        return newR * local + pose.t + translation
    }

    func testAnalyticalJacobianMatchesFiniteDifferencesAcrossAllSixAxes() throws {
        let pose = SilhouetteEdgePolish.applyingDelta(
            to: SilhouetteEdgePolish.makePose(
                rotation: simd_float3x3(simd_quatf(angle: 0.45, axis: simd_normalize(SIMD3<Float>(-0.3, 0.7, 0.4)))),
                translation: SIMD3<Float>(0.04, -0.02, 0.42)
            ),
            translationDelta: SIMD3<Float>(0.003, -0.002, 0.001),
            rotationDelta: SIMD3<Float>(0.12, -0.08, 0.05)
        )
        let p = poseDouble(pose)
        let local = SIMD3<Double>(0.045, -0.025, 0.03)
        let rotatedLocal = p.r * local
        let cam = rotatedLocal + p.t
        let fx = 462.222, fy = 462.222, cx = 320.0, cy = 240.0
        let normal = simd_normalize(SIMD2<Double>(0.6, -0.8))
        let jac = try XCTUnwrap(SilhouetteEdgePolish.projectedPointJacobian(
            cam: cam, rotatedLocal: rotatedLocal, imageNormal: normal, fx: fx, fy: fy
        ))

        func scalar(_ trans: SIMD3<Double>, _ rot: SIMD3<Double>) -> Double {
            let q = applyDeltaDouble(pose: p, local: local, translation: trans, rotation: rot)
            let u = fx * q.x / q.z + cx
            let v = fy * q.y / q.z + cy
            return normal.x * u + normal.y * v
        }
        let eps = 1e-6
        for axis in 0..<6 {
            var plusT = SIMD3<Double>.zero, minusT = SIMD3<Double>.zero
            var plusR = SIMD3<Double>.zero, minusR = SIMD3<Double>.zero
            if axis < 3 {
                plusT[axis] = eps
                minusT[axis] = -eps
            } else {
                plusR[axis - 3] = eps
                minusR[axis - 3] = -eps
            }
            let numeric = (scalar(plusT, plusR) - scalar(minusT, minusR)) / (2.0 * eps)
            XCTAssertEqual(numeric, jac[axis], accuracy: 1e-4,
                           "Jacobian axis \(axis) mismatch: numeric \(numeric) analytic \(jac[axis])")
        }

        // Sign sanity: with n = +x, moving tx positively moves the projected point along +n.
        let simplePose = SilhouetteEdgePolish.makePose(rotation: matrix_identity_float3x3, translation: SIMD3<Float>(0, 0, 0.5))
        let sp = poseDouble(simplePose)
        let simpleLocal = SIMD3<Double>(0.01, 0.02, 0.0)
        let simpleRotated = sp.r * simpleLocal
        let simpleCam = simpleRotated + sp.t
        let simpleJac = try XCTUnwrap(SilhouetteEdgePolish.projectedPointJacobian(
            cam: simpleCam, rotatedLocal: simpleRotated, imageNormal: SIMD2<Double>(1, 0), fx: fx, fy: fy
        ))
        XCTAssertGreaterThan(simpleJac[0], 0)
        // Rotation about camera optical axis (+rz) with q=(0.01, 0.02, 0) moves image point
        // left/up (q × g with g ~ (fx/z, 0, ...) gives negative y lever): verify sign via numeric.
        let q = applyDeltaDouble(pose: sp, local: simpleLocal, translation: .zero, rotation: SIMD3<Double>(0, 0, eps))
        let v0 = fy * simpleCam.y / simpleCam.z
        let v1 = fy * q.y / q.z
        // n=(0,1): dv/drz should match explicit derivative.
        let jacY = try XCTUnwrap(SilhouetteEdgePolish.projectedPointJacobian(
            cam: simpleCam, rotatedLocal: simpleRotated, imageNormal: SIMD2<Double>(0, 1), fx: fx, fy: fy
        ))
        XCTAssertEqual((v1 - v0) / eps, jacY[5], accuracy: 1e-3)
    }

    func testCoupledSixDofLevenbergMarquardtRecoversTranslationAndRotation() throws {
        let truth = SilhouetteEdgePolish.makePose(
            rotation: simd_float3x3(simd_quatf(angle: 0.25, axis: simd_normalize(SIMD3<Float>(-0.4, 0.6, 0.7)))),
            translation: SIMD3<Float>(0.02, -0.015, 0.5)
        )
        let perturbT = SIMD3<Float>(0.0035, -0.0012, 0.0006)
        let perturbW = SIMD3<Float>(1.2, -1.1, 0.9) * Float.pi / 180.0
        let start = SilhouetteEdgePolish.applyingDelta(
            to: truth, translationDelta: perturbT, rotationDelta: perturbW
        )
        let fx = 462.222, fy = 462.222, cx = 320.0, cy = 240.0
        // Deterministic 3D point distribution on an asymmetric box volume so all six DoF are observable.
        var locals: [SIMD3<Double>] = []
        var normals: [SIMD2<Double>] = []
        for i in 0..<72 {
            let fxr = Double(i % 6) / 5.0 - 0.5
            let fyr = Double((i / 6) % 4) / 3.0 - 0.5
            let fzr = Double((i / 24) % 3) / 2.0 - 0.5
            locals.append(SIMD3<Double>(fxr * 0.10, fyr * 0.06, fzr * 0.08))
            let angle = Double(i) * 0.37
            normals.append(SIMD2<Double>(cos(angle), sin(angle)))
        }
        let truthD = poseDouble(truth)
        var truthProj: [SIMD2<Double>] = []
        for x in locals {
            let cam = truthD.r * x + truthD.t
            truthProj.append(SIMD2<Double>(fx * cam.x / cam.z + cx, fy * cam.y / cam.z + cy))
        }

        var current = start
        let ts = Double(SilhouetteEdgePolish.maxTranslationMeters)
        let rs = Double(SilhouetteEdgePolish.maxRotationRadians)
        for _ in 0..<10 {
            let cur = poseDouble(current)
            var h = [Double](repeating: 0, count: 36)
            var b = [Double](repeating: 0, count: 6)
            for i in 0..<locals.count {
                let rotated = cur.r * locals[i]
                let cam = rotated + cur.t
                let u = fx * cam.x / cam.z + cx
                let v = fy * cam.y / cam.z + cy
                let residual = normals[i].x * (truthProj[i].x - u) + normals[i].y * (truthProj[i].y - v)
                guard let j = SilhouetteEdgePolish.projectedPointJacobian(
                    cam: cam, rotatedLocal: rotated, imageNormal: normals[i], fx: fx, fy: fy
                ) else { continue }
                let scaled = [
                    j[0] * ts, j[1] * ts, j[2] * ts,
                    j[3] * rs, j[4] * rs, j[5] * rs
                ]
                for a in 0..<6 {
                    b[a] += scaled[a] * residual
                    for c in 0..<6 { h[a * 6 + c] += scaled[a] * scaled[c] }
                }
            }
            var system = EdgeNormalSystem.empty
            system.h = h; system.b = b
            let step = try XCTUnwrap(
                SilhouetteEdgePolish.levMarStep(system: system, lambda: 1e-8, rotationFraction: 0)
            )
            current = try XCTUnwrap(
                SilhouetteEdgePolish.candidatePose(base: start, current: current, scaledStep: step)
            )
        }
        let transErrorBefore = SilhouetteEdgePolish.translationDistance(start, truth)
        let transErrorAfter = SilhouetteEdgePolish.translationDistance(current, truth)
        let rotErrorBefore = SilhouetteEdgePolish.rotationAngle(start, truth)
        let rotErrorAfter = SilhouetteEdgePolish.rotationAngle(current, truth)
        let initialTransMagnitude = simd_length(perturbT)
        XCTAssertLessThan(transErrorBefore, initialTransMagnitude * 1.05)
        XCTAssertLessThan(transErrorAfter, 0.00035, "translation did not recover: \(transErrorAfter * 1000) mm")
        XCTAssertLessThan(rotErrorAfter, 0.0035, "rotation did not recover: \(rotErrorAfter * 180 / .pi) deg")
        XCTAssertLessThan(rotErrorAfter, rotErrorBefore * 0.1)
    }

    func testSafetyGuardRejectsEdgeGainThatViolatesLiDARConstraints() {
        // A candidate that raises both high-res and standard edge scores but loses too many
        // LiDAR inliers must be rejected.
        XCTAssertFalse(SilhouetteEdgePolish.shouldAccept(
            highResBase: 0.30, highResPolished: 0.36,
            baseComp: comp(edge: 0.30, inlier: 0.80, violation: 0.05),
            polishedComp: comp(edge: 0.34, inlier: 0.74, violation: 0.05)
        ))
        // Worsening free-space violation is rejected.
        XCTAssertFalse(SilhouetteEdgePolish.shouldAccept(
            highResBase: 0.30, highResPolished: 0.36,
            baseComp: comp(edge: 0.30, inlier: 0.80, violation: 0.05),
            polishedComp: comp(edge: 0.34, inlier: 0.80, violation: 0.075)
        ))
        // Standard rerank edge decrease beyond the 0.003 tolerance is rejected.
        XCTAssertFalse(SilhouetteEdgePolish.shouldAccept(
            highResBase: 0.30, highResPolished: 0.36,
            baseComp: comp(edge: 0.30),
            polishedComp: comp(edge: 0.295)
        ))
        // Foreground coverage drop beyond 0.02 is rejected when available.
        XCTAssertFalse(SilhouetteEdgePolish.shouldAccept(
            highResBase: 0.30, highResPolished: 0.36,
            baseComp: comp(coverage: 0.70),
            polishedComp: comp(coverage: 0.66)
        ))
        // A tiny/noisy high-res improvement is rejected.
        XCTAssertFalse(SilhouetteEdgePolish.shouldAccept(
            highResBase: 0.30, highResPolished: 0.3005,
            baseComp: comp(), polishedComp: comp(edge: 0.31)
        ))
        // ScoreNet logit regression is rejected.
        XCTAssertFalse(SilhouetteEdgePolish.shouldAccept(
            highResBase: 0.30, highResPolished: 0.36,
            baseComp: comp(), polishedComp: comp(edge: 0.34),
            baseScore: -20.0, polishedScore: -18.0
        ))
        // A candidate satisfying every guard is accepted.
        XCTAssertTrue(SilhouetteEdgePolish.shouldAccept(
            highResBase: 0.30, highResPolished: 0.36,
            baseComp: comp(edge: 0.30, inlier: 0.80, violation: 0.05, coverage: 0.70),
            polishedComp: comp(edge: 0.32, inlier: 0.78, violation: 0.06, coverage: 0.69),
            baseScore: -20.0, polishedScore: -20.4
        ))
    }

    func testStrongHighResGainAllowsBoundedCoarseEdgeTradeWhenLiDARHealthy() {
        let base = comp(edge: 0.30, inlier: 0.80, violation: 0.05, coverage: 0.70)
        let healthy = comp(edge: 0.24, inlier: 0.78, violation: 0.06, coverage: 0.675)
        // 60% native-resolution gain justifies a 20% coarse-crop edge trade with healthy LiDAR.
        XCTAssertTrue(SilhouetteEdgePolish.shouldAccept(
            highResBase: 0.20, highResPolished: 0.32,
            baseComp: base, polishedComp: healthy,
            baseScore: -20.0, polishedScore: -19.8
        ))
        // Without a strong native gain the original strict edge tolerance still applies.
        XCTAssertFalse(SilhouetteEdgePolish.shouldAccept(
            highResBase: 0.30, highResPolished: 0.36,
            baseComp: base, polishedComp: healthy
        ))
        // LiDAR inlier loss beyond the relaxed 0.03 tolerance is still rejected.
        XCTAssertFalse(SilhouetteEdgePolish.shouldAccept(
            highResBase: 0.20, highResPolished: 0.32,
            baseComp: base, polishedComp: comp(edge: 0.24, inlier: 0.76, coverage: 0.675)
        ))
        // Foreground coverage loss beyond the relaxed 0.03 tolerance is still rejected.
        XCTAssertFalse(SilhouetteEdgePolish.shouldAccept(
            highResBase: 0.20, highResPolished: 0.32,
            baseComp: base, polishedComp: comp(edge: 0.24, inlier: 0.78, coverage: 0.66)
        ))
        // Free-space violation regression is still capped by the original tolerance.
        XCTAssertFalse(SilhouetteEdgePolish.shouldAccept(
            highResBase: 0.20, highResPolished: 0.32,
            baseComp: base, polishedComp: comp(edge: 0.24, inlier: 0.78, violation: 0.07, coverage: 0.675)
        ))
        // Coarse edge drop beyond 30% relative is still rejected even with strong native gain.
        XCTAssertFalse(SilhouetteEdgePolish.shouldAccept(
            highResBase: 0.20, highResPolished: 0.32,
            baseComp: base, polishedComp: comp(edge: 0.20, inlier: 0.80, coverage: 0.70)
        ))
        // Coarse edge may never drop below the handoff edge floor in the relaxed branch.
        XCTAssertFalse(SilhouetteEdgePolish.shouldAccept(
            highResBase: 0.20, highResPolished: 0.32,
            baseComp: comp(edge: 0.13),
            polishedComp: comp(edge: 0.10)
        ))
        // Same-batch ScoreCross regression beyond tolerance still rejects a strong native gain.
        XCTAssertFalse(SilhouetteEdgePolish.shouldAccept(
            highResBase: 0.20, highResPolished: 0.32,
            baseComp: base, polishedComp: healthy,
            baseScore: -20.0, polishedScore: -18.0
        ))
    }

    func testOODAndLowInlierPosesBypassPolish() {
        let good = pose()
        let goodComp = comp()
        XCTAssertTrue(SilhouetteEdgePolish.isPlausible(score: -20.0, comp: goodComp, poseCentered: good))
        XCTAssertFalse(SilhouetteEdgePolish.isPlausible(score: 11.0, comp: goodComp, poseCentered: good))
        XCTAssertFalse(SilhouetteEdgePolish.isPlausible(score: .nan, comp: goodComp, poseCentered: good))
        XCTAssertFalse(SilhouetteEdgePolish.isPlausible(score: -20.0, comp: comp(valid: 0.10), poseCentered: good))
        XCTAssertFalse(SilhouetteEdgePolish.isPlausible(score: -20.0, comp: comp(inlier: 0.30), poseCentered: good))
        XCTAssertFalse(SilhouetteEdgePolish.isPlausible(score: -20.0, comp: comp(edge: 0.05), poseCentered: good))

        var nonFinite = good
        nonFinite.columns.3.x = .nan
        XCTAssertFalse(SilhouetteEdgePolish.isPlausible(score: -20.0, comp: goodComp, poseCentered: nonFinite))
    }

    private func diagonalNormalSystem(hDiag: Double = 10.0, b0: Double) -> EdgeNormalSystem {
        var h = [Double](repeating: 0, count: 36)
        for i in 0..<6 { h[i * 6 + i] = hDiag }
        var b = [Double](repeating: 0, count: 6)
        b[0] = b0
        return EdgeNormalSystem(
            h: h, b: b, weightSum: 100.0, inlierCount: 64, matchedCount: 64, weightedResidual: 1.0
        )
    }

    func testBacktrackStepAcceptsImprovingTrialAndDecreasesLambda() throws {
        let base = pose()
        let system = diagonalNormalSystem(b0: 5.0)
        var evalCount = 0
        let result = try XCTUnwrap(SilhouetteEdgePolish.backtrackStep(
            base: base,
            current: base,
            currentScore: 0.40,
            system: system,
            lambda: 1e-2,
            scoreCandidate: { _ in
                evalCount += 1
                return 0.50
            }
        ))
        XCTAssertEqual(evalCount, 1)
        XCTAssertEqual(result.score, 0.50, accuracy: 1e-6)
        XCTAssertEqual(result.lambda, 1e-2 * SilhouetteEdgePolish.lambdaDecrease, accuracy: 1e-12)
        XCTAssertGreaterThan(SilhouetteEdgePolish.translationDistance(base, result.pose), 0.002)

        // Decreased lambda clamps at minLambda.
        let clamped = try XCTUnwrap(SilhouetteEdgePolish.backtrackStep(
            base: base,
            current: base,
            currentScore: 0.40,
            system: system,
            lambda: SilhouetteEdgePolish.minLambda,
            scoreCandidate: { _ in 0.50 }
        ))
        XCTAssertEqual(clamped.lambda, SilhouetteEdgePolish.minLambda, accuracy: 1e-15)
    }

    func testBacktrackStepIncreasesLambdaOnRejectedTrialsBeforeAccepting() throws {
        let base = pose()
        let system = diagonalNormalSystem(b0: 5.0)
        var trialDistances: [Float] = []
        let trialScores: [Float] = [
            0.40,
            0.40 + SilhouetteEdgePolish.minScoreImprovement * 0.5,
            0.45,
        ]
        let result = try XCTUnwrap(SilhouetteEdgePolish.backtrackStep(
            base: base,
            current: base,
            currentScore: 0.40,
            system: system,
            lambda: 1e-3,
            scoreCandidate: { candidate in
                let idx = trialDistances.count
                trialDistances.append(SilhouetteEdgePolish.translationDistance(base, candidate))
                return trialScores[idx]
            }
        ))
        XCTAssertEqual(trialDistances.count, 3)
        XCTAssertGreaterThan(trialDistances[0], trialDistances[1])
        XCTAssertGreaterThan(trialDistances[1], trialDistances[2])
        XCTAssertEqual(result.score, 0.45, accuracy: 1e-6)
        // Two rejections increase lambda from 1e-3 -> 1e-2 -> 1e-1; acceptance scales by lambdaDecrease.
        XCTAssertEqual(result.lambda, 1e-1 * SilhouetteEdgePolish.lambdaDecrease, accuracy: 1e-12)

        // Rejecting all maxBacktracks trials returns nil.
        var rejectedCount = 0
        let none = SilhouetteEdgePolish.backtrackStep(
            base: base,
            current: base,
            currentScore: 0.40,
            system: system,
            lambda: 1e-3,
            scoreCandidate: { _ in
                rejectedCount += 1
                return 0.40
            }
        )
        XCTAssertNil(none)
        XCTAssertEqual(rejectedCount, SilhouetteEdgePolish.maxBacktracks)
    }

    func testBacktrackStepTerminatesEarlyAtMaxLambda() {
        let base = pose()
        // Large RHS ensures stepNorm remains above minScaledStepNorm even at high lambda.
        let system = diagonalNormalSystem(b0: 1e6)
        var evalCount = 0
        let startLambda = SilhouetteEdgePolish.maxLambda / SilhouetteEdgePolish.lambdaIncrease
        let result = SilhouetteEdgePolish.backtrackStep(
            base: base,
            current: base,
            currentScore: 0.40,
            system: system,
            lambda: startLambda,
            scoreCandidate: { _ in
                evalCount += 1
                return 0.40
            }
        )
        XCTAssertNil(result)
        XCTAssertEqual(evalCount, 1)
    }

    func testBacktrackStepBreaksEarlyOnSmallScaledStepNorm() {
        let base = pose()
        // step[0] ~= 0.005 / (10 * 1.001) ~= 5e-4 < minScaledStepNorm (2e-3).
        let system = diagonalNormalSystem(b0: 0.005)
        var evalCount = 0
        let result = SilhouetteEdgePolish.backtrackStep(
            base: base,
            current: base,
            currentScore: 0.40,
            system: system,
            lambda: 1e-3,
            scoreCandidate: { _ in
                evalCount += 1
                return 0.99
            }
        )
        XCTAssertNil(result)
        XCTAssertEqual(evalCount, 0)
    }

    func testBacktrackStepRejectsTinyDeltaAtClampBoundary() {
        let base = pose()
        // Current pose is already saturated at the +x translation clamp bound; a +x step clamps back
        // to current within < 1e-7 m and < 1e-7 rad and must be skipped without scoring.
        let clampedCurrent = pose(tx: SilhouetteEdgePolish.maxTranslationMeters)
        let system = diagonalNormalSystem(b0: 5.0)
        var evalCount = 0
        let result = SilhouetteEdgePolish.backtrackStep(
            base: base,
            current: clampedCurrent,
            currentScore: 0.40,
            system: system,
            lambda: 1e-3,
            scoreCandidate: { _ in
                evalCount += 1
                return 0.99
            }
        )
        XCTAssertNil(result)
        XCTAssertEqual(evalCount, 0)
    }

    func testBacktrackStepPropagatesScoringErrors() {
        enum MockScoringError: Error, Equatable {
            case gpuFailure
        }
        let base = pose()
        let system = diagonalNormalSystem(b0: 5.0)
        XCTAssertThrowsError(try SilhouetteEdgePolish.backtrackStep(
            base: base,
            current: base,
            currentScore: 0.40,
            system: system,
            lambda: 1e-3,
            scoreCandidate: { _ in throw MockScoringError.gpuFailure }
        )) { error in
            XCTAssertEqual(error as? MockScoringError, .gpuFailure)
        }
    }

    func testHasMeaningfulMovementGatesTranslationAndRotationThresholds() {
        let base = pose()
        let largeMove = pose(tx: 0.003, yawDeg: 2.0)
        // moved == false always returns false even if poses differ.
        XCTAssertFalse(SilhouetteEdgePolish.hasMeaningfulMovement(base: base, current: largeMove, moved: false))
        // Identical pose returns false even when moved == true.
        XCTAssertFalse(SilhouetteEdgePolish.hasMeaningfulMovement(base: base, current: base, moved: true))
        // Sub-threshold translation (< 1e-6 m) and rotation (< 1e-5 rad) return false.
        let tinyNoise = pose(tx: 5e-7, yawDeg: 5e-6 * 180 / .pi)
        XCTAssertFalse(SilhouetteEdgePolish.hasMeaningfulMovement(base: base, current: tinyNoise, moved: true))
        // Translation strictly above 1e-6 m passes.
        let transOnly = pose(tx: 2e-6)
        XCTAssertTrue(SilhouetteEdgePolish.hasMeaningfulMovement(base: base, current: transOnly, moved: true))
        // Rotation strictly above 1e-5 rad passes.
        let rotOnly = pose(yawDeg: 0.1)
        XCTAssertTrue(SilhouetteEdgePolish.hasMeaningfulMovement(base: base, current: rotOnly, moved: true))
    }

    func testSyntheticShiftedPoseMovesTowardTruth() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Metal unavailable") }
        let renderer = try MetalCropRenderer(device: device, size: 160, maxBatch: 1)

        // Asymmetric 3D box (0.10 x 0.06 x 0.08 m) so all rotations are observable.
        let hx: Float = 0.05, hy: Float = 0.03, hz: Float = 0.04
        let corners: [SIMD3<Float>] = [
            SIMD3(-hx, -hy, -hz), SIMD3(hx, -hy, -hz), SIMD3(hx, hy, -hz), SIMD3(-hx, hy, -hz),
            SIMD3(-hx, -hy, hz), SIMD3(hx, -hy, hz), SIMD3(hx, hy, hz), SIMD3(-hx, hy, hz),
        ]
        let triIndices: [(Int, Int, Int)] = [
            (0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7),
            (0, 1, 5), (0, 5, 4), (2, 3, 7), (2, 7, 6),
            (1, 2, 6), (1, 6, 5), (0, 4, 7), (0, 7, 3),
        ]
        var ply = """
        ply
        format ascii 1.0
        element vertex 8
        property float x
        property float y
        property float z
        property float nx
        property float ny
        property float nz
        element face 12
        property list uchar int vertex_indices
        end_header
        """
        ply += "\n"
        for p in corners { ply += "\(p.x) \(p.y) \(p.z) 0 0 1\n" }
        for (a, b, c) in triIndices { ply += "3 \(a) \(b) \(c)\n" }
        let tmp = FileManager.default.temporaryDirectory
            .appendingPathComponent("edge-polish-synthetic-\(UUID().uuidString).ply")
        try ply.write(to: tmp, atomically: true, encoding: .utf8)
        defer { try? FileManager.default.removeItem(at: tmp) }
        let mesh = try CADTrackingMesh(plyURL: tmp, device: device)

        let obsW = 1024, obsH = 1024
        let k = simd_float3x3(rows: [
            SIMD3<Float>(1400, 0, 512),
            SIMD3<Float>(0, 1400, 512),
            SIMD3<Float>(0, 0, 1),
        ])
        let truth = pose(tz: 0.5)
        let base = SilhouetteEdgePolish.applyingDelta(
            to: truth,
            translationDelta: SIMD3(0.003, 0, 0),
            rotationDelta: SIMD3(0, 0, 1.5 * .pi / 180)
        )

        // Rasterize a crisp white observed silhouette of the 3D box at the true pose.
        let R = SilhouetteEdgePolish.rotationMatrix(truth)
        let t = SilhouetteEdgePolish.translation(truth)
        let projected = corners.map { p -> SIMD3<Float> in
            let cam = R * p + t
            return SIMD3<Float>(k[0][0] * cam.x / cam.z + k[2][0],
                                k[1][1] * cam.y / cam.z + k[2][1], cam.z)
        }
        var yData = [UInt8](repeating: 0, count: obsW * obsH)
        for (a, b, c) in triIndices {
            let p0 = projected[a], p1 = projected[b], p2 = projected[c]
            let minX = max(0, Int(floor(min(p0.x, p1.x, p2.x))))
            let maxX = min(obsW - 1, Int(ceil(max(p0.x, p1.x, p2.x))))
            let minY = max(0, Int(floor(min(p0.y, p1.y, p2.y))))
            let maxY = min(obsH - 1, Int(ceil(max(p0.y, p1.y, p2.y))))
            let denom = (p1.y - p2.y) * (p0.x - p2.x) + (p2.x - p1.x) * (p0.y - p2.y)
            if abs(denom) < 1e-6 { continue }
            for y in minY...maxY {
                for x in minX...maxX {
                    let px = Float(x) + 0.5, py = Float(y) + 0.5
                    let w0 = ((p1.y - p2.y) * (px - p2.x) + (p2.x - p1.x) * (py - p2.y)) / denom
                    let w1 = ((p2.y - p0.y) * (px - p2.x) + (p0.x - p2.x) * (py - p2.y)) / denom
                    let w2 = 1 - w0 - w1
                    if w0 >= 0 && w1 >= 0 && w2 >= 0 {
                        yData[y * obsW + x] = 255
                    }
                }
            }
        }
        let yDesc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .r8Unorm, width: obsW, height: obsH, mipmapped: false
        )
        yDesc.usage = [.shaderRead]
        let yTex = try XCTUnwrap(device.makeTexture(descriptor: yDesc))
        yTex.replace(
            region: MTLRegionMake2D(0, 0, obsW, obsH), mipmapLevel: 0,
            withBytes: yData, bytesPerRow: obsW
        )

        let uvW = obsW / 2, uvH = obsH / 2
        let uvDesc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .rg8Unorm, width: uvW, height: uvH, mipmapped: false
        )
        uvDesc.usage = [.shaderRead]
        let uvTex = try XCTUnwrap(device.makeTexture(descriptor: uvDesc))
        var uvData = [UInt8](repeating: 128, count: uvW * uvH * 2)
        uvTex.replace(
            region: MTLRegionMake2D(0, 0, uvW, uvH), mipmapLevel: 0,
            withBytes: &uvData, bytesPerRow: uvW * 2
        )

        let depthW = 256, depthH = 192
        let dDesc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .r32Float, width: depthW, height: depthH, mipmapped: false
        )
        dDesc.usage = [.shaderRead]
        let dTex = try XCTUnwrap(device.makeTexture(descriptor: dDesc))
        var depthData = [Float](repeating: 0.5, count: depthW * depthH)
        dTex.replace(
            region: MTLRegionMake2D(0, 0, depthW, depthH), mipmapLevel: 0,
            withBytes: &depthData, bytesPerRow: depthW * MemoryLayout<Float>.stride
        )

        let frame = GPUFrameSnapshot(
            yTex: yTex, cbcrTex: uvTex, depthTex: dTex,
            obsWidth: obsW, obsHeight: obsH, depthWidth: depthW, depthHeight: depthH,
            K: k, arkitWorldFromCam: matrix_identity_float4x4, timestamp: 0
        )

        let result = try renderer.polishPoseEdges(
            mesh: mesh, frame: frame, basePoseCentered: base
        )
        XCTAssertTrue(result.moved)
        XCTAssertGreaterThan(result.polishedEdgeScore, result.baseEdgeScore)

        let transBefore = SilhouetteEdgePolish.translationDistance(truth, base)
        let transAfter = SilhouetteEdgePolish.translationDistance(truth, result.poseCentered)
        let rotBefore = SilhouetteEdgePolish.rotationAngle(truth, base)
        let rotAfter = SilhouetteEdgePolish.rotationAngle(truth, result.poseCentered)
        XCTAssertLessThan(transAfter, transBefore * 0.6)
        XCTAssertLessThan(rotAfter, rotBefore * 0.7)
        // Hard bounds remain respected.
        XCTAssertLessThanOrEqual(
            SilhouetteEdgePolish.translationDistance(base, result.poseCentered),
            SilhouetteEdgePolish.maxTranslationMeters + 1e-5
        )
        XCTAssertLessThanOrEqual(
            SilhouetteEdgePolish.rotationAngle(base, result.poseCentered),
            SilhouetteEdgePolish.maxRotationRadians + 1e-4
        )
    }
}
