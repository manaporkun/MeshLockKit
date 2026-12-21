import Foundation
import simd

/// Result of the high-resolution GPU silhouette edge search (before the final physics/ScoreNet guard).
struct SilhouetteEdgePolishSearchResult: Sendable {
    let poseCentered: simd_float4x4
    let baseEdgeScore: Float
    let polishedEdgeScore: Float
    let moved: Bool
}

/// Accumulated 6x6 damped Gauss-Newton / IRLS normal equations from the GPU correspondence kernel.
/// All entries are produced in Float on the GPU per threadgroup and summed in Double on the CPU.
struct EdgeNormalSystem: Sendable {
    /// Row-major symmetric 6x6 H = sum_i w_i J_i^T J_i (scaled parameters).
    var h: [Double]
    /// 6-vector b = sum_i w_i J_i^T r_i (scaled parameters, pixels).
    var b: [Double]
    var weightSum: Double
    var inlierCount: Int
    var matchedCount: Int
    var weightedResidual: Double

    static let empty = EdgeNormalSystem(
        h: [Double](repeating: 0, count: 36),
        b: [Double](repeating: 0, count: 6),
        weightSum: 0, inlierCount: 0, matchedCount: 0, weightedResidual: 0
    )
}

/// Pure geometry, trigger, 6-DoF solver and safety-guard logic for the bounded post-refine RGB
/// silhouette edge polish. Kept separate from Metal/CoreML so every guard and solver step can be
/// unit-tested deterministically.
enum SilhouetteEdgePolish {
    static let maxTranslationMeters: Float = 0.006
    static let maxRotationRadians: Float = 3.5 * Float.pi / 180.0
    static let cropRatio: Float = 1.25
    static let renderSize: Int = 384
    static let maxCandidatesPerBatch: Int = 16
    static let sampleCapacity: Int = 8192
    static let translationDepthScale: Float = 0.5
    static let minRelativeImprovement: Float = 0.15
    static let strongHighResGain: Float = 0.40
    static let standardEdgeTolerance: Float = 0.003
    static let strongStandardEdgeRelativeDrop: Float = 0.30
    static let minimumHandoffEdge: Float = 0.12
    static let standardInlierTolerance: Float = 0.025
    static let strongInlierTolerance: Float = 0.030
    static let standardViolationTolerance: Float = 0.015
    static let standardCoverageTolerance: Float = 0.020
    static let strongCoverageTolerance: Float = 0.030
    static let scoreCrossTolerance: Float = 0.75

    /// Include sharp internal self-occlusion depth-step rims in addition to the outer silhouette.
    static let includeSelfOcclusionEdges = false
    static let selfOcclusionMinJumpMeters: Float = 0.012
    static let selfOcclusionRadiusJumpScale: Float = 0.12

    /// Re-extract high-resolution contour samples once if rotation moved beyond this angle.
    static let reextractRotationRadians: Float = 1.5 * Float.pi / 180.0

    /// Correspondence confidence / robust thresholds (pixels and edge-score units).
    static let minEdgeScore: Float = 0.05
    static let strongEdgeScore: Float = 0.18
    static let minInliers: Int = 16

    /// LM damping bounds.
    static let initialLambda: Double = 1e-3
    static let minLambda: Double = 1e-8
    static let maxLambda: Double = 1e5
    static let lambdaIncrease: Double = 10.0
    static let lambdaDecrease: Double = 0.3
    static let maxBacktracks: Int = 3
    static let minScoreImprovement: Float = 1e-6
    static let minScaledStepNorm: Double = 2e-3

    /// Coarse-to-fine coupled 6-DoF LM schedule. Radii/sigmas are derived geometry-agnostically
    /// from the maximum pixel displacement allowed by the displacement clamp at the current depth.
    struct Stage: Sendable {
        let radiusFraction: Float
        let minRadiusPx: Float
        let maxRadiusPx: Float
        let gridCount: Int
        let maxIterations: Int
        let sigmaFraction: Float
        let minSigma: Float
        let maxSigma: Float
        let residualScaleFraction: Float
        let minResidualScalePx: Float
    }

    static let stages: [Stage] = [
        Stage(radiusFraction: 1.0, minRadiusPx: 5.0, maxRadiusPx: 14.0, gridCount: 25,
              maxIterations: 4, sigmaFraction: 0.28, minSigma: 1.6, maxSigma: 4.0,
              residualScaleFraction: 0.75, minResidualScalePx: 2.0),
        Stage(radiusFraction: 0.50, minRadiusPx: 3.0, maxRadiusPx: 7.0, gridCount: 17,
              maxIterations: 4, sigmaFraction: 0.26, minSigma: 1.0, maxSigma: 2.2,
              residualScaleFraction: 0.75, minResidualScalePx: 1.5),
        Stage(radiusFraction: 0.25, minRadiusPx: 1.5, maxRadiusPx: 3.5, gridCount: 13,
              maxIterations: 3, sigmaFraction: 0.24, minSigma: 0.75, maxSigma: 1.4,
              residualScaleFraction: 0.75, minResidualScalePx: 1.0),
    ]

    struct StageConfiguration: Sendable {
        let radiusPx: Float
        let sigma: Float
        let stepPx: Float
        let gridCount: Int
        let residualScalePx: Float
        let ambiguityGuardPx: Float
        let maxIterations: Int
    }

    /// Maximum image-plane displacement (pixels) allowed by the hard clamp at the current depth.
    static func maxShiftPixels(meshRadius: Float, K: simd_float3x3, tz: Float) -> Float {
        let focal = max(K[0][0], K[1][1])
        let pixelsPerMeter = focal / max(tz, 0.05)
        let radius = max(meshRadius, 0.02)
        return (maxTranslationMeters + maxRotationRadians * radius) * pixelsPerMeter
    }

    static func stageConfiguration(
        stageIndex: Int,
        meshRadius: Float,
        K: simd_float3x3,
        tz: Float
    ) -> StageConfiguration {
        let stage = stages[max(0, min(stageIndex, stages.count - 1))]
        let maxShift = maxShiftPixels(meshRadius: meshRadius, K: K, tz: tz)
        let radius = min(max(maxShift * stage.radiusFraction, stage.minRadiusPx), stage.maxRadiusPx)
        let sigma = min(max(radius * stage.sigmaFraction, stage.minSigma), stage.maxSigma)
        let step = 2.0 * radius / Float(max(stage.gridCount - 1, 1))
        let residualScale = max(radius * stage.residualScaleFraction, stage.minResidualScalePx)
        let guardPx = max(2.0 * sigma, 2.0 * step)
        return StageConfiguration(
            radiusPx: radius, sigma: sigma, stepPx: step, gridCount: stage.gridCount,
            residualScalePx: residualScale, ambiguityGuardPx: guardPx,
            maxIterations: stage.maxIterations
        )
    }

    /// Only plausible in-distribution winners may run polish; OOD/empty/wrong poses bypass it at zero cost.
    static func isPlausible(
        score: Float,
        comp: RerankComponents,
        poseCentered: simd_float4x4
    ) -> Bool {
        guard FoundationPoseEngine.passesPrecisionNeuralGate(score),
              comp.validFraction >= 0.15,
              comp.inlierFraction >= 0.40,
              comp.edgeScore >= 0.10,
              comp.tz > 0.05, comp.tz < 4.5,
              isFinite(poseCentered) else { return false }
        return true
    }

    static func isFinite(_ pose: simd_float4x4) -> Bool {
        for c in 0..<4 {
            for r in 0..<4 where !pose[c][r].isFinite { return false }
        }
        return true
    }

    static func rotationMatrix(_ pose: simd_float4x4) -> simd_float3x3 {
        simd_float3x3(
            SIMD3(pose.columns.0.x, pose.columns.0.y, pose.columns.0.z),
            SIMD3(pose.columns.1.x, pose.columns.1.y, pose.columns.1.z),
            SIMD3(pose.columns.2.x, pose.columns.2.y, pose.columns.2.z)
        )
    }

    static func translation(_ pose: simd_float4x4) -> SIMD3<Float> {
        SIMD3(pose.columns.3.x, pose.columns.3.y, pose.columns.3.z)
    }

    static func makePose(rotation: simd_float3x3, translation: SIMD3<Float>) -> simd_float4x4 {
        simd_float4x4(columns: (
            SIMD4<Float>(rotation.columns.0, 0),
            SIMD4<Float>(rotation.columns.1, 0),
            SIMD4<Float>(rotation.columns.2, 0),
            SIMD4<Float>(translation, 1)
        ))
    }

    static func rotationAngle(_ a: simd_float4x4, _ b: simd_float4x4) -> Float {
        let relative = rotationMatrix(a).transpose * rotationMatrix(b)
        let trace = relative[0][0] + relative[1][1] + relative[2][2]
        return acos(min(1, max(-1, (trace - 1) * 0.5)))
    }

    static func translationDistance(_ a: simd_float4x4, _ b: simd_float4x4) -> Float {
        simd_distance(translation(a), translation(b))
    }

    /// Hard clamp of any candidate pose to the bounded displacement from the RefineNet winner:
    /// mesh-center translation ≤ 6.0 mm and rotation ≤ 3.5°.
    static func clamp(base: simd_float4x4, candidate: simd_float4x4) -> simd_float4x4 {
        guard isFinite(base), isFinite(candidate) else { return base }
        let baseT = translation(base)
        var t = translation(candidate)
        let dt = t - baseT
        let dtLen = simd_length(dt)
        if dtLen > maxTranslationMeters {
            t = baseT + dt * (maxTranslationMeters / dtLen)
        }

        let rBase = rotationMatrix(base)
        var rCand = rotationMatrix(candidate)
        // Orthonormalize the candidate rotation before measuring/clamping it.
        rCand = simd_float3x3(simd_normalize(simd_quatf(rCand)))
        let relative = rBase.transpose * rCand
        let trace = relative[0][0] + relative[1][1] + relative[2][2]
        let angle = acos(min(1, max(-1, (trace - 1) * 0.5)))
        var rOut = rCand
        if angle > maxRotationRadians {
            let sinAngle = sin(angle)
            var axis = SIMD3<Float>(1, 0, 0)
            if sinAngle > 1e-5 {
                let v = SIMD3<Float>(
                    relative[1][2] - relative[2][1],
                    relative[2][0] - relative[0][2],
                    relative[0][1] - relative[1][0]
                ) / (2.0 * sinAngle)
                if simd_length(v) > 1e-5 { axis = simd_normalize(v) }
            }
            let clamped = simd_float3x3(simd_quatf(angle: maxRotationRadians * 0.9995, axis: axis))
            rOut = rBase * clamped
            rOut = simd_float3x3(simd_normalize(simd_quatf(rOut)))
        }
        return makePose(rotation: rOut, translation: t)
    }

    /// Left perturbation of the rotation with a camera-frame translation of the mesh center:
    /// `R' = exp(w) R`, `t' = t + dt`. A CAD point `X` maps to `p = R X + t`, so its camera-space
    /// motion is `δp = dt + w × (R X)`, where the rotation lever arm is the rotated CAD-local
    /// vector `q = R X = p - t` (rotation about the mesh center). This matches the exact 1x6
    /// Jacobian `J = [g, q × g]` used by the GPU correspondence kernel.
    static func applyingDelta(
        to pose: simd_float4x4,
        translationDelta: SIMD3<Float>,
        rotationDelta: SIMD3<Float>
    ) -> simd_float4x4 {
        let r = rotationMatrix(pose)
        let t = translation(pose)
        let deltaR = PoseMath.so3ExpMap(rotationDelta)
        let newR = deltaR * r
        let newT = t + translationDelta
        return makePose(rotation: newR, translation: newT)
    }

    /// Convert a scaled 6-vector LM step `z` (fractions of the clamp bounds) into a candidate pose
    /// relative to `current`, clamped to the hard displacement bounds around `base`.
    static func candidatePose(
        base: simd_float4x4,
        current: simd_float4x4,
        scaledStep: [Double]
    ) -> simd_float4x4? {
        guard scaledStep.count == 6 else { return nil }
        let ts = Double(maxTranslationMeters)
        let rs = Double(maxRotationRadians)
        for v in scaledStep where !v.isFinite { return nil }
        let dt = SIMD3<Float>(
            Float(scaledStep[0] * ts), Float(scaledStep[1] * ts), Float(scaledStep[2] * ts)
        )
        let dw = SIMD3<Float>(
            Float(scaledStep[3] * rs), Float(scaledStep[4] * rs), Float(scaledStep[5] * rs)
        )
        let candidate = applyingDelta(to: current, translationDelta: dt, rotationDelta: dw)
        return clamp(base: base, candidate: candidate)
    }

    // MARK: - 6x6 linear solver (Double precision)

    /// Solve a symmetric positive-definite 6x6 system `A x = b` with LDL^T factorization.
    /// Returns nil when `A` is not finite positive definite (singular / indefinite).
    static func solveSymmetric6x6(_ h: [Double], _ b: [Double]) -> [Double]? {
        guard h.count == 36, b.count == 6 else { return nil }
        for v in h where !v.isFinite { return nil }
        for v in b where !v.isFinite { return nil }
        var maxDiag = 0.0
        for i in 0..<6 { maxDiag = max(maxDiag, abs(h[i * 6 + i])) }
        guard maxDiag > 0 else { return nil }
        let tiny = maxDiag * 1e-15

        var l = [Double](repeating: 0, count: 36)
        var d = [Double](repeating: 0, count: 6)
        for i in 0..<6 { l[i * 6 + i] = 1 }
        for j in 0..<6 {
            var dj = h[j * 6 + j]
            for k in 0..<j {
                let ljk = l[j * 6 + k]
                dj -= ljk * ljk * d[k]
            }
            guard dj.isFinite, dj > tiny else { return nil }
            d[j] = dj
            for i in (j + 1)..<6 {
                var s = h[i * 6 + j]
                for k in 0..<j {
                    s -= l[i * 6 + k] * l[j * 6 + k] * d[k]
                }
                l[i * 6 + j] = s / dj
            }
        }
        // Forward substitution: L y = b.
        var y = [Double](repeating: 0, count: 6)
        for i in 0..<6 {
            var s = b[i]
            for k in 0..<i { s -= l[i * 6 + k] * y[k] }
            y[i] = s
        }
        // Diagonal solve, then back substitution: L^T x = z.
        for i in 0..<6 { y[i] /= d[i] }
        var x = [Double](repeating: 0, count: 6)
        for i in stride(from: 5, through: 0, by: -1) {
            var s = y[i]
            for k in (i + 1)..<6 { s -= l[k * 6 + i] * x[k] }
            x[i] = s
        }
        for v in x where !v.isFinite { return nil }
        return x
    }

    /// Prior/damping diagonal weights for the scaled 6-vector `[tx, ty, tz, rx, ry, rz]`.
    /// Depth (`tz`) receives stronger damping so 2D silhouette edges cannot trade scale against
    /// depth easily, and rotations are damped more as they approach the hard rotation bound.
    static func priorWeights(rotationFraction: Float) -> [Double] {
        let f = min(max(Double(rotationFraction), 0.0), 1.0)
        let rot = 1.0 + 2.0 * f * f
        return [1.0, 1.0, 1.8, rot, rot, rot]
    }

    /// Solve the damped LM normal equations with a fallback schedule if the factorization fails.
    static func solveDampedNormalEquations(
        h: [Double],
        b: [Double],
        lambda: Double,
        priorWeights: [Double] = [1, 1, 1, 1, 1, 1]
    ) -> [Double]? {
        guard h.count == 36, b.count == 6, priorWeights.count == 6 else { return nil }
        var trace = 0.0
        for i in 0..<6 { trace += h[i * 6 + i] }
        let scale = max(trace / 6.0, 1e-12)
        var lambdaTry = max(lambda, 1e-12)
        for _ in 0..<3 {
            var damped = h
            for i in 0..<6 {
                damped[i * 6 + i] += lambdaTry * scale * priorWeights[i]
            }
            if let x = solveSymmetric6x6(damped, b) { return x }
            lambdaTry *= 10.0
        }
        return nil
    }

    /// Scaled LM step for an accumulated correspondence system.
    static func levMarStep(
        system: EdgeNormalSystem,
        lambda: Double,
        rotationFraction: Float
    ) -> [Double]? {
        solveDampedNormalEquations(
            h: system.h, b: system.b, lambda: lambda,
            priorWeights: priorWeights(rotationFraction: rotationFraction)
        )
    }

    /// Precomputed Levenberg-Marquardt damping candidate ready for batched GPU scoring.
    struct LMBacktrackCandidate: Sendable {
        let pose: simd_float4x4
        let trialLambda: Double
    }

    /// Selected Levenberg-Marquardt backtrack candidate and updated damping factor.
    struct LMBacktrackSelection: Sendable {
        let pose: simd_float4x4
        let score: Float
        let nextLambda: Double
        let candidateIndex: Int
    }

    /// Precompute all valid LM backtrack damping candidates for one iteration on the CPU.
    /// Produces the exact same ordered candidate sequence as sequential backtracking.
    static func backtrackCandidates(
        system: EdgeNormalSystem,
        base: simd_float4x4,
        current: simd_float4x4,
        lambda: Double,
        rotationFraction: Float
    ) -> [LMBacktrackCandidate] {
        var candidates: [LMBacktrackCandidate] = []
        candidates.reserveCapacity(maxBacktracks)
        var trialLambda = lambda
        for _ in 0..<maxBacktracks {
            guard let step = levMarStep(
                system: system, lambda: trialLambda, rotationFraction: rotationFraction
            ) else {
                trialLambda = min(trialLambda * lambdaIncrease, maxLambda)
                continue
            }
            var stepNorm = 0.0
            for v in step { stepNorm += v * v }
            stepNorm = sqrt(stepNorm)
            if stepNorm < minScaledStepNorm {
                break
            }
            guard let candidate = candidatePose(
                base: base, current: current, scaledStep: step
            ) else {
                trialLambda = min(trialLambda * lambdaIncrease, maxLambda)
                continue
            }
            if translationDistance(current, candidate) < 1e-7,
               rotationAngle(current, candidate) < 1e-7 {
                trialLambda = min(trialLambda * lambdaIncrease, maxLambda)
                continue
            }
            candidates.append(LMBacktrackCandidate(pose: candidate, trialLambda: trialLambda))
            trialLambda = min(trialLambda * lambdaIncrease, maxLambda)
            if trialLambda >= maxLambda { break }
        }
        return candidates
    }

    /// Select the first scored backtrack candidate in order that improves on `currentScore`
    /// by at least `minScoreImprovement`, matching sequential LM acceptance semantics.
    static func selectAcceptedCandidate(
        candidates: [LMBacktrackCandidate],
        scores: [Float],
        currentScore: Float
    ) -> LMBacktrackSelection? {
        let count = min(candidates.count, scores.count)
        for index in 0..<count {
            let candidateScore = scores[index]
            if candidateScore > currentScore + minScoreImprovement {
                let nextLambda = max(candidates[index].trialLambda * lambdaDecrease, minLambda)
                return LMBacktrackSelection(
                    pose: candidates[index].pose,
                    score: candidateScore,
                    nextLambda: nextLambda,
                    candidateIndex: index
                )
            }
        }
        return nil
    }

    // MARK: - Multi-view normal-system adjoint transform

    /// Transform an `EdgeNormalSystem` accumulated in another view's scaled
    /// `[dt/s_t, dw/s_r]` parameterization into the reference view's parameterization.
    ///
    /// The relative OpenCV camera rotation `R` maps reference-camera perturbation
    /// vectors into the other view's camera axes (`dt_v = R dt_0`, `dw_v = R dw_0`),
    /// so the 6-vector transform is the block-diagonal adjoint `Q = blockdiag(R, R)`.
    /// With `H_ref = Q^T H_v Q` and `b_ref = Q^T b_v`, each 3x3 block transforms as
    /// `R^T * H_block * R` and each 3-vector as `R^T * b_block`. All arithmetic is
    /// performed in Double precision.
    static func transformNormalSystem(
        _ system: EdgeNormalSystem,
        byRelativeRotation rotation: simd_float3x3
    ) -> EdgeNormalSystem {
        guard system.h.count == 36, system.b.count == 6 else { return system }
        // Recover the closest exact Double-precision SO(3) rotation from the Float matrix
        // (Float entries carry ~1e-7 orthonormality error, which would otherwise seed ~1e-8
        // drift into the solve equivalence and the adjoint invariants).
        var c0 = [Double(rotation.columns.0.x), Double(rotation.columns.0.y), Double(rotation.columns.0.z)]
        var c1 = [Double(rotation.columns.1.x), Double(rotation.columns.1.y), Double(rotation.columns.1.z)]
        let c2Raw = [Double(rotation.columns.2.x), Double(rotation.columns.2.y), Double(rotation.columns.2.z)]
        func normalize3(_ v: [Double]) -> [Double] {
            let len = sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
            return len > 1e-15 ? v.map { $0 / len } : [1, 0, 0]
        }
        func dot3(_ a: [Double], _ b: [Double]) -> Double {
            a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
        }
        c0 = normalize3(c0)
        let projection = dot3(c1, c0)
        c1 = normalize3([c1[0] - projection * c0[0], c1[1] - projection * c0[1], c1[2] - projection * c0[2]])
        var c2 = [
            c0[1] * c1[2] - c0[2] * c1[1],
            c0[2] * c1[0] - c0[0] * c1[2],
            c0[0] * c1[1] - c0[1] * c1[0],
        ]
        if dot3(c2, c2Raw) < 0 { c2 = c2.map { -$0 } }
        var r = [Double](repeating: 0, count: 9) // row-major 3x3
        let columns = [c0, c1, c2]
        for row in 0..<3 {
            for col in 0..<3 {
                r[row * 3 + col] = columns[col][row]
            }
        }
        // X = R^T * A * R for a 3x3 block A stored row-major.
        func transformBlock(_ a: [Double]) -> [Double] {
            var tmp = [Double](repeating: 0, count: 9) // A * R
            for i in 0..<3 {
                for j in 0..<3 {
                    var sum = 0.0
                    for k in 0..<3 { sum += a[i * 3 + k] * r[k * 3 + j] }
                    tmp[i * 3 + j] = sum
                }
            }
            var out = [Double](repeating: 0, count: 9) // R^T * tmp
            for i in 0..<3 {
                for j in 0..<3 {
                    var sum = 0.0
                    for k in 0..<3 { sum += r[k * 3 + i] * tmp[k * 3 + j] }
                    out[i * 3 + j] = sum
                }
            }
            return out
        }
        var h = [Double](repeating: 0, count: 36)
        for blockRow in 0..<2 {
            for blockCol in 0..<2 {
                var block = [Double](repeating: 0, count: 9)
                for i in 0..<3 {
                    for j in 0..<3 {
                        block[i * 3 + j] = system.h[(blockRow * 3 + i) * 6 + (blockCol * 3 + j)]
                    }
                }
                let transformed = transformBlock(block)
                for i in 0..<3 {
                    for j in 0..<3 {
                        h[(blockRow * 3 + i) * 6 + (blockCol * 3 + j)] = transformed[i * 3 + j]
                    }
                }
            }
        }
        var b = [Double](repeating: 0, count: 6)
        for block in 0..<2 {
            for i in 0..<3 {
                var sum = 0.0
                for j in 0..<3 { sum += r[j * 3 + i] * Double(system.b[block * 3 + j]) }
                b[block * 3 + i] = sum
            }
        }
        return EdgeNormalSystem(
            h: h, b: b, weightSum: system.weightSum, inlierCount: system.inlierCount,
            matchedCount: system.matchedCount, weightedResidual: system.weightedResidual
        )
    }

    /// Sum a collection of edge normal systems (already expressed in the same reference
    /// view parameterization). Returns `.empty` for an empty collection.
    static func sumNormalSystems(_ systems: [EdgeNormalSystem]) -> EdgeNormalSystem {
        guard let first = systems.first else { return .empty }
        var h = first.h
        var b = first.b
        var weightSum = first.weightSum
        var inlierCount = first.inlierCount
        var matchedCount = first.matchedCount
        var weightedResidual = first.weightedResidual
        for system in systems.dropFirst() {
            if h.count == 36, system.h.count == 36 {
                for i in 0..<36 { h[i] += system.h[i] }
            }
            if b.count == 6, system.b.count == 6 {
                for i in 0..<6 { b[i] += system.b[i] }
            }
            weightSum += system.weightSum
            inlierCount += system.inlierCount
            matchedCount += system.matchedCount
            weightedResidual += system.weightedResidual
        }
        return EdgeNormalSystem(
            h: h, b: b, weightSum: weightSum, inlierCount: inlierCount,
            matchedCount: matchedCount, weightedResidual: weightedResidual
        )
    }

    /// Exact 1x6 image-plane Jacobian of the normal-projected residual along `imageNormal` for a
    /// camera-space point `cam = R X + t` with rotated CAD-local lever arm `rotatedLocal = R X`:
    /// `J = [g.x, g.y, g.z, (q × g).x, (q × g).y, (q × g).z]` where
    /// `g = nx * du/dp + ny * dv/dp` and `M = [[fx/z, 0, -fx x/z²], [0, fy/z, -fy y/z²]]`.
    /// Matches the pose perturbation `R' = exp(w) R`, `t' = t + dt` (`δp = dt + w × q`).
    static func projectedPointJacobian(
        cam: SIMD3<Double>,
        rotatedLocal: SIMD3<Double>,
        imageNormal: SIMD2<Double>,
        fx: Double,
        fy: Double
    ) -> [Double]? {
        guard cam.z.isFinite, cam.z > 1e-6, fx.isFinite, fy.isFinite else { return nil }
        let invZ = 1.0 / cam.z
        let invZ2 = invZ * invZ
        let g = SIMD3<Double>(
            imageNormal.x * fx * invZ,
            imageNormal.y * fy * invZ,
            imageNormal.x * (-fx * cam.x * invZ2) + imageNormal.y * (-fy * cam.y * invZ2)
        )
        let cross = SIMD3<Double>(
            rotatedLocal.y * g.z - rotatedLocal.z * g.y,
            rotatedLocal.z * g.x - rotatedLocal.x * g.z,
            rotatedLocal.x * g.y - rotatedLocal.y * g.x
        )
        return [g.x, g.y, g.z, cross.x, cross.y, cross.z]
    }

    /// Geometry-aware Gaussian derivative scale for one coarse-to-fine round, scaled to the
    /// projected object distance so the capture basin covers the displacement clamp across
    /// working distances while the fine round localizes to sub-pixel silhouette edges.
    static func sigma(
        translationStep: Float,
        roundIndex: Int,
        K: simd_float3x3,
        tz: Float
    ) -> Float {
        let focal = max(K[0][0], K[1][1])
        let pixelsPerMeter = focal / max(tz, 0.05)
        let stepPixels = translationStep * pixelsPerMeter
        switch roundIndex {
        case 0: return min(max(stepPixels * 1.6, 1.5), 14.0)
        case 1: return min(max(stepPixels * 1.4, 1.0), 8.0)
        default: return min(max(stepPixels * 1.5, 0.9), 4.0)
        }
    }

    /// Fixed fine verification scale, matching the previous polish evaluation objective.
    static func verifySigma(K: simd_float3x3, tz: Float) -> Float {
        sigma(translationStep: 0.0004, roundIndex: 2, K: K, tz: tz)
    }

    /// Mandatory safety guard: accept the polished pose only when the high-resolution oriented
    /// RGB edge objective improves by a real margin AND the exact standard rerank metrics and
    /// ScoreNet logit do not regress.
    static func shouldAccept(
        highResBase: Float,
        highResPolished: Float,
        baseComp: RerankComponents,
        polishedComp: RerankComponents,
        baseScore: Float? = nil,
        polishedScore: Float? = nil
    ) -> Bool {
        guard highResBase.isFinite, highResPolished.isFinite,
              baseComp.inlierFraction.isFinite, polishedComp.inlierFraction.isFinite,
              baseComp.violationFraction.isFinite, polishedComp.violationFraction.isFinite,
              baseComp.edgeScore.isFinite, polishedComp.edgeScore.isFinite else { return false }
        // A real margin, not pixel/edge noise: require a >=15% relative jump (or 0.0015 floor).
        let margin = max(0.0015, minRelativeImprovement * max(highResBase, 0.0))
        guard highResPolished >= highResBase + margin else { return false }
        // The standard rerank edge score is computed on a coarse 160x160 score crop, so a few
        // native pixels of genuine silhouette motion can quantize into a sizeable coarse-crop
        // edge drop. When the native-resolution contour objective improves strongly (>=40%)
        // and LiDAR support stays healthy, allow the coarse standard edge score to trade down
        // by up to 30% relative (never below the handoff edge floor) instead of blocking a real
        // geometric correction. Otherwise the original strict tolerances apply unchanged.
        let relativeGain = highResBase > 1e-6 ? (highResPolished - highResBase) / highResBase : 0
        let strongGain = relativeGain >= strongHighResGain
        let standardEdgeOK = polishedComp.edgeScore >= baseComp.edgeScore - standardEdgeTolerance
        let strongEdgeOK = strongGain
            && polishedComp.edgeScore >= baseComp.edgeScore * (1 - strongStandardEdgeRelativeDrop)
            && polishedComp.edgeScore >= minimumHandoffEdge
        guard standardEdgeOK || strongEdgeOK else { return false }
        let inlierTolerance = strongGain ? strongInlierTolerance : standardInlierTolerance
        guard polishedComp.inlierFraction >= baseComp.inlierFraction - inlierTolerance else { return false }
        guard polishedComp.violationFraction <= baseComp.violationFraction + standardViolationTolerance else { return false }
        if baseComp.foregroundCoverage >= 0 {
            let coverageTolerance = strongGain ? strongCoverageTolerance : standardCoverageTolerance
            guard polishedComp.foregroundCoverage >= 0,
                  polishedComp.foregroundCoverage >= baseComp.foregroundCoverage - coverageTolerance else { return false }
        }
        if let baseScore, let polishedScore {
            guard baseScore.isFinite, polishedScore.isFinite else { return false }
            // Lower ScoreCross logit is better. Compare relative scores from the same small batch.
            guard polishedScore <= baseScore + scoreCrossTolerance else { return false }
        }
        return true
    }
}
