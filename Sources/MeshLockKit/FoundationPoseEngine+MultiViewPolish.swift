import Foundation
import simd

extension FoundationPoseEngine {
    private struct MultiViewPolishState {
        let viewSlot: Int
        let view: MultiViewPolishView
        let tzBase: Float
        var referencePose: simd_float4x4
        var halfPixelNative: Float
        var samples: [EdgeSample]
        var reextracted: Bool
    }

    private func meanMultiViewEdgeScore(
        states: [MultiViewPolishState],
        pose0: simd_float4x4,
        sigmas: [Float]
    ) throws -> Float {
        var total: Float = 0
        for (i, state) in states.enumerated() {
            renderer.loadEdgeSamples(state.samples)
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
        let S = SilhouetteEdgePolish.renderSize

        var states: [MultiViewPolishState] = []
        for (slot, view) in views.enumerated() {
            if slot > 0 && view.baseComponents.validFraction < 0.15 { continue }
            let basePoseV = view.relativeTransform * basePoseCentered
            let crop = PoseMath.computeCropWindow(
                poseCentered: basePoseV, K: view.frame.K, meshDiameter: mesh.diameter,
                cropRatio: SilhouetteEdgePolish.cropRatio, outSize: S
            )
            let samples = try renderer.extractEdgeSamples(
                mesh: mesh, frame: view.frame, poseCentered: basePoseV, crop: crop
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
                    renderer.loadEdgeSamples(state.samples)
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
                    let newSamples = try renderer.extractEdgeSamples(
                        mesh: mesh, frame: states[i].view.frame, poseCentered: poseV, crop: newCrop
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
            renderer.loadEdgeSamples(state.samples)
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
        let referenceFrame = renderer.withForegroundMask(referenceView.foregroundMask, on: referenceView.frame)
        let preComp = try rescoreSinglePose(frame: referenceFrame, poseCentered: current0)
        guard SilhouetteEdgePolish.shouldAccept(
            highResBase: baseMean, highResPolished: polishedMean,
            baseComp: referenceView.baseComponents, polishedComp: preComp
        ) else { return nil }
        let refPair = try rescorePosePair(
            frame: referenceFrame,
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
            let viewFrame = renderer.withForegroundMask(view.foregroundMask, on: view.frame)
            let baseV = state.view.relativeTransform * basePoseCentered
            let currentV = state.view.relativeTransform * current0
            let pair = try rescorePosePair(
                frame: viewFrame, posesCentered: [baseV, currentV]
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
