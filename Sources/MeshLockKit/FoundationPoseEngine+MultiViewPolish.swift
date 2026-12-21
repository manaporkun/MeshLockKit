import Foundation
import simd

extension FoundationPoseEngine {
    private struct MultiViewPolishState {
        let viewSlot: Int
        let bufferSlot: Int
        let view: MultiViewPolishView
        let tzBase: Float
        var referencePose: simd_float4x4
        var crop: CropWindow
        var halfPixelNative: Float
        var sampleCount: Int
        var reextracted: Bool
    }

    private func meanMultiViewEdgeScores(
        states: [MultiViewPolishState],
        poses0: [simd_float4x4],
        sigmas: [Float]
    ) throws -> [Float] {
        guard !states.isEmpty, !poses0.isEmpty else { return [] }
        let requests = states.enumerated().map { (i, state) in
            EdgeScoreViewRequest(
                slot: state.bufferSlot,
                frame: state.view.frame,
                basePoseCentered: state.referencePose,
                posesCentered: poses0.map { state.view.relativeTransform * $0 },
                sampleCount: state.sampleCount,
                sigma: sigmas[i],
                halfPixelNative: state.halfPixelNative
            )
        }
        let perViewScores = try renderer.edgePolishScoresBatch(requests: requests)
        let viewCount = Float(states.count)
        return (0..<poses0.count).map { candidateIdx in
            var total: Float = 0
            for viewIdx in 0..<states.count {
                total += perViewScores[viewIdx][candidateIdx].edgeScore
            }
            return total / viewCount
        }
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
        let startDiag = renderer.edgePolishDiagnostics
        defer { renderer.recordLastEdgePolishDiagnostics(since: startDiag) }

        guard let referenceView = views.first,
              SilhouetteEdgePolish.isPlausible(
                  score: referenceView.baseScore,
                  comp: referenceView.baseComponents,
                  poseCentered: basePoseCentered
              ) else { return nil }
        let S = SilhouetteEdgePolish.renderSize

        struct CandidateViewSetup {
            let viewSlot: Int
            let bufferSlot: Int
            let view: MultiViewPolishView
            let basePoseV: simd_float4x4
            let crop: CropWindow
        }

        var setups: [CandidateViewSetup] = []
        setups.reserveCapacity(views.count)
        for (slot, view) in views.enumerated() {
            if slot > 0 && view.baseComponents.validFraction < 0.15 { continue }
            let basePoseV = view.relativeTransform * basePoseCentered
            let crop = PoseMath.computeCropWindow(
                poseCentered: basePoseV, K: view.frame.K, meshDiameter: mesh.diameter,
                cropRatio: SilhouetteEdgePolish.cropRatio, outSize: S
            )
            setups.append(CandidateViewSetup(
                viewSlot: slot,
                bufferSlot: setups.count,
                view: view,
                basePoseV: basePoseV,
                crop: crop
            ))
        }
        guard !setups.isEmpty else { return nil }

        let extractRequests = setups.map { setup in
            EdgeSampleExtractionRequest(
                slot: setup.bufferSlot,
                frame: setup.view.frame,
                poseCentered: setup.basePoseV,
                crop: setup.crop
            )
        }
        let sampleCounts = try renderer.extractEdgeSamplesBatch(
            mesh: mesh, requests: extractRequests
        )

        var states: [MultiViewPolishState] = []
        states.reserveCapacity(setups.count)
        for (idx, setup) in setups.enumerated() {
            let count = sampleCounts[idx]
            guard count >= 16 else {
                if setup.viewSlot == 0 { return nil }
                continue
            }
            states.append(MultiViewPolishState(
                viewSlot: setup.viewSlot,
                bufferSlot: setup.bufferSlot,
                view: setup.view,
                tzBase: max(setup.basePoseV.columns.3.z, 0.05),
                referencePose: setup.basePoseV,
                crop: setup.crop,
                halfPixelNative: 0.5 * (setup.crop.right - setup.crop.left) / Float(S),
                sampleCount: count,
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
            var currentScore = try meanMultiViewEdgeScores(
                states: states, poses0: [current0], sigmas: sigmas
            )[0]
            var lambda = SilhouetteEdgePolish.initialLambda

            for _ in 0..<stage.maxIterations {
                let irlsRequests = states.enumerated().map { (i, state) in
                    let poseV = state.view.relativeTransform * current0
                    let config = configs[i]
                    return EdgeIrlsViewRequest(
                        slot: state.bufferSlot,
                        frame: state.view.frame,
                        poseCentered: poseV,
                        referencePose: state.referencePose,
                        sampleCount: state.sampleCount,
                        sigma: config.sigma,
                        halfPixelNative: state.halfPixelNative,
                        radiusPx: config.radiusPx,
                        stepPx: config.stepPx,
                        gridCount: config.gridCount,
                        residualScalePx: config.residualScalePx,
                        ambiguityGuardPx: config.ambiguityGuardPx
                    )
                }
                let systems = try renderer.edgeIrlsSystemsBatch(requests: irlsRequests)
                var transformedSystems: [EdgeNormalSystem] = []
                transformedSystems.reserveCapacity(states.count)
                for (i, system) in systems.enumerated() {
                    if system.inlierCount >= SilhouetteEdgePolish.minInliers,
                       system.weightSum > 1e-6 {
                        transformedSystems.append(SilhouetteEdgePolish.transformNormalSystem(
                            system, byRelativeRotation: states[i].view.relativeRotation
                        ))
                    }
                }
                guard !transformedSystems.isEmpty else { break }
                let totalSystem = SilhouetteEdgePolish.sumNormalSystems(transformedSystems)
                let rotationFraction = SilhouetteEdgePolish.rotationAngle(
                    basePoseCentered, current0
                ) / SilhouetteEdgePolish.maxRotationRadians
                let candidates = SilhouetteEdgePolish.backtrackCandidates(
                    system: totalSystem,
                    base: basePoseCentered,
                    current: current0,
                    lambda: lambda,
                    rotationFraction: rotationFraction
                )
                guard !candidates.isEmpty else { break }
                let candidateScores = try meanMultiViewEdgeScores(
                    states: states,
                    poses0: candidates.map(\.pose),
                    sigmas: sigmas
                )
                guard let selected = SilhouetteEdgePolish.selectAcceptedCandidate(
                    candidates: candidates,
                    scores: candidateScores,
                    currentScore: currentScore
                ) else { break }
                current0 = selected.pose
                currentScore = selected.score
                moved = true
                lambda = selected.nextLambda
            }

            // Refresh each view's high-resolution contour once if rotation moved > 1.5°.
            var reextractIndices: [Int] = []
            var reextractPoses: [simd_float4x4] = []
            var reextractCrops: [CropWindow] = []
            var reextractRequests: [EdgeSampleExtractionRequest] = []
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
                    reextractIndices.append(i)
                    reextractPoses.append(poseV)
                    reextractCrops.append(newCrop)
                    reextractRequests.append(EdgeSampleExtractionRequest(
                        slot: states[i].bufferSlot,
                        frame: states[i].view.frame,
                        poseCentered: poseV,
                        crop: newCrop
                    ))
                }
            }
            if !reextractRequests.isEmpty {
                let newCounts = try renderer.extractEdgeSamplesBatch(
                    mesh: mesh, requests: reextractRequests
                )
                var fallbackIndices: [Int] = []
                var fallbackRequests: [EdgeSampleExtractionRequest] = []
                for reqIdx in 0..<reextractIndices.count {
                    let stateIdx = reextractIndices[reqIdx]
                    let newCount = newCounts[reqIdx]
                    if newCount >= 16 {
                        let newCrop = reextractCrops[reqIdx]
                        states[stateIdx].referencePose = reextractPoses[reqIdx]
                        states[stateIdx].crop = newCrop
                        states[stateIdx].sampleCount = newCount
                        states[stateIdx].halfPixelNative =
                            0.5 * (newCrop.right - newCrop.left) / Float(S)
                    } else {
                        fallbackIndices.append(stateIdx)
                        fallbackRequests.append(EdgeSampleExtractionRequest(
                            slot: states[stateIdx].bufferSlot,
                            frame: states[stateIdx].view.frame,
                            poseCentered: states[stateIdx].referencePose,
                            crop: states[stateIdx].crop
                        ))
                    }
                }
                if !fallbackRequests.isEmpty {
                    let restoredCounts = try renderer.extractEdgeSamplesBatch(
                        mesh: mesh, requests: fallbackRequests
                    )
                    for (idx, stateIdx) in fallbackIndices.enumerated() {
                        states[stateIdx].sampleCount = restoredCounts[idx]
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
        let verifyRequests = states.map { state in
            let verifySigma = SilhouetteEdgePolish.verifySigma(
                K: state.view.frame.K, tz: state.tzBase
            )
            let baseV = state.view.relativeTransform * basePoseCentered
            let currentV = state.view.relativeTransform * current0
            return EdgeScoreViewRequest(
                slot: state.bufferSlot,
                frame: state.view.frame,
                basePoseCentered: state.referencePose,
                posesCentered: [baseV, currentV],
                sampleCount: state.sampleCount,
                sigma: verifySigma,
                halfPixelNative: state.halfPixelNative
            )
        }
        let verifyResults = try renderer.edgePolishScoresBatch(requests: verifyRequests)
        var polishedMeanAccum: Float = 0
        var baseMeanAccum: Float = 0
        for verify in verifyResults {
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
