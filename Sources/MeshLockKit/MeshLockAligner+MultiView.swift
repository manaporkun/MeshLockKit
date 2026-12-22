import Foundation
import simd

struct MultiViewZoneCandidate: Equatable, Sendable {
    let zoneIndex: Int
    let referenceScore: Float
    let supportMeanScore: Float
    let combinedScore: Float
}

private struct MultiViewAttemptOutcome {
    let result: MultiViewAlignmentResult?
    let fallbackReason: String?
}


private struct MultiViewActiveView {
    let inputIndex: Int
    let positioned: PositionedRGBDFrame
    let snapshot: GPUFrameSnapshot
    let detection: DINOv2CadDetector.DetectionResult
    let relativeTransform: simd_float4x4
    let relativeRotation: simd_float3x3
    let baselineMeters: Float
    let orbitDegrees: Float
}

private struct MultiViewEvaluatedState {
    let quality: LockQualityMetrics
    let gradeOverride: LockConfidenceGrade?
    let effectiveGrade: LockConfidenceGrade
    let agreement: Int
    let vetoed: Bool
    let consensusCredited: Bool
}

extension MeshLockAligner {
    /// Experimental additive multi-view alignment using natural camera motion across 2–4
    /// positioned frames (`frames.last` is the live reference anchor). Falls back cleanly to
    /// the existing single-frame `align(frame:)` when the baseline is too small, the object
    /// moved in world space, or no supporting detection survives. Single-frame alignment is
    /// untouched.
    public func alignMultiView(
        frames: [PositionedRGBDFrame],
        config: MultiViewAlignmentConfig = MultiViewAlignmentConfig(),
        progress: ((Float) -> Void)? = nil,
        shouldCancel: (() -> Bool)? = nil
    ) throws -> MultiViewAlignmentResult? {
        pipelineLock.lock()
        defer { pipelineLock.unlock() }
        try checkCancellation(shouldCancel)
        let start = CFAbsoluteTimeGetCurrent()
        guard !frames.isEmpty else {
            throw MeshLockError.invalidInput("alignMultiView requires at least one positioned frame")
        }
        let (detector, renderer, engine) = try requireFullPipeline()
        try checkCancellation(shouldCancel)
        var snapshots: [GPUFrameSnapshot] = []
        var activeViews: [MultiViewActiveView] = []
        func releaseSnapshotsAndFlush() {
            autoreleasepool {
                activeViews.removeAll()
                snapshots.removeAll()
            }
            renderer.flushTextureCache()
        }
        defer {
            releaseSnapshotsAndFlush()
        }

        let referenceIndex = frames.count - 1
        let reference = frames[referenceIndex]
        let maxViews = min(max(config.maxViews, 2), 4)
        let minBaseline = max(config.minBaselineMeters, 0)
        let minOrbit = max(config.minOrbitDegrees, 0)

        func singleFrameFallback(reason: String) throws -> MultiViewAlignmentResult? {
            releaseSnapshotsAndFlush()
            try checkCancellation(shouldCancel)
            guard let single = try align(
                frame: reference.frame, progress: progress, shouldCancel: shouldCancel
            ) else { return nil }
            let totalMs = (CFAbsoluteTimeGetCurrent() - start) * 1000.0
            let arkitWorld = PoseMath.arkitWorldFromCAD(
                arkitWorldFromCam: reference.arkitWorldFromCam,
                cvCamFromCAD: single.cvCamFromCAD
            )
            let q = single.quality
            let metric = MultiViewPerViewMetrics(
                viewIndex: referenceIndex,
                baselineMetersFromRef: 0,
                orbitDegreesFromRef: 0,
                scoreNetLogit: q.scoreNetLogit,
                visibleInlierFraction: q.visibleInlierFraction,
                freeSpaceViolationFraction: q.freeSpaceViolationFraction,
                visibleEdgeScore: q.visibleEdgeScore,
                validDepthFraction: q.validDepthFraction,
                distanceMeters: q.distanceMeters
            )
            return MultiViewAlignmentResult(
                alignment: single,
                arkitWorldFromCAD: arkitWorld,
                viewsSelected: 1,
                maxBaselineMeters: 0,
                maxOrbitDegrees: 0,
                usedMultiViewVerification: false,
                usedMultiViewEdgePolish: false,
                fellBackToSingleFrame: true,
                fallbackReason: reason,
                perViewMetrics: [metric],
                proposalMs: totalMs,
                verifyMs: 0,
                polishMs: 0,
                elapsedMs: totalMs
            )
        }

        // 1. Baseline / orbit selection against the newest frame (reference).
        let supportingInputIndices = MultiViewLogic.selectSupportingViewIndices(
            frames: frames,
            minBaselineMeters: minBaseline,
            minOrbitDegrees: minOrbit,
            maxViews: maxViews
        )
        guard !supportingInputIndices.isEmpty else {
            return try singleFrameFallback(reason: "insufficient_baseline")
        }

        let localInputIndices = [referenceIndex] + supportingInputIndices
        let localFrames = [reference] + supportingInputIndices.map { frames[$0] }
        let localCount = localFrames.count
        var relativeTransforms: [simd_float4x4] = [matrix_identity_float4x4]
        var relativeRotations: [simd_float3x3] = [matrix_identity_float3x3]
        var baselineByLocal: [Float] = [0]
        var orbitByLocal: [Float] = [0]
        for k in 1..<localCount {
            let rel = MultiViewGeometry.relativeOpenCVCamTransform(
                referenceWorldFromCam: reference.arkitWorldFromCam,
                otherWorldFromCam: localFrames[k].arkitWorldFromCam
            )
            relativeTransforms.append(rel)
            relativeRotations.append(MultiViewGeometry.relativeRotation(rel))
            baselineByLocal.append(MultiViewGeometry.baselineMeters(
                reference.arkitWorldFromCam, localFrames[k].arkitWorldFromCam
            ))
            orbitByLocal.append(MultiViewGeometry.orbitDegrees(
                reference.arkitWorldFromCam, localFrames[k].arkitWorldFromCam
            ))
        }

        // Upload GPU snapshots for the selected views.
        snapshots.reserveCapacity(localCount)
        for positioned in localFrames {
            try checkCancellation(shouldCancel)
            guard let snapshot = try makeSnapshot(
                frame: positioned.frame, renderer: renderer, includeDepth: true
            ) else {
                throw MeshLockError.gpuUploadFailed("snapshot upload returned nil")
            }
            snapshots.append(snapshot)
        }

        if cadZones.count >= 2, let fullMesh = activeMesh,
           let fullBank = fullTemplateBank,
           fullMesh.diameter > CADZonePartitionConfig.default.directZoneRoutingDiameterMeters {
            let routed = try alignMultiViewViaLargeCADZones(
                localFrames: localFrames,
                snapshots: snapshots,
                localInputIndices: localInputIndices,
                reference: reference,
                referenceIndex: referenceIndex,
                relativeTransforms: relativeTransforms,
                relativeRotations: relativeRotations,
                baselineByLocal: baselineByLocal,
                orbitByLocal: orbitByLocal,
                fullMesh: fullMesh,
                fullBank: fullBank,
                config: config,
                progress: progress,
                shouldCancel: shouldCancel,
                start: start,
                detector: detector,
                renderer: renderer,
                engine: engine
            )
            if let ready = routed.result, ready.alignment.grade == .trackerReady {
                return ready
            }
            if let fallback = try singleFrameFallback(
                reason: routed.fallbackReason ?? "large_zone_multiview_not_ready"
            ) {
                return fallback
            }
            return routed.result
        }

        let outcome = try attemptMultiViewOnActiveMesh(
            localFrames: localFrames,
            snapshots: snapshots,
            localInputIndices: localInputIndices,
            reference: reference,
            referenceIndex: referenceIndex,
            relativeTransforms: relativeTransforms,
            relativeRotations: relativeRotations,
            baselineByLocal: baselineByLocal,
            orbitByLocal: orbitByLocal,
            config: config,
            progress: progress,
            shouldCancel: shouldCancel,
            start: start,
            detector: detector,
            renderer: renderer,
            engine: engine
        )
        if let result = outcome.result {
            return result
        }
        if let reason = outcome.fallbackReason {
            return try singleFrameFallback(reason: reason)
        }
        return nil
    }

    private func attemptMultiViewOnActiveMesh(
        localFrames: [PositionedRGBDFrame],
        snapshots: [GPUFrameSnapshot],
        localInputIndices: [Int],
        reference: PositionedRGBDFrame,
        referenceIndex: Int,
        relativeTransforms: [simd_float4x4],
        relativeRotations: [simd_float3x3],
        baselineByLocal: [Float],
        orbitByLocal: [Float],
        config: MultiViewAlignmentConfig,
        progress: ((Float) -> Void)?,
        shouldCancel: (() -> Bool)?,
        start: CFAbsoluteTime,
        detector: DINOv2CadDetector,
        renderer: MetalCropRenderer,
        engine: FoundationPoseEngine
    ) throws -> MultiViewAttemptOutcome {
        let localCount = localFrames.count
        let minBaseline = max(config.minBaselineMeters, 0)
        let minOrbit = max(config.minOrbitDegrees, 0)
        var activeViews: [MultiViewActiveView] = []
        // 2. Fast single-pass detector on every selected view + static-object guard.
        let proposalStart = CFAbsoluteTimeGetCurrent()
        let minPeak = configuration.resolvedMinimumDetectionScore(
            modelRecommended: detector.recommendedMinimumDetectionScore
        )
        var detections: [DINOv2CadDetector.DetectionResult?] = []
        detections.reserveCapacity(localCount)
        for k in 0..<localCount {
            try checkCancellation(shouldCancel)
            let f = localFrames[k].frame
            var bestDet = try detector.detect(
                gpuFrame: snapshots[k],
                depthBuffer: f.depthBuffer,
                rgbBuffer: f.rgbBuffer,
                K: f.intrinsics,
                gravityUpInCvCam: f.gravityUpInCvCam,
                renderer: renderer,
                rotation90CW: f.rotation90CW
            )
            // Use the single-frame recovery policy on the reference view.
            if k == 0, let first = bestDet,
               first.shouldProbeOtherRotations(minimum: minPeak, objectDiameter: engine.mesh.diameter) {
                for step in 1..<4 {
                    try checkCancellation(shouldCancel)
                    if let d = try detector.detect(
                        gpuFrame: snapshots[k],
                        depthBuffer: f.depthBuffer,
                        rgbBuffer: f.rgbBuffer,
                        K: f.intrinsics,
                        gravityUpInCvCam: f.gravityUpInCvCam,
                        renderer: renderer,
                        rotation90CW: (f.rotation90CW + UInt32(step)) % 4
                    ), d.peakScore > (bestDet?.peakScore ?? -Float.greatestFiniteMagnitude) {
                        bestDet = d
                    }
                }
            }
            detections.append(bestDet)
        }
        guard let refDetection = detections[0],
              refDetection.peakScore.isFinite,
              refDetection.peakScore >= minPeak else {
            return MultiViewAttemptOutcome(result: nil, fallbackReason: nil)
        }

        func detectionPrimarySeed(_ det: DINOv2CadDetector.DetectionResult) -> SIMD3<Float>? {
            if let primary = det.primarySeeds.first { return primary }
            return det.seedCentersCam.first
        }
        let refSeed = detectionPrimarySeed(refDetection) ?? SIMD3<Float>(0, 0, 0)
        let refSeedWorld = MultiViewGeometry.arkitWorldPoint(
            fromCvCamPoint: refSeed,
            arkitWorldFromCam: reference.arkitWorldFromCam
        )
        let guardTolerance = max(config.staticObjectToleranceMeters, engine.mesh.diameter * 0.65)
        var supportingLabels: [Int] = []
        var supportingSeedsWorld: [SIMD3<Float>?] = []
        for k in 1..<localCount {
            supportingLabels.append(k)
            if let det = detections[k], det.peakScore.isFinite, det.peakScore >= minPeak,
               let seed = detectionPrimarySeed(det) {
                let world = MultiViewGeometry.arkitWorldPoint(
                    fromCvCamPoint: seed,
                    arkitWorldFromCam: localFrames[k].arkitWorldFromCam
                )
                if world.x.isFinite, world.y.isFinite, world.z.isFinite {
                    supportingSeedsWorld.append(world)
                } else {
                    supportingSeedsWorld.append(nil)
                }
            } else {
                supportingSeedsWorld.append(nil)
            }
        }
        let staticGuard = MultiViewLogic.evaluateStaticObjectGuard(
            referenceSeedWorld: refSeedWorld,
            supportingViewIndices: supportingLabels,
            supportingSeedsWorld: supportingSeedsWorld,
            toleranceMeters: guardTolerance
        )
        if let reason = staticGuard.fallbackReason {
            return MultiViewAttemptOutcome(result: nil, fallbackReason: reason)
        }

        // True viewing-ray parallax around the detected reference seed: also rejects
        // zero-baseline in-place camera roll even when config minBaseline is relaxed.
        let keptSupportingLocal = staticGuard.keptViewIndices.filter { local in
            MultiViewLogic.hasQualifiedParallax(
                camAWorldFromCam: reference.arkitWorldFromCam,
                camBWorldFromCam: localFrames[local].arkitWorldFromCam,
                targetWorldPoint: refSeedWorld,
                minBaselineMeters: minBaseline,
                minOrbitDegrees: minOrbit
            )
        }
        guard !keptSupportingLocal.isEmpty else {
            return MultiViewAttemptOutcome(result: nil, fallbackReason: "no_supporting_detection")
        }

        let activeLocals = [0] + keptSupportingLocal
        for local in activeLocals {
            guard let det = detections[local] else { continue }
            activeViews.append(MultiViewActiveView(
                inputIndex: localInputIndices[local],
                positioned: localFrames[local],
                snapshot: renderer.withForegroundMask(det.foregroundMask, on: snapshots[local]),
                detection: det,
                relativeTransform: relativeTransforms[local],
                relativeRotation: relativeRotations[local],
                baselineMeters: baselineByLocal[local],
                orbitDegrees: orbitByLocal[local]
            ))
        }
        guard activeViews.count >= 2, activeViews[0].inputIndex == referenceIndex else {
            return MultiViewAttemptOutcome(result: nil, fallbackReason: "no_supporting_detection")
        }

        // World-space DINO viewpoint prior fusion (matching priors across >=2 views promoted).
        var perViewPriors: [[simd_float3x3]] = [refDetection.priorRotations]
        var refFromViewRotations: [simd_float3x3] = [matrix_identity_float3x3]
        for k in 1..<activeViews.count {
            perViewPriors.append(activeViews[k].detection.priorRotations)
            refFromViewRotations.append(activeViews[k].relativeRotation.transpose)
        }
        let fusedPriors = MultiViewLogic.fuseWorldPriors(
            perViewPriors: perViewPriors,
            refFromViewRotations: refFromViewRotations
        )

        // 3. Fast single-pass proposal on the reference view (no single-frame Full
        // escalation and no single-view edge polish).
        try checkCancellation(shouldCancel)
        let fastReg = try engine.register(
            frame: activeViews[0].snapshot,
            seedCentersCam: activeViews[0].detection.seedCentersCam,
            gravityUpInCvCam: activeViews[0].positioned.frame.gravityUpInCvCam,
            speed: .fast,
            priorRotations: fusedPriors,
            fastPoseCulling: configuration.fastPoseCulling,
            optimizeFastFallback: configuration.optimizeFastFallback,
            applyEdgePolish: false,
            progress: { fraction in progress?(0.35 * fraction) },
            shouldCancel: shouldCancel
        )
        try checkCancellation(shouldCancel)
        let plan = MultiViewLogic.proposalClusterAndFlipPlan(
            finalistPoses: fastReg.finalistPoses,
            scores: fastReg.finalistScores,
            components: fastReg.finalistComponents,
            winnerIndex: fastReg.selectedIndex
        )
        var refinedFlips: [simd_float4x4] = []
        if !plan.flips.isEmpty {
            try checkCancellation(shouldCancel)
            let refined = try engine.refineMultiViewPoses(
                frame: activeViews[0].snapshot,
                posesCentered: plan.flips,
                iterations: 2,
                shouldCancel: shouldCancel
            )
            refinedFlips = refined.count == plan.flips.count ? refined : plan.flips
        }
        let verificationBatch = MultiViewLogic.assembleVerificationBatch(
            clusters: plan.clusters,
            refinedFlips: refinedFlips,
            remainingFinalists: plan.rankedFinalists,
            maxPoses: 16
        )
        guard !verificationBatch.isEmpty else {
            return MultiViewAttemptOutcome(result: nil, fallbackReason: "no_supporting_detection")
        }
        let proposalMs = (CFAbsoluteTimeGetCurrent() - proposalStart) * 1000.0

        // 4. Multi-view parallax verification: one B=16 rerank + ScoreNet batch per view.
        try checkCancellation(shouldCancel)
        let verifyStart = CFAbsoluteTimeGetCurrent()
        let (refLogits, refComps) = try engine.scoreMultiViewPoses(
            frame: activeViews[0].snapshot,
            posesCentered: verificationBatch,
            shouldCancel: shouldCancel
        )
        let refFused = FoundationPoseEngine.precisionFuse(logits: refLogits, comps: refComps)
        var supportBatches: [MultiViewLogic.ViewScoreBatch] = []
        supportBatches.reserveCapacity(activeViews.count - 1)
        for k in 1..<activeViews.count {
            try checkCancellation(shouldCancel)
            let view = activeViews[k]
            let posesInView = verificationBatch.map { view.relativeTransform * $0 }
            let (logitsV, compsV) = try engine.scoreMultiViewPoses(
                frame: view.snapshot,
                posesCentered: posesInView,
                shouldCancel: shouldCancel
            )
            supportBatches.append(MultiViewLogic.makeViewScoreBatch(
                logits: logitsV, components: compsV
            ))
        }
        let combinedScores = MultiViewLogic.combineVerificationScores(
            referenceFused: refFused,
            supporting: supportBatches,
            verifyWeight: config.verifyWeight
        )
        let bestIdx = MultiViewLogic.argmaxIndex(combinedScores)

        var finalPoseCentered = verificationBatch[bestIdx]
        var finalRefLogit = refLogits[bestIdx]
        var finalRefComp = refComps[bestIdx]
        var finalSupportLogits: [Float] = []
        var finalSupportComps: [RerankComponents] = []
        for k in 1..<activeViews.count {
            let batch = supportBatches[k - 1]
            let idx = min(bestIdx, batch.logits.count - 1)
            finalSupportLogits.append(batch.logits[idx])
            finalSupportComps.append(batch.components[idx])
        }

        func emptyComponent(tz: Float) -> RerankComponents {
            RerankComponents(
                depthScore: 0, edgeScore: 0, inlierFraction: 0,
                violationFraction: 0, validFraction: 0, tz: tz
            )
        }

        func evaluateState(
            refLogit: Float,
            refComp: RerankComponents,
            supportLogits: [Float],
            supportComps: [RerankComponents],
            poseCentered: simd_float4x4,
            finalists: [simd_float4x4],
            dinoPeak: Float
        ) -> MultiViewEvaluatedState {
            let agreement = FoundationPoseEngine.passesPrecisionNeuralGate(refLogit)
                ? FoundationPoseEngine.supportCount(for: poseCentered, among: finalists)
                : 1
            let referenceQuality = LockQualityMetrics(
                scoreNetLogit: refLogit,
                dinoPeakScore: dinoPeak,
                visibleInlierFraction: refComp.inlierFraction,
                freeSpaceViolationFraction: refComp.violationFraction,
                visibleEdgeScore: refComp.edgeScore,
                validDepthFraction: refComp.validFraction,
                distanceMeters: refComp.tz,
                agreeingHypotheses: agreement
            )
            var evidence: [MultiViewLogic.SupportingEvidence] = []
            for k in 1..<activeViews.count {
                let comp = supportComps[k - 1]
                let logit = supportLogits[k - 1]
                evidence.append(MultiViewLogic.SupportingEvidence(
                    viewIndex: activeViews[k].inputIndex,
                    baselineMetersFromRef: activeViews[k].baselineMeters,
                    orbitDegreesFromRef: activeViews[k].orbitDegrees,
                    scoreNetLogit: logit,
                    visibleInlierFraction: comp.inlierFraction,
                    freeSpaceViolationFraction: comp.violationFraction,
                    visibleEdgeScore: comp.edgeScore,
                    validDepthFraction: comp.validFraction,
                    distanceMeters: comp.tz
                ))
            }
            let adjusted = MultiViewLogic.adjustQualityForMultiView(
                reference: referenceQuality,
                supporting: evidence
            )
            let effectiveGrade = adjusted.gradeOverride ?? adjusted.quality.evaluateGrade()
            return MultiViewEvaluatedState(
                quality: adjusted.quality,
                gradeOverride: adjusted.gradeOverride,
                effectiveGrade: effectiveGrade,
                agreement: agreement,
                vetoed: adjusted.vetoed,
                consensusCredited: adjusted.consensusCredited
            )
        }

        var adoptedReg = fastReg
        var extraHypotheses = 0
        var currentState = evaluateState(
            refLogit: finalRefLogit,
            refComp: finalRefComp,
            supportLogits: finalSupportLogits,
            supportComps: finalSupportComps,
            poseCentered: finalPoseCentered,
            finalists: adoptedReg.finalistPoses,
            dinoPeak: refDetection.peakScore
        )
        var didAttemptEscalation = false
        var preEscalationGrade: LockConfidenceGrade?

        // Optional escalation only when the multi-view-graded winner still is not Ready.
        if config.allowFallbackEscalation && currentState.effectiveGrade != .trackerReady {
            try checkCancellation(shouldCancel)
            didAttemptEscalation = true
            preEscalationGrade = currentState.effectiveGrade
            let fullReg = try engine.register(
                frame: activeViews[0].snapshot,
                seedCentersCam: Array(activeViews[0].detection.seedCentersCam.prefix(1)),
                gravityUpInCvCam: activeViews[0].positioned.frame.gravityUpInCvCam,
                speed: .full,
                priorRotations: activeViews[0].detection.priorRotations,
                applyEdgePolish: false,
                progress: { fraction in progress?(0.45 + 0.30 * fraction) },
                shouldCancel: shouldCancel
            )
            try checkCancellation(shouldCancel)
            extraHypotheses += fullReg.hypothesesEvaluated
            let fullWinnerCentered = PoseMath.centeredPose(
                fromOriginal: fullReg.cvCamFromCAD, modelCenter: engine.mesh.modelCenter
            )
            var fullSupportLogits: [Float] = []
            var fullSupportComps: [RerankComponents] = []
            for k in 1..<activeViews.count {
                try checkCancellation(shouldCancel)
                let view = activeViews[k]
                let poseInView = view.relativeTransform * fullWinnerCentered
                let (logitsV, compsV) = try engine.scoreMultiViewPoses(
                    frame: view.snapshot,
                    posesCentered: [poseInView],
                    shouldCancel: shouldCancel
                )
                fullSupportLogits.append(logitsV.first ?? -Float.greatestFiniteMagnitude)
                fullSupportComps.append(
                    compsV.first ?? emptyComponent(tz: poseInView.columns.3.z)
                )
            }
            let fullState = evaluateState(
                refLogit: fullReg.bestScore,
                refComp: fullReg.winnerComponents,
                supportLogits: fullSupportLogits,
                supportComps: fullSupportComps,
                poseCentered: fullWinnerCentered,
                finalists: fullReg.finalistPoses,
                dinoPeak: refDetection.peakScore
            )
            if MultiViewLogic.isBetterMultiViewCandidate(
                effectiveGradeA: fullState.effectiveGrade,
                qualityA: fullState.quality,
                effectiveGradeB: currentState.effectiveGrade,
                qualityB: currentState.quality
            ) {
                finalPoseCentered = fullWinnerCentered
                finalRefLogit = fullReg.bestScore
                finalRefComp = fullReg.winnerComponents
                finalSupportLogits = fullSupportLogits
                finalSupportComps = fullSupportComps
                adoptedReg = fullReg
                currentState = fullState
            }
        }
        let verifyMs = (CFAbsoluteTimeGetCurrent() - verifyStart) * 1000.0
        progress?(0.80)

        // 5. Joint multi-view 6-DoF Tukey-IRLS RGB silhouette edge polish.
        var polishMs = 0.0
        var usedMultiViewEdgePolish = false
        if config.enableMultiViewEdgePolish {
            try checkCancellation(shouldCancel)
            let polishStart = CFAbsoluteTimeGetCurrent()
            let polishViews: [MultiViewPolishView] = activeViews.enumerated().map { slot, view in
                MultiViewPolishView(
                    frame: view.snapshot,
                    relativeTransform: view.relativeTransform,
                    relativeRotation: view.relativeRotation,
                    baseComponents: slot == 0 ? finalRefComp : finalSupportComps[slot - 1],
                    baseScore: slot == 0 ? finalRefLogit : finalSupportLogits[slot - 1],
                    foregroundMask: view.detection.foregroundMask
                )
            }
            if let outcome = try? engine.polishMultiViewEdges(
                views: polishViews, basePoseCentered: finalPoseCentered
            ), outcome.moved,
               outcome.viewScores.count == activeViews.count,
               outcome.viewComponents.count == activeViews.count {
                finalPoseCentered = outcome.poseCentered
                finalRefLogit = outcome.viewScores[0]
                finalRefComp = outcome.viewComponents[0]
                for k in 1..<activeViews.count {
                    finalSupportLogits[k - 1] = outcome.viewScores[k]
                    finalSupportComps[k - 1] = outcome.viewComponents[k]
                }
                usedMultiViewEdgePolish = true
                currentState = evaluateState(
                    refLogit: finalRefLogit,
                    refComp: finalRefComp,
                    supportLogits: finalSupportLogits,
                    supportComps: finalSupportComps,
                    poseCentered: finalPoseCentered,
                    finalists: adoptedReg.finalistPoses,
                    dinoPeak: refDetection.peakScore
                )
            }
            polishMs = (CFAbsoluteTimeGetCurrent() - polishStart) * 1000.0
        }
        try checkCancellation(shouldCancel)
        progress?(1.0)

        let elapsedMs = (CFAbsoluteTimeGetCurrent() - start) * 1000.0
        let alignment = AlignmentResult(
            cvCamFromCAD: PoseMath.originalCADPose(
                fromCentered: finalPoseCentered, modelCenter: engine.mesh.modelCenter
            ),
            bestScore: finalRefLogit,
            dinoPeakScore: refDetection.peakScore,
            quality: currentState.quality,
            hypothesesEvaluated: fastReg.hypothesesEvaluated + extraHypotheses,
            seedCount: adoptedReg.seedCount,
            priorCount: adoptedReg.priorCount,
            isPartialOrClipped: refDetection.isPartialOrClipped,
            projectedDiameterFraction: refDetection.projectedDiameterFraction,
            isCloseUpView: refDetection.isCloseUpView,
            acceptedFastShortlist: adoptedReg.acceptedFastShortlist,
            fastShortlistStop: fastReg.fastShortlistStop,
            escalatedToFull: didAttemptEscalation,
            preEscalationGrade: preEscalationGrade,
            elapsedMs: elapsedMs,
            gradeOverride: currentState.gradeOverride
        )

        var perViewMetrics: [MultiViewPerViewMetrics] = []
        perViewMetrics.reserveCapacity(activeViews.count)
        perViewMetrics.append(MultiViewPerViewMetrics(
            viewIndex: activeViews[0].inputIndex,
            baselineMetersFromRef: 0,
            orbitDegreesFromRef: 0,
            scoreNetLogit: finalRefLogit,
            visibleInlierFraction: finalRefComp.inlierFraction,
            freeSpaceViolationFraction: finalRefComp.violationFraction,
            visibleEdgeScore: finalRefComp.edgeScore,
            validDepthFraction: finalRefComp.validFraction,
            distanceMeters: finalRefComp.tz
        ))
        for k in 1..<activeViews.count {
            let comp = finalSupportComps[k - 1]
            perViewMetrics.append(MultiViewPerViewMetrics(
                viewIndex: activeViews[k].inputIndex,
                baselineMetersFromRef: activeViews[k].baselineMeters,
                orbitDegreesFromRef: activeViews[k].orbitDegrees,
                scoreNetLogit: finalSupportLogits[k - 1],
                visibleInlierFraction: comp.inlierFraction,
                freeSpaceViolationFraction: comp.violationFraction,
                visibleEdgeScore: comp.edgeScore,
                validDepthFraction: comp.validFraction,
                distanceMeters: comp.tz
            ))
        }
        let maxBaseline = activeViews.dropFirst().map(\.baselineMeters).max() ?? 0
        let maxOrbit = activeViews.dropFirst().map(\.orbitDegrees).max() ?? 0
        let arkitWorld = PoseMath.arkitWorldFromCAD(
            arkitWorldFromCam: reference.arkitWorldFromCam,
            cvCamFromCAD: alignment.cvCamFromCAD
        )

        logger?.log(.info, category: .handoff, "Multi-view align -> \(alignment.grade.rawValue)", metrics: [
            "mv_views": Double(activeViews.count),
            "mv_baseline_m": Double(maxBaseline),
            "mv_orbit_deg": Double(maxOrbit),
            "mv_verified": 1,
            "mv_polished": usedMultiViewEdgePolish ? 1 : 0,
            "mv_escalated": didAttemptEscalation ? 1 : 0,
            "mv_proposal_ms": proposalMs,
            "mv_verify_ms": verifyMs,
            "mv_polish_ms": polishMs,
            "mv_elapsed_ms": elapsedMs,
            "mv_fit": Double(currentState.agreement),
            "mv_vetoed": currentState.vetoed ? 1 : 0,
            "mv_consensus_credit": currentState.consensusCredited ? 1 : 0,
        ])

        return MultiViewAttemptOutcome(
            result: MultiViewAlignmentResult(
                alignment: alignment,
                arkitWorldFromCAD: arkitWorld,
                viewsSelected: activeViews.count,
                maxBaselineMeters: maxBaseline,
                maxOrbitDegrees: maxOrbit,
                usedMultiViewVerification: true,
                usedMultiViewEdgePolish: usedMultiViewEdgePolish,
                fellBackToSingleFrame: false,
                fallbackReason: nil,
                perViewMetrics: perViewMetrics,
                proposalMs: proposalMs,
                verifyMs: verifyMs,
                polishMs: polishMs,
                elapsedMs: elapsedMs
            ),
            fallbackReason: nil
        )
    }

    private func alignMultiViewViaLargeCADZones(
        localFrames: [PositionedRGBDFrame],
        snapshots: [GPUFrameSnapshot],
        localInputIndices: [Int],
        reference: PositionedRGBDFrame,
        referenceIndex: Int,
        relativeTransforms: [simd_float4x4],
        relativeRotations: [simd_float3x3],
        baselineByLocal: [Float],
        orbitByLocal: [Float],
        fullMesh: CADTrackingMesh,
        fullBank: CADTemplateBank,
        config: MultiViewAlignmentConfig,
        progress: ((Float) -> Void)?,
        shouldCancel: (() -> Bool)?,
        start: CFAbsoluteTime,
        detector: DINOv2CadDetector,
        renderer: MetalCropRenderer,
        engine: FoundationPoseEngine
    ) throws -> MultiViewAttemptOutcome {
        var referenceScores: [DINOv2CadDetector.ZoneRoutingScore] = []
        var supportingScores: [[DINOv2CadDetector.ZoneRoutingScore]] = []
        supportingScores.reserveCapacity(max(0, localFrames.count - 1))
        for index in 0..<localFrames.count {
            try checkCancellation(shouldCancel)
            let scored = try detector.scoreZonesSinglePass(
                zones: cadZones,
                includeActiveFullBank: false,
                gpuFrame: snapshots[index],
                depthBuffer: localFrames[index].frame.depthBuffer,
                renderer: renderer,
                rotation90CW: localFrames[index].frame.rotation90CW
            ).zoneScores
            if index == 0 {
                referenceScores = scored
            } else {
                supportingScores.append(scored)
            }
        }
        let candidates = Self.rankMultiViewZoneCandidates(
            referenceScores: referenceScores,
            supportingScores: supportingScores,
            maxCandidates: 2
        )
        guard !candidates.isEmpty else {
            logger?.log(.info, category: .detect, "Multi-view large-CAD zone router found no candidate")
            return MultiViewAttemptOutcome(result: nil, fallbackReason: "no_large_zone_candidate")
        }
        var bestResult: MultiViewAlignmentResult?
        var firstFallbackReason: String?
        for (candidateRank, candidate) in candidates.enumerated() {
            try checkCancellation(shouldCancel)
            guard candidate.zoneIndex >= 0, candidate.zoneIndex < cadZones.count else { continue }
            let preparedZone = cadZones[candidate.zoneIndex]
            do {
                let outcome = try Self.withRestoredState(
                    apply: {
                        try detector.applyTemplateBank(
                            .precomputed(preparedZone.templateBank),
                            mesh: preparedZone.zone.mesh,
                            renderer: renderer
                        )
                        engine.setActiveMesh(preparedZone.zone.mesh)
                    },
                    restore: {
                        engine.setActiveMesh(fullMesh)
                        try? detector.applyTemplateBank(
                            .precomputed(fullBank), mesh: fullMesh, renderer: renderer
                        )
                    },
                    body: {
                        try attemptMultiViewOnActiveMesh(
                            localFrames: localFrames,
                            snapshots: snapshots,
                            localInputIndices: localInputIndices,
                            reference: reference,
                            referenceIndex: referenceIndex,
                            relativeTransforms: relativeTransforms,
                            relativeRotations: relativeRotations,
                            baselineByLocal: baselineByLocal,
                            orbitByLocal: orbitByLocal,
                            config: config,
                            progress: progress,
                            shouldCancel: shouldCancel,
                            start: start,
                            detector: detector,
                            renderer: renderer,
                            engine: engine
                        )
                    }
                )
                if let result = outcome.result {
                    let isBetter: Bool
                    if let current = bestResult {
                        if result.alignment.grade == .trackerReady && current.alignment.grade != .trackerReady {
                            isBetter = true
                        } else if result.alignment.grade == current.alignment.grade {
                            isBetter = MultiViewLogic.isBetterMultiViewCandidate(
                                effectiveGradeA: result.alignment.grade,
                                qualityA: result.alignment.quality,
                                effectiveGradeB: current.alignment.grade,
                                qualityB: current.alignment.quality
                            )
                        } else {
                            isBetter = false
                        }
                    } else {
                        isBetter = true
                    }
                    if isBetter { bestResult = result }
                    logger?.log(.info, category: .handoff, "Multi-view large-CAD zone [\(preparedZone.zone.name)] -> \(result.alignment.grade.rawValue)", metrics: [
                        "mv_zone_rank": Double(candidateRank),
                        "mv_zone_score": Double(candidate.combinedScore),
                        "mv_zone_id": Double(preparedZone.zone.id),
                        "mv_zone_count": Double(cadZones.count),
                        "mv_zone_ready": result.alignment.grade == .trackerReady ? 1 : 0,
                        "mv_elapsed_ms": result.elapsedMs,
                    ])
                    if result.alignment.grade == .trackerReady {
                        return MultiViewAttemptOutcome(result: result, fallbackReason: nil)
                    }
                } else if let reason = outcome.fallbackReason, firstFallbackReason == nil {
                    firstFallbackReason = reason
                }
            } catch is CancellationError {
                throw CancellationError()
            } catch {
                logger?.log(.info, category: .detect, "Multi-view large-CAD zone attempt skipped", metrics: [
                    "mv_zone_rank": Double(candidateRank),
                    "mv_zone_score": Double(candidate.combinedScore),
                ])
                continue
            }
        }
        return MultiViewAttemptOutcome(
            result: bestResult,
            fallbackReason: firstFallbackReason ?? "large_zone_multiview_not_ready"
        )
    }

    static func rankMultiViewZoneCandidates(
        referenceScores: [DINOv2CadDetector.ZoneRoutingScore],
        supportingScores: [[DINOv2CadDetector.ZoneRoutingScore]],
        maxCandidates: Int = 2,
        relativeFloor: Float = 0.70
    ) -> [MultiViewZoneCandidate] {
        guard maxCandidates > 0 else { return [] }
        let supportMaps: [[Int: Float]] = supportingScores.map { scores in
            var map: [Int: Float] = [:]
            for score in scores where score.routingScore.isFinite {
                map[score.zoneIndex] = score.routingScore
            }
            return map
        }
        var combined: [MultiViewZoneCandidate] = []
        combined.reserveCapacity(referenceScores.count)
        for ref in referenceScores {
            guard ref.routingScore.isFinite, ref.rawPeakScore.isFinite, ref.rawPeakScore > -0.5 else { continue }
            var supportSum: Float = 0
            var supportCount = 0
            for map in supportMaps {
                if let value = map[ref.zoneIndex], value.isFinite {
                    supportSum += value
                    supportCount += 1
                }
            }
            let supportMean = supportCount > 0 ? supportSum / Float(supportCount) : ref.routingScore
            let score = 0.60 * ref.routingScore + 0.40 * supportMean
            guard score.isFinite else { continue }
            combined.append(MultiViewZoneCandidate(
                zoneIndex: ref.zoneIndex,
                referenceScore: ref.routingScore,
                supportMeanScore: supportMean,
                combinedScore: score
            ))
        }
        combined.sort {
            if $0.combinedScore != $1.combinedScore { return $0.combinedScore > $1.combinedScore }
            if $0.referenceScore != $1.referenceScore { return $0.referenceScore > $1.referenceScore }
            return $0.zoneIndex < $1.zoneIndex
        }
        guard let top = combined.first else { return [] }
        var shortlist: [MultiViewZoneCandidate] = [top]
        if maxCandidates > 1 {
            let floor = top.combinedScore * relativeFloor
            for candidate in combined.dropFirst() where shortlist.count < maxCandidates {
                guard candidate.combinedScore >= floor else { break }
                shortlist.append(candidate)
            }
        }
        return shortlist
    }

    static func withRestoredState<R>(
        apply: () throws -> Void,
        restore: () -> Void,
        body: () throws -> R
    ) throws -> R {
        defer { restore() }
        try apply()
        return try body()
    }
}
