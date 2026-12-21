import CoreVideo
import Foundation
import simd

extension MeshLockAligner {
    /// Effective detection threshold active for the loaded DINOv2 CoreML bundle (adopts the
    /// bundle's calibrated `meshlock_min_detection_score` metadata when config is left at default).
    public var effectiveMinimumDetectionScore: Float {
        pipelineLock.lock()
        defer { pipelineLock.unlock() }
        return configuration.resolvedMinimumDetectionScore(
            modelRecommended: detector?.recommendedMinimumDetectionScore
        )
    }

    /// Ultra-fast (~3.5 ms) single-pass contrastive DINOv2 presence check for
    /// hands-free auto-lock watch loops. Returns the peak CAD similarity over
    /// patches with valid LiDAR depth (0 when nothing plausible is visible).
    public func quickPresenceCheck(
        frame: RGBDInputFrame,
        shouldCancel: (() -> Bool)? = nil
    ) throws -> Float {
        pipelineLock.lock()
        defer { pipelineLock.unlock() }
        try checkCancellation(shouldCancel)
        let (detector, renderer) = try requirePipeline()
        let peak = try withOptionalSnapshot(
            frame: frame, renderer: renderer, includeDepth: false
        ) { snapshot -> Float in
            try checkCancellation(shouldCancel)
            if cadZones.count >= 2, let fullMesh = activeMesh {
                let directZonesOnly = fullMesh.diameter > CADZonePartitionConfig.default.directZoneRoutingDiameterMeters
                let scored = try detector.scoreZonesSinglePass(
                    zones: cadZones,
                    includeActiveFullBank: !directZonesOnly,
                    gpuFrame: snapshot,
                    depthBuffer: frame.depthBuffer,
                    renderer: renderer,
                    rotation90CW: frame.rotation90CW
                )
                let bestZone = scored.zoneScores.map(\.presenceScore).max() ?? 0
                return directZonesOnly ? bestZone : max(scored.fullPresenceScore, bestZone)
            }
            return try detector.quickPresenceCheck(
                gpuFrame: snapshot,
                depthBuffer: frame.depthBuffer,
                renderer: renderer,
                rotation90CW: frame.rotation90CW
            )
        }
        try checkCancellation(shouldCancel)
        guard let peak else { return 0 }
        logger?.log(.debug, category: .detect, "Quick presence check", metrics: ["peak": Double(peak)])
        return peak
    }

    /// Full one-shot alignment: DINOv2 detection + FoundationPose registration.
    /// When `hintSensorUV` (normalized sensor `(0...1, 0...1)`) is supplied from a user tap on the
    /// physical object, detection focuses directly on the tapped object and bypasses global peak
    /// rejection while keeping all physical/depth/edge/consensus handoff gates intact.
    /// Returns `nil` when no seed survives detection or the peak is too weak.
    /// `progress` reports registration progress in `0...1` (called off the main queue).
    public func align(
        frame: RGBDInputFrame,
        hintSensorUV: SIMD2<Float>? = nil,
        speed: RegistrationSpeed? = nil,
        progress: ((Float) -> Void)? = nil,
        shouldCancel: (() -> Bool)? = nil
    ) throws -> AlignmentResult? {
        pipelineLock.lock()
        defer { pipelineLock.unlock() }
        try checkCancellation(shouldCancel)
        let validHint = DINOv2CadDetector.validHintSensorUV(hintSensorUV)
        let effectiveSpeed = speed ?? presetSpec.defaultRegistrationSpeed
        let (detector, renderer, engine) = try requireFullPipeline()
        try checkCancellation(shouldCancel)
        return try withRequiredSnapshot(frame: frame, renderer: renderer, includeDepth: true) { snapshot in
            try alignWithSnapshot(
                frame: frame,
                snapshot: snapshot,
                validHint: validHint,
                effectiveSpeed: effectiveSpeed,
                detector: detector,
                renderer: renderer,
                engine: engine,
                progress: progress,
                shouldCancel: shouldCancel
            )
        }
    }

    struct SingleMeshPassAResult {
        let detection: DINOv2CadDetector.DetectionResult
        let searchSeeds: [SIMD3<Float>]
        let maskedSnapshot: GPUFrameSnapshot
        let registration: RegistrationResult
        let quality: LockQualityMetrics
        let shortlistStop: FastShortlistStop?
        let detectMs: Double
        let regMs: Double
    }

    private func alignWithSnapshot(
        frame: RGBDInputFrame,
        snapshot: GPUFrameSnapshot,
        validHint: SIMD2<Float>?,
        effectiveSpeed: RegistrationSpeed,
        detector: DINOv2CadDetector,
        renderer: MetalCropRenderer,
        engine: FoundationPoseEngine,
        progress: ((Float) -> Void)?,
        shouldCancel: (() -> Bool)?
    ) throws -> AlignmentResult? {
        try checkCancellation(shouldCancel)
        if cadZones.count >= 2, let fullMesh = activeMesh {
            let directThreshold = CADZonePartitionConfig.default.directZoneRoutingDiameterMeters
            if fullMesh.diameter > directThreshold {
                // Multi-meter CAD (e.g. 6–12 m bus chassis): route directly through local
                // sub-CAD zones without paying for a doomed full-chassis pass.
                return try alignViaLargeCADZones(
                    frame: frame,
                    snapshot: snapshot,
                    validHint: validHint,
                    effectiveSpeed: effectiveSpeed,
                    detector: detector,
                    renderer: renderer,
                    engine: engine,
                    fullMesh: fullMesh,
                    progress: progress,
                    shouldCancel: shouldCancel
                )
            }

            // Medium-large CAD (1.6–2.5 m, e.g. 1.5 m industrial frame): try normal full-CAD
            // first so full/moderate views keep full-mesh latency, and fall through to local
            // zones whenever the full pass does not achieve `.trackerReady`.
            let totalStart = CFAbsoluteTimeGetCurrent()
            var maxReportedProgress: Float = 0
            let monotonicProgress: ((Float) -> Void)? = progress.map { callback in
                { value in
                    let clamped = min(max(value, 0), 1)
                    if clamped > maxReportedProgress {
                        maxReportedProgress = clamped
                        callback(clamped)
                    }
                }
            }

            let fullResult = try alignActiveMeshWithSnapshot(
                frame: frame,
                snapshot: snapshot,
                validHint: validHint,
                effectiveSpeed: effectiveSpeed,
                detector: detector,
                renderer: renderer,
                engine: engine,
                progress: monotonicProgress.map { cb in { frac in cb(0.55 * frac) } },
                shouldCancel: shouldCancel
            )
            if let fullResult, fullResult.grade == .trackerReady {
                monotonicProgress?(1.0)
                return fullResult
            }

            let zoneResult = try alignViaLargeCADZones(
                frame: frame,
                snapshot: snapshot,
                validHint: validHint,
                effectiveSpeed: effectiveSpeed,
                detector: detector,
                renderer: renderer,
                engine: engine,
                fullMesh: fullMesh,
                progress: monotonicProgress.map { cb in { frac in cb(0.55 + 0.45 * frac) } },
                shouldCancel: shouldCancel
            )
            monotonicProgress?(1.0)

            let chosen: AlignmentResult?
            switch (fullResult, zoneResult) {
            case let (full?, zone?):
                chosen = Self.isBetterCandidate(zone.quality, than: full.quality) ? zone : full
            case let (nil, zone?):
                chosen = zone
            case let (full?, nil):
                chosen = full
            case (nil, nil):
                chosen = nil
            }
            guard let winner = chosen else { return nil }
            let totalMs = (CFAbsoluteTimeGetCurrent() - totalStart) * 1000.0
            return AlignmentResult(
                cvCamFromCAD: winner.cvCamFromCAD,
                bestScore: winner.bestScore,
                dinoPeakScore: winner.dinoPeakScore,
                quality: winner.quality,
                hypothesesEvaluated: (fullResult?.hypothesesEvaluated ?? 0) + (zoneResult?.hypothesesEvaluated ?? 0),
                seedCount: winner.seedCount,
                priorCount: winner.priorCount,
                isPartialOrClipped: winner.isPartialOrClipped,
                projectedDiameterFraction: winner.projectedDiameterFraction,
                isCloseUpView: winner.isCloseUpView,
                acceptedFastShortlist: winner.acceptedFastShortlist,
                fastShortlistStop: winner.fastShortlistStop,
                escalatedToFull: winner.escalatedToFull,
                preEscalationGrade: winner.preEscalationGrade,
                elapsedMs: totalMs,
                gradeOverride: winner.gradeOverride
            )
        }

        return try alignActiveMeshWithSnapshot(
            frame: frame,
            snapshot: snapshot,
            validHint: validHint,
            effectiveSpeed: effectiveSpeed,
            detector: detector,
            renderer: renderer,
            engine: engine,
            progress: progress,
            shouldCancel: shouldCancel
        )
    }

    func runSingleMeshPassA(
        frame: RGBDInputFrame,
        snapshot: GPUFrameSnapshot,
        validHint: SIMD2<Float>?,
        effectiveSpeed: RegistrationSpeed,
        detector: DINOv2CadDetector,
        renderer: MetalCropRenderer,
        engine: FoundationPoseEngine,
        runConsensusRescue: Bool,
        progress: ((Float) -> Void)?,
        shouldCancel: (() -> Bool)? = nil
    ) throws -> SingleMeshPassAResult? {
        try checkCancellation(shouldCancel)
        let detectStart = CFAbsoluteTimeGetCurrent()
        var detections: [DINOv2CadDetector.DetectionResult] = []
        let rotSteps = (effectiveSpeed == .precision) ? 4 : 1
        for step in 0..<rotSteps {
            try checkCancellation(shouldCancel)
            if let d = try detector.detect(
                gpuFrame: snapshot,
                depthBuffer: frame.depthBuffer,
                rgbBuffer: frame.rgbBuffer,
                K: frame.intrinsics,
                gravityUpInCvCam: frame.gravityUpInCvCam,
                renderer: renderer,
                rotation90CW: (frame.rotation90CW + UInt32(step)) % 4,
                hintSensorUV: validHint
            ) {
                detections.append(d)
            }
        }
        let minPeak = configuration.resolvedMinimumDetectionScore(
            modelRecommended: detector.recommendedMinimumDetectionScore
        )
        // Precision has already sampled all four rotations.
        if rotSteps == 1, let first = detections.first,
           first.shouldProbeOtherRotations(minimum: minPeak, objectDiameter: engine.mesh.diameter) {
            for step in 1..<4 {
                try checkCancellation(shouldCancel)
                if let d = try detector.detect(
                    gpuFrame: snapshot,
                    depthBuffer: frame.depthBuffer,
                    rgbBuffer: frame.rgbBuffer,
                    K: frame.intrinsics,
                    gravityUpInCvCam: frame.gravityUpInCvCam,
                    renderer: renderer,
                    rotation90CW: (frame.rotation90CW + UInt32(step)) % 4,
                    hintSensorUV: validHint
                ) {
                    detections.append(d)
                }
            }
        }
        let detectMs = (CFAbsoluteTimeGetCurrent() - detectStart) * 1000.0
        detections.sort { $0.peakScore > $1.peakScore }
        guard let det = detections.first else {
            logger?.log(.info, category: .detect, "No detection seeds survived LiDAR depth gate")
            return nil
        }
        if validHint == nil {
            guard det.peakScore.isFinite && det.peakScore >= minPeak else {
                logger?.log(.info, category: .detect, "Detection rejected below peak threshold", metrics: [
                    "peak": Double(det.peakScore),
                    "min_peak": Double(minPeak),
                    "detect_ms": detectMs,
                ])
                return nil
            }
        }
        var searchSeeds = det.seedCentersCam
        var searchPriors = det.priorRotations
        if effectiveSpeed == .precision {
            // Keep only rotations competitive with the strongest detection peak so weak
            // rotated false peaks cannot inject distractors into high-confidence frames.
            let validDetections = detections.filter { $0.peakScore >= det.peakScore - 0.055 }
            let peakSep = max(engine.mesh.radius * 0.55, 0.05)
            let shiftSep = max(engine.mesh.radius * 0.35, 0.03)
            var merged: [SIMD3<Float>] = []
            func addSeed(_ s: SIMD3<Float>, radius: Float = peakSep) {
                if merged.count < 4 && !merged.contains(where: { simd_distance($0, s) < radius }) {
                    merged.append(s)
                }
            }

            // 1. Primary peak centroid from each competitive rotation
            for d in validDetections {
                if let first = d.primarySeeds.first { addSeed(first) }
            }
            let primaryClusters = merged.count

            // 2. Bimodal foreground seeds (hollow/thin parts over deeper backgrounds)
            for d in validDetections {
                for fg in d.primarySeeds.dropFirst() { addSeed(fg) }
            }

            if det.isPartialOrClipped && primaryClusters == 1 && merged.count == 1 {
                // All competitive rotations agreed on one clipped/occluded object: expand
                // with its occlusion/clip shift seeds rather than distant weak secondary peaks.
                for s in det.shiftSeeds.prefix(2) { addSeed(s, radius: shiftSep) }
            } else {
                // 3. Secondary (peak #2) centroids from competitive rotations
                for d in validDetections {
                    for s in d.secondarySeeds { addSeed(s) }
                }
                // 4. Backfill with shift seeds if slots remain
                for d in validDetections {
                    for s in d.shiftSeeds { addSeed(s, radius: shiftSep) }
                }
            }
            searchSeeds = merged.isEmpty ? det.seedCentersCam : merged
            var mergedPriors: [simd_float3x3] = []
            for d in validDetections {
                for r in d.priorRotations where mergedPriors.count < 6 {
                    let dup = mergedPriors.contains { p in
                        let rel = p.transpose * r
                        let tr = rel[0][0] + rel[1][1] + rel[2][2]
                        return (tr - 1) * 0.5 > cos(20 * Float.pi / 180)
                    }
                    if !dup { mergedPriors.append(r) }
                }
            }
            searchPriors = mergedPriors
        }
        let maskedSnapshot = renderer.withForegroundMask(det.foregroundMask, on: snapshot)
        if let fg = det.foregroundMask {
            logger?.log(.debug, category: .detect, "Depth-aware foreground mask", metrics: [
                "fg_px": Double(fg.foregroundPixelCount),
                "has_table": fg.supportPlaneHeight != nil ? 1 : 0,
                "seg_ms": fg.elapsedMs,
            ])
        }

        try checkCancellation(shouldCancel)
        let bestReg = try engine.register(
            frame: maskedSnapshot,
            seedCentersCam: searchSeeds,
            gravityUpInCvCam: frame.gravityUpInCvCam,
            speed: effectiveSpeed,
            priorRotations: searchPriors,
            fastPoseCulling: configuration.fastPoseCulling,
            optimizeFastFallback: configuration.optimizeFastFallback,
            progress: progress,
            shouldCancel: shouldCancel
        )
        try checkCancellation(shouldCancel)
        let shortlistStop = bestReg.fastShortlistStop
        var bestQuality = LockQualityMetrics(
            scoreNetLogit: bestReg.bestScore,
            dinoPeakScore: det.peakScore,
            visibleInlierFraction: bestReg.winnerComponents.inlierFraction,
            freeSpaceViolationFraction: bestReg.winnerComponents.violationFraction,
            visibleEdgeScore: bestReg.winnerComponents.edgeScore,
            validDepthFraction: bestReg.winnerComponents.validFraction,
            distanceMeters: bestReg.winnerComponents.tz,
            agreeingHypotheses: bestReg.agreeingHypotheses
        )
        var totalRegMs = bestReg.elapsedMs

        // Bounded local basin-consensus rescue before paying for a dense Full escalation.
        // Runs only when consensus is the sole failing Ready gate and all depth/edge/neural
        // bars already pass; probes use a stricter 8 mm / 6° local convergence tolerance.
        if runConsensusRescue {
            try checkCancellation(shouldCancel)
            totalRegMs += try tryFastConsensusRescue(
                frame: maskedSnapshot,
                registration: bestReg,
                quality: &bestQuality,
                engine: engine,
                tag: "Fast",
                shouldCancel: shouldCancel
            )
        }

        return SingleMeshPassAResult(
            detection: det,
            searchSeeds: searchSeeds,
            maskedSnapshot: maskedSnapshot,
            registration: bestReg,
            quality: bestQuality,
            shortlistStop: shortlistStop,
            detectMs: detectMs,
            regMs: totalRegMs
        )
    }

    private func alignActiveMeshWithSnapshot(
        frame: RGBDInputFrame,
        snapshot: GPUFrameSnapshot,
        validHint: SIMD2<Float>?,
        effectiveSpeed: RegistrationSpeed,
        detector: DINOv2CadDetector,
        renderer: MetalCropRenderer,
        engine: FoundationPoseEngine,
        progress: ((Float) -> Void)?,
        shouldCancel: (() -> Bool)? = nil
    ) throws -> AlignmentResult? {
        try checkCancellation(shouldCancel)
        let canEscalate = (effectiveSpeed != .full && effectiveSpeed != .precision && configuration.escalateOnMarginalFit)
        guard let passA = try runSingleMeshPassA(
            frame: frame,
            snapshot: snapshot,
            validHint: validHint,
            effectiveSpeed: effectiveSpeed,
            detector: detector,
            renderer: renderer,
            engine: engine,
            runConsensusRescue: canEscalate,
            progress: canEscalate ? { frac in progress?(0.55 * frac) } : progress,
            shouldCancel: shouldCancel
        ) else {
            return nil
        }

        let det = passA.detection
        let searchSeeds = passA.searchSeeds
        let maskedSnapshot = passA.maskedSnapshot
        let detectMs = passA.detectMs
        let shortlistStop = passA.shortlistStop
        var bestReg = passA.registration
        var bestQuality = passA.quality
        var totalRegMs = passA.regMs
        var totalHypotheses = bestReg.hypothesesEvaluated
        var didEscalate = false
        var preEscalationGrade: LockConfidenceGrade?

        if canEscalate && bestQuality.evaluateGrade() != .trackerReady {
            try checkCancellation(shouldCancel)
            didEscalate = true
            preEscalationGrade = bestQuality.evaluateGrade()
            logger?.log(.info, category: .register, "Fast pass -> \(bestQuality.evaluateGrade().rawValue), escalating to Full 3D sphere", metrics: [
                "fast_ms": bestReg.elapsedMs,
                "fast_fit": Double(bestReg.agreeingHypotheses),
                "fast_inlier": Double(bestQuality.visibleInlierFraction),
            ])
            // Preserve shift/secondary seeds when the view is partial or clipped so off-center
            // observations can escape a wrong primary patch center; non-partial views stay on
            // the primary seed to keep escalation latency bounded and avoid flat-surface duplicates.
            let escalatedSeeds = det.isPartialOrClipped
                ? Array(searchSeeds.prefix(3))
                : Array(det.seedCentersCam.prefix(1))
            let fullReg = try engine.register(
                frame: maskedSnapshot,
                seedCentersCam: escalatedSeeds,
                gravityUpInCvCam: frame.gravityUpInCvCam,
                speed: .full,
                priorRotations: det.priorRotations,
                escalatedFull: true,
                progress: { frac in progress?(0.55 + 0.45 * frac) },
                shouldCancel: shouldCancel
            )
            var fullQuality = LockQualityMetrics(
                scoreNetLogit: fullReg.bestScore,
                dinoPeakScore: det.peakScore,
                visibleInlierFraction: fullReg.winnerComponents.inlierFraction,
                freeSpaceViolationFraction: fullReg.winnerComponents.violationFraction,
                visibleEdgeScore: fullReg.winnerComponents.edgeScore,
                validDepthFraction: fullReg.winnerComponents.validFraction,
                distanceMeters: fullReg.winnerComponents.tz,
                agreeingHypotheses: fullReg.agreeingHypotheses
            )
            totalRegMs += fullReg.elapsedMs
            totalHypotheses += fullReg.hypothesesEvaluated
            // A trimmed escalation pool can leave the winning Full pose with only 1–2
            // agreeing finalists even though its pose and all physical/neural metrics are
            // Ready-quality. Apply the same bounded local-consensus verification used for
            // Fast before rejecting a sole-consensus Full result.
            try checkCancellation(shouldCancel)
            totalRegMs += try tryFastConsensusRescue(
                frame: maskedSnapshot,
                registration: fullReg,
                quality: &fullQuality,
                engine: engine,
                tag: "Full",
                shouldCancel: shouldCancel
            )
            let allowFull = fullQuality.evaluateGrade() != .trackerReady
                || Self.passesEscalatedHandoffConfidence(fullQuality)
            if allowFull && Self.isBetterCandidate(fullQuality, than: bestQuality) {
                bestReg = fullReg
                bestQuality = fullQuality
            }
        } else if canEscalate {
            progress?(1.0)
        }

        let quality = bestQuality
        let result = AlignmentResult(
            cvCamFromCAD: bestReg.cvCamFromCAD,
            bestScore: bestReg.bestScore,
            dinoPeakScore: det.peakScore,
            quality: quality,
            hypothesesEvaluated: totalHypotheses,
            seedCount: bestReg.seedCount,
            priorCount: bestReg.priorCount,
            isPartialOrClipped: det.isPartialOrClipped,
            projectedDiameterFraction: det.projectedDiameterFraction,
            isCloseUpView: det.isCloseUpView,
            acceptedFastShortlist: bestReg.acceptedFastShortlist,
            fastShortlistStop: shortlistStop,
            escalatedToFull: didEscalate,
            preEscalationGrade: preEscalationGrade,
            elapsedMs: detectMs + totalRegMs
        )
        let grade = result.grade
        let reasons = quality.diagnosticReasons
        let reasonSuffix = reasons.isEmpty ? "" : " (\(reasons.joined(separator: ", ")))"
        logger?.log(.info, category: .handoff, "Align -> \(grade.rawValue)\(reasonSuffix)", metrics: [
            "align_ms": result.elapsedMs,
            "detect_ms": detectMs,
            "register_ms": totalRegMs,
            "shortlist_accepted": result.acceptedFastShortlist ? 1 : 0,
            "escalated": didEscalate ? 1 : 0,
            "peak": Double(det.peakScore),
            "diam_frac": Double(det.projectedDiameterFraction),
            "closeup": det.isCloseUpView ? 1 : 0,
            "seeds": Double(bestReg.seedCount),
            "priors": Double(bestReg.priorCount),
            "hypotheses": Double(totalHypotheses),
            "score": Double(bestReg.bestScore),
            "inlier": Double(quality.visibleInlierFraction),
            "viol": Double(quality.freeSpaceViolationFraction),
            "edge": Double(quality.visibleEdgeScore),
            "valid_depth": Double(quality.validDepthFraction),
            "dist_m": Double(quality.distanceMeters),
            "fit": Double(quality.agreeingHypotheses ?? bestReg.agreeingHypotheses),
        ])
        return result
    }

    /// Bounded local basin-consensus rescue shared by the Fast and Full passes.
    /// Returns the probe elapsed time in milliseconds (0 when the rescue gate is not met).
    func tryFastConsensusRescue(
        frame: GPUFrameSnapshot,
        registration: RegistrationResult,
        quality: inout LockQualityMetrics,
        engine: FoundationPoseEngine,
        tag: String,
        shouldCancel: (() -> Bool)? = nil
    ) throws -> Double {
        try checkCancellation(shouldCancel)
        guard FoundationPoseEngine.shouldRunFastConsensusRescue(
            quality: quality,
            bestScore: registration.bestScore,
            foregroundCoverage: registration.winnerComponents.foregroundCoverage
        ) else { return 0 }
        let probeStart = CFAbsoluteTimeGetCurrent()
        let winnerCentered = PoseMath.centeredPose(
            fromOriginal: registration.cvCamFromCAD, modelCenter: engine.mesh.modelCenter
        )
        let initialAgreement = quality.agreeingHypotheses ?? 0
        let rescuedAgreement = try engine.probeLocalBasinConsensus(
            frame: frame,
            winnerCentered: winnerCentered,
            initialAgreement: initialAgreement,
            shouldCancel: shouldCancel
        )
        let probeMs = (CFAbsoluteTimeGetCurrent() - probeStart) * 1000.0
        let didRescue = rescuedAgreement >= 3
        if didRescue {
            quality = LockQualityMetrics(
                scoreNetLogit: quality.scoreNetLogit,
                dinoPeakScore: quality.dinoPeakScore,
                visibleInlierFraction: quality.visibleInlierFraction,
                freeSpaceViolationFraction: quality.freeSpaceViolationFraction,
                visibleEdgeScore: quality.visibleEdgeScore,
                validDepthFraction: quality.validDepthFraction,
                distanceMeters: quality.distanceMeters,
                agreeingHypotheses: rescuedAgreement,
                burstAcceptedFrames: quality.burstAcceptedFrames,
                burstTotalFrames: quality.burstTotalFrames,
                burstMaxJitterMm: quality.burstMaxJitterMm
            )
        }
        let prefix = tag.lowercased()
        logger?.log(.info, category: .register, "\(tag) local basin consensus probe", metrics: [
            "\(prefix)_consensus_rescued": didRescue ? 1 : 0,
            "probe_ms": probeMs,
            "\(prefix)_fit_before": Double(initialAgreement),
            "\(prefix)_fit_after": Double(rescuedAgreement),
        ])
        return probeMs
    }

    /// Ultra-fast single-pose refinement from a seed pose (~5–6 ms for 2 iterations).
    public func trackOne(
        frame: RGBDInputFrame,
        seedCvCamFromCAD: simd_float4x4,
        iterations: Int = 2,
        shouldCancel: (() -> Bool)? = nil
    ) throws -> TrackingResult {
        pipelineLock.lock()
        defer { pipelineLock.unlock() }
        try checkCancellation(shouldCancel)
        let (_, renderer, engine) = try requireFullPipeline()
        let res = try withRequiredSnapshot(frame: frame, renderer: renderer, includeDepth: true) { snapshot in
            try checkCancellation(shouldCancel)
            let result = try engine.trackOne(
                frame: snapshot,
                seedCvCamFromCAD: seedCvCamFromCAD,
                iterations: iterations,
                shouldCancel: shouldCancel
            )
            try checkCancellation(shouldCancel)
            return result
        }
        logger?.log(.debug, category: .track, "trackOne refined", metrics: [
            "track_ms": res.elapsedMs,
            "iters": Double(iterations),
        ])
        return res
    }

    /// Hybrid live tracking: RefineNet on ANE (`refineIterations`) followed by an optional
    /// fast bounded 6-DoF GPU Tukey-IRLS silhouette edge polish pass. No ScoreNet call is
    /// made; acceptance is gated by a high-resolution RGB edge gain plus LiDAR
    /// non-regression from the exact standard rerank (~10–12 ms total on M5).
    public func trackHybrid(
        frame: RGBDInputFrame,
        seedCvCamFromCAD: simd_float4x4,
        refineIterations: Int = 1,
        polishEdges: Bool = true,
        shouldCancel: (() -> Bool)? = nil
    ) throws -> TrackingResult {
        pipelineLock.lock()
        defer { pipelineLock.unlock() }
        try checkCancellation(shouldCancel)
        let (_, renderer, engine) = try requireFullPipeline()
        let res = try withRequiredSnapshot(frame: frame, renderer: renderer, includeDepth: true) { snapshot in
            try checkCancellation(shouldCancel)
            let result = try engine.trackHybrid(
                frame: snapshot,
                seedCvCamFromCAD: seedCvCamFromCAD,
                refineIterations: refineIterations,
                polishEdges: polishEdges,
                shouldCancel: shouldCancel
            )
            try checkCancellation(shouldCancel)
            return result
        }
        logger?.log(.debug, category: .track, "trackHybrid refined", metrics: [
            "track_ms": res.elapsedMs,
            "iters": Double(refineIterations),
            "polish": polishEdges ? 1 : 0,
        ])
        return res
    }

    /// Fast local re-lock from a recent camera-space pose. Returns a result only
    /// when the local batch meets normal tracker handoff quality and continuity
    /// gates; uncertain candidates should use `align(frame:)` instead.
    public func recoverLocal(
        frame: RGBDInputFrame,
        lastCvCamFromCAD: simd_float4x4,
        shouldCancel: (() -> Bool)? = nil
    ) throws -> AlignmentResult? {
        pipelineLock.lock()
        defer { pipelineLock.unlock() }
        try checkCancellation(shouldCancel)
        let start = CFAbsoluteTimeGetCurrent()
        let (_, renderer, engine) = try requireFullPipeline()
        return try withRequiredSnapshot(frame: frame, renderer: renderer, includeDepth: true) { snapshot in
            try checkCancellation(shouldCancel)
            let centroid = quickDepthCentroid(
                near: lastCvCamFromCAD, modelCenter: engine.mesh.modelCenter, frame: frame
            )
            do {
                let registration = try engine.recoverLocal(
                    frame: snapshot,
                    lastCvCamFromCAD: lastCvCamFromCAD,
                    lidarCentroid: centroid,
                    shouldCancel: shouldCancel
                )
                try checkCancellation(shouldCancel)
                let components = registration.winnerComponents
                let quality = LockQualityMetrics(
                    scoreNetLogit: registration.bestScore,
                    dinoPeakScore: 0,
                    visibleInlierFraction: components.inlierFraction,
                    freeSpaceViolationFraction: components.violationFraction,
                    visibleEdgeScore: components.edgeScore,
                    validDepthFraction: components.validFraction,
                    distanceMeters: components.tz,
                    agreeingHypotheses: registration.agreeingHypotheses
                )
                let grade = quality.evaluateGrade()
                let consistent = PoseMath.isLocallyConsistent(
                    candidate: PoseMath.centeredPose(
                        fromOriginal: registration.cvCamFromCAD, modelCenter: engine.mesh.modelCenter
                    ),
                    reference: PoseMath.centeredPose(
                        fromOriginal: lastCvCamFromCAD, modelCenter: engine.mesh.modelCenter
                    ),
                    objectDiameter: engine.mesh.diameter,
                    maxTranslationMeters: max(engine.mesh.radius * 1.5, 0.06),
                    maxRotationDegrees: 48
                )
                let accepted = registration.bestScore.isFinite
                    && registration.bestScore <= 6.0
                    && registration.agreeingHypotheses >= 3
                    && grade == .trackerReady
                    && consistent
                let elapsedMs = (CFAbsoluteTimeGetCurrent() - start) * 1000.0
                logger?.log(
                    accepted ? .info : .debug,
                    category: .register,
                    accepted ? "recover_local accepted" : "recover_local rejected",
                    metrics: [
                        "recover_local_ms": elapsedMs,
                        "hypotheses": Double(registration.hypothesesEvaluated),
                        "fit": Double(registration.agreeingHypotheses),
                        "inlier": Double(components.inlierFraction),
                        "viol": Double(components.violationFraction),
                        "edge": Double(components.edgeScore),
                        "valid_depth": Double(components.validFraction),
                        "consistent": consistent ? 1 : 0,
                        "grade_ready": grade == .trackerReady ? 1 : 0,
                    ]
                )
                guard accepted else { return nil }
                return AlignmentResult(
                    cvCamFromCAD: registration.cvCamFromCAD,
                    bestScore: registration.bestScore,
                    dinoPeakScore: 0,
                    quality: quality,
                    hypothesesEvaluated: registration.hypothesesEvaluated,
                    seedCount: registration.seedCount,
                    priorCount: registration.priorCount,
                    isPartialOrClipped: false,
                    projectedDiameterFraction: 0,
                    isCloseUpView: false,
                    elapsedMs: elapsedMs
                )
            } catch {
                if !(error is CancellationError) {
                    logger?.log(.error, category: .register, "recover_local failed", metrics: [
                        "recover_local_ms": (CFAbsoluteTimeGetCurrent() - start) * 1000.0,
                    ])
                }
                throw error
            }
        }
    }

    /// Read a bounded 7×7 LiDAR patch centered on the last pose's projection.
    /// Its fixed work avoids a foreground segmentation pass during recovery.
    private func quickDepthCentroid(
        near cvCamFromCAD: simd_float4x4,
        modelCenter: SIMD3<Float>,
        frame: RGBDInputFrame
    ) -> SIMD3<Float>? {
        let cameraCenter = cvCamFromCAD * SIMD4<Float>(modelCenter, 1)
        guard cameraCenter.z.isFinite, cameraCenter.z > 0.06 else { return nil }
        let fx = frame.intrinsics[0][0], fy = frame.intrinsics[1][1]
        let cx = frame.intrinsics[2][0], cy = frame.intrinsics[2][1]
        guard fx.isFinite, fy.isFinite, fx > 0, fy > 0 else { return nil }
        let rgbWidth = CVPixelBufferGetWidth(frame.rgbBuffer)
        let rgbHeight = CVPixelBufferGetHeight(frame.rgbBuffer)
        let depthWidth = CVPixelBufferGetWidth(frame.depthBuffer)
        let depthHeight = CVPixelBufferGetHeight(frame.depthBuffer)
        let u = (fx * cameraCenter.x / cameraCenter.z + cx) * Float(depthWidth) / Float(rgbWidth)
        let v = (fy * cameraCenter.y / cameraCenter.z + cy) * Float(depthHeight) / Float(rgbHeight)
        guard u.isFinite, v.isFinite, u >= 0, v >= 0,
              u < Float(depthWidth), v < Float(depthHeight),
              CVPixelBufferLockBaseAddress(frame.depthBuffer, .readOnly) == kCVReturnSuccess else {
            return nil
        }
        defer { CVPixelBufferUnlockBaseAddress(frame.depthBuffer, .readOnly) }
        guard let base = CVPixelBufferGetBaseAddress(frame.depthBuffer) else { return nil }
        let centerX = Int(u.rounded()), centerY = Int(v.rounded())
        var samples: [Float] = []
        samples.reserveCapacity(49)
        for y in (centerY - 3)...(centerY + 3) where y >= 0 && y < depthHeight {
            let row = base.advanced(by: y * CVPixelBufferGetBytesPerRow(frame.depthBuffer))
                .assumingMemoryBound(to: Float.self)
            for x in (centerX - 3)...(centerX + 3) where x >= 0 && x < depthWidth {
                let z = row[x]
                if z.isFinite && z >= 0.06 && z < 4.5 { samples.append(z) }
            }
        }
        guard !samples.isEmpty else { return nil }
        samples.sort()
        let median = samples[samples.count / 2]
        var sum = SIMD3<Float>(repeating: 0)
        var count: Float = 0
        for y in (centerY - 3)...(centerY + 3) where y >= 0 && y < depthHeight {
            let row = base.advanced(by: y * CVPixelBufferGetBytesPerRow(frame.depthBuffer))
                .assumingMemoryBound(to: Float.self)
            for x in (centerX - 3)...(centerX + 3) where x >= 0 && x < depthWidth {
                let z = row[x]
                guard z.isFinite, z >= 0.06, z < 4.5, abs(z - median) <= 0.04 else { continue }
                let sensorU = Float(x) * Float(rgbWidth) / Float(depthWidth)
                let sensorV = Float(y) * Float(rgbHeight) / Float(depthHeight)
                sum += SIMD3((sensorU - cx) * z / fx, (sensorV - cy) * z / fy, z)
                count += 1
            }
        }
        return count > 0 ? sum / count : nil
    }
}
