import Accelerate
import CoreML
import CoreVideo
import Foundation
import simd

/// A partitioned sub-CAD zone paired with its precomputed DINOv2 template bank and
/// pre-transposed descriptor matrices for fast single-pass multi-zone routing.
struct PreparedCADZone {
    let zone: CADZone
    let templateBank: CADTemplateBank
    /// Pre-transposed `[descriptorDimension, fgCount]` for `vDSP_mmul`.
    let fgBankT: [Float]
    let fgCount: Int
    /// Pre-transposed `[descriptorDimension, bgCount]` for `vDSP_mmul`.
    let bgBankT: [Float]
    let bgCount: Int
    let descriptorDimension: Int
}

extension DINOv2CadDetector {

    struct ZoneRoutingScore {
        let zoneIndex: Int
        /// Combined peak + top-8 mean score over valid LiDAR patches for sharp zone ranking.
        let routingScore: Float
        /// Raw contrastive peak (`top5_fg - 0.75 * top5_bg`) over valid LiDAR patches.
        let rawPeakScore: Float
        /// Center- and working-distance-weighted peak matching `quickPresenceCheck` semantics.
        let presenceScore: Float
    }

    /// Run **1 single DINOv2 forward pass** on the live camera frame and score every
    /// precomputed zone (and optionally the active full-CAD bank) via `vDSP_mmul` (~1–2 ms CPU).
    func scoreZonesSinglePass(
        zones: [PreparedCADZone],
        includeActiveFullBank: Bool = false,
        gpuFrame: GPUFrameSnapshot,
        depthBuffer: CVPixelBuffer,
        renderer: MetalCropRenderer,
        rotation90CW: UInt32,
        hintSensorUV: SIMD2<Float>? = nil
    ) throws -> (zoneScores: [ZoneRoutingScore], fullPresenceScore: Float) {
        guard !zones.isEmpty else { return ([], 0) }
        guard CVPixelBufferLockBaseAddress(depthBuffer, .readOnly) == kCVReturnSuccess else {
            return ([], 0)
        }
        defer { CVPixelBufferUnlockBaseAddress(depthBuffer, .readOnly) }
        let dW = CVPixelBufferGetWidth(depthBuffer)
        let dH = CVPixelBufferGetHeight(depthBuffer)
        guard let dBase = CVPixelBufferGetBaseAddress(depthBuffer) else { return ([], 0) }
        let dStride = CVPixelBufferGetBytesPerRow(depthBuffer) / MemoryLayout<Float>.stride
        let dPtr = dBase.assumingMemoryBound(to: Float.self)

        var maxDiam = objectDiameter
        for prepared in zones {
            maxDiam = max(maxDiam, prepared.zone.mesh.diameter)
        }
        let maxDepth = Self.maxLiDARDetectionDepth(objectDiameter: maxDiam)
        let focalPx = 0.5 * (gpuFrame.K[0][0] + gpuFrame.K[1][1])
        let fullCrop = SIMD4<Float>(0, 0, 1, 1)
        let summaries = patchLiDARDepthSummaries(
            dPtr: UnsafePointer(dPtr),
            dW: dW,
            dH: dH,
            dStride: dStride,
            cropRect: fullCrop,
            maxDepth: maxDepth,
            rotation90CW: rotation90CW
        )

        var validMask = summaries.valid
        if let hintUV = Self.validHintSensorUV(hintSensorUV) {
            let (cxN, cyN) = Self.sensorToDisplayUV(hintUV.x, hintUV.y, rotation90CW: rotation90CW)
            let tapPatchX = cxN * Float(gridDim) - 0.5
            let tapPatchY = cyN * Float(gridDim) - 0.5
            let maxPatchRadius = max(Float(gridDim) * 0.38, 4.5)
            var gated = validMask
            var keptCount = 0
            for i in 0..<patchCount where gated[i] {
                let px = Float(i % gridDim)
                let py = Float(i / gridDim)
                if hypot(px - tapPatchX, py - tapPatchY) > maxPatchRadius {
                    gated[i] = false
                } else {
                    keptCount += 1
                }
            }
            if keptCount >= 4 {
                validMask = gated
            }
        }

        guard renderer.sampleFrameForDINOv2(
            frame: gpuFrame,
            rotation90CW: rotation90CW,
            cropRectDisplay: fullCrop,
            rgbDst: rgbInputArray.dataPointer
        ) else {
            return ([], 0)
        }
        let provider = try MLDictionaryFeatureProvider(dictionary: [
            "rgb": MLFeatureValue(multiArray: rgbInputArray),
        ])
        let out = try dinoModel.prediction(from: provider)
        guard let qArr = out.featureValue(for: "patch_tokens")?.multiArrayValue,
              qArr.count == patchCount * descriptorDimension else {
            return ([], 0)
        }
        let qPtr = qArr.dataPointer.assumingMemoryBound(to: Float.self)
        let dim = descriptorDimension
        let nPatches = patchCount

        func topKMeanPerPatch(
            bankT: [Float],
            bankCount: Int,
            scratchSim: inout [Float]
        ) -> [Float] {
            let needed = nPatches * bankCount
            if scratchSim.count < needed {
                scratchSim = [Float](repeating: 0, count: needed)
            }
            bankT.withUnsafeBufferPointer { bBuf in
                vDSP_mmul(
                    qPtr, 1,
                    bBuf.baseAddress!, 1,
                    &scratchSim, 1,
                    vDSP_Length(nPatches),
                    vDSP_Length(bankCount),
                    vDSP_Length(dim)
                )
            }
            var out = [Float](repeating: 0, count: nPatches)
            let kTop = min(5, bankCount)
            var topBuf = [Float](repeating: -1, count: kTop)
            for p in 0..<nPatches {
                for j in 0..<kTop { topBuf[j] = -1.0 }
                let rowStart = p * bankCount
                for m in 0..<bankCount {
                    let v = scratchSim[rowStart + m]
                    if v > topBuf[kTop - 1] {
                        var pos = kTop - 1
                        while pos > 0 && v > topBuf[pos - 1] {
                            topBuf[pos] = topBuf[pos - 1]
                            pos -= 1
                        }
                        topBuf[pos] = v
                    }
                }
                var sum: Float = 0
                for j in 0..<kTop { sum += topBuf[j] }
                out[p] = sum / Float(kTop)
            }
            return out
        }

        var scratchSim: [Float] = []
        func scoreBank(
            fgBankT: [Float],
            fgCount: Int,
            bgBankT: [Float],
            bgCount: Int,
            bankDiameter: Float
        ) -> (routing: Float, rawPeak: Float, presence: Float) {
            guard fgCount > 0, bgCount > 0,
                  fgBankT.count == dim * fgCount,
                  bgBankT.count == dim * bgCount else {
                return (-1, -1, 0)
            }
            let fgTop5 = topKMeanPerPatch(bankT: fgBankT, bankCount: fgCount, scratchSim: &scratchSim)
            let bgTop5 = topKMeanPerPatch(bankT: bgBankT, bankCount: bgCount, scratchSim: &scratchSim)
            let bankMaxDepth = Self.maxLiDARDetectionDepth(objectDiameter: bankDiameter)

            var rawPeak: Float = -1.0
            var presenceBest: Float = -1.0
            let kCluster = 8
            var topCluster = [Float](repeating: -1.0, count: kCluster)
            var validCount = 0

            for pIdx in 0..<nPatches where validMask[pIdx] {
                let z = summaries.depthMeters[pIdx]
                guard z.isFinite, z > 0.08, z < bankMaxDepth else { continue }
                let raw = fgTop5[pIdx] - 0.75 * bgTop5[pIdx]
                guard raw.isFinite else { continue }
                validCount += 1
                if raw > rawPeak { rawPeak = raw }
                if raw > topCluster[kCluster - 1] {
                    var pos = kCluster - 1
                    while pos > 0 && raw > topCluster[pos - 1] {
                        topCluster[pos] = topCluster[pos - 1]
                        pos -= 1
                    }
                    topCluster[pos] = raw
                }
                let py = pIdx / gridDim, px = pIdx % gridDim
                let nx = (Float(px) + 0.5) / Float(gridDim)
                let ny = (Float(py) + 0.5) / Float(gridDim)
                let weighted = raw
                    * Self.centerPriorWeight(normalizedX: nx, normalizedY: ny)
                    * Self.workingDistancePriorWeight(
                        depthMeters: z,
                        objectDiameter: bankDiameter,
                        focalPx: focalPx,
                        frameWidth: gpuFrame.obsWidth,
                        frameHeight: gpuFrame.obsHeight
                    )
                if weighted > presenceBest { presenceBest = weighted }
            }

            guard validCount > 0 else { return (-1, -1, 0) }
            let usedK = min(kCluster, validCount)
            var clusterSum: Float = 0
            for j in 0..<usedK { clusterSum += topCluster[j] }
            let clusterMean = clusterSum / Float(usedK)
            let routing = 0.55 * rawPeak + 0.45 * clusterMean
            let presence = presenceBest > -0.5 ? max(0, presenceBest) : 0
            return (routing, rawPeak, presence)
        }

        var results: [ZoneRoutingScore] = []
        results.reserveCapacity(zones.count)
        for (idx, prepared) in zones.enumerated() {
            guard prepared.descriptorDimension == dim else { continue }
            let s = scoreBank(
                fgBankT: prepared.fgBankT,
                fgCount: prepared.fgCount,
                bgBankT: prepared.bgBankT,
                bgCount: prepared.bgCount,
                bankDiameter: prepared.zone.mesh.diameter
            )
            results.append(ZoneRoutingScore(
                zoneIndex: idx,
                routingScore: s.routing,
                rawPeakScore: s.rawPeak,
                presenceScore: s.presence
            ))
        }

        var fullPresence: Float = 0
        if includeActiveFullBank && fgCount > 0 && bgCount > 0 {
            let s = scoreBank(
                fgBankT: fgBankT,
                fgCount: fgCount,
                bgBankT: bgBankT,
                bgCount: bgCount,
                bankDiameter: objectDiameter
            )
            fullPresence = s.presence
        }
        return (results, fullPresence)
    }
}

extension MeshLockAligner {

    /// Build overlapping local sub-CAD zones and precomputed zone template banks whenever
    /// `mesh.diameter >= CADZonePartitionConfig.default.triggerDiameterMeters` (1.6 m).
    /// Normal parts (`< 1.6 m`) leave `cadZones` empty with zero extra cost.
    func rebuildLargeCADZones(
        for mesh: CADTrackingMesh,
        detector: DINOv2CadDetector,
        renderer: MetalCropRenderer,
        engine: FoundationPoseEngine
    ) {
        self.cadZones = []
        self.fullTemplateBank = nil

        let config = CADZonePartitionConfig.default
        guard mesh.diameter >= config.triggerDiameterMeters else { return }

        let t0 = CFAbsoluteTimeGetCurrent()
        let rawZones = CADZonePartitioner.partition(mesh: mesh, device: metalDevice, config: config)
        guard rawZones.count >= 2 else { return }

        guard let fullBank = try? detector.exportActiveTemplateBank() else { return }
        self.fullTemplateBank = fullBank

        defer {
            engine.setActiveMesh(mesh)
            try? detector.applyTemplateBank(.precomputed(fullBank), mesh: mesh, renderer: renderer)
        }

        let viewCount = rawZones.count <= 6 ? 16 : 12
        let zoneTemplateSource = TemplateBankSource.autoGenerated(
            viewCount: viewCount,
            distanceScale: 1.45,
            closeUpViewCount: 0,
            closeUpDistanceScale: 0.6
        )

        var prepared: [PreparedCADZone] = []
        prepared.reserveCapacity(rawZones.count)
        for zone in rawZones {
            do {
                try detector.applyTemplateBank(zoneTemplateSource, mesh: zone.mesh, renderer: renderer)
                let bank = try detector.exportActiveTemplateBank()
                prepared.append(PreparedCADZone(
                    zone: zone,
                    templateBank: bank,
                    fgBankT: detector.fgBankT,
                    fgCount: detector.fgCount,
                    bgBankT: detector.bgBankT,
                    bgCount: detector.bgCount,
                    descriptorDimension: detector.descriptorDimension
                ))
            } catch {
                logger?.log(.debug, category: .mesh, "Skipped CAD zone \(zone.name) during template encoding: \(error.localizedDescription)")
            }
        }

        if prepared.count >= 2 {
            self.cadZones = prepared
            let buildMs = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
            let maxZoneDiam = prepared.map(\.zone.mesh.diameter).max() ?? 0
            logger?.log(.info, category: .mesh, "Prepared \(prepared.count) local CAD zones for large mesh", metrics: [
                "zone_count": Double(prepared.count),
                "full_diam_m": Double(mesh.diameter),
                "max_zone_diam_m": Double(maxZoneDiam),
                "zone_views": Double(viewCount),
                "zone_build_ms": buildMs,
            ])
        } else {
            self.cadZones = []
            self.fullTemplateBank = nil
        }
    }

    /// Refresh the cached full-CAD template bank after `setTemplateBank(_:)` so zone
    /// restoration always returns to the caller's latest bank.
    func refreshFullTemplateBankForZones(detector: DINOv2CadDetector) {
        guard !cadZones.isEmpty else {
            fullTemplateBank = nil
            return
        }
        fullTemplateBank = try? detector.exportActiveTemplateBank()
    }

    /// Route a live RGB-D frame across partitioned local sub-CAD zones using a single DINOv2
    /// forward pass, register the top shortlisted zone(s) natively at local scale, and return
    /// the pose already lifted into exact full-CAD coordinates (`T_cv_cam_from_fullCAD`).
    func alignViaLargeCADZones(
        frame: RGBDInputFrame,
        snapshot: GPUFrameSnapshot,
        validHint: SIMD2<Float>?,
        effectiveSpeed: RegistrationSpeed,
        detector: DINOv2CadDetector,
        renderer: MetalCropRenderer,
        engine: FoundationPoseEngine,
        fullMesh: CADTrackingMesh,
        progress: ((Float) -> Void)?,
        shouldCancel: (() -> Bool)? = nil
    ) throws -> AlignmentResult? {
        try checkCancellation(shouldCancel)
        guard cadZones.count >= 2, let fullBank = fullTemplateBank else { return nil }

        // Always restore the full-CAD mesh and template bank before returning or throwing.
        defer {
            engine.setActiveMesh(fullMesh)
            try? detector.applyTemplateBank(.precomputed(fullBank), mesh: fullMesh, renderer: renderer)
        }

        let totalStart = CFAbsoluteTimeGetCurrent()
        let minPeak = configuration.resolvedMinimumDetectionScore(
            modelRecommended: detector.recommendedMinimumDetectionScore
        )

        let routed = try detector.scoreZonesSinglePass(
            zones: cadZones,
            includeActiveFullBank: false,
            gpuFrame: snapshot,
            depthBuffer: frame.depthBuffer,
            renderer: renderer,
            rotation90CW: frame.rotation90CW,
            hintSensorUV: validHint
        ).zoneScores

        let ranked = routed
            .filter { $0.rawPeakScore.isFinite && $0.rawPeakScore > -0.5 }
            .sorted { $0.routingScore > $1.routingScore }

        guard let top = ranked.first else {
            logger?.log(.info, category: .detect, "Large-CAD zone router found no valid LiDAR patches")
            return nil
        }

        // Reject completely empty scenes early when no tap hint is provided.
        if validHint == nil && top.rawPeakScore < 0.05 {
            logger?.log(.info, category: .detect, "Large-CAD zone router rejected weak scene", metrics: [
                "top_zone_raw_peak": Double(top.rawPeakScore),
                "min_peak": Double(minPeak),
            ])
            return nil
        }

        // Shortlist competitive zones in rank order (up to 6 in Pass A, stopping on the
        // first `.trackerReady`). Symmetric multi-meter frames (e.g. front vs rear bus
        // ladder rails) can score closely in 224x224 DINOv2, so trying additional
        // competitive zones in cheap Pass A beats escalating the wrong zone to Full.
        var shortlist: [DINOv2CadDetector.ZoneRoutingScore] = [top]
        let maxPassAZones = min(ranked.count, 6)
        if maxPassAZones >= 2 {
            let floorThresh = max(minPeak - 0.08, top.routingScore * 0.70)
            for idx in 1..<maxPassAZones {
                let candidate = ranked[idx]
                if (idx == 1 && validHint != nil) || candidate.routingScore >= floorThresh {
                    shortlist.append(candidate)
                }
            }
        }

        let canEscalate = (effectiveSpeed != .full && effectiveSpeed != .precision && configuration.escalateOnMarginalFit)

        struct ZoneCandidate {
            let preparedZone: PreparedCADZone
            let routeRank: Int
            let routingScore: Float
            let detection: DINOv2CadDetector.DetectionResult
            let searchSeeds: [SIMD3<Float>]
            var registration: RegistrationResult
            var quality: LockQualityMetrics
            let shortlistStop: FastShortlistStop?
            var escalated: Bool
            var preEscalationGrade: LockConfidenceGrade?
        }

        var candidates: [ZoneCandidate] = []
        candidates.reserveCapacity(shortlist.count)
        var bestCandidate: ZoneCandidate?
        var totalHypotheses = 0

        func buildResult(from chosen: ZoneCandidate) -> AlignmentResult {
            let elapsedMs = (CFAbsoluteTimeGetCurrent() - totalStart) * 1000.0
            let isPartial = chosen.detection.isPartialOrClipped
                || chosen.preparedZone.zone.mesh.diameter < fullMesh.diameter * 0.85
            let result = AlignmentResult(
                cvCamFromCAD: chosen.registration.cvCamFromCAD,
                bestScore: chosen.registration.bestScore,
                dinoPeakScore: chosen.detection.peakScore,
                quality: chosen.quality,
                hypothesesEvaluated: totalHypotheses,
                seedCount: chosen.registration.seedCount,
                priorCount: chosen.registration.priorCount,
                isPartialOrClipped: isPartial,
                projectedDiameterFraction: chosen.detection.projectedDiameterFraction,
                isCloseUpView: chosen.detection.isCloseUpView,
                acceptedFastShortlist: chosen.registration.acceptedFastShortlist,
                fastShortlistStop: chosen.shortlistStop,
                escalatedToFull: chosen.escalated,
                preEscalationGrade: chosen.preEscalationGrade,
                elapsedMs: elapsedMs
            )
            let grade = result.grade
            let reasons = chosen.quality.diagnosticReasons
            let reasonSuffix = reasons.isEmpty ? "" : " (\(reasons.joined(separator: ", ")))"
            logger?.log(.info, category: .handoff, "Large-CAD zone align [\(chosen.preparedZone.zone.name)] -> \(grade.rawValue)\(reasonSuffix)", metrics: [
                "align_ms": elapsedMs,
                "zone_id": Double(chosen.preparedZone.zone.id),
                "zone_count": Double(cadZones.count),
                "zone_diam_m": Double(chosen.preparedZone.zone.mesh.diameter),
                "route_rank": Double(chosen.routeRank),
                "route_score": Double(chosen.routingScore),
                "escalated": chosen.escalated ? 1 : 0,
                "peak": Double(chosen.detection.peakScore),
                "hypotheses": Double(totalHypotheses),
                "score": Double(chosen.registration.bestScore),
                "inlier": Double(chosen.quality.visibleInlierFraction),
                "viol": Double(chosen.quality.freeSpaceViolationFraction),
                "edge": Double(chosen.quality.visibleEdgeScore),
                "valid_depth": Double(chosen.quality.validDepthFraction),
                "dist_m": Double(chosen.quality.distanceMeters),
                "fit": Double(chosen.quality.agreeingHypotheses ?? chosen.registration.agreeingHypotheses),
            ])
            return result
        }

        // Pass A: Run the requested speed (plus bounded local basin consensus rescue) on each
        // shortlisted zone in rank order. Stop immediately once any zone hits `.trackerReady`.
        let passAWeight: Float = canEscalate ? 0.60 : 1.0
        for (slotIdx, route) in shortlist.enumerated() {
            try checkCancellation(shouldCancel)
            let pZone = cadZones[route.zoneIndex]
            try detector.applyTemplateBank(.precomputed(pZone.templateBank), mesh: pZone.zone.mesh, renderer: renderer)
            engine.setActiveMesh(pZone.zone.mesh)

            let slotStart = passAWeight * Float(slotIdx) / Float(shortlist.count)
            let slotSpan = passAWeight / Float(shortlist.count)

            guard let passA = try runSingleMeshPassA(
                frame: frame,
                snapshot: snapshot,
                validHint: validHint,
                effectiveSpeed: effectiveSpeed,
                detector: detector,
                renderer: renderer,
                engine: engine,
                runConsensusRescue: canEscalate,
                progress: { frac in progress?(slotStart + slotSpan * frac) },
                shouldCancel: shouldCancel
            ) else {
                continue
            }

            totalHypotheses += passA.registration.hypothesesEvaluated
            let candidate = ZoneCandidate(
                preparedZone: pZone,
                routeRank: slotIdx,
                routingScore: route.routingScore,
                detection: passA.detection,
                searchSeeds: passA.searchSeeds,
                registration: passA.registration,
                quality: passA.quality,
                shortlistStop: passA.shortlistStop,
                escalated: false,
                preEscalationGrade: nil
            )
            candidates.append(candidate)
            if let currentBest = bestCandidate {
                if Self.isBetterCandidate(candidate.quality, than: currentBest.quality) {
                    bestCandidate = candidate
                }
            } else {
                bestCandidate = candidate
            }

            if candidate.quality.evaluateGrade() == .trackerReady {
                progress?(1.0)
                return buildResult(from: candidate)
            }
        }

        guard var best = bestCandidate else { return nil }

        // Pass B: Escalate the strongest Pass-A zone candidate(s) to Full 3D sphere only when
        // no shortlisted zone reached `.trackerReady` in Pass A.
        if canEscalate && best.quality.evaluateGrade() != .trackerReady {
            let sortedForEscalation = candidates.sorted {
                Self.isBetterCandidate($0.quality, than: $1.quality)
            }
            let escalateList = Array(sortedForEscalation.prefix(2))
            for (escIdx, cand) in escalateList.enumerated() {
                try checkCancellation(shouldCancel)
                let pZone = cand.preparedZone
                try detector.applyTemplateBank(.precomputed(pZone.templateBank), mesh: pZone.zone.mesh, renderer: renderer)
                engine.setActiveMesh(pZone.zone.mesh)

                let escStart = passAWeight + (1.0 - passAWeight) * Float(escIdx) / Float(escalateList.count)
                let escSpan = (1.0 - passAWeight) / Float(escalateList.count)

                let maskedSnapshot = renderer.withForegroundMask(cand.detection.foregroundMask, on: snapshot)
                let escalatedSeeds = cand.detection.isPartialOrClipped
                    ? Array(cand.searchSeeds.prefix(3))
                    : Array(cand.detection.seedCentersCam.prefix(1))

                let fullReg = try engine.register(
                    frame: maskedSnapshot,
                    seedCentersCam: escalatedSeeds,
                    gravityUpInCvCam: frame.gravityUpInCvCam,
                    speed: .full,
                    priorRotations: cand.detection.priorRotations,
                    escalatedFull: true,
                    progress: { frac in progress?(escStart + escSpan * frac) },
                    shouldCancel: shouldCancel
                )
                var fullQuality = LockQualityMetrics(
                    scoreNetLogit: fullReg.bestScore,
                    dinoPeakScore: cand.detection.peakScore,
                    visibleInlierFraction: fullReg.winnerComponents.inlierFraction,
                    freeSpaceViolationFraction: fullReg.winnerComponents.violationFraction,
                    visibleEdgeScore: fullReg.winnerComponents.edgeScore,
                    validDepthFraction: fullReg.winnerComponents.validFraction,
                    distanceMeters: fullReg.winnerComponents.tz,
                    agreeingHypotheses: fullReg.agreeingHypotheses
                )
                totalHypotheses += fullReg.hypothesesEvaluated
                try checkCancellation(shouldCancel)
                _ = try tryFastConsensusRescue(
                    frame: maskedSnapshot,
                    registration: fullReg,
                    quality: &fullQuality,
                    engine: engine,
                    tag: "ZoneFull",
                    shouldCancel: shouldCancel
                )
                let allowFull = fullQuality.evaluateGrade() != .trackerReady
                    || Self.passesEscalatedHandoffConfidence(fullQuality)
                if allowFull && Self.isBetterCandidate(fullQuality, than: best.quality) {
                    best = ZoneCandidate(
                        preparedZone: pZone,
                        routeRank: cand.routeRank,
                        routingScore: cand.routingScore,
                        detection: cand.detection,
                        searchSeeds: cand.searchSeeds,
                        registration: fullReg,
                        quality: fullQuality,
                        shortlistStop: cand.shortlistStop,
                        escalated: true,
                        preEscalationGrade: cand.quality.evaluateGrade()
                    )
                }
                if best.quality.evaluateGrade() == .trackerReady {
                    break
                }
            }
        }

        progress?(1.0)
        return buildResult(from: best)
    }
}
