import CoreML
import Foundation
import simd

extension FoundationPoseEngine {

    /// Precision fusion that excludes zero-support or buried-behind-surface poses
    /// from poisoning batch z-scores. Silhouette edge strength, visible foreground
    /// coverage, Depth and ScoreNet stay in the same balanced regime as Fast/Full:
    /// high LiDAR inliers from a compact pose that leaves the visible outline and
    /// foreground unexplained must not outrank the true full-silhouette pose.
    static func precisionFuse(
        logits: [Float],
        comps: [RerankComponents],
        logitFloorStd: Float = 0.5,
        depthWeight: Float = 0.85,
        edgeWeight: Float = 0.70,
        edgeCap: Float = 1.0,
        coverageWeight: Float = 0.45
    ) -> [Float] {
        let n = min(logits.count, comps.count)
        guard n > 0 else { return logits }
        let active = (0..<n).filter {
            logits[$0].isFinite && comps[$0].validFraction >= 0.15 && comps[$0].inlierFraction >= 0.08
        }
        let pool = active.isEmpty ? Array(0..<n) : active
        func zscore(_ values: [Float], floorStd: Float) -> [Float] {
            let mean = values.reduce(0, +) / Float(values.count)
            let variance = values.reduce(0) { $0 + ($1 - mean) * ($1 - mean) } / Float(values.count)
            let denom = max(sqrt(variance), floorStd)
            return values.map { ($0 - mean) / denom }
        }
        let sortedTz = pool.map { comps[$0].tz }.sorted()
        let medZ = sortedTz.count % 2 == 0
            ? (sortedTz[sortedTz.count / 2 - 1] + sortedTz[sortedTz.count / 2]) * 0.5
            : sortedTz[sortedTz.count / 2]
        let meanValid = pool.reduce(0) { $0 + comps[$1].validFraction } / Float(pool.count)
        let distGate = min(max((1.05 - medZ) / 0.65, 0.15), 1.0)
        let validGate = min(max(meanValid * 1.6, 0.25), 1.0)
        let gate = distGate * validGate

        let zLogit = zscore(pool.map { logits[$0] }, floorStd: logitFloorStd)
        let zDepth = zscore(pool.map { comps[$0].depthScore }, floorStd: 0.05)
        let zEdge = zscore(pool.map { min(comps[$0].edgeScore, edgeCap) }, floorStd: 0.04)
        let hasCoverage = pool.contains { comps[$0].foregroundCoverage >= 0 }
        let zCoverage = hasCoverage
            ? zscore(pool.map { max(comps[$0].foregroundCoverage, 0) }, floorStd: 0.08)
            : [Float](repeating: 0, count: pool.count)

        var out = [Float](repeating: -Float.greatestFiniteMagnitude, count: logits.count)
        for (k, idx) in pool.enumerated() {
            // Penalize near-zero silhouette edge poses (e.g. a flat desk or dark phone screen
            // that produces deceptive LiDAR inliers without matching the CAD's visible outline).
            let lowEdgePenalty: Float = comps[idx].edgeScore < 0.095
                ? ((0.095 - comps[idx].edgeScore) / 0.03) * 1.4
                : 0.0
            let coverageTerm = hasCoverage ? coverageWeight * gate * zCoverage[k] : 0.0
            out[idx] = zLogit[k] + depthWeight * gate * zDepth[k] + edgeWeight * gate * zEdge[k]
                + coverageTerm - lowEdgePenalty
        }
        return out
    }

    /// Gate for the Precision basin stability probe. RefineNet pulling perturbed
    /// starts back into the same compact wrong basin is not independent consensus:
    /// require strong silhouette evidence (or a very confident in-batch neural
    /// match paired with real edge support) plus foreground coverage before probes
    /// can promote a winner from 1-2 agreeing hypotheses to tracker handoff.
    static func passesPrecisionBasinProbe(
        score: Float, comp: RerankComponents
    ) -> Bool {
        guard passesPrecisionNeuralGate(score), score < 4.0,
              comp.validFraction >= 0.35,
              comp.inlierFraction >= 0.65,
              comp.violationFraction <= 0.14 else { return false }
        if comp.foregroundCoverage >= 0 && comp.foregroundCoverage < 0.25 {
            return false
        }
        let strongEdge = comp.edgeScore >= 0.24
        let deepNeuralMatch = score <= -12.0 && comp.edgeScore >= 0.17
        return strongEdge || deepNeuralMatch
    }

    /// Floor-standardized fusion identical to the virtual bench: ScoreNet logit term plus
    /// reliability-gated depth/edge terms (gate shrinks with distance and sparse LiDAR coverage).
    static func rerankFuse(logits: [Float], comps: [RerankComponents]) -> [Float] {
        let n = min(logits.count, comps.count)
        guard n > 0 else { return logits }
        func zscore(_ xs: [Float], floorStd: Float) -> [Float] {
            let mean = xs.reduce(0, +) / Float(xs.count)
            let variance = xs.reduce(0) { $0 + ($1 - mean) * ($1 - mean) } / Float(xs.count)
            let denom = max(sqrt(variance), floorStd)
            return xs.map { ($0 - mean) / denom }
        }
        let sortedTz = comps.prefix(n).map { $0.tz }.sorted()
        let medZ = sortedTz.count % 2 == 0
            ? (sortedTz[sortedTz.count / 2 - 1] + sortedTz[sortedTz.count / 2]) * 0.5
            : sortedTz[sortedTz.count / 2]
        let meanValid = comps.prefix(n).reduce(0) { $0 + $1.validFraction } / Float(n)
        let distGate = min(max((1.05 - medZ) / 0.65, 0.15), 1.0)
        let validGate = min(max(meanValid * 1.6, 0.25), 1.0)
        let gate = distGate * validGate
        let zLogit = zscore(Array(logits.prefix(n)), floorStd: 0.5)
        let zDepth = zscore(comps.prefix(n).map { $0.depthScore }, floorStd: 0.05)
        let zEdge = zscore(comps.prefix(n).map { $0.edgeScore }, floorStd: 0.04)
        var out = logits
        for i in 0..<n {
            out[i] = zLogit[i] + 0.85 * gate * zDepth[i] + 0.70 * gate * zEdge[i]
        }
        return out
    }

    func refineBatchedB16(
        frame: GPUFrameSnapshot,
        poses inputPoses: [simd_float4x4],
        iterations: Int,
        progress: ((Float) -> Void)? = nil,
        shouldCancel: (() -> Bool)? = nil
    ) throws -> [simd_float4x4] {
        if shouldCancel?() == true { throw CancellationError() }
        var poses = inputPoses
        let n = poses.count
        guard n > 0 else { return poses }
        let numBatches = (n + 15) / 16
        let totalSteps = max(numBatches * iterations, 1)
        var doneSteps = 0
        let slots = renderer.renderBatchBuffers.count
        let canPrefetch = slots >= 2

        for _ in 0..<iterations {
            if shouldCancel?() == true { throw CancellationError() }
            var idx = 0
            var batchCount = min(16, n)
            let firstPoses = paddedPoses(poses, start: 0, count: batchCount, batchSize: 16)
            var handle = try renderer.startPackBatch(
                mesh: mesh, frame: frame, posesCentered: firstPoses,
                cropRatio: refineCropRatio, zInvalidThreshold: 0.001,
                bufferSet: .refine, slot: 0
            )
            try renderer.waitForPackBatch(handle)

            while true {
                if shouldCancel?() == true { throw CancellationError() }
                let slot = handle.slot
                var next: (handle: MetalCropRenderer.PackedBatchHandle, idx: Int, count: Int)?
                if canPrefetch && idx + batchCount < n {
                    let nextIdx = idx + batchCount
                    let nextCount = min(16, n - nextIdx)
                    let nextPoses = paddedPoses(poses, start: nextIdx, count: nextCount, batchSize: 16)
                    let nextHandle = try renderer.startPackBatch(
                        mesh: mesh, frame: frame, posesCentered: nextPoses,
                        cropRatio: refineCropRatio, zInvalidThreshold: 0.001,
                        bufferSet: .refine, slot: 1 - slot
                    )
                    next = (nextHandle, nextIdx, nextCount)
                }
                do {
                    if shouldCancel?() == true { throw CancellationError() }
                    let provider = try MLDictionaryFeatureProvider(dictionary: [
                        "render_input": MLFeatureValue(multiArray: renderArraysB16[slot]),
                        "obs_input": MLFeatureValue(multiArray: obsArraysB16[slot]),
                    ])
                    let out = try refineB16Model.prediction(from: provider)
                    guard let transArr = out.featureValue(for: "trans")?.multiArrayValue,
                          let rotArr = out.featureValue(for: "rot")?.multiArrayValue else {
                        throw NSError(domain: "FoundationPoseEngine", code: 5, userInfo: [NSLocalizedDescriptionKey: "Missing RefineNet B16 outputs"])
                    }
                    let tp = transArr.dataPointer.assumingMemoryBound(to: Float.self)
                    let rp = rotArr.dataPointer.assumingMemoryBound(to: Float.self)
                    for b in 0..<batchCount {
                        let tOut = SIMD3<Float>(tp[b * 3], tp[b * 3 + 1], tp[b * 3 + 2])
                        let rOut = SIMD3<Float>(rp[b * 3], rp[b * 3 + 1], rp[b * 3 + 2])
                        poses[idx + b] = PoseMath.applyRefineDelta(
                            poseCentered: poses[idx + b],
                            transOut: tOut, rotOut: rOut,
                            meshDiameter: mesh.diameter
                        )
                    }
                } catch {
                    if let next { try? renderer.waitForPackBatch(next.handle) }
                    throw error
                }
                doneSteps += 1
                progress?(Float(doneSteps) / Float(totalSteps))
                if let next {
                    try renderer.waitForPackBatch(next.handle)
                    handle = next.handle
                    idx = next.idx
                    batchCount = next.count
                } else if idx + batchCount < n {
                    idx += batchCount
                    batchCount = min(16, n - idx)
                    let nextPoses = paddedPoses(poses, start: idx, count: batchCount, batchSize: 16)
                    handle = try renderer.startPackBatch(
                        mesh: mesh, frame: frame, posesCentered: nextPoses,
                        cropRatio: refineCropRatio, zInvalidThreshold: 0.001,
                        bufferSet: .refine, slot: 0
                    )
                    try renderer.waitForPackBatch(handle)
                } else {
                    break
                }
            }
        }
        return poses
    }

    private func paddedPoses(
        _ poses: [simd_float4x4], start: Int, count: Int, batchSize: Int
    ) -> [simd_float4x4] {
        var batchPoses = [simd_float4x4]()
        batchPoses.reserveCapacity(batchSize)
        for b in 0..<batchSize {
            batchPoses.append(poses[start + min(b, count - 1)])
        }
        return batchPoses
    }

    func scorePosesBatched(
        frame: GPUFrameSnapshot,
        poses: [simd_float4x4],
        rerank: Bool = false,
        skipImpossibleShortlist: Bool = false,
        progress: ((Float) -> Void)? = nil,
        shouldCancel: (() -> Bool)? = nil
    ) throws -> ([Float], [RerankComponents]) {
        if shouldCancel?() == true { throw CancellationError() }
        var components: [RerankComponents] = []
        let n = poses.count
        guard n > 0 else { return ([], []) }
        let slots = renderer.renderBatchBuffers.count
        let canPrefetch = slots >= 2
        var renderViews = renderArraysB16
        var obsViews = obsArraysB16
        var batchSize = 16
        // The small upright shortlist can use the flexible ScoreFeature model
        // directly. Preserve B=16 padding for fixed-shape exports.
        if n == Self.uprightFinalists {
            let smallRender = try Self.cropArray(renderer.renderBatchBuffers[0], batch: n)
            let smallObs = try Self.cropArray(renderer.obsBatchBuffers[0], batch: n)
            let inputs = scoreFeatureModel.modelDescription.inputDescriptionsByName
            if inputs["render_input"]?.isAllowedValue(MLFeatureValue(multiArray: smallRender)) == true,
               inputs["obs_input"]?.isAllowedValue(MLFeatureValue(multiArray: smallObs)) == true {
                var smallRenders: [MLMultiArray] = []
                var smallObsList: [MLMultiArray] = []
                for slot in 0..<slots {
                    smallRenders.append(try Self.cropArray(renderer.renderBatchBuffers[slot], batch: n))
                    smallObsList.append(try Self.cropArray(renderer.obsBatchBuffers[slot], batch: n))
                }
                renderViews = smallRenders
                obsViews = smallObsList
                batchSize = n
            }
        }

        let featsArray = try MLMultiArray(shape: [1, NSNumber(value: n), 512], dataType: .float32)
        let featsPtr = featsArray.dataPointer.assumingMemoryBound(to: Float.self)

        var idx = 0
        var batchCount = min(batchSize, n)
        let firstPoses = paddedPoses(poses, start: 0, count: batchCount, batchSize: batchSize)
        let firstRerank: [simd_float4x4]? = rerank ? Array(firstPoses.prefix(batchCount)) : nil
        var handle = try renderer.startPackBatch(
            mesh: mesh, frame: frame, posesCentered: firstPoses,
            cropRatio: scoreCropRatio, zInvalidThreshold: 0.1,
            bufferSet: .refine, slot: 0,
            rerankPoses: firstRerank, rerankCropRatio: scoreCropRatio
        )
        try renderer.waitForPackBatch(handle)

        while true {
            if shouldCancel?() == true { throw CancellationError() }
            let slot = handle.slot
            if rerank {
                components += renderer.decodeRerankComponents(handle, mesh: mesh, frame: frame)
                // The shortlist is one complete batch. Never prune individual
                // starts, since ScoreCross uses all 16 for its relative scores.
                if skipImpossibleShortlist && batchCount == n &&
                    !components.contains(where: { Self.canPassCulledGate($0) }) {
                    return ([], components)
                }
            }
            var next: (handle: MetalCropRenderer.PackedBatchHandle, idx: Int, count: Int)?
            if canPrefetch && idx + batchCount < n {
                let nextIdx = idx + batchCount
                let nextCount = min(batchSize, n - nextIdx)
                let nextPoses = paddedPoses(poses, start: nextIdx, count: nextCount, batchSize: batchSize)
                let nextRerank: [simd_float4x4]? = rerank ? Array(nextPoses.prefix(nextCount)) : nil
                let nextHandle = try renderer.startPackBatch(
                    mesh: mesh, frame: frame, posesCentered: nextPoses,
                    cropRatio: scoreCropRatio, zInvalidThreshold: 0.1,
                    bufferSet: .refine, slot: 1 - slot,
                    rerankPoses: nextRerank, rerankCropRatio: scoreCropRatio
                )
                next = (nextHandle, nextIdx, nextCount)
            }
            do {
                if shouldCancel?() == true { throw CancellationError() }
                try Self.writeFeatures(
                    model: scoreFeatureModel, render: renderViews[slot], observation: obsViews[slot],
                    count: batchCount, to: featsPtr.advanced(by: idx * 512)
                )
            } catch {
                if let next { try? renderer.waitForPackBatch(next.handle) }
                throw error
            }
            idx += batchCount
            progress?(0.9 * Float(idx) / Float(n))
            if let next {
                try renderer.waitForPackBatch(next.handle)
                handle = next.handle
                idx = next.idx
                batchCount = next.count
            } else if idx < n {
                batchCount = min(batchSize, n - idx)
                let nextPoses = paddedPoses(poses, start: idx, count: batchCount, batchSize: batchSize)
                let nextRerank: [simd_float4x4]? = rerank ? Array(nextPoses.prefix(batchCount)) : nil
                handle = try renderer.startPackBatch(
                    mesh: mesh, frame: frame, posesCentered: nextPoses,
                    cropRatio: scoreCropRatio, zInvalidThreshold: 0.1,
                    bufferSet: .refine, slot: 0,
                    rerankPoses: nextRerank, rerankCropRatio: scoreCropRatio
                )
                try renderer.waitForPackBatch(handle)
            } else {
                break
            }
        }

        if shouldCancel?() == true { throw CancellationError() }
        let crossProvider = try MLDictionaryFeatureProvider(dictionary: [
            "feats": MLFeatureValue(multiArray: featsArray),
        ])
        let crossOut = try scoreCrossModel.prediction(from: crossProvider)
        guard let logitsArr = crossOut.featureValue(for: "score_logit")?.multiArrayValue else {
            throw NSError(domain: "FoundationPoseEngine", code: 3, userInfo: [NSLocalizedDescriptionKey: "Missing ScoreCross output"])
        }
        let logitsPtr = logitsArr.dataPointer.assumingMemoryBound(to: Float.self)
        var scores = [Float](repeating: -Float.greatestFiniteMagnitude, count: n)
        for i in 0..<n { scores[i] = logitsPtr[i] }
        progress?(1.0)
        return (scores, components)
    }

    /// ScoreFeature is per pose. Copy only real rows of the padded model
    /// output, so the subsequent attention pass sees the original pool.
    private static func writeFeatures(
        model: MLModel, render: MLMultiArray, observation: MLMultiArray,
        count: Int, to destination: UnsafeMutablePointer<Float>
    ) throws {
        let provider = try MLDictionaryFeatureProvider(dictionary: [
            "render_input": MLFeatureValue(multiArray: render),
            "obs_input": MLFeatureValue(multiArray: observation),
        ])
        let out = try model.prediction(from: provider)
        try copyScoreFeatures(out.featureValue(for: "feat")?.multiArrayValue, count: count, to: destination)
    }

    static func copyScoreFeatures(
        _ output: MLMultiArray?, count: Int, to destination: UnsafeMutablePointer<Float>
    ) throws {
        guard let features = output, features.dataType == .float32, count > 0,
              features.shape.count == 2, features.shape[0].intValue >= count,
              features.shape[1].intValue == 512, features.strides[1].intValue == 1,
              features.strides[0].intValue >= 512 else {
            throw NSError(domain: "FoundationPoseEngine", code: 2,
                          userInfo: [NSLocalizedDescriptionKey: "Missing or invalid ScoreFeature output"])
        }
        let stride = features.strides[0].intValue
        let bytes = 512 * MemoryLayout<Float>.stride
        if stride == 512 {
            memcpy(destination, features.dataPointer, count * bytes)
        } else {
            let source = features.dataPointer.assumingMemoryBound(to: Float.self)
            for i in 0..<count {
                memcpy(destination + i * 512, source + i * stride, bytes)
            }
        }
    }

    private func copyFeatures(_ feats: [Float], into base: UnsafeMutablePointer<Float>, offset: Int) {
        feats.withUnsafeBufferPointer { src in
            guard let address = src.baseAddress, !feats.isEmpty else { return }
            memcpy(base.advanced(by: offset), address, feats.count * MemoryLayout<Float>.stride)
        }
    }

    private func launchScoreFeatureGPU(
        slot: Int,
        destinationCount: Int
    ) throws -> GPUFeatureJob {
        guard let model = scoreFeatureGPUModel else {
            throw NSError(
                domain: "FoundationPoseEngine", code: 9,
                userInfo: [NSLocalizedDescriptionKey: "Misconfigured GPU ScoreFeature model"]
            )
        }
        let job = GPUFeatureJob()
        let slotSemaphore = scoreSlotSemaphores[slot]
        let renderArray = scoreRenderArraysB16[slot]
        let obsArray = scoreObsArraysB16[slot]
        scoreGPUQueue.async {
            defer { slotSemaphore.signal() }
            do {
                var feats = [Float](repeating: 0, count: destinationCount * 512)
                try feats.withUnsafeMutableBufferPointer { dst in
                    guard let address = dst.baseAddress else { return }
                    try Self.writeFeatures(
                        model: model, render: renderArray, observation: obsArray,
                        count: destinationCount, to: address
                    )
                }
                job.complete(.success(feats))
            } catch {
                job.complete(.failure(error))
            }
        }
        return job
    }

    /// Split `count` poses into ordered B=16 chunks (last chunk may be partial).
    static func stage1ChunkRanges(count: Int, batchSize: Int = 16) -> [(offset: Int, count: Int)] {
        guard count > 0, batchSize > 0 else { return [] }
        var ranges: [(offset: Int, count: Int)] = []
        ranges.reserveCapacity((count + batchSize - 1) / batchSize)
        var offset = 0
        while offset < count {
            let length = min(batchSize, count - offset)
            ranges.append((offset, length))
            offset += length
        }
        return ranges
    }

    /// Stage-1 chunk-major pipeline: refine one B=16 chunk on ANE, then launch its
    /// `.cpuAndGPU` ScoreFeature prediction while the next chunk refines on ANE.
    /// Score the final chunk on the freed ANE. Collect every chunk in original
    /// order into a `[1, N, 512]` buffer for one ScoreCross invocation.
    func refineAndScoreStage1Overlapped(
        frame: GPUFrameSnapshot,
        poses inputPoses: [simd_float4x4],
        iterations: Int,
        rerank: Bool,
        progress: ((Float) -> Void)?,
        shouldCancel: (() -> Bool)? = nil
    ) throws -> (poses: [simd_float4x4], scores: [Float], components: [RerankComponents]) {
        if shouldCancel?() == true { throw CancellationError() }
        var poses = inputPoses
        let n = poses.count
        guard n > 0 else { return ([], [], []) }
        let chunks = Self.stage1ChunkRanges(count: n)
        let featsArray = try MLMultiArray(shape: [1, NSNumber(value: n), 512], dataType: .float32)
        let featsPtr = featsArray.dataPointer.assumingMemoryBound(to: Float.self)
        var components: [RerankComponents] = []
        var pending: (job: GPUFeatureJob, offset: Int)?
        var completed = 0
        let total = chunks.count * (iterations + 1)
        func advance() {
            completed += 1
            progress?(0.9 * Float(completed) / Float(total))
        }
        func finishGPUJob() throws {
            guard let current = pending else { return }
            pending = nil
            let feats = try current.job.waitOnce()
            copyFeatures(feats, into: featsPtr, offset: current.offset * 512)
        }

        do {
            for (chunkIndex, range) in chunks.enumerated() {
                if shouldCancel?() == true { throw CancellationError() }
                let idx = range.offset
                let batchCount = range.count
                for _ in 0..<iterations {
                    if shouldCancel?() == true { throw CancellationError() }
                    let batchPoses = paddedPoses(poses, start: idx, count: batchCount, batchSize: 16)
                    let handle = try renderer.startPackBatch(
                        mesh: mesh, frame: frame, posesCentered: batchPoses,
                        cropRatio: refineCropRatio, zInvalidThreshold: 0.001,
                        bufferSet: .refine, slot: 0
                    )
                    try renderer.waitForPackBatch(handle)
                    let provider = try MLDictionaryFeatureProvider(dictionary: [
                        "render_input": MLFeatureValue(multiArray: renderArraysB16[0]),
                        "obs_input": MLFeatureValue(multiArray: obsArraysB16[0]),
                    ])
                    let out = try refineB16Model.prediction(from: provider)
                    guard let transArr = out.featureValue(for: "trans")?.multiArrayValue,
                          let rotArr = out.featureValue(for: "rot")?.multiArrayValue else {
                        throw NSError(domain: "FoundationPoseEngine", code: 5, userInfo: [NSLocalizedDescriptionKey: "Missing RefineNet B16 outputs"])
                    }
                    let tp = transArr.dataPointer.assumingMemoryBound(to: Float.self)
                    let rp = rotArr.dataPointer.assumingMemoryBound(to: Float.self)
                    for b in 0..<batchCount {
                        let tOut = SIMD3<Float>(tp[b * 3], tp[b * 3 + 1], tp[b * 3 + 2])
                        let rOut = SIMD3<Float>(rp[b * 3], rp[b * 3 + 1], rp[b * 3 + 2])
                        poses[idx + b] = PoseMath.applyRefineDelta(
                            poseCentered: poses[idx + b],
                            transOut: tOut, rotOut: rOut,
                            meshDiameter: mesh.diameter
                        )
                    }
                    advance()
                }

                // No subsequent refinement needs the Neural Engine on the
                // last chunk. Score it there while the previous GPU job
                // finishes in the other slot, then join before ScoreCross.
                let last = chunkIndex == chunks.count - 1
                if !last { try finishGPUJob() }
                let scoreSlot = chunkIndex % 2
                let scorePoses = paddedPoses(poses, start: idx, count: batchCount, batchSize: 16)
                let rerankPoses: [simd_float4x4]? = rerank ? Array(scorePoses.prefix(batchCount)) : nil
                scoreSlotSemaphores[scoreSlot].wait()
                var launched = false
                do {
                    defer { if !launched { scoreSlotSemaphores[scoreSlot].signal() } }
                    let handle = try renderer.startPackBatch(
                        mesh: mesh, frame: frame, posesCentered: scorePoses,
                        cropRatio: scoreCropRatio, zInvalidThreshold: 0.1,
                        bufferSet: .score, slot: scoreSlot,
                        rerankPoses: rerankPoses, rerankCropRatio: scoreCropRatio
                    )
                    try renderer.waitForPackBatch(handle)
                    if rerank {
                        components += renderer.decodeRerankComponents(handle, mesh: mesh, frame: frame)
                    }
                    if last {
                        try Self.writeFeatures(
                            model: scoreFeatureModel, render: scoreRenderArraysB16[scoreSlot],
                            observation: scoreObsArraysB16[scoreSlot], count: batchCount,
                            to: featsPtr.advanced(by: idx * 512)
                        )
                    } else {
                        let job = try launchScoreFeatureGPU(slot: scoreSlot, destinationCount: batchCount)
                        pending = (job, idx)
                        launched = true
                    }
                    advance()
                }
            }
            try finishGPUJob()
        } catch {
            if let current = pending {
                _ = try? current.job.waitOnce()
            }
            throw error
        }

        if shouldCancel?() == true { throw CancellationError() }
        let crossProvider = try MLDictionaryFeatureProvider(dictionary: [
            "feats": MLFeatureValue(multiArray: featsArray),
        ])
        let crossOut = try scoreCrossModel.prediction(from: crossProvider)
        guard let logitsArr = crossOut.featureValue(for: "score_logit")?.multiArrayValue else {
            throw NSError(domain: "FoundationPoseEngine", code: 3, userInfo: [NSLocalizedDescriptionKey: "Missing ScoreCross output"])
        }
        let logitsPtr = logitsArr.dataPointer.assumingMemoryBound(to: Float.self)
        var scores = [Float](repeating: -Float.greatestFiniteMagnitude, count: n)
        for i in 0..<n { scores[i] = logitsPtr[i] }
        progress?(1.0)
        return (poses, scores, components)
    }
}

/// Completion handle for one asynchronous GPU ScoreFeature prediction.
/// `waitOnce` is idempotent and always releases its semaphore, even when the
/// prediction threw, so cleanup paths can drain a pending job without deadlock.
final class GPUFeatureJob: @unchecked Sendable {
    private let semaphore = DispatchSemaphore(value: 0)
    private let lock = NSLock()
    private var stored: Result<[Float], Error>?
    private var consumed = false

    func complete(_ result: Result<[Float], Error>) {
        lock.lock()
        stored = result
        lock.unlock()
        semaphore.signal()
    }

    func waitOnce() throws -> [Float] {
        lock.lock()
        if consumed, let stored {
            lock.unlock()
            return try stored.get()
        }
        lock.unlock()
        semaphore.wait()
        lock.lock()
        consumed = true
        let result = stored ?? .failure(NSError(
            domain: "FoundationPoseEngine", code: 99,
            userInfo: [NSLocalizedDescriptionKey: "GPU feature job completed without a result"]
        ))
        lock.unlock()
        return try result.get()
    }
}
