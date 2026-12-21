import Metal
import simd

struct EdgeSample {
    var position: SIMD4<Float>
    var normal: SIMD4<Float>
}

struct EdgeExtractUniforms {
    var pose: simd_float4x4
    var dims: SIMD4<UInt32>   // x = outSize, y = sample capacity, z = include self-occlusion edges, w = 0
    var params: SIMD4<Float>  // x = mesh radius, y = min depth-step, z = depth-step radius scale, w = 0
}

struct EdgeIrlsUniforms {
    var pose: simd_float4x4
    var referencePose: simd_float4x4
    var K: SIMD4<Float>          // fx, fy, cx, cy in native observation pixels
    var params: SIMD4<Float>     // sigma, halfPixelNative, searchRadiusPx, searchStepPx
    var robust: SIMD4<Float>     // residualScalePx, minEdgeScore, strongEdgeScore, ambiguityGuardPx
    var scales: SIMD4<Float>     // translationScaleMeters, rotationScaleRadians, 0, 0
    var dims: SIMD4<UInt32>      // sampleCount, obsWidth, obsHeight, gridCount
    var depthDims: SIMD4<UInt32> // depthWidth, depthHeight, 0, 0
}

struct EdgeScoreUniforms {
    var basePose: simd_float4x4
    var K: SIMD4<Float>          // fx, fy, cx, cy in native observation pixels
    var params: SIMD4<Float>     // x = Gaussian derivative sigma, y = half render pixel in native px
    var dims: SIMD4<UInt32>      // x = candidate count, y = sample count, z = obsWidth, w = obsHeight
    var depthDims: SIMD4<UInt32> // x = depthWidth, y = depthHeight, z/w = 0
}

/// Per-candidate high-resolution silhouette edge score.
struct EdgePolishScore: Sendable, Equatable {
    let edgeScore: Float
    let boundaryPixels: Int
    let scoreSum: UInt32
}

/// Request to rasterize and extract silhouette edge samples into a dedicated GPU buffer slot.
struct EdgeSampleExtractionRequest {
    let slot: Int
    let frame: GPUFrameSnapshot
    let poseCentered: simd_float4x4
    let crop: CropWindow
}

/// Request to score one or more candidate poses against a view's resident GPU edge samples.
struct EdgeScoreViewRequest {
    let slot: Int
    let frame: GPUFrameSnapshot
    let basePoseCentered: simd_float4x4
    let posesCentered: [simd_float4x4]
    let sampleCount: Int
    let sigma: Float
    let halfPixelNative: Float
}

/// Request to accumulate a coupled 6-DoF IRLS normal-equation system for one resident view slot.
struct EdgeIrlsViewRequest {
    let slot: Int
    let frame: GPUFrameSnapshot
    let poseCentered: simd_float4x4
    let referencePose: simd_float4x4
    let sampleCount: Int
    let sigma: Float
    let halfPixelNative: Float
    let radiusPx: Float
    let stepPx: Float
    let gridCount: Int
    let residualScalePx: Float
    let ambiguityGuardPx: Float
}

extension MetalCropRenderer {
    static let edgeIrlsThreadgroupSize = 128
    static let edgeIrlsPartialStride = 32
    static let edgeIrlsGroupCount =
        (SilhouetteEdgePolish.sampleCapacity + edgeIrlsThreadgroupSize - 1) / edgeIrlsThreadgroupSize

    private static func validateUniqueSlots(_ slots: [Int]) throws -> Int {
        var maxSlot = 0
        for i in 0..<slots.count {
            let slot = slots[i]
            guard slot >= 0 else { throw RenderError.batchEncodingFailed }
            if slot > maxSlot { maxSlot = slot }
            for j in (i + 1)..<slots.count {
                guard slots[j] != slot else { throw RenderError.batchEncodingFailed }
            }
        }
        return maxSlot
    }

    private static func reduceEdgeIrlsPartials(
        partials: UnsafePointer<Float>,
        groupCount: Int
    ) -> EdgeNormalSystem {
        var h = [Double](repeating: 0, count: 36)
        var b = [Double](repeating: 0, count: 6)
        var weightSum = 0.0
        var inlierCount = 0
        var matchedCount = 0
        var weightedResidual = 0.0
        for g in 0..<groupCount {
            let p = partials + g * Self.edgeIrlsPartialStride
            var idx = 0
            for a in 0..<6 {
                for bb in a..<6 {
                    let value = Double(p[idx])
                    h[a * 6 + bb] += value
                    if a != bb { h[bb * 6 + a] += value }
                    idx += 1
                }
            }
            for a in 0..<6 { b[a] += Double(p[21 + a]) }
            weightSum += Double(p[27])
            inlierCount += Int(p[28].rounded())
            matchedCount += Int(p[29].rounded())
            weightedResidual += Double(p[30])
        }
        return EdgeNormalSystem(
            h: h, b: b, weightSum: weightSum, inlierCount: inlierCount,
            matchedCount: matchedCount, weightedResidual: weightedResidual
        )
    }

    /// Render one pose at high resolution and extract the fixed CAD-local silhouette contour
    /// samples used by the continuous sub-pixel edge polish objective.
    func extractEdgeSamples(
        mesh: CADTrackingMesh,
        frame: GPUFrameSnapshot,
        poseCentered: simd_float4x4,
        crop: CropWindow
    ) throws -> [EdgeSample] {
        let count = try extractEdgeSamplesIntoBuffer(
            mesh: mesh, frame: frame, poseCentered: poseCentered, crop: crop
        )
        let ptr = edgeSampleBuffer.contents().assumingMemoryBound(to: EdgeSample.self)
        return Array(UnsafeBufferPointer(start: ptr, count: count))
    }

    /// Upload previously extracted silhouette samples into the shared GPU edge buffers (slot 0).
    func loadEdgeSamples(_ samples: [EdgeSample]) {
        guard !samples.isEmpty else { return }
        recordEdgePolishLoad()
        let count = min(samples.count, SilhouetteEdgePolish.sampleCapacity)
        let ptr = edgeSampleBuffer.contents().assumingMemoryBound(to: EdgeSample.self)
        samples.withUnsafeBufferPointer { buffer in
            if let base = buffer.baseAddress {
                memcpy(ptr, base, count * MemoryLayout<EdgeSample>.stride)
            }
        }
        edgeSampleCountBuffer.contents()
            .assumingMemoryBound(to: UInt32.self).pointee = UInt32(count)
    }

    /// Extract high-resolution silhouette contour samples for one or more views into dedicated
    /// GPU buffer slices in a single Metal command buffer.
    func extractEdgeSamplesBatch(
        mesh: CADTrackingMesh,
        requests: [EdgeSampleExtractionRequest]
    ) throws -> [Int] {
        guard !requests.isEmpty else { return [] }
        let maxSlot = try Self.validateUniqueSlots(requests.map(\.slot))
        try ensureMultiViewEdgeCapacity(maxSlot + 1)

        guard let cmd = commandQueue.makeCommandBuffer() else {
            throw RenderError.batchEncodingFailed
        }
        let S = SilhouetteEdgePolish.renderSize
        let tgSize = MTLSize(width: 16, height: 16, depth: 1)
        let tgCount = MTLSize(width: (S + 15) / 16, height: (S + 15) / 16, depth: 1)

        var countPointers: [UnsafeMutablePointer<UInt32>] = []
        countPointers.reserveCapacity(requests.count)

        for req in requests {
            let sampleSlice = try edgeSampleSlice(forSlot: req.slot)
            let countSlice = try edgeSampleCountSlice(forSlot: req.slot)
            let countPtr = countSlice.buffer.contents()
                .advanced(by: countSlice.offset)
                .assumingMemoryBound(to: UInt32.self)
            countPtr.pointee = 0
            countPointers.append(countPtr)

            let rp = MTLRenderPassDescriptor()
            rp.colorAttachments[0].texture = polishColorTexture
            rp.colorAttachments[0].loadAction = .clear
            rp.colorAttachments[0].storeAction = .store
            rp.colorAttachments[0].clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 0)
            rp.colorAttachments[1].texture = polishXyzTexture
            rp.colorAttachments[1].loadAction = .clear
            rp.colorAttachments[1].storeAction = .store
            rp.colorAttachments[1].clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 0)
            rp.depthAttachment.texture = polishDepthTexture
            rp.depthAttachment.loadAction = .clear
            rp.depthAttachment.storeAction = .dontCare
            rp.depthAttachment.clearDepth = 1.0

            var rUniforms = RenderUniforms(
                pose: req.poseCentered,
                K: req.frame.K,
                cropBBox: req.crop.renderBBox,
                outSize: SIMD2<Float>(Float(S), Float(S)),
                zNear: 0.01,
                zFar: Self.dynamicZFar(poseZ: req.poseCentered.columns.3.z, meshRadius: mesh.radius)
            )
            guard let rEnc = cmd.makeRenderCommandEncoder(descriptor: rp) else {
                throw RenderError.batchEncodingFailed
            }
            rEnc.setRenderPipelineState(renderPipeline)
            rEnc.setDepthStencilState(depthStencilState)
            rEnc.setCullMode(.none)
            rEnc.setVertexBuffer(mesh.vertexBuffer, offset: 0, index: 0)
            rEnc.setVertexBytes(&rUniforms, length: MemoryLayout<RenderUniforms>.stride, index: 1)
            rEnc.drawIndexedPrimitives(
                type: .triangle,
                indexCount: mesh.indexCount,
                indexType: .uint32,
                indexBuffer: mesh.indexBuffer,
                indexBufferOffset: 0
            )
            rEnc.endEncoding()

            var u = EdgeExtractUniforms(
                pose: req.poseCentered,
                dims: SIMD4<UInt32>(
                    UInt32(S), UInt32(SilhouetteEdgePolish.sampleCapacity),
                    SilhouetteEdgePolish.includeSelfOcclusionEdges ? 1 : 0, 0
                ),
                params: SIMD4<Float>(
                    mesh.radius,
                    SilhouetteEdgePolish.selfOcclusionMinJumpMeters,
                    SilhouetteEdgePolish.selfOcclusionRadiusJumpScale, 0
                )
            )
            guard let cEnc = cmd.makeComputeCommandEncoder() else {
                throw RenderError.batchEncodingFailed
            }
            cEnc.setComputePipelineState(edgeExtractPipeline)
            cEnc.setTexture(polishXyzTexture, index: 0)
            cEnc.setBuffer(sampleSlice.buffer, offset: sampleSlice.offset, index: 0)
            cEnc.setBuffer(countSlice.buffer, offset: countSlice.offset, index: 1)
            cEnc.setBytes(&u, length: MemoryLayout<EdgeExtractUniforms>.stride, index: 2)
            cEnc.dispatchThreadgroups(tgCount, threadsPerThreadgroup: tgSize)
            cEnc.endEncoding()
        }

        cmd.commit()
        cmd.waitUntilCompleted()
        guard cmd.status == .completed else { throw cmd.error ?? RenderError.commandFailed }
        recordEdgePolishExtraction(viewCount: requests.count)

        return countPointers.map { min(Int($0.pointee), SilhouetteEdgePolish.sampleCapacity) }
    }

    /// Shared extraction path that leaves the samples resident in slot 0 GPU edge buffers.
    private func extractEdgeSamplesIntoBuffer(
        mesh: CADTrackingMesh,
        frame: GPUFrameSnapshot,
        poseCentered: simd_float4x4,
        crop: CropWindow
    ) throws -> Int {
        try extractEdgeSamplesBatch(
            mesh: mesh,
            requests: [
                EdgeSampleExtractionRequest(
                    slot: 0, frame: frame, poseCentered: poseCentered, crop: crop
                )
            ]
        )[0]
    }

    /// Score batches of candidate poses across one or more resident view slots in a single
    /// Metal command buffer and compute encoder.
    func edgePolishScoresBatch(
        requests: [EdgeScoreViewRequest]
    ) throws -> [[EdgePolishScore]] {
        guard !requests.isEmpty else { return [] }
        let maxSlot = try Self.validateUniqueSlots(requests.map(\.slot))
        var totalCandidates = 0
        for req in requests {
            let count = req.posesCentered.count
            guard count > 0, count <= SilhouetteEdgePolish.maxCandidatesPerBatch,
                  req.sampleCount > 0, req.sampleCount <= SilhouetteEdgePolish.sampleCapacity,
                  req.frame.depthTex != nil else {
                throw RenderError.batchEncodingFailed
            }
            totalCandidates += count
        }
        try ensureMultiViewEdgeCapacity(maxSlot + 1)

        guard let cmd = commandQueue.makeCommandBuffer(),
              let enc = cmd.makeComputeCommandEncoder() else {
            throw RenderError.batchEncodingFailed
        }
        enc.setComputePipelineState(edgeScorePipeline)

        var statsPointers: [(ptr: UnsafeMutablePointer<UInt32>, count: Int)] = []
        statsPointers.reserveCapacity(requests.count)

        for req in requests {
            let count = req.posesCentered.count
            let sampleSlice = try edgeSampleSlice(forSlot: req.slot)
            let poseSlice = try edgePoseSlice(forSlot: req.slot)
            let statsSlice = try edgePolishStatsSlice(forSlot: req.slot)

            let posesPtr = poseSlice.buffer.contents()
                .advanced(by: poseSlice.offset)
                .assumingMemoryBound(to: simd_float4x4.self)
            for i in 0..<count { posesPtr[i] = req.posesCentered[i] }

            let statsRaw = statsSlice.buffer.contents().advanced(by: statsSlice.offset)
            memset(statsRaw, 0, count * 4 * MemoryLayout<UInt32>.stride)
            statsPointers.append((statsRaw.assumingMemoryBound(to: UInt32.self), count))

            guard let depthTex = req.frame.depthTex else {
                enc.endEncoding()
                throw RenderError.batchEncodingFailed
            }
            let k = req.frame.K
            var u = EdgeScoreUniforms(
                basePose: req.basePoseCentered,
                K: SIMD4<Float>(k[0][0], k[1][1], k[2][0], k[2][1]),
                params: SIMD4<Float>(req.sigma, req.halfPixelNative, 0, 0),
                dims: SIMD4<UInt32>(
                    UInt32(count), UInt32(req.sampleCount),
                    UInt32(req.frame.obsWidth), UInt32(req.frame.obsHeight)
                ),
                depthDims: SIMD4<UInt32>(
                    UInt32(req.frame.depthWidth), UInt32(req.frame.depthHeight), 0, 0
                )
            )
            enc.setTexture(req.frame.yTex, index: 0)
            enc.setTexture(req.frame.cbcrTex, index: 1)
            enc.setTexture(depthTex, index: 2)
            enc.setBuffer(sampleSlice.buffer, offset: sampleSlice.offset, index: 0)
            enc.setBuffer(poseSlice.buffer, offset: poseSlice.offset, index: 1)
            enc.setBuffer(statsSlice.buffer, offset: statsSlice.offset, index: 2)
            enc.setBytes(&u, length: MemoryLayout<EdgeScoreUniforms>.stride, index: 3)
            let groups = MTLSize(width: (req.sampleCount + 63) / 64, height: count, depth: 1)
            enc.dispatchThreadgroups(groups, threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
        }

        enc.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()
        guard cmd.status == .completed else { throw cmd.error ?? RenderError.commandFailed }
        recordEdgePolishScores(candidateCount: totalCandidates)

        return statsPointers.map { entry in
            (0..<entry.count).map { b in
                let base = b * 4
                let n = Int(entry.ptr[base])
                let sum = entry.ptr[base + 1]
                let denom = max(n, 1)
                let score = n > 0 ? Float(sum) / (10000.0 * Float(denom)) : 0
                return EdgePolishScore(edgeScore: score, boundaryPixels: n, scoreSum: sum)
            }
        }
    }

    /// Score candidate poses against the fixed silhouette samples in slot 0 at native RGB resolution.
    func edgePolishScores(
        frame: GPUFrameSnapshot,
        basePoseCentered: simd_float4x4,
        posesCentered: [simd_float4x4],
        sampleCount: Int,
        sigma: Float,
        halfPixelNative: Float
    ) throws -> [EdgePolishScore] {
        try edgePolishScoresBatch(
            requests: [
                EdgeScoreViewRequest(
                    slot: 0,
                    frame: frame,
                    basePoseCentered: basePoseCentered,
                    posesCentered: posesCentered,
                    sampleCount: sampleCount,
                    sigma: sigma,
                    halfPixelNative: halfPixelNative
                )
            ]
        )[0]
    }

    /// Accumulate coupled 6-DoF IRLS normal-equation systems across one or more resident view
    /// slots in a single Metal command buffer and compute encoder.
    func edgeIrlsSystemsBatch(
        requests: [EdgeIrlsViewRequest]
    ) throws -> [EdgeNormalSystem] {
        guard !requests.isEmpty else { return [] }
        let maxSlot = try Self.validateUniqueSlots(requests.map(\.slot))
        var groupCounts: [Int] = []
        groupCounts.reserveCapacity(requests.count)
        for req in requests {
            let groupCount = max(
                1,
                (req.sampleCount + Self.edgeIrlsThreadgroupSize - 1) / Self.edgeIrlsThreadgroupSize
            )
            guard req.sampleCount > 0, groupCount <= Self.edgeIrlsGroupCount,
                  req.frame.depthTex != nil else {
                throw RenderError.batchEncodingFailed
            }
            groupCounts.append(groupCount)
        }
        try ensureMultiViewEdgeCapacity(maxSlot + 1)

        guard let cmd = commandQueue.makeCommandBuffer(),
              let enc = cmd.makeComputeCommandEncoder() else {
            throw RenderError.batchEncodingFailed
        }
        enc.setComputePipelineState(edgeIrlsPipeline)

        var partialPointers: [UnsafePointer<Float>] = []
        partialPointers.reserveCapacity(requests.count)

        for (idx, req) in requests.enumerated() {
            let groupCount = groupCounts[idx]
            let sampleSlice = try edgeSampleSlice(forSlot: req.slot)
            let partialSlice = try edgeIrlsPartialSlice(forSlot: req.slot)
            guard let depthTex = req.frame.depthTex else {
                enc.endEncoding()
                throw RenderError.batchEncodingFailed
            }

            let k = req.frame.K
            var u = EdgeIrlsUniforms(
                pose: req.poseCentered,
                referencePose: req.referencePose,
                K: SIMD4<Float>(k[0][0], k[1][1], k[2][0], k[2][1]),
                params: SIMD4<Float>(req.sigma, req.halfPixelNative, req.radiusPx, req.stepPx),
                robust: SIMD4<Float>(
                    req.residualScalePx,
                    SilhouetteEdgePolish.minEdgeScore,
                    SilhouetteEdgePolish.strongEdgeScore,
                    req.ambiguityGuardPx
                ),
                scales: SIMD4<Float>(
                    SilhouetteEdgePolish.maxTranslationMeters,
                    SilhouetteEdgePolish.maxRotationRadians, 0, 0
                ),
                dims: SIMD4<UInt32>(
                    UInt32(req.sampleCount), UInt32(req.frame.obsWidth),
                    UInt32(req.frame.obsHeight), UInt32(req.gridCount)
                ),
                depthDims: SIMD4<UInt32>(
                    UInt32(req.frame.depthWidth), UInt32(req.frame.depthHeight), 0, 0
                )
            )
            enc.setTexture(req.frame.yTex, index: 0)
            enc.setTexture(req.frame.cbcrTex, index: 1)
            enc.setTexture(depthTex, index: 2)
            enc.setBuffer(sampleSlice.buffer, offset: sampleSlice.offset, index: 0)
            enc.setBuffer(partialSlice.buffer, offset: partialSlice.offset, index: 1)
            enc.setBytes(&u, length: MemoryLayout<EdgeIrlsUniforms>.stride, index: 2)
            enc.dispatchThreadgroups(
                MTLSize(width: groupCount, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: Self.edgeIrlsThreadgroupSize, height: 1, depth: 1)
            )
            partialPointers.append(
                UnsafePointer(
                    partialSlice.buffer.contents()
                        .advanced(by: partialSlice.offset)
                        .assumingMemoryBound(to: Float.self)
                )
            )
        }

        enc.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()
        guard cmd.status == .completed else { throw cmd.error ?? RenderError.commandFailed }
        recordEdgePolishIrls(viewCount: requests.count)

        return (0..<requests.count).map { idx in
            Self.reduceEdgeIrlsPartials(partials: partialPointers[idx], groupCount: groupCounts[idx])
        }
    }

    /// Accumulate one coupled 6-DoF IRLS normal-equation system over the fixed edge samples in slot 0.
    func edgeIrlsSystem(
        frame: GPUFrameSnapshot,
        poseCentered: simd_float4x4,
        referencePose: simd_float4x4,
        sampleCount: Int,
        sigma: Float,
        halfPixelNative: Float,
        radiusPx: Float,
        stepPx: Float,
        gridCount: Int,
        residualScalePx: Float,
        ambiguityGuardPx: Float
    ) throws -> EdgeNormalSystem {
        try edgeIrlsSystemsBatch(
            requests: [
                EdgeIrlsViewRequest(
                    slot: 0,
                    frame: frame,
                    poseCentered: poseCentered,
                    referencePose: referencePose,
                    sampleCount: sampleCount,
                    sigma: sigma,
                    halfPixelNative: halfPixelNative,
                    radiusPx: radiusPx,
                    stepPx: stepPx,
                    gridCount: gridCount,
                    residualScalePx: residualScalePx,
                    ambiguityGuardPx: ambiguityGuardPx
                )
            ]
        )[0]
    }

    /// Coupled 6-DoF Levenberg-Marquardt edge polish maximizing the high-resolution oriented RGB
    /// silhouette edge objective around the RefineNet winner. No CoreML is required here; the
    /// engine still runs the exact standard rerank + ScoreNet guard before accepting this pose.
    func polishPoseEdges(
        mesh: CADTrackingMesh,
        frame: GPUFrameSnapshot,
        basePoseCentered: simd_float4x4,
        cropRatio: Float = SilhouetteEdgePolish.cropRatio
    ) throws -> SilhouetteEdgePolishSearchResult {
        let startDiag = edgePolishDiagnostics
        defer { recordLastEdgePolishDiagnostics(since: startDiag) }

        guard SilhouetteEdgePolish.isFinite(basePoseCentered) else {
            return SilhouetteEdgePolishSearchResult(
                poseCentered: basePoseCentered, baseEdgeScore: 0, polishedEdgeScore: 0, moved: false
            )
        }
        let S = SilhouetteEdgePolish.renderSize
        var referencePose = basePoseCentered
        var crop = PoseMath.computeCropWindow(
            poseCentered: referencePose, K: frame.K, meshDiameter: mesh.diameter,
            cropRatio: cropRatio, outSize: S
        )
        var sampleCount = try extractEdgeSamplesIntoBuffer(
            mesh: mesh, frame: frame, poseCentered: referencePose, crop: crop
        )
        guard sampleCount >= 16 else {
            return SilhouetteEdgePolishSearchResult(
                poseCentered: basePoseCentered, baseEdgeScore: 0, polishedEdgeScore: 0, moved: false
            )
        }
        var halfPixelNative = 0.5 * (crop.right - crop.left) / Float(S)
        let tz = max(basePoseCentered.columns.3.z, 0.05)
        var current = basePoseCentered
        var moved = false
        var reextracted = false

        for (stageIndex, stage) in SilhouetteEdgePolish.stages.enumerated() {
            let config = SilhouetteEdgePolish.stageConfiguration(
                stageIndex: stageIndex, meshRadius: mesh.radius, K: frame.K, tz: tz
            )
            let sigma = config.sigma
            var currentScore = try edgePolishScores(
                frame: frame, basePoseCentered: referencePose, posesCentered: [current],
                sampleCount: sampleCount, sigma: sigma, halfPixelNative: halfPixelNative
            )[0].edgeScore
            var lambda = SilhouetteEdgePolish.initialLambda

            for _ in 0..<stage.maxIterations {
                let system = try edgeIrlsSystem(
                    frame: frame, poseCentered: current, referencePose: referencePose,
                    sampleCount: sampleCount, sigma: sigma, halfPixelNative: halfPixelNative,
                    radiusPx: config.radiusPx, stepPx: config.stepPx, gridCount: config.gridCount,
                    residualScalePx: config.residualScalePx, ambiguityGuardPx: config.ambiguityGuardPx
                )
                guard system.inlierCount >= SilhouetteEdgePolish.minInliers,
                      system.weightSum > 1e-6 else { break }
                let rotationFraction = SilhouetteEdgePolish.rotationAngle(basePoseCentered, current)
                    / SilhouetteEdgePolish.maxRotationRadians
                let candidates = SilhouetteEdgePolish.backtrackCandidates(
                    system: system,
                    base: basePoseCentered,
                    current: current,
                    lambda: lambda,
                    rotationFraction: rotationFraction
                )
                guard !candidates.isEmpty else { break }
                let candidateScores = try edgePolishScores(
                    frame: frame,
                    basePoseCentered: referencePose,
                    posesCentered: candidates.map(\.pose),
                    sampleCount: sampleCount,
                    sigma: sigma,
                    halfPixelNative: halfPixelNative
                ).map(\.edgeScore)
                guard let selected = SilhouetteEdgePolish.selectAcceptedCandidate(
                    candidates: candidates,
                    scores: candidateScores,
                    currentScore: currentScore
                ) else { break }
                current = selected.pose
                currentScore = selected.score
                moved = true
                lambda = selected.nextLambda
            }

            // Refresh the high-resolution contour once after a significant rotation so newly
            // exposed silhouette / self-occlusion edges participate in the fine stages.
            if !reextracted,
               SilhouetteEdgePolish.rotationAngle(basePoseCentered, current) > SilhouetteEdgePolish.reextractRotationRadians {
                reextracted = true
                let previousReference = referencePose
                let previousCrop = crop
                let newCrop = PoseMath.computeCropWindow(
                    poseCentered: current, K: frame.K, meshDiameter: mesh.diameter,
                    cropRatio: cropRatio, outSize: S
                )
                let newCount = try extractEdgeSamplesIntoBuffer(
                    mesh: mesh, frame: frame, poseCentered: current, crop: newCrop
                )
                if newCount >= 16 {
                    referencePose = current
                    crop = newCrop
                    sampleCount = newCount
                    halfPixelNative = 0.5 * (crop.right - crop.left) / Float(S)
                } else {
                    referencePose = previousReference
                    crop = previousCrop
                    sampleCount = try extractEdgeSamplesIntoBuffer(
                        mesh: mesh, frame: frame, poseCentered: referencePose, crop: crop
                    )
                }
            }
        }

        // Fixed fine verification scale scored symmetrically on the same fixed sample set.
        let verifySigma = SilhouetteEdgePolish.verifySigma(K: frame.K, tz: tz)
        let verify = try edgePolishScores(
            frame: frame, basePoseCentered: referencePose,
            posesCentered: [basePoseCentered, current],
            sampleCount: sampleCount, sigma: verifySigma, halfPixelNative: halfPixelNative
        )
        let baseScore = verify[0].edgeScore
        let polishedScore = verify[1].edgeScore
        let movedFinal = moved && (SilhouetteEdgePolish.translationDistance(basePoseCentered, current) > 1e-6
            || SilhouetteEdgePolish.rotationAngle(basePoseCentered, current) > 1e-5)
        return SilhouetteEdgePolishSearchResult(
            poseCentered: current,
            baseEdgeScore: baseScore,
            polishedEdgeScore: polishedScore,
            moved: movedFinal
        )
    }
}
