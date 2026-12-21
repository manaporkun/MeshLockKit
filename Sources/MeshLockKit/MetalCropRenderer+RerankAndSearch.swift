import Metal
import simd

struct RerankUniforms {
    var cropBox: SIMD4<Float>
    var batchIndex: UInt32
    var outSize: UInt32
    var tz: Float
    var radius: Float
    var obsWidth: UInt32
    var obsHeight: UInt32
    var depthWidth: UInt32
    var depthHeight: UInt32
}

/// Per-candidate physics scores from `fp_rerank_scores` (mirrors `rerank_components` in the virtual bench).
struct RerankComponents: Sendable {
    var depthScore: Float         // inlierFraction - 1.6 * violationFraction
    var edgeScore: Float          // mean tanh(3 * Sobel) over visible silhouette pixels
    var inlierFraction: Float     // fraction of valid CAD pixels with |dz| <= 12 mm
    var violationFraction: Float  // free-space violations over eroded CAD interior (dz > 20 mm)
    var validFraction: Float      // valid LiDAR coverage over rendered CAD silhouette
    var tz: Float
    /// Fraction of the segmented LiDAR foreground inside the score crop covered by the
    /// rendered CAD silhouette, or a negative value when no foreground mask is available.
    var foregroundCoverage: Float = -1
}

extension MetalCropRenderer {
    static let sphereRolls = 24
    private static let sphereOffsets = 7 * 7 * 7
    private static let translationOffsets = 13 * 11 * 11
    private static let translationSIMDWidth = 32
    private static let translationThreads = 128

    // fp_search_translation_blocks returns one winner per SIMD group, including
    // the final partial group. Both lattices reuse the same small readback buffer.
    private static func winnersPerRoll(_ offsets: Int) -> Int {
        (offsets + translationSIMDWidth - 1) / translationSIMDWidth
    }

    static func translationResultRowCount() -> Int {
        max(winnersPerRoll(translationOffsets), sphereRolls * winnersPerRoll(sphereOffsets))
    }

    func supportsTranslationSearch() -> Bool {
        guard let pipeline = translationPipeline else { return false }
        return size == 160 && pipeline.threadExecutionWidth == Self.translationSIMDWidth
            && pipeline.maxTotalThreadsPerThreadgroup >= Self.translationThreads
            && translationResults != nil
    }

    /// Per-candidate rerank counters produced by `fp_rerank_scores`.
    struct RerankViolationCounts: Equatable, Sendable {
        var rawValid: UInt32
        var rawViolation: UInt32
        var inner1Valid: UInt32
        var inner1Violation: UInt32
        var inner2Valid: UInt32
        var inner2Violation: UInt32
    }

    /// Erosion radius in 160x160 crop pixels that matches one LiDAR depth texel.
    /// The 256x192 depth map is sampled across the full-resolution observation crop,
    /// so one LiDAR texel spans `outSize * (obs/depth) / crop` crop pixels.
    static func erosionRadiusPx(
        outSize: Int,
        cropWidth: Float,
        cropHeight: Float,
        obsWidth: Int,
        obsHeight: Int,
        depthWidth: Int,
        depthHeight: Int
    ) -> Int {
        guard depthWidth > 1, depthHeight > 1,
              obsWidth > 0, obsHeight > 0,
              cropWidth > 0, cropHeight > 0 else { return 1 }
        let footprintX = Float(outSize) * (Float(obsWidth) / Float(depthWidth)) / cropWidth
        let footprintY = Float(outSize) * (Float(obsHeight) / Float(depthHeight)) / cropHeight
        return min(max(Int(ceil(max(footprintX, footprintY))), 1), 2)
    }

    /// Choose the free-space violation fraction from eroded interior counts.
    /// Fall back from 2 px to 1 px to raw when the interior sample is too small
    /// for reliable estimation (thin wires, narrow struts, grazing edge views),
    /// so a thin wrong pose can never collapse to a fake zero violation fraction.
    static func erodedViolationFraction(
        _ counts: RerankViolationCounts,
        primaryRadius: Int
    ) -> Float {
        let minInterior = max(24, Int(counts.rawValid) / 4)
        func fraction(_ valid: UInt32, _ violation: UInt32) -> Float? {
            guard valid > 0, Int(valid) >= minInterior else { return nil }
            return min(max(Float(violation) / Float(valid), 0), 1)
        }
        if primaryRadius >= 2, let value = fraction(counts.inner2Valid, counts.inner2Violation) {
            return value
        }
        if primaryRadius >= 1, let value = fraction(counts.inner1Valid, counts.inner1Violation) {
            return value
        }
        guard counts.rawValid > 0 else { return 0 }
        return min(max(Float(counts.rawViolation) / Float(counts.rawValid), 0), 1)
    }

    enum RenderError: Error {
        case batchEncodingFailed, commandFailed
    }

    enum CropBufferSet {
        case refine
        case score
    }

    /// A committed-but-possibly-in-flight render+pack (and optional fused rerank) command buffer.
    struct PackedBatchHandle {
        let commandBuffer: MTLCommandBuffer
        let slot: Int
        let bufferSet: CropBufferSet
        let paddedCount: Int
        let rerankPoses: [simd_float4x4]?
        let rerankCropRatio: Float
        let hasForegroundMask: Bool
    }

    private func cropBuffers(for set: CropBufferSet, slot: Int) throws -> (MTLBuffer, MTLBuffer) {
        switch set {
        case .refine:
            guard renderBatchBuffers.indices.contains(slot), obsBatchBuffers.indices.contains(slot) else {
                throw RenderError.batchEncodingFailed
            }
            return (renderBatchBuffers[slot], obsBatchBuffers[slot])
        case .score:
            guard scoreRenderBatchBuffers.indices.contains(slot), scoreObsBatchBuffers.indices.contains(slot) else {
                throw RenderError.batchEncodingFailed
            }
            return (scoreRenderBatchBuffers[slot], scoreObsBatchBuffers[slot])
        }
    }

    /// Encode render + pack (+ optional fused rerank in the same command buffer) into `slot`
    /// and commit without waiting. Callers must `waitForPackBatch` before reading the buffers.
    func startPackBatch(
        mesh: CADTrackingMesh,
        frame: GPUFrameSnapshot,
        posesCentered: [simd_float4x4],
        cropRatio: Float,
        zInvalidThreshold: Float,
        bufferSet: CropBufferSet = .refine,
        slot: Int = 0,
        rerankPoses: [simd_float4x4]? = nil,
        rerankCropRatio: Float = 1.1,
        searchOnly: Bool = false
    ) throws -> PackedBatchHandle {
        let count = posesCentered.count
        guard (1...maxBatch).contains(count),
              !searchOnly || (size == 160 && rerankPoses == nil),
              let cmd = commandQueue.makeCommandBuffer() else {
            throw RenderError.batchEncodingFailed
        }
        let (renderBuf, obsBuf) = try cropBuffers(for: bufferSet, slot: slot)
        try renderBatchCrops(
            mesh: mesh, frame: frame, posesCentered: posesCentered,
            cropRatio: cropRatio, zInvalidThreshold: zInvalidThreshold,
            searchOnly: searchOnly, renderBuf: renderBuf, obsBuf: obsBuf, cmd: cmd
        )

        let hasForegroundMask = frame.foregroundMaskTexture != nil
        if let rerankPoses, !rerankPoses.isEmpty {
            let rerankCount = rerankPoses.count
            guard (1...maxBatch).contains(rerankCount) else {
                throw RenderError.batchEncodingFailed
            }
            let statsCount = 12
            memset(rerankStatsBuffer.contents(), 0, maxBatch * statsCount * MemoryLayout<UInt32>.stride)
            guard let depthTex = frame.depthTex,
                  let enc = cmd.makeComputeCommandEncoder() else {
                throw RenderError.batchEncodingFailed
            }
            enc.setComputePipelineState(rerankPipeline)
            enc.setBuffer(renderBuf, offset: 0, index: 0)
            enc.setBuffer(obsBuf, offset: 0, index: 1)
            enc.setBuffer(rerankStatsBuffer, offset: 0, index: 2)
            enc.setTexture(depthTex, index: 0)
            enc.setTexture(frame.foregroundMaskTexture ?? defaultFgMaskTex, index: 1)
            let statsTgSize = MTLSize(width: 16, height: 16, depth: 1)
            let statsTgCount = MTLSize(
                width: (size + 15) / 16, height: (size + 15) / 16, depth: 1
            )
            for b in 0..<rerankCount {
                let pose = rerankPoses[b]
                let crop = PoseMath.computeCropWindow(
                    poseCentered: pose, K: frame.K, meshDiameter: mesh.diameter,
                    cropRatio: rerankCropRatio, outSize: size
                )
                var u = RerankUniforms(
                    cropBox: SIMD4<Float>(crop.left, crop.top, crop.right, crop.bottom),
                    batchIndex: UInt32(b), outSize: UInt32(size),
                    tz: pose.columns.3.z, radius: mesh.radius,
                    obsWidth: UInt32(frame.obsWidth), obsHeight: UInt32(frame.obsHeight),
                    depthWidth: UInt32(frame.depthWidth), depthHeight: UInt32(frame.depthHeight)
                )
                enc.setBytes(&u, length: MemoryLayout<RerankUniforms>.stride, index: 3)
                enc.dispatchThreadgroups(statsTgCount, threadsPerThreadgroup: statsTgSize)
            }
            enc.endEncoding()
        }
        cmd.commit()
        return PackedBatchHandle(
            commandBuffer: cmd, slot: slot, bufferSet: bufferSet,
            paddedCount: count, rerankPoses: rerankPoses,
            rerankCropRatio: rerankCropRatio, hasForegroundMask: hasForegroundMask
        )
    }

    func waitForPackBatch(_ handle: PackedBatchHandle) throws {
        handle.commandBuffer.waitUntilCompleted()
        guard handle.commandBuffer.status == .completed else {
            throw handle.commandBuffer.error ?? RenderError.commandFailed
        }
    }

    /// Decode rerank counters from a completed handle. Caller must have waited first.
    func decodeRerankComponents(
        _ handle: PackedBatchHandle,
        mesh: CADTrackingMesh,
        frame: GPUFrameSnapshot
    ) -> [RerankComponents] {
        guard let posesCentered = handle.rerankPoses else { return [] }
        let count = posesCentered.count
        let statsCount = 12
        let rerankCropRatio = handle.rerankCropRatio
        let hasForegroundMask = handle.hasForegroundMask
        let stats = rerankStatsBuffer.contents().assumingMemoryBound(to: UInt32.self)
        return (0..<count).map { b in
            let base = b * statsCount
            let nFg = stats[base], nBoth = stats[base + 1], nInl = stats[base + 2]
            let nViol = stats[base + 3], nBnd = stats[base + 4], eSum = stats[base + 5]
            let nObsFg = stats[base + 6], nCoveredFg = stats[base + 7]
            let nInner2Both = stats[base + 8], nInner2Viol = stats[base + 9]
            let nInner1Both = stats[base + 10], nInner1Viol = stats[base + 11]
            let pose = posesCentered[b]
            let tz = pose.columns.3.z
            let coverage: Float = hasForegroundMask
                ? (nObsFg >= 16 ? Float(nCoveredFg) / Float(nObsFg) : 0)
                : -1
            guard nFg >= 50, nBoth >= 20 else {
                return RerankComponents(
                    depthScore: 0, edgeScore: 0,
                    inlierFraction: 0, violationFraction: 0,
                    validFraction: 0, tz: tz, foregroundCoverage: coverage
                )
            }
            let crop = PoseMath.computeCropWindow(
                poseCentered: pose, K: frame.K, meshDiameter: mesh.diameter,
                cropRatio: rerankCropRatio, outSize: size
            )
            let erosionRadius = Self.erosionRadiusPx(
                outSize: size,
                cropWidth: crop.right - crop.left,
                cropHeight: crop.bottom - crop.top,
                obsWidth: frame.obsWidth, obsHeight: frame.obsHeight,
                depthWidth: frame.depthWidth, depthHeight: frame.depthHeight
            )
            let counts = RerankViolationCounts(
                rawValid: nBoth, rawViolation: nViol,
                inner1Valid: nInner1Both, inner1Violation: nInner1Viol,
                inner2Valid: nInner2Both, inner2Violation: nInner2Viol
            )
            let violFrac = Self.erodedViolationFraction(counts, primaryRadius: erosionRadius)
            let inlierFrac = Float(nInl) / Float(nBoth)
            let depth = inlierFrac - 1.6 * violFrac
            let edge = nBnd >= 12 ? Float(eSum) / (10000.0 * Float(nBnd)) : 0.0
            return RerankComponents(
                depthScore: depth, edgeScore: edge,
                inlierFraction: inlierFrac, violationFraction: violFrac,
                validFraction: Float(nBoth) / Float(nFg), tz: tz,
                foregroundCoverage: coverage
            )
        }
    }

    @discardableResult
    func renderAndPackBatchFusedRerank(
        mesh: CADTrackingMesh,
        frame: GPUFrameSnapshot,
        posesCentered: [simd_float4x4],
        cropRatio: Float,
        zInvalidThreshold: Float,
        rerankPoses: [simd_float4x4],
        rerankCropRatio: Float,
        bufferSet: CropBufferSet = .refine,
        slot: Int = 0
    ) throws -> [RerankComponents] {
        let handle = try startPackBatch(
            mesh: mesh, frame: frame, posesCentered: posesCentered,
            cropRatio: cropRatio, zInvalidThreshold: zInvalidThreshold,
            bufferSet: bufferSet, slot: slot,
            rerankPoses: rerankPoses, rerankCropRatio: rerankCropRatio
        )
        try waitForPackBatch(handle)
        return decodeRerankComponents(handle, mesh: mesh, frame: frame)
    }

    /// Encode Stage 0 tiled render + render-only pack into `slot` and commit without waiting.
    /// Never binds or writes `obsBatchBuffer` or observed camera textures.
    func startRenderOnlyBatchTiled(
        mesh: CADTrackingMesh,
        frame: GPUFrameSnapshot,
        posesCentered: [simd_float4x4],
        cropRatio: Float,
        zInvalidThreshold: Float,
        bufferSet: CropBufferSet = .refine,
        slot: Int = 0,
        searchOnly: Bool = false
    ) throws -> PackedBatchHandle {
        let count = posesCentered.count
        guard (1...maxBatch).contains(count),
              !searchOnly || size == 160,
              let cmd = commandQueue.makeCommandBuffer() else {
            throw RenderError.batchEncodingFailed
        }
        let (renderBuf, _) = try cropBuffers(for: bufferSet, slot: slot)
        try renderBatchCropsTiled(
            mesh: mesh, frame: frame, posesCentered: posesCentered,
            cropRatio: cropRatio, zInvalidThreshold: zInvalidThreshold,
            searchOnly: searchOnly, renderBuf: renderBuf, cmd: cmd
        )
        cmd.commit()
        return PackedBatchHandle(
            commandBuffer: cmd, slot: slot, bufferSet: bufferSet,
            paddedCount: count, rerankPoses: nil,
            rerankCropRatio: 1.1, hasForegroundMask: false
        )
    }

    /// Render the batch into the 4x4 Stage 0 tiled atlas in one render pass and
    /// pack only the 400 translation-search samples per pose in one compute pass.
    /// Unsampled pixels and `obsBatchBuffer` remain untouched until the next full crop.
    func renderAndSearchTranslations(
        mesh: CADTrackingMesh, frame: GPUFrameSnapshot, poses: [simd_float4x4],
        cropRatio: Float, seed: SIMD3<Float>, sphere: Bool, culling: FastPoseCulling
    ) throws -> [SIMD4<Float>] {
        let packed = try startRenderOnlyBatchTiled(
            mesh: mesh, frame: frame, posesCentered: poses, cropRatio: cropRatio,
            zInvalidThreshold: 0.1, searchOnly: true
        )
        // Both commands are on the same queue. Submit the search immediately
        // and check both completions before reading or reusing the buffers.
        let matches: [SIMD4<Float>]
        do {
            matches = try searchTranslations(
                frame: frame, seed: seed, radius: mesh.radius, count: poses.count,
                sphere: sphere, culling: culling
            )
        } catch {
            try? waitForPackBatch(packed)
            throw error
        }
        try waitForPackBatch(packed)
        return matches
    }

    /// Best translation and coarse score per orientation, ordered by view then roll.
    /// All rotations share the detector's primary seed.
    func searchTranslations(
        frame: GPUFrameSnapshot, seed: SIMD3<Float>, radius: Float, count: Int, sphere: Bool = false,
        culling: FastPoseCulling = .disabled
    ) throws -> [SIMD4<Float>] {
        precondition((1...maxBatch).contains(count))
        let offsets = sphere ? Self.sphereOffsets : Self.translationOffsets
        let rolls = sphere ? Self.sphereRolls : 1
        let winners = Self.winnersPerRoll(offsets)
        let threads = Self.translationThreads
        let stride = MemoryLayout<SIMD4<Float>>.stride
        guard supportsTranslationSearch(), let pipeline = translationPipeline,
              let results = translationResults,
              let depthTex = frame.depthTex,
              let cmd = commandQueue.makeCommandBuffer(),
              let enc = cmd.makeComputeCommandEncoder() else {
            throw RenderError.batchEncodingFailed
        }
        let k = frame.K
        let width = Float(frame.obsWidth), height = Float(frame.obsHeight)
        var intrinsics = SIMD4<Float>(k[0][0], k[1][1], k[2][0], k[2][1]) / SIMD4(width, height, width, height)
        var seedAndRadius = SIMD4<Float>(seed, radius)
        // Keep the original luma weighting for Upright, Any Pose and Precision.
        var appearance: UInt32
        switch culling {
        case .disabled: appearance = 0
        case .depth: appearance = 1
        case .depthAndRGB: appearance = 2
        case .guided: appearance = 3
        }
        enc.setComputePipelineState(pipeline)
        enc.setTexture(depthTex, index: 0)
        enc.setTexture(frame.yTex, index: 1)
        enc.setTexture(frame.foregroundMaskTexture ?? defaultFgMaskTex, index: 2)
        enc.setTexture(frame.cbcrTex, index: 3)
        enc.setBuffer(renderBatchBuffer, offset: 0, index: 0)
        enc.setBytes(&seedAndRadius, length: stride, index: 1)
        enc.setBytes(&intrinsics, length: stride, index: 2)
        enc.setBuffer(results, offset: 0, index: 3)
        enc.setBytes(&appearance, length: MemoryLayout<UInt32>.stride, index: 4)
        enc.dispatchThreadgroups(
            MTLSize(width: (offsets + threads - 1) / threads, height: count, depth: rolls),
            threadsPerThreadgroup: MTLSize(width: threads, height: 1, depth: 1)
        )
        enc.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()
        guard cmd.status == .completed else { throw cmd.error ?? RenderError.commandFailed }

        return withExtendedLifetime(results) {
            let ptr = results.contents().assumingMemoryBound(to: SIMD4<Float>.self)
            return (0..<(count * rolls)).map { b in
                let row = UnsafeBufferPointer(start: ptr + b * winners, count: winners)
                return row.max { $0.w < $1.w }!
            }
        }
    }

    /// Reduce the current ScoreNet batch before its packed crops are overwritten.
    /// Ignore padded hypotheses in the final batch.
    func rerankPackedBatch(
        mesh: CADTrackingMesh,
        frame: GPUFrameSnapshot,
        posesCentered: ArraySlice<simd_float4x4>,
        cropRatio: Float = 1.1
    ) throws -> [RerankComponents] {
        let count = posesCentered.count
        precondition((1...maxBatch).contains(count))
        let statsCount = 12
        memset(rerankStatsBuffer.contents(), 0, maxBatch * statsCount * MemoryLayout<UInt32>.stride)
        let hasForegroundMask = frame.foregroundMaskTexture != nil
        guard let depthTex = frame.depthTex,
              let cmd = commandQueue.makeCommandBuffer(),
              let enc = cmd.makeComputeCommandEncoder() else {
            throw RenderError.batchEncodingFailed
        }
        enc.setComputePipelineState(rerankPipeline)
        enc.setBuffer(renderBatchBuffer, offset: 0, index: 0)
        enc.setBuffer(obsBatchBuffer, offset: 0, index: 1)
        enc.setBuffer(rerankStatsBuffer, offset: 0, index: 2)
        enc.setTexture(depthTex, index: 0)
        enc.setTexture(frame.foregroundMaskTexture ?? defaultFgMaskTex, index: 1)
        let tgSize = MTLSize(width: 16, height: 16, depth: 1)
        let tgCount = MTLSize(width: (size + 15) / 16, height: (size + 15) / 16, depth: 1)
        for b in 0..<count {
            let pose = posesCentered[posesCentered.startIndex + b]
            let crop = PoseMath.computeCropWindow(
                poseCentered: pose, K: frame.K, meshDiameter: mesh.diameter,
                cropRatio: cropRatio, outSize: size
            )
            var u = RerankUniforms(
                cropBox: SIMD4<Float>(crop.left, crop.top, crop.right, crop.bottom),
                batchIndex: UInt32(b), outSize: UInt32(size),
                tz: pose.columns.3.z, radius: mesh.radius,
                obsWidth: UInt32(frame.obsWidth), obsHeight: UInt32(frame.obsHeight),
                depthWidth: UInt32(frame.depthWidth), depthHeight: UInt32(frame.depthHeight)
            )
            enc.setBytes(&u, length: MemoryLayout<RerankUniforms>.stride, index: 3)
            enc.dispatchThreadgroups(tgCount, threadsPerThreadgroup: tgSize)
        }
        enc.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()
        guard cmd.status == .completed else { throw cmd.error ?? RenderError.commandFailed }

        let stats = rerankStatsBuffer.contents().assumingMemoryBound(to: UInt32.self)
        return (0..<count).map { b in
            let base = b * statsCount
            let nFg = stats[base], nBoth = stats[base + 1], nInl = stats[base + 2]
            let nViol = stats[base + 3], nBnd = stats[base + 4], eSum = stats[base + 5]
            let nObsFg = stats[base + 6], nCoveredFg = stats[base + 7]
            let nInner2Both = stats[base + 8], nInner2Viol = stats[base + 9]
            let nInner1Both = stats[base + 10], nInner1Viol = stats[base + 11]
            let pose = posesCentered[posesCentered.startIndex + b]
            let tz = pose.columns.3.z
            let coverage: Float = hasForegroundMask
                ? (nObsFg >= 16 ? Float(nCoveredFg) / Float(nObsFg) : 0)
                : -1
            guard nFg >= 50, nBoth >= 20 else {
                return RerankComponents(
                    depthScore: 0, edgeScore: 0,
                    inlierFraction: 0, violationFraction: 0,
                    validFraction: 0, tz: tz, foregroundCoverage: coverage
                )
            }
            let crop = PoseMath.computeCropWindow(
                poseCentered: pose, K: frame.K, meshDiameter: mesh.diameter,
                cropRatio: cropRatio, outSize: size
            )
            let erosionRadius = Self.erosionRadiusPx(
                outSize: size,
                cropWidth: crop.right - crop.left,
                cropHeight: crop.bottom - crop.top,
                obsWidth: frame.obsWidth, obsHeight: frame.obsHeight,
                depthWidth: frame.depthWidth, depthHeight: frame.depthHeight
            )
            let counts = RerankViolationCounts(
                rawValid: nBoth, rawViolation: nViol,
                inner1Valid: nInner1Both, inner1Violation: nInner1Viol,
                inner2Valid: nInner2Both, inner2Violation: nInner2Viol
            )
            let violFrac = Self.erodedViolationFraction(counts, primaryRadius: erosionRadius)
            let inlierFrac = Float(nInl) / Float(nBoth)
            let depth = inlierFrac - 1.6 * violFrac
            let edge = nBnd >= 12 ? Float(eSum) / (10000.0 * Float(nBnd)) : 0.0
            return RerankComponents(
                depthScore: depth, edgeScore: edge,
                inlierFraction: inlierFrac, violationFraction: violFrac,
                validFraction: Float(nBoth) / Float(nFg), tz: tz,
                foregroundCoverage: coverage
            )
        }
    }
}
