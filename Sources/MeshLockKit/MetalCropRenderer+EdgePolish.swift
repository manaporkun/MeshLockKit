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

extension MetalCropRenderer {
    static let edgeIrlsThreadgroupSize = 128
    static let edgeIrlsPartialStride = 32
    static let edgeIrlsGroupCount =
        (SilhouetteEdgePolish.sampleCapacity + edgeIrlsThreadgroupSize - 1) / edgeIrlsThreadgroupSize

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

    /// Upload previously extracted silhouette samples into the shared GPU edge buffers.
    func loadEdgeSamples(_ samples: [EdgeSample]) {
        guard !samples.isEmpty else { return }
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

    /// Shared extraction path that leaves the samples resident in the GPU edge buffers.
    private func extractEdgeSamplesIntoBuffer(
        mesh: CADTrackingMesh,
        frame: GPUFrameSnapshot,
        poseCentered: simd_float4x4,
        crop: CropWindow
    ) throws -> Int {
        guard let cmd = commandQueue.makeCommandBuffer() else {
            throw RenderError.batchEncodingFailed
        }
        let S = SilhouetteEdgePolish.renderSize
        let countPtr = edgeSampleCountBuffer.contents().assumingMemoryBound(to: UInt32.self)
        countPtr.pointee = 0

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
            pose: poseCentered,
            K: frame.K,
            cropBBox: crop.renderBBox,
            outSize: SIMD2<Float>(Float(S), Float(S)),
            zNear: 0.01,
            zFar: 10.0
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
            pose: poseCentered,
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
        let tgSize = MTLSize(width: 16, height: 16, depth: 1)
        let tgCount = MTLSize(width: (S + 15) / 16, height: (S + 15) / 16, depth: 1)
        cEnc.setComputePipelineState(edgeExtractPipeline)
        cEnc.setTexture(polishXyzTexture, index: 0)
        cEnc.setBuffer(edgeSampleBuffer, offset: 0, index: 0)
        cEnc.setBuffer(edgeSampleCountBuffer, offset: 0, index: 1)
        cEnc.setBytes(&u, length: MemoryLayout<EdgeExtractUniforms>.stride, index: 2)
        cEnc.dispatchThreadgroups(tgCount, threadsPerThreadgroup: tgSize)
        cEnc.endEncoding()

        cmd.commit()
        cmd.waitUntilCompleted()
        guard cmd.status == .completed else { throw cmd.error ?? RenderError.commandFailed }
        return min(Int(countPtr.pointee), SilhouetteEdgePolish.sampleCapacity)
    }

    /// Score candidate poses against the fixed silhouette samples at native RGB resolution.
    func edgePolishScores(
        frame: GPUFrameSnapshot,
        basePoseCentered: simd_float4x4,
        posesCentered: [simd_float4x4],
        sampleCount: Int,
        sigma: Float,
        halfPixelNative: Float
    ) throws -> [EdgePolishScore] {
        let count = posesCentered.count
        guard count > 0, count <= SilhouetteEdgePolish.maxCandidatesPerBatch,
              sampleCount > 0, sampleCount <= SilhouetteEdgePolish.sampleCapacity,
              let cmd = commandQueue.makeCommandBuffer() else {
            throw RenderError.batchEncodingFailed
        }
        let posesPtr = edgePoseBuffer.contents().assumingMemoryBound(to: simd_float4x4.self)
        for i in 0..<count { posesPtr[i] = posesCentered[i] }
        let statsPtr = edgePolishStatsBuffer.contents().assumingMemoryBound(to: UInt32.self)
        memset(edgePolishStatsBuffer.contents(), 0, count * 4 * MemoryLayout<UInt32>.stride)

        let k = frame.K
        var u = EdgeScoreUniforms(
            basePose: basePoseCentered,
            K: SIMD4<Float>(k[0][0], k[1][1], k[2][0], k[2][1]),
            params: SIMD4<Float>(sigma, halfPixelNative, 0, 0),
            dims: SIMD4<UInt32>(UInt32(count), UInt32(sampleCount), UInt32(frame.obsWidth), UInt32(frame.obsHeight)),
            depthDims: SIMD4<UInt32>(UInt32(frame.depthWidth), UInt32(frame.depthHeight), 0, 0)
        )
        guard let depthTex = frame.depthTex,
              let enc = cmd.makeComputeCommandEncoder() else {
            throw RenderError.batchEncodingFailed
        }
        enc.setComputePipelineState(edgeScorePipeline)
        enc.setTexture(frame.yTex, index: 0)
        enc.setTexture(frame.cbcrTex, index: 1)
        enc.setTexture(depthTex, index: 2)
        enc.setBuffer(edgeSampleBuffer, offset: 0, index: 0)
        enc.setBuffer(edgePoseBuffer, offset: 0, index: 1)
        enc.setBuffer(edgePolishStatsBuffer, offset: 0, index: 2)
        enc.setBytes(&u, length: MemoryLayout<EdgeScoreUniforms>.stride, index: 3)
        let groups = MTLSize(width: (sampleCount + 63) / 64, height: count, depth: 1)
        enc.dispatchThreadgroups(groups, threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
        enc.endEncoding()

        cmd.commit()
        cmd.waitUntilCompleted()
        guard cmd.status == .completed else { throw cmd.error ?? RenderError.commandFailed }

        return (0..<count).map { b in
            let base = b * 4
            let n = Int(statsPtr[base])
            let sum = statsPtr[base + 1]
            let denom = max(n, 1)
            let score = n > 0 ? Float(sum) / (10000.0 * Float(denom)) : 0
            return EdgePolishScore(edgeScore: score, boundaryPixels: n, scoreSum: sum)
        }
    }

    /// Accumulate one coupled 6-DoF IRLS normal-equation system over the fixed edge samples.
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
        let groupCount = max(1, (sampleCount + Self.edgeIrlsThreadgroupSize - 1) / Self.edgeIrlsThreadgroupSize)
        guard sampleCount > 0, groupCount <= Self.edgeIrlsGroupCount,
              let cmd = commandQueue.makeCommandBuffer() else {
            throw RenderError.batchEncodingFailed
        }
        let k = frame.K
        var u = EdgeIrlsUniforms(
            pose: poseCentered,
            referencePose: referencePose,
            K: SIMD4<Float>(k[0][0], k[1][1], k[2][0], k[2][1]),
            params: SIMD4<Float>(sigma, halfPixelNative, radiusPx, stepPx),
            robust: SIMD4<Float>(
                residualScalePx,
                SilhouetteEdgePolish.minEdgeScore,
                SilhouetteEdgePolish.strongEdgeScore,
                ambiguityGuardPx
            ),
            scales: SIMD4<Float>(
                SilhouetteEdgePolish.maxTranslationMeters,
                SilhouetteEdgePolish.maxRotationRadians, 0, 0
            ),
            dims: SIMD4<UInt32>(
                UInt32(sampleCount), UInt32(frame.obsWidth), UInt32(frame.obsHeight), UInt32(gridCount)
            ),
            depthDims: SIMD4<UInt32>(
                UInt32(frame.depthWidth), UInt32(frame.depthHeight), 0, 0
            )
        )
        guard let depthTex = frame.depthTex,
              let enc = cmd.makeComputeCommandEncoder() else { throw RenderError.batchEncodingFailed }
        enc.setComputePipelineState(edgeIrlsPipeline)
        enc.setTexture(frame.yTex, index: 0)
        enc.setTexture(frame.cbcrTex, index: 1)
        enc.setTexture(depthTex, index: 2)
        enc.setBuffer(edgeSampleBuffer, offset: 0, index: 0)
        enc.setBuffer(edgeIrlsPartialBuffer, offset: 0, index: 1)
        enc.setBytes(&u, length: MemoryLayout<EdgeIrlsUniforms>.stride, index: 2)
        enc.dispatchThreadgroups(
            MTLSize(width: groupCount, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: Self.edgeIrlsThreadgroupSize, height: 1, depth: 1)
        )
        enc.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()
        guard cmd.status == .completed else { throw cmd.error ?? RenderError.commandFailed }

        let partials = edgeIrlsPartialBuffer.contents().assumingMemoryBound(to: Float.self)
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

    /// Coupled 6-DoF Levenberg-Marquardt edge polish maximizing the high-resolution oriented RGB
    /// silhouette edge objective around the RefineNet winner. No CoreML is required here; the
    /// engine still runs the exact standard rerank + ScoreNet guard before accepting this pose.
    func polishPoseEdges(
        mesh: CADTrackingMesh,
        frame: GPUFrameSnapshot,
        basePoseCentered: simd_float4x4,
        cropRatio: Float = SilhouetteEdgePolish.cropRatio
    ) throws -> SilhouetteEdgePolishSearchResult {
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
                var accepted = false
                var trialLambda = lambda
                for _ in 0..<SilhouetteEdgePolish.maxBacktracks {
                    guard let step = SilhouetteEdgePolish.levMarStep(
                        system: system, lambda: trialLambda, rotationFraction: rotationFraction
                    ) else {
                        trialLambda = min(trialLambda * SilhouetteEdgePolish.lambdaIncrease, SilhouetteEdgePolish.maxLambda)
                        continue
                    }
                    var stepNorm = 0.0
                    for v in step { stepNorm += v * v }
                    stepNorm = sqrt(stepNorm)
                    if stepNorm < SilhouetteEdgePolish.minScaledStepNorm {
                        break
                    }
                    guard let candidate = SilhouetteEdgePolish.candidatePose(
                        base: basePoseCentered, current: current, scaledStep: step
                    ) else {
                        trialLambda = min(trialLambda * SilhouetteEdgePolish.lambdaIncrease, SilhouetteEdgePolish.maxLambda)
                        continue
                    }
                    if SilhouetteEdgePolish.translationDistance(current, candidate) < 1e-7,
                       SilhouetteEdgePolish.rotationAngle(current, candidate) < 1e-7 {
                        trialLambda = min(trialLambda * SilhouetteEdgePolish.lambdaIncrease, SilhouetteEdgePolish.maxLambda)
                        continue
                    }
                    let candidateScore = try edgePolishScores(
                        frame: frame, basePoseCentered: referencePose, posesCentered: [candidate],
                        sampleCount: sampleCount, sigma: sigma, halfPixelNative: halfPixelNative
                    )[0].edgeScore
                    if candidateScore > currentScore + SilhouetteEdgePolish.minScoreImprovement {
                        current = candidate
                        currentScore = candidateScore
                        moved = true
                        accepted = true
                        lambda = max(trialLambda * SilhouetteEdgePolish.lambdaDecrease, SilhouetteEdgePolish.minLambda)
                        break
                    }
                    trialLambda = min(trialLambda * SilhouetteEdgePolish.lambdaIncrease, SilhouetteEdgePolish.maxLambda)
                    if trialLambda >= SilhouetteEdgePolish.maxLambda { break }
                }
                if !accepted { break }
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
