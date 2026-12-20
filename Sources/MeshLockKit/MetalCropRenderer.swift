import CoreVideo
import Foundation
import Metal
import simd

struct RenderUniforms {
    var pose: simd_float4x4
    var K: simd_float3x3
    var cropBBox: SIMD4<Float>
    var outSize: SIMD2<Float>
    var zNear: Float
    var zFar: Float
}

struct PackUniforms {
    var cropBox: SIMD4<Float>
    var K: simd_float3x3
    var poseTransAndInvRad: SIMD4<Float>
    var zInvalidThreshold: Float
    var outSize: UInt32
    var batchIndex: UInt32
    var obsWidth: UInt32
    var obsHeight: UInt32
    var depthWidth: UInt32
    var depthHeight: UInt32
    var searchOnly: UInt32 = 0
}

struct DinoSampleUniforms {
    var cropRectDisplay: SIMD4<Float>
    var outSize: UInt32
    var rotation90CW: UInt32
    var pad0: UInt32 = 0
    var pad1: UInt32 = 0
}

/// GPU-resident snapshot of one ARFrame's sensor-native YCbCr planes + LiDAR depth.
/// Zero CPU pixel loops; uploaded directly into Metal textures in <0.4 ms.
struct GPUFrameSnapshot: @unchecked Sendable {
    let yTex: MTLTexture
    let cbcrTex: MTLTexture
    let depthTex: MTLTexture
    let obsWidth: Int
    let obsHeight: Int
    let depthWidth: Int
    let depthHeight: Int
    let K: simd_float3x3
    let arkitWorldFromCam: simd_float4x4
    let timestamp: TimeInterval
    /// Optional depth-resolution (256x192) foreground mask attached to this snapshot.
    var foregroundMaskTexture: MTLTexture? = nil
}

/// High-speed Metal GPU renderer + compute crop packer for FoundationPose and DINOv2.
final class MetalCropRenderer: @unchecked Sendable {
    private let device: MTLDevice
    let commandQueue: MTLCommandQueue
    let renderPipeline: MTLRenderPipelineState
    private let packPipeline: MTLComputePipelineState
    let dinoSamplePipeline: MTLComputePipelineState
    private let dinoTemplatePipeline: MTLComputePipelineState
    let translationPipeline: MTLComputePipelineState?

    lazy var translationResults: MTLBuffer? = {
        let rows = Self.translationResultRowCount()
        return device.makeBuffer(
            length: maxBatch * rows * MemoryLayout<SIMD4<Float>>.stride, options: .storageModeShared
        )
    }()

    let rerankPipeline: MTLComputePipelineState
    let rerankStatsBuffer: MTLBuffer
    let edgeExtractPipeline: MTLComputePipelineState
    let edgeScorePipeline: MTLComputePipelineState
    let edgeIrlsPipeline: MTLComputePipelineState
    let edgePolishStatsBuffer: MTLBuffer
    let edgeSampleBuffer: MTLBuffer
    let edgeSampleCountBuffer: MTLBuffer
    let edgePoseBuffer: MTLBuffer
    let edgeIrlsPartialBuffer: MTLBuffer
    let depthStencilState: MTLDepthStencilState
    private let colorTexture: MTLTexture
    private let xyzTexture: MTLTexture
    private let depthTexture: MTLTexture
    let polishColorTexture: MTLTexture
    let polishXyzTexture: MTLTexture
    let polishDepthTexture: MTLTexture
    private let dinoColorTex: MTLTexture
    private let dinoXyzTex: MTLTexture
    private let dinoDepthTex: MTLTexture
    let renderBatchBuffer: MTLBuffer
    let obsBatchBuffer: MTLBuffer
    /// Double-buffered crop slots (slot 0 is the legacy `renderBatchBuffer` pair).
    let renderBatchBuffers: [MTLBuffer]
    let obsBatchBuffers: [MTLBuffer]
    /// Dedicated buffer slots used only by the `.cpuAndGPU` ScoreFeature overlap path.
    let scoreRenderBatchBuffers: [MTLBuffer]
    let scoreObsBatchBuffers: [MTLBuffer]
    let dinoRgbBuffer: MTLBuffer
    private let dinoMaskBuffer: MTLBuffer
    let defaultFgMaskTex: MTLTexture
    let size: Int
    let dinoSize: Int = 224
    let maxBatch: Int

    init(
        device: MTLDevice,
        size: Int = 160,
        maxBatch: Int = 16,
        cropBufferSlots: Int = 1,
        allocateScoreSlots: Bool = false
    ) throws {
        guard (1...2).contains(cropBufferSlots) else {
            throw NSError(domain: "MetalCropRenderer", code: 3, userInfo: [NSLocalizedDescriptionKey: "cropBufferSlots must be 1 or 2"])
        }
        self.device = device
        self.size = size
        self.maxBatch = maxBatch

        // SPM: shaders are compiled into the MeshLockKit resource bundle metallib.
        // Fall back to the host app's default library for non-SPM integrations, and
        // finally compile the bundled .metal source at runtime when SwiftPM/CI keeps
        // the shader as a raw resource instead of generating default.metallib.
        let defaultLibraries: [MTLLibrary] = [
            try? device.makeDefaultLibrary(bundle: .module),
            try? device.makeDefaultLibrary(bundle: .main),
            device.makeDefaultLibrary(),
        ].compactMap { $0 }
        let library: MTLLibrary?
        if let preferred = defaultLibraries.first(where: { candidate in
            candidate.makeFunction(name: "fp_crop_vertex") != nil
                && candidate.makeFunction(name: "fp_pack_crop_pair") != nil
        }) {
            library = preferred
        } else if let url = Bundle.module.url(forResource: "CropRasterizer", withExtension: "metal"),
                  let source = try? String(contentsOf: url, encoding: .utf8) {
            library = try? device.makeLibrary(source: source, options: nil)
        } else {
            library = nil
        }
        guard let queue = device.makeCommandQueue(),
              let library,
              let vFn = library.makeFunction(name: "fp_crop_vertex"),
              let fFn = library.makeFunction(name: "fp_crop_fragment"),
              let packFn = library.makeFunction(name: "fp_pack_crop_pair"),
              let dinoSampleFn = library.makeFunction(name: "fp_sample_rgb_224"),
              let rerankFn = library.makeFunction(name: "fp_rerank_scores"),
              let edgeExtractFn = library.makeFunction(name: "fp_extract_edge_samples"),
              let edgeScoreFn = library.makeFunction(name: "fp_score_edge_samples"),
              let edgeIrlsFn = library.makeFunction(name: "fp_edge_irls_accumulate"),
              let dinoTplFn = library.makeFunction(name: "fp_pack_template_224") else {
            throw NSError(domain: "MetalCropRenderer", code: 1, userInfo: [NSLocalizedDescriptionKey: "Failed to load Metal CropRasterizer functions"])
        }
        self.commandQueue = queue

        let pipeDesc = MTLRenderPipelineDescriptor()
        pipeDesc.vertexFunction = vFn
        pipeDesc.fragmentFunction = fFn
        pipeDesc.colorAttachments[0].pixelFormat = .rgba32Float
        pipeDesc.colorAttachments[1].pixelFormat = .rgba32Float
        pipeDesc.depthAttachmentPixelFormat = .depth32Float
        self.renderPipeline = try device.makeRenderPipelineState(descriptor: pipeDesc)
        self.packPipeline = try device.makeComputePipelineState(function: packFn)
        self.dinoSamplePipeline = try device.makeComputePipelineState(function: dinoSampleFn)
        self.dinoTemplatePipeline = try device.makeComputePipelineState(function: dinoTplFn)
        self.translationPipeline = library.makeFunction(name: "fp_search_translation_blocks").flatMap {
            try? device.makeComputePipelineState(function: $0)
        }
        self.rerankPipeline = try device.makeComputePipelineState(function: rerankFn)
        self.edgeExtractPipeline = try device.makeComputePipelineState(function: edgeExtractFn)
        self.edgeScorePipeline = try device.makeComputePipelineState(function: edgeScoreFn)
        self.edgeIrlsPipeline = try device.makeComputePipelineState(function: edgeIrlsFn)

        let dsDesc = MTLDepthStencilDescriptor()
        dsDesc.depthCompareFunction = .less
        dsDesc.isDepthWriteEnabled = true
        guard let ds = device.makeDepthStencilState(descriptor: dsDesc) else {
            throw NSError(domain: "MetalCropRenderer", code: 2, userInfo: [NSLocalizedDescriptionKey: "Failed to create DepthStencilState"])
        }
        self.depthStencilState = ds

        func makeTex(_ dim: Int, format: MTLPixelFormat, usage: MTLTextureUsage) -> MTLTexture? {
            let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: format, width: dim, height: dim, mipmapped: false)
            d.usage = usage
            d.storageMode = .private
            return device.makeTexture(descriptor: d)
        }
        func makeSharedBuffer(_ length: Int) -> MTLBuffer? {
            device.makeBuffer(length: length, options: .storageModeShared)
        }

        let batchBytes = maxBatch * 6 * size * size * MemoryLayout<Float>.stride
        let dinoRgbBytes = 3 * 224 * 224 * MemoryLayout<Float>.stride
        let dinoMaskBytes = 224 * 224 * MemoryLayout<Float>.stride
        let rerankStatsCount = 12
        let polishSize = SilhouetteEdgePolish.renderSize
        var renderBufs: [MTLBuffer] = []
        var obsBufs: [MTLBuffer] = []
        var scoreRenderBufs: [MTLBuffer] = []
        var scoreObsBufs: [MTLBuffer] = []
        for _ in 0..<cropBufferSlots {
            guard let rb = makeSharedBuffer(batchBytes),
                  let ob = makeSharedBuffer(batchBytes) else {
                throw NSError(domain: "MetalCropRenderer", code: 3, userInfo: [NSLocalizedDescriptionKey: "Failed to allocate Metal buffers/textures"])
            }
            renderBufs.append(rb)
            obsBufs.append(ob)
        }
        if allocateScoreSlots {
            for _ in 0..<2 {
                guard let rb = makeSharedBuffer(batchBytes),
                      let ob = makeSharedBuffer(batchBytes) else {
                    throw NSError(domain: "MetalCropRenderer", code: 3, userInfo: [NSLocalizedDescriptionKey: "Failed to allocate Metal buffers/textures"])
                }
                scoreRenderBufs.append(rb)
                scoreObsBufs.append(ob)
            }
        }
        guard let cTex = makeTex(size, format: .rgba32Float, usage: [.renderTarget, .shaderRead]),
              let xTex = makeTex(size, format: .rgba32Float, usage: [.renderTarget, .shaderRead]),
              let dTex = makeTex(size, format: .depth32Float, usage: [.renderTarget]),
              let pcTex = makeTex(polishSize, format: .rgba32Float, usage: [.renderTarget, .shaderRead]),
              let pxTex = makeTex(polishSize, format: .rgba32Float, usage: [.renderTarget, .shaderRead]),
              let pdTex = makeTex(polishSize, format: .depth32Float, usage: [.renderTarget]),
              let dcTex = makeTex(224, format: .rgba32Float, usage: [.renderTarget, .shaderRead]),
              let dxTex = makeTex(224, format: .rgba32Float, usage: [.renderTarget, .shaderRead]),
              let ddTex = makeTex(224, format: .depth32Float, usage: [.renderTarget]),
              let drBuf = makeSharedBuffer(dinoRgbBytes),
              let rrStats = makeSharedBuffer(maxBatch * rerankStatsCount * MemoryLayout<UInt32>.stride),
              let epStats = makeSharedBuffer(SilhouetteEdgePolish.maxCandidatesPerBatch * 4 * MemoryLayout<UInt32>.stride),
              let epSamples = makeSharedBuffer(SilhouetteEdgePolish.sampleCapacity * MemoryLayout<EdgeSample>.stride),
              let epCount = makeSharedBuffer(MemoryLayout<UInt32>.stride),
              let epPoses = makeSharedBuffer(SilhouetteEdgePolish.maxCandidatesPerBatch * MemoryLayout<simd_float4x4>.stride),
              let epIrls = makeSharedBuffer(Self.edgeIrlsGroupCount * Self.edgeIrlsPartialStride * MemoryLayout<Float>.stride),
              let dmBuf = makeSharedBuffer(dinoMaskBytes) else {
            throw NSError(domain: "MetalCropRenderer", code: 3, userInfo: [NSLocalizedDescriptionKey: "Failed to allocate Metal buffers/textures"])
        }
        self.colorTexture = cTex
        self.xyzTexture = xTex
        self.depthTexture = dTex
        self.polishColorTexture = pcTex
        self.polishXyzTexture = pxTex
        self.polishDepthTexture = pdTex
        self.dinoColorTex = dcTex
        self.dinoXyzTex = dxTex
        self.dinoDepthTex = ddTex
        self.renderBatchBuffers = renderBufs
        self.obsBatchBuffers = obsBufs
        self.renderBatchBuffer = renderBufs[0]
        self.obsBatchBuffer = obsBufs[0]
        self.scoreRenderBatchBuffers = scoreRenderBufs
        self.scoreObsBatchBuffers = scoreObsBufs
        self.dinoRgbBuffer = drBuf
        self.dinoMaskBuffer = dmBuf
        self.rerankStatsBuffer = rrStats
        self.edgePolishStatsBuffer = epStats
        self.edgeSampleBuffer = epSamples
        self.edgeSampleCountBuffer = epCount
        self.edgePoseBuffer = epPoses
        self.edgeIrlsPartialBuffer = epIrls

        let fgDesc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .r8Unorm, width: 1, height: 1, mipmapped: false)
        fgDesc.usage = [.shaderRead]
        guard let defaultFg = device.makeTexture(descriptor: fgDesc) else {
            throw NSError(domain: "MetalCropRenderer", code: 3, userInfo: [NSLocalizedDescriptionKey: "Failed to allocate default foreground mask texture"])
        }
        var oneByte: UInt8 = 255
        defaultFg.replace(region: MTLRegionMake2D(0, 0, 1, 1), mipmapLevel: 0, withBytes: &oneByte, bytesPerRow: 1)
        self.defaultFgMaskTex = defaultFg
    }

    /// Build a depth-resolution (`256×192`) foreground mask texture for GPU orientation/translation
    /// search to suppress support-plane and touching-clutter matches.
    func makeForegroundMaskTexture(from seg: ForegroundSegmentationResult?) -> MTLTexture? {
        guard let seg, seg.width > 0, seg.height > 0,
              seg.mask.count == seg.width * seg.height,
              seg.foregroundPixelCount >= 16 else {
            return nil
        }
        let desc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .r8Unorm, width: seg.width, height: seg.height, mipmapped: false
        )
        desc.usage = [.shaderRead]
        guard let tex = device.makeTexture(descriptor: desc) else { return nil }
        seg.mask.withUnsafeBytes { raw in
            guard let ptr = raw.baseAddress else { return }
            tex.replace(
                region: MTLRegionMake2D(0, 0, seg.width, seg.height),
                mipmapLevel: 0,
                withBytes: ptr,
                bytesPerRow: seg.width
            )
        }
        return tex
    }

    /// Return a copy of `frame` with the optional segmentation mask attached.
    func withForegroundMask(
        _ seg: ForegroundSegmentationResult?,
        on frame: GPUFrameSnapshot
    ) -> GPUFrameSnapshot {
        var copy = frame
        copy.foregroundMaskTexture = makeForegroundMaskTexture(from: seg)
        return copy
    }

    /// Upload ARFrame's YCbCr planes + LiDAR Float32 depth directly to GPU textures (zero CPU loops!).
    func makeFrameSnapshot(
        rgbBuffer: CVPixelBuffer,
        depthBuffer: CVPixelBuffer,
        K: simd_float3x3,
        arkitWorldFromCam: simd_float4x4,
        timestamp: TimeInterval
    ) -> GPUFrameSnapshot? {
        guard CVPixelBufferLockBaseAddress(rgbBuffer, .readOnly) == kCVReturnSuccess else { return nil }
        guard CVPixelBufferLockBaseAddress(depthBuffer, .readOnly) == kCVReturnSuccess else {
            CVPixelBufferUnlockBaseAddress(rgbBuffer, .readOnly)
            return nil
        }
        defer {
            CVPixelBufferUnlockBaseAddress(rgbBuffer, .readOnly)
            CVPixelBufferUnlockBaseAddress(depthBuffer, .readOnly)
        }

        let yW = CVPixelBufferGetWidthOfPlane(rgbBuffer, 0)
        let yH = CVPixelBufferGetHeightOfPlane(rgbBuffer, 0)
        let uvW = CVPixelBufferGetWidthOfPlane(rgbBuffer, 1)
        let uvH = CVPixelBufferGetHeightOfPlane(rgbBuffer, 1)
        let dW = CVPixelBufferGetWidth(depthBuffer)
        let dH = CVPixelBufferGetHeight(depthBuffer)

        guard let yBase = CVPixelBufferGetBaseAddressOfPlane(rgbBuffer, 0),
              let uvBase = CVPixelBufferGetBaseAddressOfPlane(rgbBuffer, 1),
              let dBase = CVPixelBufferGetBaseAddress(depthBuffer) else {
            return nil
        }

        func makeTexture(_ format: MTLPixelFormat, _ width: Int, _ height: Int) -> MTLTexture? {
            let desc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: format, width: width, height: height, mipmapped: false)
            desc.usage = [.shaderRead]
            return device.makeTexture(descriptor: desc)
        }
        guard let yTex = makeTexture(.r8Unorm, yW, yH),
              let uvTex = makeTexture(.rg8Unorm, uvW, uvH),
              let dTex = makeTexture(.r32Float, dW, dH) else {
            return nil
        }

        yTex.replace(
            region: MTLRegionMake2D(0, 0, yW, yH), mipmapLevel: 0,
            withBytes: yBase, bytesPerRow: CVPixelBufferGetBytesPerRowOfPlane(rgbBuffer, 0)
        )
        uvTex.replace(
            region: MTLRegionMake2D(0, 0, uvW, uvH), mipmapLevel: 0,
            withBytes: uvBase, bytesPerRow: CVPixelBufferGetBytesPerRowOfPlane(rgbBuffer, 1)
        )
        dTex.replace(
            region: MTLRegionMake2D(0, 0, dW, dH), mipmapLevel: 0,
            withBytes: dBase, bytesPerRow: CVPixelBufferGetBytesPerRow(depthBuffer)
        )

        return GPUFrameSnapshot(
            yTex: yTex,
            cbcrTex: uvTex,
            depthTex: dTex,
            obsWidth: yW,
            obsHeight: yH,
            depthWidth: dW,
            depthHeight: dH,
            K: K,
            arkitWorldFromCam: arkitWorldFromCam,
            timestamp: timestamp
        )
    }

    /// Hardware-rasterize and GPU-pack one batch of centered CAD crops into
    /// `renderBuf`/`obsBuf`. The caller owns and commits the command buffer.
    func renderBatchCrops(
        mesh: CADTrackingMesh,
        frame: GPUFrameSnapshot,
        posesCentered: [simd_float4x4],
        cropRatio: Float,
        zInvalidThreshold: Float,
        searchOnly: Bool,
        renderBuf: MTLBuffer,
        obsBuf: MTLBuffer,
        cmd: MTLCommandBuffer
    ) throws {
        let count = posesCentered.count
        let tgSize = MTLSize(width: 16, height: 16, depth: 1)
        let packedSize = searchOnly ? 20 : size
        let tgCount = MTLSize(
            width: (packedSize + tgSize.width - 1) / tgSize.width,
            height: (packedSize + tgSize.height - 1) / tgSize.height,
            depth: 1
        )
        let invRadius: Float = 1.0 / max(mesh.radius, 1e-5)

        for b in 0..<count {
            let pose = posesCentered[b]
            let crop = PoseMath.computeCropWindow(
                poseCentered: pose, K: frame.K, meshDiameter: mesh.diameter,
                cropRatio: cropRatio, outSize: size
            )

            // Pass 1: Hardware rasterize CAD crop into colorTexture + xyzTexture
            let rp = MTLRenderPassDescriptor()
            rp.colorAttachments[0].texture = colorTexture
            rp.colorAttachments[0].loadAction = .clear
            rp.colorAttachments[0].storeAction = .store
            rp.colorAttachments[0].clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 0)

            rp.colorAttachments[1].texture = xyzTexture
            rp.colorAttachments[1].loadAction = .clear
            rp.colorAttachments[1].storeAction = .store
            rp.colorAttachments[1].clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 0)

            rp.depthAttachment.texture = depthTexture
            rp.depthAttachment.loadAction = .clear
            rp.depthAttachment.storeAction = .dontCare
            rp.depthAttachment.clearDepth = 1.0

            var rUniforms = RenderUniforms(
                pose: pose,
                K: frame.K,
                cropBBox: crop.renderBBox,
                outSize: SIMD2<Float>(Float(size), Float(size)),
                zNear: 0.01,
                zFar: 10.0
            )
            if let rEnc = cmd.makeRenderCommandEncoder(descriptor: rp) {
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
            } else {
                throw RenderError.batchEncodingFailed
            }

            // Pass 2: GPU compute pack rendered + observed YCbCr/LiDAR directly into NCHW batch buffers
            let t = SIMD3<Float>(pose.columns.3.x, pose.columns.3.y, pose.columns.3.z)
            var pUniforms = PackUniforms(
                cropBox: SIMD4<Float>(crop.left, crop.top, crop.right, crop.bottom),
                K: frame.K,
                poseTransAndInvRad: SIMD4<Float>(t.x, t.y, t.z, invRadius),
                zInvalidThreshold: zInvalidThreshold,
                outSize: UInt32(size),
                batchIndex: UInt32(b),
                obsWidth: UInt32(frame.obsWidth),
                obsHeight: UInt32(frame.obsHeight),
                depthWidth: UInt32(frame.depthWidth),
                depthHeight: UInt32(frame.depthHeight),
                searchOnly: searchOnly ? 1 : 0
            )
            if let cEnc = cmd.makeComputeCommandEncoder() {
                cEnc.setComputePipelineState(packPipeline)
                cEnc.setTexture(colorTexture, index: 0)
                cEnc.setTexture(xyzTexture, index: 1)
                cEnc.setTexture(frame.yTex, index: 2)
                cEnc.setTexture(frame.cbcrTex, index: 3)
                cEnc.setTexture(frame.depthTex, index: 4)
                cEnc.setBuffer(renderBuf, offset: 0, index: 0)
                cEnc.setBuffer(obsBuf, offset: 0, index: 1)
                cEnc.setBytes(&pUniforms, length: MemoryLayout<PackUniforms>.stride, index: 2)
                cEnc.dispatchThreadgroups(tgCount, threadsPerThreadgroup: tgSize)
                cEnc.endEncoding()
            } else {
                throw RenderError.batchEncodingFailed
            }
        }
    }

    /// The engine's synchronous Core ML predictions read these shared buffers
    /// after GPU completion and before the next batch reuses them.
    func renderAndPackBatch(
        mesh: CADTrackingMesh,
        frame: GPUFrameSnapshot,
        posesCentered: [simd_float4x4],
        cropRatio: Float,
        zInvalidThreshold: Float
    ) throws {
        let handle = try startPackBatch(
            mesh: mesh, frame: frame, posesCentered: posesCentered,
            cropRatio: cropRatio, zInvalidThreshold: zInvalidThreshold,
            bufferSet: .refine, slot: 0
        )
        try waitForPackBatch(handle)
    }

    /// Sample live ARFrame YCbCr (full or zoomed crop in display UV) into upright `[1, 3, 224, 224]` float32 RGB for DINOv2 (<0.2 ms).
    /// Returns `false` on command-buffer/encoder failure or incomplete GPU execution.
    @discardableResult
    func sampleFrameForDINOv2(
        frame: GPUFrameSnapshot,
        rotation90CW: UInt32,
        cropRectDisplay: SIMD4<Float> = SIMD4<Float>(0, 0, 1, 1),
        rgbDst: UnsafeMutableRawPointer
    ) -> Bool {
        guard let cmd = commandQueue.makeCommandBuffer(),
              let enc = cmd.makeComputeCommandEncoder() else { return false }
        var u = DinoSampleUniforms(
            cropRectDisplay: cropRectDisplay,
            outSize: UInt32(dinoSize),
            rotation90CW: rotation90CW
        )
        let tgSize = MTLSize(width: 16, height: 16, depth: 1)
        let tgCount = MTLSize(width: (dinoSize + 15) / 16, height: (dinoSize + 15) / 16, depth: 1)
        enc.setComputePipelineState(dinoSamplePipeline)
        enc.setTexture(frame.yTex, index: 0)
        enc.setTexture(frame.cbcrTex, index: 1)
        enc.setBuffer(dinoRgbBuffer, offset: 0, index: 0)
        enc.setBytes(&u, length: MemoryLayout<DinoSampleUniforms>.stride, index: 1)
        enc.dispatchThreadgroups(tgCount, threadsPerThreadgroup: tgSize)
        enc.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()
        guard cmd.status == .completed, cmd.error == nil else { return false }
        memcpy(rgbDst, dinoRgbBuffer.contents(), 3 * dinoSize * dinoSize * MemoryLayout<Float>.stride)
        return true
    }

    /// Render a single 224x224 CAD template over mid-gray background for DINOv2 template bank creation.
    /// Returns `[224*224]` foreground pixel mask (`1.0` = CAD, `0.0` = background).
    func renderCADTemplate224(
        mesh: CADTrackingMesh,
        poseCentered: simd_float4x4,
        K: simd_float3x3,
        rgbDst: UnsafeMutableRawPointer
    ) -> [Float] {
        if let mask = renderCADTemplate224Checked(
            mesh: mesh, poseCentered: poseCentered, K: K, rgbDst: rgbDst
        ) {
            return mask
        }
        memset(rgbDst, 0, 3 * dinoSize * dinoSize * MemoryLayout<Float>.stride)
        return [Float](repeating: 0, count: dinoSize * dinoSize)
    }

    /// Checked variant of `renderCADTemplate224` that returns `nil` on Metal failure
    /// so callers can abort instead of consuming stale RGB/empty mask data.
    func renderCADTemplate224Checked(
        mesh: CADTrackingMesh,
        poseCentered: simd_float4x4,
        K: simd_float3x3,
        rgbDst: UnsafeMutableRawPointer
    ) -> [Float]? {
        guard let cmd = commandQueue.makeCommandBuffer() else { return nil }
        let rp = MTLRenderPassDescriptor()
        rp.colorAttachments[0].texture = dinoColorTex
        rp.colorAttachments[0].loadAction = .clear
        rp.colorAttachments[0].storeAction = .store
        rp.colorAttachments[0].clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 0)
        rp.colorAttachments[1].texture = dinoXyzTex
        rp.colorAttachments[1].loadAction = .clear
        rp.colorAttachments[1].storeAction = .store
        rp.colorAttachments[1].clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 0)
        rp.depthAttachment.texture = dinoDepthTex
        rp.depthAttachment.loadAction = .clear
        rp.depthAttachment.storeAction = .dontCare
        rp.depthAttachment.clearDepth = 1.0

        var rUniforms = RenderUniforms(
            pose: poseCentered,
            K: K,
            cropBBox: SIMD4<Float>(0, 0, Float(dinoSize), Float(dinoSize)),
            outSize: SIMD2<Float>(Float(dinoSize), Float(dinoSize)),
            zNear: 0.01,
            zFar: 10.0
        )
        guard let rEnc = cmd.makeRenderCommandEncoder(descriptor: rp) else { return nil }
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

        var outDim = UInt32(dinoSize)
        let tgSize = MTLSize(width: 16, height: 16, depth: 1)
        let tgCount = MTLSize(width: (dinoSize + 15) / 16, height: (dinoSize + 15) / 16, depth: 1)
        guard let cEnc = cmd.makeComputeCommandEncoder() else { return nil }
        cEnc.setComputePipelineState(dinoTemplatePipeline)
        cEnc.setTexture(dinoColorTex, index: 0)
        cEnc.setTexture(dinoXyzTex, index: 1)
        cEnc.setBuffer(dinoRgbBuffer, offset: 0, index: 0)
        cEnc.setBuffer(dinoMaskBuffer, offset: 0, index: 1)
        cEnc.setBytes(&outDim, length: MemoryLayout<UInt32>.stride, index: 2)
        cEnc.dispatchThreadgroups(tgCount, threadsPerThreadgroup: tgSize)
        cEnc.endEncoding()

        cmd.commit()
        cmd.waitUntilCompleted()
        guard cmd.status == .completed, cmd.error == nil else { return nil }
        memcpy(rgbDst, dinoRgbBuffer.contents(), 3 * dinoSize * dinoSize * MemoryLayout<Float>.stride)

        var fgMask = [Float](repeating: 0, count: dinoSize * dinoSize)
        memcpy(&fgMask, dinoMaskBuffer.contents(), dinoSize * dinoSize * MemoryLayout<Float>.stride)
        return fgMask
    }
}
