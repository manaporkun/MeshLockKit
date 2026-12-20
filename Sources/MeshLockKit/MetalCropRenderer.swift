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
}

/// High-speed Metal GPU renderer + compute crop packer for FoundationPose and DINOv2.
final class MetalCropRenderer: @unchecked Sendable {
    let device: MTLDevice
    let commandQueue: MTLCommandQueue
    let renderPipeline: MTLRenderPipelineState
    let packPipeline: MTLComputePipelineState
    let dinoSamplePipeline: MTLComputePipelineState
    let dinoTemplatePipeline: MTLComputePipelineState
    private let translationPipeline: MTLComputePipelineState?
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

    private lazy var translationResults: MTLBuffer? = {
        let rows = max(Self.winnersPerRoll(Self.translationOffsets),
                       Self.sphereRolls * Self.winnersPerRoll(Self.sphereOffsets))
        return device.makeBuffer(
            length: maxBatch * rows * MemoryLayout<SIMD4<Float>>.stride, options: .storageModeShared
        )
    }()

    func supportsTranslationSearch() -> Bool {
        guard let pipeline = translationPipeline else { return false }
        return size == 160 && pipeline.threadExecutionWidth == Self.translationSIMDWidth
            && pipeline.maxTotalThreadsPerThreadgroup >= Self.translationThreads
            && translationResults != nil
    }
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
    static let edgeIrlsThreadgroupSize = 128
    static let edgeIrlsPartialStride = 32
    static let edgeIrlsGroupCount =
        (SilhouetteEdgePolish.sampleCapacity + edgeIrlsThreadgroupSize - 1) / edgeIrlsThreadgroupSize
    let depthStencilState: MTLDepthStencilState
    let colorTexture: MTLTexture
    let xyzTexture: MTLTexture
    let depthTexture: MTLTexture
    let polishColorTexture: MTLTexture
    let polishXyzTexture: MTLTexture
    let polishDepthTexture: MTLTexture
    let dinoColorTex: MTLTexture
    let dinoXyzTex: MTLTexture
    let dinoDepthTex: MTLTexture
    let renderBatchBuffer: MTLBuffer
    let obsBatchBuffer: MTLBuffer
    /// Double-buffered crop slots (slot 0 is the legacy `renderBatchBuffer` pair).
    let renderBatchBuffers: [MTLBuffer]
    let obsBatchBuffers: [MTLBuffer]
    /// Dedicated buffer slots used only by the `.cpuAndGPU` ScoreFeature overlap path.
    let scoreRenderBatchBuffers: [MTLBuffer]
    let scoreObsBatchBuffers: [MTLBuffer]
    let dinoRgbBuffer: MTLBuffer
    let dinoMaskBuffer: MTLBuffer
    private let defaultFgMaskTex: MTLTexture
    private var activeFgMaskTex: MTLTexture?
    let size: Int
    let dinoSize: Int = 224
    let maxBatch: Int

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

        func makeColorTex(_ dim: Int) -> MTLTexture? {
            let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba32Float, width: dim, height: dim, mipmapped: false)
            d.usage = [.renderTarget, .shaderRead]
            d.storageMode = .private
            return device.makeTexture(descriptor: d)
        }
        func makeDepthTex(_ dim: Int) -> MTLTexture? {
            let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .depth32Float, width: dim, height: dim, mipmapped: false)
            d.usage = [.renderTarget]
            d.storageMode = .private
            return device.makeTexture(descriptor: d)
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
            guard let rb = device.makeBuffer(length: batchBytes, options: .storageModeShared),
                  let ob = device.makeBuffer(length: batchBytes, options: .storageModeShared) else {
                throw NSError(domain: "MetalCropRenderer", code: 3, userInfo: [NSLocalizedDescriptionKey: "Failed to allocate Metal buffers/textures"])
            }
            renderBufs.append(rb)
            obsBufs.append(ob)
        }
        if allocateScoreSlots {
            for _ in 0..<2 {
                guard let rb = device.makeBuffer(length: batchBytes, options: .storageModeShared),
                      let ob = device.makeBuffer(length: batchBytes, options: .storageModeShared) else {
                    throw NSError(domain: "MetalCropRenderer", code: 3, userInfo: [NSLocalizedDescriptionKey: "Failed to allocate Metal buffers/textures"])
                }
                scoreRenderBufs.append(rb)
                scoreObsBufs.append(ob)
            }
        }
        guard let cTex = makeColorTex(size),
              let xTex = makeColorTex(size),
              let dTex = makeDepthTex(size),
              let pcTex = makeColorTex(polishSize),
              let pxTex = makeColorTex(polishSize),
              let pdTex = makeDepthTex(polishSize),
              let dcTex = makeColorTex(224),
              let dxTex = makeColorTex(224),
              let ddTex = makeDepthTex(224),
              let drBuf = device.makeBuffer(length: dinoRgbBytes, options: .storageModeShared),
              let rrStats = device.makeBuffer(length: maxBatch * rerankStatsCount * MemoryLayout<UInt32>.stride, options: .storageModeShared),
              let epStats = device.makeBuffer(
                  length: SilhouetteEdgePolish.maxCandidatesPerBatch * 4 * MemoryLayout<UInt32>.stride,
                  options: .storageModeShared
              ),
              let epSamples = device.makeBuffer(
                  length: SilhouetteEdgePolish.sampleCapacity * MemoryLayout<EdgeSample>.stride,
                  options: .storageModeShared
              ),
              let epCount = device.makeBuffer(length: MemoryLayout<UInt32>.stride, options: .storageModeShared),
              let epPoses = device.makeBuffer(
                  length: SilhouetteEdgePolish.maxCandidatesPerBatch * MemoryLayout<simd_float4x4>.stride,
                  options: .storageModeShared
              ),
              let epIrls = device.makeBuffer(
                  length: Self.edgeIrlsGroupCount * Self.edgeIrlsPartialStride * MemoryLayout<Float>.stride,
                  options: .storageModeShared
              ),
              let dmBuf = device.makeBuffer(length: dinoMaskBytes, options: .storageModeShared) else {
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

        let fgDesc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .r8Unorm, width: 1, height: 1, mipmapped: false
        )
        fgDesc.usage = [.shaderRead]
        guard let defaultFg = device.makeTexture(descriptor: fgDesc) else {
            throw NSError(domain: "MetalCropRenderer", code: 3, userInfo: [NSLocalizedDescriptionKey: "Failed to allocate default foreground mask texture"])
        }
        var oneByte: UInt8 = 255
        defaultFg.replace(
            region: MTLRegionMake2D(0, 0, 1, 1),
            mipmapLevel: 0,
            withBytes: &oneByte,
            bytesPerRow: 1
        )
        self.defaultFgMaskTex = defaultFg
    }

    /// Upload or clear the optional depth-resolution (`256×192`) foreground mask used by GPU
    /// orientation/translation search to suppress support-plane and touching-clutter matches.
    func setForegroundMask(_ seg: ForegroundSegmentationResult?) {
        guard let seg, seg.width > 0, seg.height > 0,
              seg.mask.count == seg.width * seg.height,
              seg.foregroundPixelCount >= 16 else {
            activeFgMaskTex = nil
            return
        }
        if activeFgMaskTex?.width != seg.width || activeFgMaskTex?.height != seg.height {
            let desc = MTLTextureDescriptor.texture2DDescriptor(
                pixelFormat: .r8Unorm, width: seg.width, height: seg.height, mipmapped: false
            )
            desc.usage = [.shaderRead]
            activeFgMaskTex = device.makeTexture(descriptor: desc)
        }
        guard let tex = activeFgMaskTex else { return }
        seg.mask.withUnsafeBytes { raw in
            guard let ptr = raw.baseAddress else { return }
            tex.replace(
                region: MTLRegionMake2D(0, 0, seg.width, seg.height),
                mipmapLevel: 0,
                withBytes: ptr,
                bytesPerRow: seg.width
            )
        }
    }

    /// Upload ARFrame's YCbCr planes + LiDAR Float32 depth directly to GPU textures (zero CPU loops!).
    func makeFrameSnapshot(
        rgbBuffer: CVPixelBuffer,
        depthBuffer: CVPixelBuffer,
        K: simd_float3x3,
        arkitWorldFromCam: simd_float4x4,
        timestamp: TimeInterval
    ) -> GPUFrameSnapshot? {
        CVPixelBufferLockBaseAddress(rgbBuffer, .readOnly)
        CVPixelBufferLockBaseAddress(depthBuffer, .readOnly)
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

        let yDesc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .r8Unorm, width: yW, height: yH, mipmapped: false)
        yDesc.usage = [.shaderRead]
        let uvDesc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rg8Unorm, width: uvW, height: uvH, mipmapped: false)
        uvDesc.usage = [.shaderRead]
        let dDesc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .r32Float, width: dW, height: dH, mipmapped: false)
        dDesc.usage = [.shaderRead]

        guard let yTex = device.makeTexture(descriptor: yDesc),
              let uvTex = device.makeTexture(descriptor: uvDesc),
              let dTex = device.makeTexture(descriptor: dDesc) else {
            return nil
        }

        yTex.replace(
            region: MTLRegionMake2D(0, 0, yW, yH),
            mipmapLevel: 0,
            withBytes: yBase,
            bytesPerRow: CVPixelBufferGetBytesPerRowOfPlane(rgbBuffer, 0)
        )
        uvTex.replace(
            region: MTLRegionMake2D(0, 0, uvW, uvH),
            mipmapLevel: 0,
            withBytes: uvBase,
            bytesPerRow: CVPixelBufferGetBytesPerRowOfPlane(rgbBuffer, 1)
        )
        dTex.replace(
            region: MTLRegionMake2D(0, 0, dW, dH),
            mipmapLevel: 0,
            withBytes: dBase,
            bytesPerRow: CVPixelBufferGetBytesPerRow(depthBuffer)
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

    private enum RenderError: Error {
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

        let hasForegroundMask = activeFgMaskTex != nil
        if let rerankPoses, !rerankPoses.isEmpty {
            let rerankCount = rerankPoses.count
            guard (1...maxBatch).contains(rerankCount) else {
                throw RenderError.batchEncodingFailed
            }
            let statsCount = 12
            memset(rerankStatsBuffer.contents(), 0, maxBatch * statsCount * MemoryLayout<UInt32>.stride)
            guard let enc = cmd.makeComputeCommandEncoder() else {
                throw RenderError.batchEncodingFailed
            }
            enc.setComputePipelineState(rerankPipeline)
            enc.setBuffer(renderBuf, offset: 0, index: 0)
            enc.setBuffer(obsBuf, offset: 0, index: 1)
            enc.setBuffer(rerankStatsBuffer, offset: 0, index: 2)
            enc.setTexture(frame.depthTex, index: 0)
            enc.setTexture(activeFgMaskTex ?? defaultFgMaskTex, index: 1)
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
    func sampleFrameForDINOv2(
        frame: GPUFrameSnapshot,
        rotation90CW: UInt32,
        cropRectDisplay: SIMD4<Float> = SIMD4<Float>(0, 0, 1, 1),
        rgbDst: UnsafeMutableRawPointer
    ) {
        guard let cmd = commandQueue.makeCommandBuffer(),
              let enc = cmd.makeComputeCommandEncoder() else { return }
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
        memcpy(rgbDst, dinoRgbBuffer.contents(), 3 * dinoSize * dinoSize * MemoryLayout<Float>.stride)
    }

    /// Render a single 224x224 CAD template over mid-gray background for DINOv2 template bank creation.
    /// Returns `[224*224]` foreground pixel mask (`1.0` = CAD, `0.0` = background).
    func renderCADTemplate224(
        mesh: CADTrackingMesh,
        poseCentered: simd_float4x4,
        K: simd_float3x3,
        rgbDst: UnsafeMutableRawPointer
    ) -> [Float] {
        guard let cmd = commandQueue.makeCommandBuffer() else {
            return [Float](repeating: 0, count: dinoSize * dinoSize)
        }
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
        }

        var outDim = UInt32(dinoSize)
        let tgSize = MTLSize(width: 16, height: 16, depth: 1)
        let tgCount = MTLSize(width: (dinoSize + 15) / 16, height: (dinoSize + 15) / 16, depth: 1)
        if let cEnc = cmd.makeComputeCommandEncoder() {
            cEnc.setComputePipelineState(dinoTemplatePipeline)
            cEnc.setTexture(dinoColorTex, index: 0)
            cEnc.setTexture(dinoXyzTex, index: 1)
            cEnc.setBuffer(dinoRgbBuffer, offset: 0, index: 0)
            cEnc.setBuffer(dinoMaskBuffer, offset: 0, index: 1)
            cEnc.setBytes(&outDim, length: MemoryLayout<UInt32>.stride, index: 2)
            cEnc.dispatchThreadgroups(tgCount, threadsPerThreadgroup: tgSize)
            cEnc.endEncoding()
        }

        cmd.commit()
        cmd.waitUntilCompleted()
        memcpy(rgbDst, dinoRgbBuffer.contents(), 3 * dinoSize * dinoSize * MemoryLayout<Float>.stride)

        var fgMask = [Float](repeating: 0, count: dinoSize * dinoSize)
        memcpy(&fgMask, dinoMaskBuffer.contents(), dinoSize * dinoSize * MemoryLayout<Float>.stride)
        return fgMask
    }

    /// Keep the full raster for correct visibility but pack only the 400
    /// samples used by translation search. The other pixels and observation
    /// buffer are stale until the next complete neural crop.
    func renderAndSearchTranslations(
        mesh: CADTrackingMesh, frame: GPUFrameSnapshot, poses: [simd_float4x4],
        cropRatio: Float, seed: SIMD3<Float>, sphere: Bool, culling: FastPoseCulling
    ) throws -> [SIMD4<Float>] {
        let packed = try startPackBatch(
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
        enc.setTexture(frame.depthTex, index: 0)
        enc.setTexture(frame.yTex, index: 1)
        enc.setTexture(activeFgMaskTex ?? defaultFgMaskTex, index: 2)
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
        let hasForegroundMask = activeFgMaskTex != nil
        guard let cmd = commandQueue.makeCommandBuffer(),
              let enc = cmd.makeComputeCommandEncoder() else {
            throw RenderError.batchEncodingFailed
        }
        enc.setComputePipelineState(rerankPipeline)
        enc.setBuffer(renderBatchBuffer, offset: 0, index: 0)
        enc.setBuffer(obsBatchBuffer, offset: 0, index: 1)
        enc.setBuffer(rerankStatsBuffer, offset: 0, index: 2)
        enc.setTexture(frame.depthTex, index: 0)
        enc.setTexture(activeFgMaskTex ?? defaultFgMaskTex, index: 1)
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

    /// Render one pose at high resolution and extract the fixed CAD-local silhouette contour
    /// samples used by the continuous sub-pixel edge polish objective.
    private func extractEdgeSamples(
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
              sampleCount > 0, let cmd = commandQueue.makeCommandBuffer() else {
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
        guard let enc = cmd.makeComputeCommandEncoder() else {
            throw RenderError.batchEncodingFailed
        }
        enc.setComputePipelineState(edgeScorePipeline)
        enc.setTexture(frame.yTex, index: 0)
        enc.setTexture(frame.cbcrTex, index: 1)
        enc.setTexture(frame.depthTex, index: 2)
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
        guard let enc = cmd.makeComputeCommandEncoder() else { throw RenderError.batchEncodingFailed }
        enc.setComputePipelineState(edgeIrlsPipeline)
        enc.setTexture(frame.yTex, index: 0)
        enc.setTexture(frame.cbcrTex, index: 1)
        enc.setTexture(frame.depthTex, index: 2)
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
        var sampleCount = try extractEdgeSamples(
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
                let newCount = try extractEdgeSamples(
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
                    sampleCount = try extractEdgeSamples(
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
