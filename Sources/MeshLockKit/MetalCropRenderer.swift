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

struct TiledRenderPackUniforms {
    var zInvalidThreshold: Float
    var outSize: UInt32
    var batchCount: UInt32
    var tileCols: UInt32
    var searchOnly: UInt32 = 0
    var pad0: UInt32 = 0
    var pad1: UInt32 = 0
    var pad2: UInt32 = 0
}

struct Stage0PassCounts: Equatable, Sendable {
    let renderEncoders: Int
    let computeEncoders: Int
    var totalEncoders: Int { renderEncoders + computeEncoders }
}

/// Lightweight telemetry counters for silhouette edge polish GPU command buffers and copies.
struct EdgePolishDiagnostics: Equatable, Sendable {
    var commandBufferCommits: Int = 0
    var extractionCommandBuffers: Int = 0
    var scoreCommandBuffers: Int = 0
    var irlsCommandBuffers: Int = 0
    var loadEdgeSamplesCalls: Int = 0
    var totalScoredCandidates: Int = 0
    var totalExtractedViews: Int = 0
    var totalIrlsViews: Int = 0

    func delta(since start: EdgePolishDiagnostics) -> EdgePolishDiagnostics {
        EdgePolishDiagnostics(
            commandBufferCommits: commandBufferCommits - start.commandBufferCommits,
            extractionCommandBuffers: extractionCommandBuffers - start.extractionCommandBuffers,
            scoreCommandBuffers: scoreCommandBuffers - start.scoreCommandBuffers,
            irlsCommandBuffers: irlsCommandBuffers - start.irlsCommandBuffers,
            loadEdgeSamplesCalls: loadEdgeSamplesCalls - start.loadEdgeSamplesCalls,
            totalScoredCandidates: totalScoredCandidates - start.totalScoredCandidates,
            totalExtractedViews: totalExtractedViews - start.totalExtractedViews,
            totalIrlsViews: totalIrlsViews - start.totalIrlsViews
        )
    }
}

/// Buffer + 256-byte-aligned byte offset identifying one per-view GPU slice.
struct EdgeBufferSlice {
    let buffer: MTLBuffer
    let offset: Int
}

struct DinoSampleUniforms {
    var cropRectDisplay: SIMD4<Float>
    var outSize: UInt32
    var rotation90CW: UInt32
    var pad0: UInt32 = 0
    var pad1: UInt32 = 0
}

/// Reusable fallback texture slot for non-IOSurface `CVPixelBuffer` inputs.
/// Wrapping `MTLTexture` in a native Swift class allows `isKnownUniquelyReferenced`
/// to safely reuse slots across frames while avoiding aliasing during multi-view calls.
final class PooledTextureSlot: @unchecked Sendable {
    let texture: MTLTexture

    init(texture: MTLTexture) {
        self.texture = texture
    }
}

/// Internal instrumentation counters for verifying zero-copy binding and pool reuse in tests.
struct FrameSnapshotDiagnostics: Equatable, Sendable {
    var totalSnapshots: Int = 0
    var textureAllocations: Int = 0
    var fallbackCopyCount: Int = 0
    var fallbackCopyBytes: Int = 0
    var zeroCopyBindings: Int = 0
    var depthBindings: Int = 0
    var cacheFlushCount: Int = 0
}

/// GPU-resident snapshot of one ARFrame's sensor-native YCbCr planes + optional LiDAR depth.
/// Wraps IOSurface-backed `CVPixelBuffer` planes via `CVMetalTextureCache` with zero copies,
/// falling back to pooled `MTLTexture` uploads for CPU-allocated buffers.
struct GPUFrameSnapshot: @unchecked Sendable {
    let yTex: MTLTexture
    let cbcrTex: MTLTexture
    let depthTex: MTLTexture?
    let obsWidth: Int
    let obsHeight: Int
    let depthWidth: Int
    let depthHeight: Int
    let K: simd_float3x3
    let arkitWorldFromCam: simd_float4x4
    let timestamp: TimeInterval
    /// Optional depth-resolution (256x192) foreground mask attached to this snapshot.
    var foregroundMaskTexture: MTLTexture? = nil
    /// Retained CoreVideo Metal texture wrappers keeping IOSurface-backed `MTLTexture` views alive.
    private let cvMetalTextures: [CVMetalTexture]
    /// Retained pooled fallback slots preventing reuse while this snapshot is alive.
    private let pooledTextureSlots: [PooledTextureSlot]

    init(
        yTex: MTLTexture,
        cbcrTex: MTLTexture,
        depthTex: MTLTexture?,
        obsWidth: Int,
        obsHeight: Int,
        depthWidth: Int,
        depthHeight: Int,
        K: simd_float3x3,
        arkitWorldFromCam: simd_float4x4,
        timestamp: TimeInterval,
        foregroundMaskTexture: MTLTexture? = nil,
        cvMetalTextures: [CVMetalTexture] = [],
        pooledTextureSlots: [PooledTextureSlot] = []
    ) {
        self.yTex = yTex
        self.cbcrTex = cbcrTex
        self.depthTex = depthTex
        self.obsWidth = obsWidth
        self.obsHeight = obsHeight
        self.depthWidth = depthWidth
        self.depthHeight = depthHeight
        self.K = K
        self.arkitWorldFromCam = arkitWorldFromCam
        self.timestamp = timestamp
        self.foregroundMaskTexture = foregroundMaskTexture
        self.cvMetalTextures = cvMetalTextures
        self.pooledTextureSlots = pooledTextureSlots
    }
}

/// High-speed Metal GPU renderer + compute crop packer for FoundationPose and DINOv2.
final class MetalCropRenderer: @unchecked Sendable {
    private let device: MTLDevice
    private let textureCacheLock = NSLock()
    private let textureCache: CVMetalTextureCache?
    private var fallbackYSlots: [PooledTextureSlot] = []
    private var fallbackCbCrSlots: [PooledTextureSlot] = []
    private var fallbackDepthSlots: [PooledTextureSlot] = []
    private var snapshotDiagnostics = FrameSnapshotDiagnostics()
    let commandQueue: MTLCommandQueue
    let renderPipeline: MTLRenderPipelineState
    private let packPipeline: MTLComputePipelineState
    private let packRenderTiledPipeline: MTLComputePipelineState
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
    private var extraEdgeSampleBuffer: MTLBuffer?
    private var extraEdgeSampleCountBuffer: MTLBuffer?
    private var extraEdgePoseBuffer: MTLBuffer?
    private var extraEdgePolishStatsBuffer: MTLBuffer?
    private var extraEdgeIrlsPartialBuffer: MTLBuffer?
    private var extraEdgeSlotCapacity: Int = 0
    /// Total number of per-view edge buffer slots currently allocated (slot 0 is always pre-allocated).
    var multiViewEdgeSlotCapacity: Int { 1 + extraEdgeSlotCapacity }
    private(set) var edgePolishDiagnostics = EdgePolishDiagnostics()
    private(set) var lastEdgePolishDiagnostics = EdgePolishDiagnostics()
    let depthStencilState: MTLDepthStencilState
    private struct Stage0Atlas {
        let color: MTLTexture
        let xyz: MTLTexture
        let depth: MTLTexture
        let tileCols: Int
        let tileRows: Int
    }

    static let stage0AtlasTileCols = 4
    private var stage0Atlas: Stage0Atlas?
    var hasStage0AtlasAllocated: Bool { stage0Atlas != nil }
    private(set) var lastStage0BatchPassCounts = Stage0PassCounts(renderEncoders: 0, computeEncoders: 0)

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
                && candidate.makeFunction(name: "fp_pack_render_batch_tiled") != nil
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
              let packTiledFn = library.makeFunction(name: "fp_pack_render_batch_tiled"),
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
        self.packRenderTiledPipeline = try device.makeComputePipelineState(function: packTiledFn)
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

        var cache: CVMetalTextureCache?
        let cacheStatus = CVMetalTextureCacheCreate(kCFAllocatorDefault, nil, device, nil, &cache)
        self.textureCache = (cacheStatus == kCVReturnSuccess) ? cache : nil
    }

    var hasTextureCache: Bool {
        textureCache != nil
    }

    var snapshotDiagnosticsForTesting: FrameSnapshotDiagnostics {
        textureCacheLock.lock()
        defer { textureCacheLock.unlock() }
        return snapshotDiagnostics
    }

    func resetSnapshotDiagnosticsForTesting() {
        textureCacheLock.lock()
        defer { textureCacheLock.unlock() }
        snapshotDiagnostics = FrameSnapshotDiagnostics()
    }

    func resetEdgePolishDiagnostics() {
        edgePolishDiagnostics = EdgePolishDiagnostics()
        lastEdgePolishDiagnostics = EdgePolishDiagnostics()
    }

    func recordEdgePolishLoad() {
        edgePolishDiagnostics.loadEdgeSamplesCalls += 1
    }

    func recordEdgePolishExtraction(viewCount: Int) {
        edgePolishDiagnostics.commandBufferCommits += 1
        edgePolishDiagnostics.extractionCommandBuffers += 1
        edgePolishDiagnostics.totalExtractedViews += viewCount
    }

    func recordEdgePolishScores(candidateCount: Int) {
        edgePolishDiagnostics.commandBufferCommits += 1
        edgePolishDiagnostics.scoreCommandBuffers += 1
        edgePolishDiagnostics.totalScoredCandidates += candidateCount
    }

    func recordEdgePolishIrls(viewCount: Int) {
        edgePolishDiagnostics.commandBufferCommits += 1
        edgePolishDiagnostics.irlsCommandBuffers += 1
        edgePolishDiagnostics.totalIrlsViews += viewCount
    }

    func recordLastEdgePolishDiagnostics(since start: EdgePolishDiagnostics) {
        lastEdgePolishDiagnostics = edgePolishDiagnostics.delta(since: start)
    }

    private static func alignedEdgeSliceBytes(_ rawBytes: Int) -> Int {
        (rawBytes + 255) & ~255
    }

    static var edgeSampleSliceBytes: Int {
        alignedEdgeSliceBytes(SilhouetteEdgePolish.sampleCapacity * MemoryLayout<EdgeSample>.stride)
    }

    static var edgeSampleCountSliceBytes: Int {
        alignedEdgeSliceBytes(MemoryLayout<UInt32>.stride)
    }

    static var edgePoseSliceBytes: Int {
        alignedEdgeSliceBytes(SilhouetteEdgePolish.maxCandidatesPerBatch * MemoryLayout<simd_float4x4>.stride)
    }

    static var edgePolishStatsSliceBytes: Int {
        alignedEdgeSliceBytes(SilhouetteEdgePolish.maxCandidatesPerBatch * 4 * MemoryLayout<UInt32>.stride)
    }

    static var edgeIrlsPartialSliceBytes: Int {
        alignedEdgeSliceBytes(Self.edgeIrlsGroupCount * Self.edgeIrlsPartialStride * MemoryLayout<Float>.stride)
    }

    /// Lazily allocate (or grow) 256-byte-aligned per-view GPU edge buffer slices for slots `1..<requiredViews`.
    /// Slot 0 always remains aliased to the pre-allocated `edgeSampleBuffer` / `edgeSampleCountBuffer`.
    func ensureMultiViewEdgeCapacity(_ requiredViews: Int) throws {
        guard requiredViews > multiViewEdgeSlotCapacity else { return }
        let newExtraCapacity = requiredViews - 1
        guard let newSamples = device.makeBuffer(
            length: newExtraCapacity * Self.edgeSampleSliceBytes, options: .storageModeShared
        ),
              let newCounts = device.makeBuffer(
                  length: newExtraCapacity * Self.edgeSampleCountSliceBytes, options: .storageModeShared
              ),
              let newPoses = device.makeBuffer(
                  length: newExtraCapacity * Self.edgePoseSliceBytes, options: .storageModeShared
              ),
              let newStats = device.makeBuffer(
                  length: newExtraCapacity * Self.edgePolishStatsSliceBytes, options: .storageModeShared
              ),
              let newIrls = device.makeBuffer(
                  length: newExtraCapacity * Self.edgeIrlsPartialSliceBytes, options: .storageModeShared
              ) else {
            throw RenderError.batchEncodingFailed
        }
        // Preserve any previously extracted resident samples/counts when growing capacity.
        if extraEdgeSlotCapacity > 0 {
            if let oldSamples = extraEdgeSampleBuffer {
                memcpy(
                    newSamples.contents(),
                    oldSamples.contents(),
                    extraEdgeSlotCapacity * Self.edgeSampleSliceBytes
                )
            }
            if let oldCounts = extraEdgeSampleCountBuffer {
                memcpy(
                    newCounts.contents(),
                    oldCounts.contents(),
                    extraEdgeSlotCapacity * Self.edgeSampleCountSliceBytes
                )
            }
        }
        extraEdgeSampleBuffer = newSamples
        extraEdgeSampleCountBuffer = newCounts
        extraEdgePoseBuffer = newPoses
        extraEdgePolishStatsBuffer = newStats
        extraEdgeIrlsPartialBuffer = newIrls
        extraEdgeSlotCapacity = newExtraCapacity
    }

    func edgeSampleSlice(forSlot slot: Int) throws -> EdgeBufferSlice {
        if slot == 0 {
            return EdgeBufferSlice(buffer: edgeSampleBuffer, offset: 0)
        }
        let extraIdx = slot - 1
        guard extraIdx >= 0, extraIdx < extraEdgeSlotCapacity, let buf = extraEdgeSampleBuffer else {
            throw RenderError.batchEncodingFailed
        }
        return EdgeBufferSlice(buffer: buf, offset: extraIdx * Self.edgeSampleSliceBytes)
    }

    func edgeSampleCountSlice(forSlot slot: Int) throws -> EdgeBufferSlice {
        if slot == 0 {
            return EdgeBufferSlice(buffer: edgeSampleCountBuffer, offset: 0)
        }
        let extraIdx = slot - 1
        guard extraIdx >= 0, extraIdx < extraEdgeSlotCapacity, let buf = extraEdgeSampleCountBuffer else {
            throw RenderError.batchEncodingFailed
        }
        return EdgeBufferSlice(buffer: buf, offset: extraIdx * Self.edgeSampleCountSliceBytes)
    }

    func edgePoseSlice(forSlot slot: Int) throws -> EdgeBufferSlice {
        if slot == 0 {
            return EdgeBufferSlice(buffer: edgePoseBuffer, offset: 0)
        }
        let extraIdx = slot - 1
        guard extraIdx >= 0, extraIdx < extraEdgeSlotCapacity, let buf = extraEdgePoseBuffer else {
            throw RenderError.batchEncodingFailed
        }
        return EdgeBufferSlice(buffer: buf, offset: extraIdx * Self.edgePoseSliceBytes)
    }

    func edgePolishStatsSlice(forSlot slot: Int) throws -> EdgeBufferSlice {
        if slot == 0 {
            return EdgeBufferSlice(buffer: edgePolishStatsBuffer, offset: 0)
        }
        let extraIdx = slot - 1
        guard extraIdx >= 0, extraIdx < extraEdgeSlotCapacity, let buf = extraEdgePolishStatsBuffer else {
            throw RenderError.batchEncodingFailed
        }
        return EdgeBufferSlice(buffer: buf, offset: extraIdx * Self.edgePolishStatsSliceBytes)
    }

    func edgeIrlsPartialSlice(forSlot slot: Int) throws -> EdgeBufferSlice {
        if slot == 0 {
            return EdgeBufferSlice(buffer: edgeIrlsPartialBuffer, offset: 0)
        }
        let extraIdx = slot - 1
        guard extraIdx >= 0, extraIdx < extraEdgeSlotCapacity, let buf = extraEdgeIrlsPartialBuffer else {
            throw RenderError.batchEncodingFailed
        }
        return EdgeBufferSlice(buffer: buf, offset: extraIdx * Self.edgeIrlsPartialSliceBytes)
    }

    /// Flush unreferenced textures from the CoreVideo Metal texture cache so ARKit
    /// pixel buffers are returned to their pool immediately after transient snapshots end.
    func flushTextureCache() {
        textureCacheLock.lock()
        defer { textureCacheLock.unlock() }
        if let cache = textureCache {
            CVMetalTextureCacheFlush(cache, 0)
            snapshotDiagnostics.cacheFlushCount += 1
        }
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

    /// Bind ARFrame's YCbCr planes + optional LiDAR Float32 depth to GPU textures.
    /// Uses `CVMetalTextureCache` zero-copy wrapping when buffers are IOSurface-backed
    /// with matching pixel formats (`420f` / `DepthFloat32`), and falls back to
    /// dimension-keyed reusable `MTLTexture` slots otherwise.
    ///
    /// - Important: Callers must keep the returned `GPUFrameSnapshot` alive until all GPU
    ///   command buffers referencing its textures have completed; releasing it earlier allows
    ///   pooled fallback slots or `CVPixelBufferPool` buffers to be recycled while still in-flight.
    func makeFrameSnapshot(
        rgbBuffer: CVPixelBuffer,
        depthBuffer: CVPixelBuffer,
        K: simd_float3x3,
        arkitWorldFromCam: simd_float4x4,
        timestamp: TimeInterval,
        includeDepth: Bool = true
    ) -> GPUFrameSnapshot? {
        let yW = CVPixelBufferGetWidthOfPlane(rgbBuffer, 0)
        let yH = CVPixelBufferGetHeightOfPlane(rgbBuffer, 0)
        let uvW = CVPixelBufferGetWidthOfPlane(rgbBuffer, 1)
        let uvH = CVPixelBufferGetHeightOfPlane(rgbBuffer, 1)
        let dW = CVPixelBufferGetWidth(depthBuffer)
        let dH = CVPixelBufferGetHeight(depthBuffer)
        guard yW > 0, yH > 0, uvW > 0, uvH > 0 else { return nil }
        if includeDepth {
            guard dW > 0, dH > 0 else { return nil }
        }

        let rgbZeroCopyEligible =
            CVPixelBufferGetPixelFormatType(rgbBuffer) == kCVPixelFormatType_420YpCbCr8BiPlanarFullRange
            && CVPixelBufferGetPlaneCount(rgbBuffer) == 2
            && CVPixelBufferGetIOSurface(rgbBuffer) != nil
        let depthZeroCopyEligible = includeDepth
            && CVPixelBufferGetPixelFormatType(depthBuffer) == kCVPixelFormatType_DepthFloat32
            && CVPixelBufferGetIOSurface(depthBuffer) != nil

        var retainedCVTextures: [CVMetalTexture] = []
        retainedCVTextures.reserveCapacity(includeDepth ? 3 : 2)
        var retainedSlots: [PooledTextureSlot] = []
        retainedSlots.reserveCapacity(includeDepth ? 3 : 2)

        textureCacheLock.lock()
        defer { textureCacheLock.unlock() }

        if let cache = textureCache {
            CVMetalTextureCacheFlush(cache, 0)
            snapshotDiagnostics.cacheFlushCount += 1
        }

        var addedZeroCopyBindings = 0
        var addedFallbackCopyCount = 0
        var addedFallbackCopyBytes = 0
        var addedDepthBindings = 0

        // 1. Bind RGB luma (plane 0) and chroma (plane 1).
        let yTex: MTLTexture
        let uvTex: MTLTexture
        if rgbZeroCopyEligible,
           let cache = textureCache,
           let wrappedRGB = wrapRGBPlanesZeroCopyLocked(
               cache: cache, rgbBuffer: rgbBuffer, yW: yW, yH: yH, uvW: uvW, uvH: uvH
           ) {
            yTex = wrappedRGB.yTex
            uvTex = wrappedRGB.uvTex
            retainedCVTextures.append(wrappedRGB.yCVTex)
            retainedCVTextures.append(wrappedRGB.uvCVTex)
            addedZeroCopyBindings += 2
        } else {
            guard let uploadedRGB = uploadRGBPlanesFallbackLocked(
                rgbBuffer: rgbBuffer, yW: yW, yH: yH, uvW: uvW, uvH: uvH
            ) else {
                return nil
            }
            yTex = uploadedRGB.ySlot.texture
            uvTex = uploadedRGB.uvSlot.texture
            retainedSlots.append(uploadedRGB.ySlot)
            retainedSlots.append(uploadedRGB.uvSlot)
            addedFallbackCopyCount += 2
            addedFallbackCopyBytes += uploadedRGB.copiedBytes
        }

        // 2. Optionally bind Float32 depth plane.
        var depthTex: MTLTexture? = nil
        if includeDepth {
            if depthZeroCopyEligible,
               let cache = textureCache,
               let wrappedDepth = wrapDepthPlaneZeroCopyLocked(
                   cache: cache, depthBuffer: depthBuffer, dW: dW, dH: dH
               ) {
                depthTex = wrappedDepth.depthTex
                retainedCVTextures.append(wrappedDepth.depthCVTex)
                addedZeroCopyBindings += 1
                addedDepthBindings += 1
            } else {
                guard let uploadedDepth = uploadDepthPlaneFallbackLocked(
                    depthBuffer: depthBuffer, dW: dW, dH: dH
                ) else {
                    return nil
                }
                depthTex = uploadedDepth.slot.texture
                retainedSlots.append(uploadedDepth.slot)
                addedFallbackCopyCount += 1
                addedFallbackCopyBytes += uploadedDepth.copiedBytes
                addedDepthBindings += 1
            }
        }

        snapshotDiagnostics.zeroCopyBindings += addedZeroCopyBindings
        snapshotDiagnostics.fallbackCopyCount += addedFallbackCopyCount
        snapshotDiagnostics.fallbackCopyBytes += addedFallbackCopyBytes
        snapshotDiagnostics.depthBindings += addedDepthBindings
        snapshotDiagnostics.totalSnapshots += 1

        return GPUFrameSnapshot(
            yTex: yTex,
            cbcrTex: uvTex,
            depthTex: depthTex,
            obsWidth: yW,
            obsHeight: yH,
            depthWidth: dW,
            depthHeight: dH,
            K: K,
            arkitWorldFromCam: arkitWorldFromCam,
            timestamp: timestamp,
            cvMetalTextures: retainedCVTextures,
            pooledTextureSlots: retainedSlots
        )
    }

    private func wrapPlaneZeroCopyLocked(
        cache: CVMetalTextureCache,
        pixelBuffer: CVPixelBuffer,
        pixelFormat: MTLPixelFormat,
        width: Int,
        height: Int,
        planeIndex: Int
    ) -> (cvTex: CVMetalTexture, mtlTex: MTLTexture)? {
        autoreleasepool {
            var cvTexture: CVMetalTexture?
            let status = CVMetalTextureCacheCreateTextureFromImage(
                kCFAllocatorDefault,
                cache,
                pixelBuffer,
                nil,
                pixelFormat,
                width,
                height,
                planeIndex,
                &cvTexture
            )
            guard status == kCVReturnSuccess,
                  let cvTex = cvTexture,
                  let mtlTex = CVMetalTextureGetTexture(cvTex) else {
                return nil
            }
            return (cvTex, mtlTex)
        }
    }

    private func wrapRGBPlanesZeroCopyLocked(
        cache: CVMetalTextureCache,
        rgbBuffer: CVPixelBuffer,
        yW: Int, yH: Int,
        uvW: Int, uvH: Int
    ) -> (yTex: MTLTexture, uvTex: MTLTexture, yCVTex: CVMetalTexture, uvCVTex: CVMetalTexture)? {
        guard let yWrapped = wrapPlaneZeroCopyLocked(
            cache: cache, pixelBuffer: rgbBuffer, pixelFormat: .r8Unorm,
            width: yW, height: yH, planeIndex: 0
        ),
              let uvWrapped = wrapPlaneZeroCopyLocked(
            cache: cache, pixelBuffer: rgbBuffer, pixelFormat: .rg8Unorm,
            width: uvW, height: uvH, planeIndex: 1
        ) else {
            return nil
        }
        return (yWrapped.mtlTex, uvWrapped.mtlTex, yWrapped.cvTex, uvWrapped.cvTex)
    }

    private func wrapDepthPlaneZeroCopyLocked(
        cache: CVMetalTextureCache,
        depthBuffer: CVPixelBuffer,
        dW: Int, dH: Int
    ) -> (depthTex: MTLTexture, depthCVTex: CVMetalTexture)? {
        guard let dWrapped = wrapPlaneZeroCopyLocked(
            cache: cache, pixelBuffer: depthBuffer, pixelFormat: .r32Float,
            width: dW, height: dH, planeIndex: 0
        ) else {
            return nil
        }
        return (dWrapped.mtlTex, dWrapped.cvTex)
    }

    private func acquireFallbackSlotLocked(
        in slots: inout [PooledTextureSlot],
        format: MTLPixelFormat,
        width: Int,
        height: Int
    ) -> PooledTextureSlot? {
        // Always check `isKnownUniquelyReferenced(&slots[i])` BEFORE any property read
        // on `slots[i]` so Debug (-Onone) temporary ARC retains cannot defeat pooling.
        var staleIndices: [Int] = []
        for i in slots.indices {
            if isKnownUniquelyReferenced(&slots[i]) {
                let tex = slots[i].texture
                if tex.pixelFormat == format,
                   tex.width == width,
                   tex.height == height {
                    return slots[i]
                }
                if tex.width != width || tex.height != height {
                    staleIndices.append(i)
                }
            }
        }
        // Evict any unreferenced slots with stale dimensions so resolution changes do not accumulate.
        for i in staleIndices.reversed() {
            slots.remove(at: i)
        }
        let desc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: format, width: width, height: height, mipmapped: false
        )
        desc.usage = [.shaderRead]
        guard let tex = device.makeTexture(descriptor: desc) else { return nil }
        snapshotDiagnostics.textureAllocations += 1
        let slot = PooledTextureSlot(texture: tex)
        slots.append(slot)
        return slot
    }

    private func uploadRGBPlanesFallbackLocked(
        rgbBuffer: CVPixelBuffer,
        yW: Int, yH: Int,
        uvW: Int, uvH: Int
    ) -> (ySlot: PooledTextureSlot, uvSlot: PooledTextureSlot, copiedBytes: Int)? {
        guard CVPixelBufferLockBaseAddress(rgbBuffer, .readOnly) == kCVReturnSuccess else {
            return nil
        }
        defer { CVPixelBufferUnlockBaseAddress(rgbBuffer, .readOnly) }
        guard let yBase = CVPixelBufferGetBaseAddressOfPlane(rgbBuffer, 0),
              let uvBase = CVPixelBufferGetBaseAddressOfPlane(rgbBuffer, 1) else {
            return nil
        }
        let yBytesPerRow = CVPixelBufferGetBytesPerRowOfPlane(rgbBuffer, 0)
        let uvBytesPerRow = CVPixelBufferGetBytesPerRowOfPlane(rgbBuffer, 1)
        guard yBytesPerRow >= yW, uvBytesPerRow >= uvW * 2 else {
            return nil
        }
        guard let ySlot = acquireFallbackSlotLocked(in: &fallbackYSlots, format: .r8Unorm, width: yW, height: yH),
              let uvSlot = acquireFallbackSlotLocked(in: &fallbackCbCrSlots, format: .rg8Unorm, width: uvW, height: uvH) else {
            return nil
        }

        ySlot.texture.replace(
            region: MTLRegionMake2D(0, 0, yW, yH), mipmapLevel: 0,
            withBytes: yBase, bytesPerRow: yBytesPerRow
        )
        uvSlot.texture.replace(
            region: MTLRegionMake2D(0, 0, uvW, uvH), mipmapLevel: 0,
            withBytes: uvBase, bytesPerRow: uvBytesPerRow
        )
        return (ySlot, uvSlot, yBytesPerRow * yH + uvBytesPerRow * uvH)
    }

    private func uploadDepthPlaneFallbackLocked(
        depthBuffer: CVPixelBuffer,
        dW: Int, dH: Int
    ) -> (slot: PooledTextureSlot, copiedBytes: Int)? {
        guard CVPixelBufferLockBaseAddress(depthBuffer, .readOnly) == kCVReturnSuccess else {
            return nil
        }
        defer { CVPixelBufferUnlockBaseAddress(depthBuffer, .readOnly) }
        guard let dBase = CVPixelBufferGetBaseAddress(depthBuffer) else {
            return nil
        }
        let dBytesPerRow = CVPixelBufferGetBytesPerRow(depthBuffer)
        guard dBytesPerRow >= dW * MemoryLayout<Float>.stride else {
            return nil
        }
        guard let depthSlot = acquireFallbackSlotLocked(
            in: &fallbackDepthSlots, format: .r32Float, width: dW, height: dH
        ) else {
            return nil
        }

        depthSlot.texture.replace(
            region: MTLRegionMake2D(0, 0, dW, dH), mipmapLevel: 0,
            withBytes: dBase, bytesPerRow: dBytesPerRow
        )
        return (depthSlot, dBytesPerRow * dH)
    }

    /// Dynamic far clip plane preventing clipping of large/multi-meter CAD meshes.
    static func dynamicZFar(poseZ: Float, meshRadius: Float) -> Float {
        let z = poseZ.isFinite ? max(poseZ, 0) : 0
        let r = meshRadius.isFinite ? max(meshRadius, 0) : 0
        return max(10.0, z + r * 2.5 + 1.0)
    }

    /// Dynamic far clip plane for 224x224 CAD template renders (prevents >6.89 m blackout).
    static func templateZFar(poseZ: Float, meshDiameter: Float) -> Float {
        let z = poseZ.isFinite ? max(poseZ, 0) : 0
        let d = meshDiameter.isFinite ? max(meshDiameter, 0) : 0
        return max(10.0, z + d + 2.0)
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
        guard let depthTex = frame.depthTex else {
            throw RenderError.batchEncodingFailed
        }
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
                zFar: Self.dynamicZFar(poseZ: pose.columns.3.z, meshRadius: mesh.radius)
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
                cEnc.setTexture(depthTex, index: 4)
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

    private func ensureStage0Atlas() throws -> Stage0Atlas {
        if let atlas = stage0Atlas {
            return atlas
        }
        let tileCols = Self.stage0AtlasTileCols
        let tileRows = max(Self.stage0AtlasTileCols, (maxBatch + tileCols - 1) / tileCols)
        let width = tileCols * size
        let height = tileRows * size
        func makeAtlasTex(format: MTLPixelFormat, usage: MTLTextureUsage) -> MTLTexture? {
            let d = MTLTextureDescriptor.texture2DDescriptor(
                pixelFormat: format, width: width, height: height, mipmapped: false
            )
            d.usage = usage
            d.storageMode = .private
            return device.makeTexture(descriptor: d)
        }
        guard let cTex = makeAtlasTex(format: .rgba32Float, usage: [.renderTarget, .shaderRead]),
              let xTex = makeAtlasTex(format: .rgba32Float, usage: [.renderTarget, .shaderRead]),
              let dTex = makeAtlasTex(format: .depth32Float, usage: [.renderTarget]) else {
            throw RenderError.batchEncodingFailed
        }
        let atlas = Stage0Atlas(color: cTex, xyz: xTex, depth: dTex, tileCols: tileCols, tileRows: tileRows)
        stage0Atlas = atlas
        return atlas
    }

    /// Stage 0 tiled batch render + render-only compute pack.
    /// Encodes all `posesCentered` into a lazily allocated 4x4 atlas inside one
    /// `MTLRenderCommandEncoder` (using per-tile viewport + scissor rect to prevent
    /// bleed) and packs only `renderBuf` in one `MTLComputeCommandEncoder` without
    /// binding any observed textures or `obsBatchBuffer`.
    func renderBatchCropsTiled(
        mesh: CADTrackingMesh,
        frame: GPUFrameSnapshot,
        posesCentered: [simd_float4x4],
        cropRatio: Float,
        zInvalidThreshold: Float,
        searchOnly: Bool = false,
        renderBuf: MTLBuffer,
        cmd: MTLCommandBuffer
    ) throws {
        let count = posesCentered.count
        guard (1...maxBatch).contains(count),
              !searchOnly || size == 160,
              count * MemoryLayout<SIMD4<Float>>.stride <= 4096 else {
            throw RenderError.batchEncodingFailed
        }
        let atlas = try ensureStage0Atlas()
        let invRadius: Float = 1.0 / max(mesh.radius, 1e-5)

        var poseTransAndInvRad: [SIMD4<Float>] = []
        poseTransAndInvRad.reserveCapacity(count)

        // Pass 1: Hardware rasterize all poses in the batch into one 4x4 tiled atlas.
        let rp = MTLRenderPassDescriptor()
        rp.colorAttachments[0].texture = atlas.color
        rp.colorAttachments[0].loadAction = .clear
        rp.colorAttachments[0].storeAction = .store
        rp.colorAttachments[0].clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 0)

        rp.colorAttachments[1].texture = atlas.xyz
        rp.colorAttachments[1].loadAction = .clear
        rp.colorAttachments[1].storeAction = .store
        rp.colorAttachments[1].clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 0)

        rp.depthAttachment.texture = atlas.depth
        rp.depthAttachment.loadAction = .clear
        rp.depthAttachment.storeAction = .dontCare
        rp.depthAttachment.clearDepth = 1.0

        guard let rEnc = cmd.makeRenderCommandEncoder(descriptor: rp) else {
            throw RenderError.batchEncodingFailed
        }
        rEnc.setRenderPipelineState(renderPipeline)
        rEnc.setDepthStencilState(depthStencilState)
        rEnc.setCullMode(.none)
        rEnc.setVertexBuffer(mesh.vertexBuffer, offset: 0, index: 0)
        for b in 0..<count {
            let pose = posesCentered[b]
            let crop = PoseMath.computeCropWindow(
                poseCentered: pose, K: frame.K, meshDiameter: mesh.diameter,
                cropRatio: cropRatio, outSize: size
            )
            let tileX = (b % atlas.tileCols) * size
            let tileY = (b / atlas.tileCols) * size
            rEnc.setViewport(MTLViewport(
                originX: Double(tileX), originY: Double(tileY),
                width: Double(size), height: Double(size),
                znear: 0.0, zfar: 1.0
            ))
            rEnc.setScissorRect(MTLScissorRect(x: tileX, y: tileY, width: size, height: size))
            var rUniforms = RenderUniforms(
                pose: pose,
                K: frame.K,
                cropBBox: crop.renderBBox,
                outSize: SIMD2<Float>(Float(size), Float(size)),
                zNear: 0.01,
                zFar: Self.dynamicZFar(poseZ: pose.columns.3.z, meshRadius: mesh.radius)
            )
            rEnc.setVertexBytes(&rUniforms, length: MemoryLayout<RenderUniforms>.stride, index: 1)
            rEnc.drawIndexedPrimitives(
                type: .triangle,
                indexCount: mesh.indexCount,
                indexType: .uint32,
                indexBuffer: mesh.indexBuffer,
                indexBufferOffset: 0
            )
            let t = SIMD3<Float>(pose.columns.3.x, pose.columns.3.y, pose.columns.3.z)
            poseTransAndInvRad.append(SIMD4<Float>(t.x, t.y, t.z, invRadius))
        }
        rEnc.endEncoding()

        // Pass 2: Pack only the 6 rendered channels from the tiled atlas into renderBuf.
        let tgSize = MTLSize(width: 16, height: 16, depth: 1)
        let packedSize = searchOnly ? 20 : size
        let tgCount = MTLSize(
            width: (packedSize + tgSize.width - 1) / tgSize.width,
            height: (packedSize + tgSize.height - 1) / tgSize.height,
            depth: count
        )
        var uniforms = TiledRenderPackUniforms(
            zInvalidThreshold: zInvalidThreshold,
            outSize: UInt32(size),
            batchCount: UInt32(count),
            tileCols: UInt32(atlas.tileCols),
            searchOnly: searchOnly ? 1 : 0
        )
        guard let cEnc = cmd.makeComputeCommandEncoder() else {
            throw RenderError.batchEncodingFailed
        }
        cEnc.setComputePipelineState(packRenderTiledPipeline)
        cEnc.setTexture(atlas.color, index: 0)
        cEnc.setTexture(atlas.xyz, index: 1)
        cEnc.setBuffer(renderBuf, offset: 0, index: 0)
        cEnc.setBytes(&uniforms, length: MemoryLayout<TiledRenderPackUniforms>.stride, index: 1)
        poseTransAndInvRad.withUnsafeBytes { raw in
            guard let baseAddress = raw.baseAddress else { return }
            cEnc.setBytes(baseAddress, length: raw.count, index: 2)
        }
        cEnc.dispatchThreadgroups(tgCount, threadsPerThreadgroup: tgSize)
        cEnc.endEncoding()

        lastStage0BatchPassCounts = Stage0PassCounts(renderEncoders: 1, computeEncoders: 1)
    }

    /// Synchronous Stage 0 tiled render-and-pack entry point.
    /// Packs only `renderBatchBuffer` in 2 GPU passes (1 render + 1 compute) and leaves
    /// `obsBatchBuffer` completely untouched.
    func renderAndPackRenderBatchTiled(
        mesh: CADTrackingMesh,
        frame: GPUFrameSnapshot,
        posesCentered: [simd_float4x4],
        cropRatio: Float,
        zInvalidThreshold: Float,
        searchOnly: Bool = false
    ) throws {
        let handle = try startRenderOnlyBatchTiled(
            mesh: mesh, frame: frame, posesCentered: posesCentered,
            cropRatio: cropRatio, zInvalidThreshold: zInvalidThreshold,
            bufferSet: .refine, slot: 0, searchOnly: searchOnly
        )
        try waitForPackBatch(handle)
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
            zFar: Self.templateZFar(poseZ: poseCentered.columns.3.z, meshDiameter: mesh.diameter)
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
