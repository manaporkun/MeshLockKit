import CoreVideo
import Foundation
import Metal
import simd
import XCTest
@testable import MeshLockKit

final class CVMetalTextureCacheTests: XCTestCase {

    // MARK: - Helpers

    private func makeYCbCrBuffer(
        width: Int,
        height: Int,
        pixelFormat: OSType = kCVPixelFormatType_420YpCbCr8BiPlanarFullRange,
        ioSurfaceBacked: Bool
    ) throws -> CVPixelBuffer {
        let attrs: CFDictionary? = ioSurfaceBacked ? ([
            kCVPixelBufferIOSurfacePropertiesKey: [:] as [CFString: Any],
            kCVPixelBufferMetalCompatibilityKey: true,
        ] as [CFString: Any] as CFDictionary) : nil
        var pb: CVPixelBuffer?
        let status = CVPixelBufferCreate(
            kCFAllocatorDefault, width, height, pixelFormat, attrs, &pb
        )
        XCTAssertEqual(status, kCVReturnSuccess)
        let buffer = try XCTUnwrap(pb)
        XCTAssertEqual(CVPixelBufferGetIOSurface(buffer) != nil, ioSurfaceBacked)

        XCTAssertEqual(CVPixelBufferLockBaseAddress(buffer, []), kCVReturnSuccess)
        defer { CVPixelBufferUnlockBaseAddress(buffer, []) }

        let yBase = try XCTUnwrap(CVPixelBufferGetBaseAddressOfPlane(buffer, 0))
        let yRowBytes = CVPixelBufferGetBytesPerRowOfPlane(buffer, 0)
        let yPtr = yBase.assumingMemoryBound(to: UInt8.self)
        for y in 0..<height {
            for x in 0..<width {
                yPtr[y * yRowBytes + x] = UInt8((x * 3 + y * 5 + 17) & 0xFF)
            }
        }

        let uvW = CVPixelBufferGetWidthOfPlane(buffer, 1)
        let uvH = CVPixelBufferGetHeightOfPlane(buffer, 1)
        let uvBase = try XCTUnwrap(CVPixelBufferGetBaseAddressOfPlane(buffer, 1))
        let uvRowBytes = CVPixelBufferGetBytesPerRowOfPlane(buffer, 1)
        let uvPtr = uvBase.assumingMemoryBound(to: UInt8.self)
        for y in 0..<uvH {
            for x in 0..<uvW {
                uvPtr[y * uvRowBytes + x * 2] = UInt8((64 + x * 7 + y * 3) & 0xFF)
                uvPtr[y * uvRowBytes + x * 2 + 1] = UInt8((96 + x * 5 + y * 11) & 0xFF)
            }
        }
        return buffer
    }

    private func makeDepthBuffer(
        width: Int,
        height: Int,
        pixelFormat: OSType = kCVPixelFormatType_DepthFloat32,
        ioSurfaceBacked: Bool,
        constantValue: Float? = nil
    ) throws -> CVPixelBuffer {
        let attrs: CFDictionary? = ioSurfaceBacked ? ([
            kCVPixelBufferIOSurfacePropertiesKey: [:] as [CFString: Any],
            kCVPixelBufferMetalCompatibilityKey: true,
        ] as [CFString: Any] as CFDictionary) : nil
        var pb: CVPixelBuffer?
        let status = CVPixelBufferCreate(
            kCFAllocatorDefault, width, height, pixelFormat, attrs, &pb
        )
        XCTAssertEqual(status, kCVReturnSuccess)
        let buffer = try XCTUnwrap(pb)
        XCTAssertEqual(CVPixelBufferGetIOSurface(buffer) != nil, ioSurfaceBacked)

        XCTAssertEqual(CVPixelBufferLockBaseAddress(buffer, []), kCVReturnSuccess)
        defer { CVPixelBufferUnlockBaseAddress(buffer, []) }

        let base = try XCTUnwrap(CVPixelBufferGetBaseAddress(buffer))
        let stride = CVPixelBufferGetBytesPerRow(buffer) / MemoryLayout<Float>.stride
        let ptr = base.assumingMemoryBound(to: Float.self)
        for y in 0..<height {
            for x in 0..<width {
                ptr[y * stride + x] = constantValue ?? (0.45 + 0.0005 * Float(x) + 0.0003 * Float(y))
            }
        }
        return buffer
    }

    private func makeSyntheticMesh(device: MTLDevice) throws -> CADTrackingMesh {
        let vertices: [SIMD3<Float>] = [
            SIMD3(-0.08, -0.06, 0.50),
            SIMD3(0.08, -0.06, 0.50),
            SIMD3(0.00, 0.08, 0.52),
        ]
        let normals = Array(repeating: SIMD3<Float>(0, 0, -1), count: 3)
        let colors: [SIMD3<Float>] = [
            SIMD3(0.8, 0.2, 0.1),
            SIMD3(0.1, 0.8, 0.2),
            SIMD3(0.1, 0.2, 0.8),
        ]
        return try CADTrackingMesh(
            vertices: vertices,
            normals: normals,
            colors: colors,
            indices: [0, 1, 2],
            device: device
        )
    }

    private func sampleDINOv2(renderer: MetalCropRenderer, frame: GPUFrameSnapshot) -> [Float] {
        var rgb = [Float](repeating: 0, count: 3 * 224 * 224)
        rgb.withUnsafeMutableBytes { raw in
            guard let ptr = raw.baseAddress else { return }
            let ok = renderer.sampleFrameForDINOv2(frame: frame, rotation90CW: 0, rgbDst: ptr)
            XCTAssertTrue(ok)
        }
        return rgb
    }

    // MARK: - Tests

    func testIOSurfaceZeroCopyBindingAndZeroPerFrameAllocations() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Metal unavailable") }
        let renderer = try MetalCropRenderer(device: device, size: 160, maxBatch: 1)
        XCTAssertTrue(renderer.hasTextureCache)

        let rgb = try makeYCbCrBuffer(width: 1920, height: 1440, ioSurfaceBacked: true)
        let depth = try makeDepthBuffer(width: 256, height: 192, ioSurfaceBacked: true)
        let k = simd_float3x3(rows: [SIMD3(1400, 0, 960), SIMD3(0, 1400, 720), SIMD3(0, 0, 1)])

        renderer.resetSnapshotDiagnosticsForTesting()
        let iterations = 10
        for i in 0..<iterations {
            let snapshot = try XCTUnwrap(renderer.makeFrameSnapshot(
                rgbBuffer: rgb,
                depthBuffer: depth,
                K: k,
                arkitWorldFromCam: matrix_identity_float4x4,
                timestamp: TimeInterval(i)
            ))
            XCTAssertEqual(snapshot.yTex.pixelFormat, .r8Unorm)
            XCTAssertEqual(snapshot.cbcrTex.pixelFormat, .rg8Unorm)
            XCTAssertEqual(snapshot.depthTex?.pixelFormat, .r32Float)
            XCTAssertEqual(snapshot.obsWidth, 1920)
            XCTAssertEqual(snapshot.obsHeight, 1440)
            XCTAssertEqual(snapshot.depthWidth, 256)
            XCTAssertEqual(snapshot.depthHeight, 192)
            XCTAssertNotNil(snapshot.yTex.iosurface)
            XCTAssertNotNil(snapshot.cbcrTex.iosurface)
            XCTAssertNotNil(snapshot.depthTex?.iosurface)
            renderer.flushTextureCache()
        }

        let diag = renderer.snapshotDiagnosticsForTesting
        XCTAssertEqual(diag.totalSnapshots, iterations)
        XCTAssertEqual(diag.textureAllocations, 0, "IOSurface frames must incur zero device.makeTexture allocations")
        XCTAssertEqual(diag.fallbackCopyCount, 0, "IOSurface frames must incur zero replace() copies")
        XCTAssertEqual(diag.fallbackCopyBytes, 0, "IOSurface frames must copy zero bytes")
        XCTAssertEqual(diag.zeroCopyBindings, iterations * 3)
        XCTAssertEqual(diag.depthBindings, iterations)
    }

    func testIncludeDepthFalseSkipsDepthBindingAndGuardsGPUDepthConsumers() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Metal unavailable") }
        let renderer = try MetalCropRenderer(device: device, size: 160, maxBatch: 1)
        let rgb = try makeYCbCrBuffer(width: 640, height: 480, ioSurfaceBacked: true)
        let depth = try makeDepthBuffer(width: 256, height: 192, ioSurfaceBacked: true)
        let k = simd_float3x3(rows: [SIMD3(500, 0, 320), SIMD3(0, 500, 240), SIMD3(0, 0, 1)])

        renderer.resetSnapshotDiagnosticsForTesting()
        let rgbOnlySnapshot = try XCTUnwrap(renderer.makeFrameSnapshot(
            rgbBuffer: rgb,
            depthBuffer: depth,
            K: k,
            arkitWorldFromCam: matrix_identity_float4x4,
            timestamp: 0,
            includeDepth: false
        ))
        XCTAssertNil(rgbOnlySnapshot.depthTex)
        let diag = renderer.snapshotDiagnosticsForTesting
        XCTAssertEqual(diag.textureAllocations, 0)
        XCTAssertEqual(diag.fallbackCopyCount, 0)
        XCTAssertEqual(diag.zeroCopyBindings, 2)
        XCTAssertEqual(diag.depthBindings, 0)

        let fullSnapshot = try XCTUnwrap(renderer.makeFrameSnapshot(
            rgbBuffer: rgb,
            depthBuffer: depth,
            K: k,
            arkitWorldFromCam: matrix_identity_float4x4,
            timestamp: 0,
            includeDepth: true
        ))
        XCTAssertNotNil(fullSnapshot.depthTex)

        let rgbOnlyDino = sampleDINOv2(renderer: renderer, frame: rgbOnlySnapshot)
        let fullDino = sampleDINOv2(renderer: renderer, frame: fullSnapshot)
        XCTAssertEqual(rgbOnlyDino, fullDino)

        // All GPU depth-requiring calls must cleanly reject a snapshot with depthTex == nil.
        let mesh = try makeSyntheticMesh(device: device)
        let pose = PoseMath.centeredPose(fromOriginal: matrix_identity_float4x4, modelCenter: mesh.modelCenter)
        XCTAssertThrowsError(try renderer.renderAndPackBatch(
            mesh: mesh, frame: rgbOnlySnapshot, posesCentered: [pose], cropRatio: 1.1, zInvalidThreshold: 0.1
        ))
        XCTAssertThrowsError(try renderer.rerankPackedBatch(
            mesh: mesh, frame: rgbOnlySnapshot, posesCentered: [pose][...]
        ))
        XCTAssertThrowsError(try renderer.edgePolishScores(
            frame: rgbOnlySnapshot, basePoseCentered: pose, posesCentered: [pose],
            sampleCount: 16, sigma: 1.0, halfPixelNative: 1.0
        ))
        XCTAssertThrowsError(try renderer.edgeIrlsSystem(
            frame: rgbOnlySnapshot, poseCentered: pose, referencePose: pose,
            sampleCount: 16, sigma: 1.0, halfPixelNative: 1.0,
            radiusPx: 4.0, stepPx: 1.0, gridCount: 9,
            residualScalePx: 2.0, ambiguityGuardPx: 3.0
        ))
        if renderer.supportsTranslationSearch() {
            XCTAssertThrowsError(try renderer.searchTranslations(
                frame: rgbOnlySnapshot, seed: SIMD3(0, 0, 0.5), radius: mesh.radius, count: 1
            ))
        }

        // Even with includeDepth: false, MeshLockAligner.withOptionalSnapshot must preserve validateSensorBuffers().
        let aligner = try MeshLockAligner()
        let emptyDepth = try makeDepthBuffer(width: 64, height: 48, ioSurfaceBacked: true, constantValue: 0)
        let invalidFrame = RGBDInputFrame(
            rgbBuffer: rgb,
            depthBuffer: emptyDepth,
            intrinsics: k,
            gravityUpInCvCam: SIMD3(0, -1, 0),
            rotation90CW: 0,
            timestamp: 0
        )
        XCTAssertThrowsError(try aligner.withOptionalSnapshot(
            frame: invalidFrame, renderer: renderer, includeDepth: false
        ) { _ in 1.0 }) { error in
            XCTAssertEqual(error as? LiDARInputError, .insufficientDepth)
        }
    }

    func testNonIOSurfaceFallbackPoolsTexturesEvictsStaleAndMatchesIOSurfaceOutputs() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Metal unavailable") }
        let renderer = try MetalCropRenderer(device: device, size: 160, maxBatch: 1)
        let k = simd_float3x3(rows: [SIMD3(500, 0, 320), SIMD3(0, 500, 240), SIMD3(0, 0, 1)])

        let ioRgb = try makeYCbCrBuffer(width: 640, height: 480, ioSurfaceBacked: true)
        let ioDepth = try makeDepthBuffer(width: 256, height: 192, ioSurfaceBacked: true)
        let cpuRgb = try makeYCbCrBuffer(width: 640, height: 480, ioSurfaceBacked: false)
        let cpuDepth = try makeDepthBuffer(width: 256, height: 192, ioSurfaceBacked: false)

        // 1. Verify fallback texture slot reuse across sequential snapshots in BOTH Debug (-Onone) and Release.
        renderer.resetSnapshotDiagnosticsForTesting()
        func captureSlotIDs(
            rgb: CVPixelBuffer,
            depth: CVPixelBuffer,
            timestamp: TimeInterval
        ) throws -> (ObjectIdentifier, ObjectIdentifier, ObjectIdentifier) {
            let snap = try XCTUnwrap(renderer.makeFrameSnapshot(
                rgbBuffer: rgb, depthBuffer: depth, K: k,
                arkitWorldFromCam: matrix_identity_float4x4, timestamp: timestamp
            ))
            return (
                ObjectIdentifier(snap.yTex as AnyObject),
                ObjectIdentifier(snap.cbcrTex as AnyObject),
                ObjectIdentifier(try XCTUnwrap(snap.depthTex) as AnyObject)
            )
        }

        let firstIDs = try captureSlotIDs(rgb: cpuRgb, depth: cpuDepth, timestamp: 1)
        let afterFirst = renderer.snapshotDiagnosticsForTesting
        XCTAssertEqual(afterFirst.textureAllocations, 3)
        XCTAssertEqual(afterFirst.fallbackCopyCount, 3)
        XCTAssertEqual(afterFirst.zeroCopyBindings, 0)

        let secondIDs = try captureSlotIDs(rgb: cpuRgb, depth: cpuDepth, timestamp: 2)
        XCTAssertEqual(secondIDs.0, firstIDs.0, "Fallback Y slot must be reused in Debug and Release")
        XCTAssertEqual(secondIDs.1, firstIDs.1, "Fallback CbCr slot must be reused in Debug and Release")
        XCTAssertEqual(secondIDs.2, firstIDs.2, "Fallback depth slot must be reused in Debug and Release")
        let afterSecond = renderer.snapshotDiagnosticsForTesting
        XCTAssertEqual(afterSecond.textureAllocations, 3, "Pooled fallback textures must be reused with zero new allocations")

        // 2. Verify simultaneous snapshots (as in alignMultiView) do not alias fallback slots.
        do {
            let snapA = try XCTUnwrap(renderer.makeFrameSnapshot(
                rgbBuffer: cpuRgb, depthBuffer: cpuDepth, K: k,
                arkitWorldFromCam: matrix_identity_float4x4, timestamp: 3
            ))
            let snapB = try XCTUnwrap(renderer.makeFrameSnapshot(
                rgbBuffer: cpuRgb, depthBuffer: cpuDepth, K: k,
                arkitWorldFromCam: matrix_identity_float4x4, timestamp: 4
            ))
            XCTAssertNotEqual(ObjectIdentifier(snapA.yTex as AnyObject), ObjectIdentifier(snapB.yTex as AnyObject))
            XCTAssertNotEqual(ObjectIdentifier(snapA.cbcrTex as AnyObject), ObjectIdentifier(snapB.cbcrTex as AnyObject))
            XCTAssertNotEqual(
                ObjectIdentifier(try XCTUnwrap(snapA.depthTex) as AnyObject),
                ObjectIdentifier(try XCTUnwrap(snapB.depthTex) as AnyObject)
            )
        }

        // 3. Verify stale-dimension eviction and pooling at a new resolution in Debug (-Onone) and Release.
        let smallRgb = try makeYCbCrBuffer(width: 320, height: 240, ioSurfaceBacked: false)
        let smallDepth = try makeDepthBuffer(width: 128, height: 96, ioSurfaceBacked: false)
        let smallIDs1 = try captureSlotIDs(rgb: smallRgb, depth: smallDepth, timestamp: 5)
        let allocsAfterResize = renderer.snapshotDiagnosticsForTesting.textureAllocations
        let smallIDs2 = try captureSlotIDs(rgb: smallRgb, depth: smallDepth, timestamp: 6)
        XCTAssertEqual(smallIDs2.0, smallIDs1.0)
        XCTAssertEqual(smallIDs2.1, smallIDs1.1)
        XCTAssertEqual(smallIDs2.2, smallIDs1.2)
        XCTAssertEqual(renderer.snapshotDiagnosticsForTesting.textureAllocations, allocsAfterResize)

        // 4. Verify bit-exact DINOv2 and renderAndPackBatch parity between IOSurface zero-copy and fallback paths.
        let ioSnap = try XCTUnwrap(renderer.makeFrameSnapshot(
            rgbBuffer: ioRgb, depthBuffer: ioDepth, K: k,
            arkitWorldFromCam: matrix_identity_float4x4, timestamp: 7
        ))
        let cpuSnap = try XCTUnwrap(renderer.makeFrameSnapshot(
            rgbBuffer: cpuRgb, depthBuffer: cpuDepth, K: k,
            arkitWorldFromCam: matrix_identity_float4x4, timestamp: 7
        ))

        let ioDino = sampleDINOv2(renderer: renderer, frame: ioSnap)
        let cpuDino = sampleDINOv2(renderer: renderer, frame: cpuSnap)
        XCTAssertEqual(ioDino, cpuDino)

        let mesh = try makeSyntheticMesh(device: device)
        let pose = PoseMath.centeredPose(fromOriginal: matrix_identity_float4x4, modelCenter: mesh.modelCenter)
        let floatCount = 6 * 160 * 160

        try renderer.renderAndPackBatch(
            mesh: mesh, frame: ioSnap, posesCentered: [pose], cropRatio: 1.1, zInvalidThreshold: 0.1
        )
        let ioRender = Array(UnsafeBufferPointer(
            start: renderer.renderBatchBuffer.contents().assumingMemoryBound(to: Float.self),
            count: floatCount
        ))
        let ioObs = Array(UnsafeBufferPointer(
            start: renderer.obsBatchBuffer.contents().assumingMemoryBound(to: Float.self),
            count: floatCount
        ))

        try renderer.renderAndPackBatch(
            mesh: mesh, frame: cpuSnap, posesCentered: [pose], cropRatio: 1.1, zInvalidThreshold: 0.1
        )
        let cpuRender = Array(UnsafeBufferPointer(
            start: renderer.renderBatchBuffer.contents().assumingMemoryBound(to: Float.self),
            count: floatCount
        ))
        let cpuObs = Array(UnsafeBufferPointer(
            start: renderer.obsBatchBuffer.contents().assumingMemoryBound(to: Float.self),
            count: floatCount
        ))

        XCTAssertEqual(ioRender, cpuRender)
        XCTAssertEqual(ioObs, cpuObs)
    }

    func testPixelFormatMismatchFallsBackCleanlyWithoutZeroCopy() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Metal unavailable") }
        let renderer = try MetalCropRenderer(device: device, size: 160, maxBatch: 1)
        let k = simd_float3x3(rows: [SIMD3(300, 0, 160), SIMD3(0, 300, 120), SIMD3(0, 0, 1)])

        // IOSurface-backed video-range 420v RGB + OneComponent32Float depth must NOT use zero-copy cache.
        let videoRangeRgb = try makeYCbCrBuffer(
            width: 320, height: 240,
            pixelFormat: kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange,
            ioSurfaceBacked: true
        )
        let genericFloatDepth = try makeDepthBuffer(
            width: 64, height: 48,
            pixelFormat: kCVPixelFormatType_OneComponent32Float,
            ioSurfaceBacked: true
        )

        renderer.resetSnapshotDiagnosticsForTesting()
        let snap = try XCTUnwrap(renderer.makeFrameSnapshot(
            rgbBuffer: videoRangeRgb,
            depthBuffer: genericFloatDepth,
            K: k,
            arkitWorldFromCam: matrix_identity_float4x4,
            timestamp: 0,
            includeDepth: true
        ))
        XCTAssertNotNil(snap.depthTex)
        let diag = renderer.snapshotDiagnosticsForTesting
        XCTAssertEqual(diag.zeroCopyBindings, 0, "Non-420f / non-DepthFloat32 buffers must not bind zero-copy")
        XCTAssertEqual(diag.fallbackCopyCount, 3)
        XCTAssertEqual(diag.depthBindings, 1)
    }

    func testScopedSnapshotHelpersRecycleCVPixelBufferPoolWithoutCallerAutoreleasepool() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Metal unavailable") }
        let aligner = try MeshLockAligner()
        let renderer = try MetalCropRenderer(device: device, size: 160, maxBatch: 1)
        let depth = try makeDepthBuffer(width: 64, height: 48, ioSurfaceBacked: true, constantValue: 0.5)
        let k = simd_float3x3(rows: [SIMD3(300, 0, 160), SIMD3(0, 300, 120), SIMD3(0, 0, 1)])

        let pbAttrs: [CFString: Any] = [
            kCVPixelBufferPixelFormatTypeKey: kCVPixelFormatType_420YpCbCr8BiPlanarFullRange,
            kCVPixelBufferWidthKey: 320,
            kCVPixelBufferHeightKey: 240,
            kCVPixelBufferIOSurfacePropertiesKey: [:] as [CFString: Any],
            kCVPixelBufferMetalCompatibilityKey: true,
        ]
        var poolOut: CVPixelBufferPool?
        XCTAssertEqual(
            CVPixelBufferPoolCreate(kCFAllocatorDefault, nil, pbAttrs as CFDictionary, &poolOut),
            kCVReturnSuccess
        )
        let pool = try XCTUnwrap(poolOut)
        let auxAttrs: [CFString: Any] = [kCVPixelBufferPoolAllocationThresholdKey: 1]

        func checkoutBufferFromPool() throws -> CVPixelBuffer {
            var pb: CVPixelBuffer?
            let status = CVPixelBufferPoolCreatePixelBufferWithAuxAttributes(
                kCFAllocatorDefault, pool, auxAttrs as CFDictionary, &pb
            )
            XCTAssertEqual(
                status, kCVReturnSuccess,
                "Expected threshold-1 CVPixelBufferPool buffer to be recycled without caller autoreleasepool"
            )
            return try XCTUnwrap(pb)
        }

        func assertPoolExhausted() {
            var pb: CVPixelBuffer?
            let status = CVPixelBufferPoolCreatePixelBufferWithAuxAttributes(
                kCFAllocatorDefault, pool, auxAttrs as CFDictionary, &pb
            )
            XCTAssertEqual(
                status, kCVReturnWouldExceedAllocationThreshold,
                "Snapshot must retain CVMetalTexture backing for the duration of the scoped closure"
            )
        }

        // Run all scoped calls inside one background GCD dispatch block WITHOUT any test-side
        // autoreleasepool or manual renderer.flushTextureCache() call.
        let bgQueue = DispatchQueue(label: "MeshLockKitTests.CVMetalTextureCache.PoolRecycle")
        var caughtError: Error?
        bgQueue.sync {
            do {
                renderer.resetSnapshotDiagnosticsForTesting()

                // 1. withRequiredSnapshot (includeDepth: true)
                let reqResult: Int = try {
                    let frame = RGBDInputFrame(
                        rgbBuffer: try checkoutBufferFromPool(),
                        depthBuffer: depth,
                        intrinsics: k,
                        gravityUpInCvCam: SIMD3(0, -1, 0),
                        rotation90CW: 0,
                        timestamp: 1
                    )
                    return try aligner.withRequiredSnapshot(
                        frame: frame, renderer: renderer, includeDepth: true
                    ) { snapshot in
                        XCTAssertNotNil(snapshot.yTex.iosurface)
                        XCTAssertNotNil(snapshot.depthTex?.iosurface)
                        assertPoolExhausted()
                        return 42
                    }
                }()
                XCTAssertEqual(reqResult, 42)

                // 2. Immediately reuse the threshold-1 pool in withOptionalSnapshot (includeDepth: false)
                let optResult: Int? = try {
                    let frame = RGBDInputFrame(
                        rgbBuffer: try checkoutBufferFromPool(),
                        depthBuffer: depth,
                        intrinsics: k,
                        gravityUpInCvCam: SIMD3(0, -1, 0),
                        rotation90CW: 0,
                        timestamp: 2
                    )
                    return try aligner.withOptionalSnapshot(
                        frame: frame, renderer: renderer, includeDepth: false
                    ) { snapshot in
                        XCTAssertNotNil(snapshot.yTex.iosurface)
                        XCTAssertNil(snapshot.depthTex)
                        assertPoolExhausted()
                        return 99
                    }
                }()
                XCTAssertEqual(optResult, 99)

                // 3. Immediately verify the pool buffer is recycled again after withOptionalSnapshot exits.
                _ = try checkoutBufferFromPool()

                let diag = renderer.snapshotDiagnosticsForTesting
                XCTAssertEqual(diag.totalSnapshots, 2)
                XCTAssertEqual(diag.textureAllocations, 0)
                XCTAssertEqual(diag.fallbackCopyCount, 0)
                XCTAssertEqual(diag.zeroCopyBindings, 5) // 3 (RGB+depth) + 2 (RGB only)
                XCTAssertEqual(diag.depthBindings, 1)
                XCTAssertGreaterThanOrEqual(diag.cacheFlushCount, 2)
            } catch {
                caughtError = error
            }
        }
        if let caughtError {
            throw caughtError
        }
    }
}
