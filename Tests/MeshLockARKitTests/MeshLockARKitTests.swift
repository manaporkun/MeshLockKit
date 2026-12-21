import CoreVideo
import Foundation
import MeshLockARKit
import MeshLockKit
import simd
import XCTest

final class MeshLockARKitTests: XCTestCase {
    // MARK: - Helpers

    private func makeYCbCr420fBuffer(
        width: Int,
        height: Int,
        ioSurfaceBacked: Bool = false
    ) throws -> CVPixelBuffer {
        let attrs: CFDictionary? = ioSurfaceBacked ? ([
            kCVPixelBufferIOSurfacePropertiesKey: [:] as [CFString: Any],
            kCVPixelBufferMetalCompatibilityKey: true,
        ] as [CFString: Any] as CFDictionary) : nil
        var pb: CVPixelBuffer?
        let status = CVPixelBufferCreate(
            kCFAllocatorDefault,
            width,
            height,
            kCVPixelFormatType_420YpCbCr8BiPlanarFullRange,
            attrs,
            &pb
        )
        XCTAssertEqual(status, kCVReturnSuccess)
        let buffer = try XCTUnwrap(pb)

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

    private func makeDepthFloat32Buffer(
        width: Int,
        height: Int,
        ioSurfaceBacked: Bool = false
    ) throws -> CVPixelBuffer {
        let attrs: CFDictionary? = ioSurfaceBacked ? ([
            kCVPixelBufferIOSurfacePropertiesKey: [:] as [CFString: Any],
            kCVPixelBufferMetalCompatibilityKey: true,
        ] as [CFString: Any] as CFDictionary) : nil
        var pb: CVPixelBuffer?
        let status = CVPixelBufferCreate(
            kCFAllocatorDefault,
            width,
            height,
            kCVPixelFormatType_DepthFloat32,
            attrs,
            &pb
        )
        XCTAssertEqual(status, kCVReturnSuccess)
        let buffer = try XCTUnwrap(pb)

        XCTAssertEqual(CVPixelBufferLockBaseAddress(buffer, []), kCVReturnSuccess)
        defer { CVPixelBufferUnlockBaseAddress(buffer, []) }

        let base = try XCTUnwrap(CVPixelBufferGetBaseAddress(buffer))
        let rowBytes = CVPixelBufferGetBytesPerRow(buffer)
        for y in 0..<height {
            let row = base.advanced(by: y * rowBytes).assumingMemoryBound(to: Float.self)
            for x in 0..<width {
                row[x] = 0.45 + 0.005 * Float(x) + 0.003 * Float(y)
            }
        }

        return buffer
    }

    // MARK: - Tests

    func testDisplayOrientationRotation90CW() {
        XCTAssertEqual(MeshLockDisplayOrientation.landscapeRight.rotation90CW, 0)
        XCTAssertEqual(MeshLockDisplayOrientation.portrait.rotation90CW, 1)
        XCTAssertEqual(MeshLockDisplayOrientation.landscapeLeft.rotation90CW, 2)
        XCTAssertEqual(MeshLockDisplayOrientation.portraitUpsideDown.rotation90CW, 3)
        XCTAssertEqual(MeshLockDisplayOrientation.allCases.count, 4)
    }

    func testMissingSceneDepthHasDescription() throws {
        let description = try XCTUnwrap(MeshLockARKitError.missingSceneDepth.errorDescription)
        XCTAssertFalse(description.isEmpty)
    }

    func testTypedARKitErrorsHaveDistinctDescriptionsAndEquatable() throws {
        var allErrors: [MeshLockARKitError] = [
            .missingSceneDepth,
            .unsupportedLiDARHardware,
            .sceneDepthUnavailable,
            .bufferCopyFailed,
        ]
        allErrors.append(contentsOf: MeshLockARKitTrackingIssue.allCases.map { .trackingNotReady($0) })

        for error in allErrors {
            let description = try XCTUnwrap(error.errorDescription)
            XCTAssertFalse(description.isEmpty)
        }

        XCTAssertNotEqual(MeshLockARKitError.unsupportedLiDARHardware, .sceneDepthUnavailable)
        XCTAssertNotEqual(MeshLockARKitError.unsupportedLiDARHardware, .missingSceneDepth)
        XCTAssertNotEqual(MeshLockARKitError.sceneDepthUnavailable, .bufferCopyFailed)
        XCTAssertNotEqual(
            MeshLockARKitError.trackingNotReady(.initializing),
            MeshLockARKitError.trackingNotReady(.excessiveMotion)
        )
        XCTAssertEqual(
            MeshLockARKitError.trackingNotReady(.relocalizing),
            MeshLockARKitError.trackingNotReady(.relocalizing)
        )
    }

    func testCopyPixelBuffer420fPreservesFormatDimensionsBytesAndIndependence() throws {
        // Use a non-64-aligned width (34x26) to also exercise differing row-stride padding.
        let width = 34
        let height = 26
        let source = try makeYCbCr420fBuffer(width: width, height: height, ioSurfaceBacked: false)
        let copied = try MeshLockARKitBridge.copyPixelBuffer(source)

        XCTAssertNotEqual(ObjectIdentifier(copied), ObjectIdentifier(source))
        XCTAssertNotNil(CVPixelBufferGetIOSurface(copied), "Copied 420f buffer must be IOSurface-backed")
        XCTAssertEqual(
            CVPixelBufferGetPixelFormatType(copied),
            kCVPixelFormatType_420YpCbCr8BiPlanarFullRange
        )
        XCTAssertTrue(CVPixelBufferIsPlanar(copied))
        XCTAssertEqual(CVPixelBufferGetPlaneCount(copied), 2)
        XCTAssertEqual(CVPixelBufferGetWidth(copied), width)
        XCTAssertEqual(CVPixelBufferGetHeight(copied), height)
        XCTAssertEqual(CVPixelBufferGetWidthOfPlane(copied, 0), CVPixelBufferGetWidthOfPlane(source, 0))
        XCTAssertEqual(CVPixelBufferGetHeightOfPlane(copied, 0), CVPixelBufferGetHeightOfPlane(source, 0))
        XCTAssertEqual(CVPixelBufferGetWidthOfPlane(copied, 1), CVPixelBufferGetWidthOfPlane(source, 1))
        XCTAssertEqual(CVPixelBufferGetHeightOfPlane(copied, 1), CVPixelBufferGetHeightOfPlane(source, 1))

        // Mutate the source buffer after copying to confirm deep-copy independence.
        XCTAssertEqual(CVPixelBufferLockBaseAddress(source, []), kCVReturnSuccess)
        if let ySrc = CVPixelBufferGetBaseAddressOfPlane(source, 0) {
            memset(ySrc, 0, CVPixelBufferGetBytesPerRowOfPlane(source, 0) * height)
        }
        if let uvSrc = CVPixelBufferGetBaseAddressOfPlane(source, 1) {
            memset(
                uvSrc,
                0,
                CVPixelBufferGetBytesPerRowOfPlane(source, 1) * CVPixelBufferGetHeightOfPlane(source, 1)
            )
        }
        CVPixelBufferUnlockBaseAddress(source, [])

        XCTAssertEqual(CVPixelBufferLockBaseAddress(copied, .readOnly), kCVReturnSuccess)
        defer { CVPixelBufferUnlockBaseAddress(copied, .readOnly) }

        let yBase = try XCTUnwrap(CVPixelBufferGetBaseAddressOfPlane(copied, 0))
        let yRowBytes = CVPixelBufferGetBytesPerRowOfPlane(copied, 0)
        let yPtr = yBase.assumingMemoryBound(to: UInt8.self)
        for y in 0..<height {
            for x in 0..<width {
                XCTAssertEqual(yPtr[y * yRowBytes + x], UInt8((x * 3 + y * 5 + 17) & 0xFF))
            }
        }

        let uvW = CVPixelBufferGetWidthOfPlane(copied, 1)
        let uvH = CVPixelBufferGetHeightOfPlane(copied, 1)
        let uvBase = try XCTUnwrap(CVPixelBufferGetBaseAddressOfPlane(copied, 1))
        let uvRowBytes = CVPixelBufferGetBytesPerRowOfPlane(copied, 1)
        let uvPtr = uvBase.assumingMemoryBound(to: UInt8.self)
        for y in 0..<uvH {
            for x in 0..<uvW {
                XCTAssertEqual(uvPtr[y * uvRowBytes + x * 2], UInt8((64 + x * 7 + y * 3) & 0xFF))
                XCTAssertEqual(uvPtr[y * uvRowBytes + x * 2 + 1], UInt8((96 + x * 5 + y * 11) & 0xFF))
            }
        }
    }

    func testCopyPixelBufferDepthFloat32PreservesFormatDimensionsFloatsAndIndependence() throws {
        // Use a non-64-aligned width (29x19) to also exercise differing row-stride padding.
        let width = 29
        let height = 19
        let source = try makeDepthFloat32Buffer(width: width, height: height, ioSurfaceBacked: false)
        let copied = try MeshLockARKitBridge.copyPixelBuffer(source)

        XCTAssertNotEqual(ObjectIdentifier(copied), ObjectIdentifier(source))
        XCTAssertNotNil(CVPixelBufferGetIOSurface(copied), "Copied DepthFloat32 buffer must be IOSurface-backed")
        XCTAssertEqual(CVPixelBufferGetPixelFormatType(copied), kCVPixelFormatType_DepthFloat32)
        XCTAssertFalse(CVPixelBufferIsPlanar(copied))
        XCTAssertEqual(CVPixelBufferGetWidth(copied), width)
        XCTAssertEqual(CVPixelBufferGetHeight(copied), height)

        // Mutate the source buffer after copying to confirm deep-copy independence.
        XCTAssertEqual(CVPixelBufferLockBaseAddress(source, []), kCVReturnSuccess)
        if let srcBase = CVPixelBufferGetBaseAddress(source) {
            memset(srcBase, 0, CVPixelBufferGetBytesPerRow(source) * height)
        }
        CVPixelBufferUnlockBaseAddress(source, [])

        XCTAssertEqual(CVPixelBufferLockBaseAddress(copied, .readOnly), kCVReturnSuccess)
        defer { CVPixelBufferUnlockBaseAddress(copied, .readOnly) }

        let dstBase = try XCTUnwrap(CVPixelBufferGetBaseAddress(copied))
        let dstRowBytes = CVPixelBufferGetBytesPerRow(copied)
        for y in 0..<height {
            let row = dstBase.advanced(by: y * dstRowBytes).assumingMemoryBound(to: Float.self)
            for x in 0..<width {
                let expected: Float = 0.45 + 0.005 * Float(x) + 0.003 * Float(y)
                XCTAssertEqual(row[x], expected)
            }
        }
    }

    func testMakeInputFrameCopyBuffersDefaultAndOptOut() throws {
        let rgb = try makeYCbCr420fBuffer(width: 64, height: 48, ioSurfaceBacked: true)
        let depth = try makeDepthFloat32Buffer(width: 32, height: 24, ioSurfaceBacked: true)
        let intrinsics = simd_float3x3(rows: [SIMD3(500, 0, 32), SIMD3(0, 500, 24), SIMD3(0, 0, 1)])
        let pose = matrix_identity_float4x4

        let copiedFrame = try MeshLockARKitBridge.makeInputFrame(
            rgbBuffer: rgb,
            depthBuffer: depth,
            intrinsics: intrinsics,
            arkitWorldFromCam: pose,
            rotation90CW: MeshLockDisplayOrientation.portrait.rotation90CW,
            timestamp: 12.5
        )
        XCTAssertNotEqual(ObjectIdentifier(copiedFrame.rgbBuffer), ObjectIdentifier(rgb))
        XCTAssertNotEqual(ObjectIdentifier(copiedFrame.depthBuffer), ObjectIdentifier(depth))
        XCTAssertNotNil(CVPixelBufferGetIOSurface(copiedFrame.rgbBuffer))
        XCTAssertNotNil(CVPixelBufferGetIOSurface(copiedFrame.depthBuffer))
        XCTAssertEqual(copiedFrame.rotation90CW, 1)
        XCTAssertEqual(copiedFrame.timestamp, 12.5)
        XCTAssertEqual(
            copiedFrame.gravityUpInCvCam,
            PoseMath.gravityUpInOpenCVCam(arkitWorldFromCam: pose)
        )

        let zeroCopyFrame = try MeshLockARKitBridge.makeInputFrame(
            rgbBuffer: rgb,
            depthBuffer: depth,
            intrinsics: intrinsics,
            arkitWorldFromCam: pose,
            rotation90CW: MeshLockDisplayOrientation.landscapeRight.rotation90CW,
            timestamp: 13.0,
            copyBuffers: false
        )
        XCTAssertEqual(ObjectIdentifier(zeroCopyFrame.rgbBuffer), ObjectIdentifier(rgb))
        XCTAssertEqual(ObjectIdentifier(zeroCopyFrame.depthBuffer), ObjectIdentifier(depth))
        XCTAssertEqual(zeroCopyFrame.rotation90CW, 0)
        XCTAssertEqual(zeroCopyFrame.timestamp, 13.0)
    }

    func testDefaultCopyReleasesSourceCVPixelBufferPoolImmediately() throws {
        let pbAttrs: [CFString: Any] = [
            kCVPixelBufferPixelFormatTypeKey: kCVPixelFormatType_420YpCbCr8BiPlanarFullRange,
            kCVPixelBufferWidthKey: 64,
            kCVPixelBufferHeightKey: 48,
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
        let depth = try makeDepthFloat32Buffer(width: 32, height: 24, ioSurfaceBacked: true)

        func makeCopiedFrameFromPool() throws -> RGBDInputFrame {
            var pooledRGB: CVPixelBuffer?
            let status = CVPixelBufferPoolCreatePixelBufferWithAuxAttributes(
                kCFAllocatorDefault, pool, auxAttrs as CFDictionary, &pooledRGB
            )
            XCTAssertEqual(status, kCVReturnSuccess)
            let rgb = try XCTUnwrap(pooledRGB)
            return try MeshLockARKitBridge.makeInputFrame(
                rgbBuffer: rgb,
                depthBuffer: depth,
                intrinsics: matrix_identity_float3x3,
                arkitWorldFromCam: matrix_identity_float4x4,
                rotation90CW: 1,
                timestamp: 1.0
            )
        }

        // Hold the returned RGBDInputFrame across the next pool checkout.
        let retainedFrame = try makeCopiedFrameFromPool()

        var nextPooledRGB: CVPixelBuffer?
        let nextStatus = CVPixelBufferPoolCreatePixelBufferWithAuxAttributes(
            kCFAllocatorDefault, pool, auxAttrs as CFDictionary, &nextPooledRGB
        )
        XCTAssertEqual(
            nextStatus,
            kCVReturnSuccess,
            "Threshold-1 source CVPixelBufferPool must recycle immediately while copied RGBDInputFrame is still retained"
        )
        XCTAssertNotNil(nextPooledRGB)
        XCTAssertEqual(CVPixelBufferGetWidth(retainedFrame.rgbBuffer), 64)
    }

    func testBridgeMatchesPoseMath() {
        var arkitWorldFromCam = matrix_identity_float4x4
        arkitWorldFromCam.columns.0 = SIMD4<Float>(0.8, 0.1, -0.6, 0)
        arkitWorldFromCam.columns.1 = SIMD4<Float>(-0.1, 0.99, 0.05, 0)
        arkitWorldFromCam.columns.2 = SIMD4<Float>(0.6, 0.02, 0.8, 0)
        arkitWorldFromCam.columns.3 = SIMD4<Float>(0.3, 1.2, -0.7, 1)

        var cvCamFromCAD = matrix_identity_float4x4
        cvCamFromCAD.columns.0 = SIMD4<Float>(0, 1, 0, 0)
        cvCamFromCAD.columns.1 = SIMD4<Float>(0, 0, 1, 0)
        cvCamFromCAD.columns.2 = SIMD4<Float>(1, 0, 0, 0)
        cvCamFromCAD.columns.3 = SIMD4<Float>(0.1, -0.2, 0.5, 1)

        XCTAssertEqual(
            MeshLockARKitBridge.arkitWorldFromCAD(
                arkitWorldFromCam: arkitWorldFromCam,
                cvCamFromCAD: cvCamFromCAD
            ),
            PoseMath.arkitWorldFromCAD(
                arkitWorldFromCam: arkitWorldFromCam,
                cvCamFromCAD: cvCamFromCAD
            )
        )
        XCTAssertEqual(
            MeshLockARKitBridge.gravityUpInOpenCVCam(arkitWorldFromCam: arkitWorldFromCam),
            PoseMath.gravityUpInOpenCVCam(arkitWorldFromCam: arkitWorldFromCam)
        )
    }
}
