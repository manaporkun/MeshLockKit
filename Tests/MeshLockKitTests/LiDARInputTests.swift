import simd
import CoreVideo
import Foundation
import XCTest
@testable import MeshLockKit

final class LiDARInputTests: XCTestCase {

    // MARK: - Helpers

    private func makeDepthBuffer(width: Int, height: Int, fillValue: Float) throws -> CVPixelBuffer {
        var buffer: CVPixelBuffer?
        let status = CVPixelBufferCreate(
            kCFAllocatorDefault, width, height,
            kCVPixelFormatType_DepthFloat32, nil, &buffer
        )
        XCTAssertEqual(status, kCVReturnSuccess)
        let pb = try XCTUnwrap(buffer)
        CVPixelBufferLockBaseAddress(pb, [])
        defer { CVPixelBufferUnlockBaseAddress(pb, []) }
        let base = try XCTUnwrap(CVPixelBufferGetBaseAddress(pb))
        let stride = CVPixelBufferGetBytesPerRow(pb) / MemoryLayout<Float>.stride
        let ptr = base.assumingMemoryBound(to: Float.self)
        for v in 0..<height {
            for u in 0..<width {
                ptr[v * stride + u] = fillValue
            }
        }
        return pb
    }

    private func frame(depth: CVPixelBuffer, format: OSType = kCVPixelFormatType_420YpCbCr8BiPlanarFullRange) throws -> RGBDInputFrame {
        var rgb: CVPixelBuffer?
        XCTAssertEqual(CVPixelBufferCreate(nil, 64, 48, format, nil, &rgb), kCVReturnSuccess)
        return RGBDInputFrame(rgbBuffer: try XCTUnwrap(rgb), depthBuffer: depth,
                              intrinsics: matrix_identity_float3x3, gravityUpInCvCam: [0, -1, 0],
                              rotation90CW: 0, timestamp: 0)
    }

    func testDetectionRequiresAFinitePeakAfterZoom() {
        let config = MeshLockConfig()
        XCTAssertFalse(config.meshDecimationEnabled)
        XCTAssertFalse(config.acceptsDetection(peak: 0.235))
        XCTAssertTrue(config.acceptsDetection(peak: 0.253))
        XCTAssertFalse(config.acceptsDetection(peak: .nan))
        XCTAssertFalse(config.acceptsDetection(peak: .infinity))
        XCTAssertTrue(MeshLockConfig(minimumDetectionScore: 0.2).acceptsDetection(peak: 0.2))
        XCTAssertTrue(MeshLockConfig(meshDecimationEnabled: true).meshDecimationEnabled)
    }

    func testNativeLiDAR() throws {
        let input = try frame(depth: makeDepthBuffer(width: 256, height: 192, fillValue: 0.62))
        XCTAssertNoThrow(try input.validateSensorBuffers())
    }

    func testInvalidMeasurements() throws {
        for value: Float in [0, -1, .nan, .infinity, 4] {
            let input = try frame(depth: makeDepthBuffer(width: 256, height: 192, fillValue: value))
            XCTAssertThrowsError(try input.validateSensorBuffers()) {
                XCTAssertEqual($0 as? LiDARInputError, .insufficientDepth)
            }
        }
    }

    func testCoverageMustExceedQuarterEvenWithPaddedRows() throws {
        let depth = try makeDepthBuffer(width: 7, height: 4, fillValue: 0)
        let input = try frame(depth: depth)
        func fillRow(_ y: Int) throws {
            CVPixelBufferLockBaseAddress(depth, [])
            defer { CVPixelBufferUnlockBaseAddress(depth, []) }
            let base = try XCTUnwrap(CVPixelBufferGetBaseAddress(depth))
            let row = base.advanced(by: y * CVPixelBufferGetBytesPerRow(depth)).assumingMemoryBound(to: Float.self)
            for x in 0..<7 { row[x] = 0.5 }
        }
        try fillRow(3)
        XCTAssertThrowsError(try input.validateSensorBuffers())
        try fillRow(2)
        XCTAssertNoThrow(try input.validateSensorBuffers())
    }

    func testRejectsWrongSensorFormats() throws {
        let depth = try makeDepthBuffer(width: 256, height: 192, fillValue: 1)
        let bgra = try frame(depth: depth, format: kCVPixelFormatType_32BGRA)
        XCTAssertThrowsError(try bgra.validateSensorBuffers()) {
            XCTAssertEqual($0 as? LiDARInputError, .unsupportedCameraFormat)
        }
        let invalid = try frame(depth: bgra.rgbBuffer)
        XCTAssertThrowsError(try invalid.validateSensorBuffers()) {
            XCTAssertEqual($0 as? LiDARInputError, .unsupportedDepthFormat)
        }
    }

    func testDevicePerformancePresetResolution() {
        let lowRAM = DevicePerformancePreset.auto.resolvedSpec(physicalMemoryBytes: 4_000_000_000)
        XCTAssertEqual(lowRAM.resolvedPreset, .lite)
        XCTAssertEqual(lowRAM.meshDecimationMaxTriangles, 15_000)
        XCTAssertEqual(lowRAM.defaultRegistrationSpeed, .fast)

        let midRAM = DevicePerformancePreset.auto.resolvedSpec(physicalMemoryBytes: 6_000_000_000)
        XCTAssertEqual(midRAM.resolvedPreset, .balanced)
        XCTAssertEqual(midRAM.meshDecimationMaxTriangles, 25_000)
        XCTAssertEqual(midRAM.defaultRegistrationSpeed, .fast)

        let highRAM = DevicePerformancePreset.auto.resolvedSpec(physicalMemoryBytes: 16_000_000_000)
        XCTAssertEqual(highRAM.resolvedPreset, .pro)
        XCTAssertEqual(highRAM.meshDecimationMaxTriangles, 40_000)
        XCTAssertEqual(highRAM.defaultRegistrationSpeed, .fast)
    }
}
