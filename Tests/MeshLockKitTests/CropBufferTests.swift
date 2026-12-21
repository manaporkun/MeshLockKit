import CoreML
import Metal
import XCTest
@testable import MeshLockKit

final class CropBufferTests: XCTestCase {
    func testSharedCropViewsUseContiguousNCHWLayout() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Metal unavailable") }
        let count = 16 * 6 * 160 * 160
        let buffer = try XCTUnwrap(device.makeBuffer(length: count * 4, options: .storageModeShared))
        let single = try FoundationPoseEngine.cropArray(buffer, batch: 1)
        let batch = try FoundationPoseEngine.cropArray(buffer, batch: 16)
        XCTAssertEqual(single.count, 6 * 160 * 160)
        XCTAssertEqual(batch.count, count)
        XCTAssertEqual(batch.strides, [153600, 25600, 160, 1])
        let packed = buffer.contents().assumingMemoryBound(to: Float.self)
        packed[0] = 0.25
        packed[count - 1] = 0.75
        XCTAssertEqual(single[0], 0.25)
        XCTAssertEqual(batch[0], 0.25)
        XCTAssertEqual(batch[[15, 5, 159, 159] as [NSNumber]], 0.75)
    }

    func testTiledRenderPackUniformsLayoutAndPassCounts() {
        XCTAssertEqual(MemoryLayout<TiledRenderPackUniforms>.size, 32)
        XCTAssertEqual(MemoryLayout<TiledRenderPackUniforms>.stride, 32)
        XCTAssertEqual(MemoryLayout<SIMD4<Float>>.stride, 16)
        XCTAssertEqual(MetalCropRenderer.stage0AtlasTileCols, 4)
        let counts = Stage0PassCounts(renderEncoders: 1, computeEncoders: 1)
        XCTAssertEqual(counts.totalEncoders, 2)
    }
}
