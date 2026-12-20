import Metal
import simd
import XCTest
@testable import MeshLockKit

final class PipelineOverlapTests: XCTestCase {
    func testDoubleBufferedSlotsAndFusedRerankMatchSeparatePipeline() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Metal unavailable") }
        let renderer = try MetalCropRenderer(
            device: device, size: 160, maxBatch: 16,
            cropBufferSlots: 2, allocateScoreSlots: true
        )
        XCTAssertEqual(renderer.renderBatchBuffers.count, 2)
        XCTAssertEqual(renderer.obsBatchBuffers.count, 2)
        XCTAssertEqual(renderer.scoreRenderBatchBuffers.count, 2)
        XCTAssertEqual(renderer.scoreObsBatchBuffers.count, 2)
        XCTAssertFalse(renderer.renderBatchBuffers[0] === renderer.renderBatchBuffers[1])
        XCTAssertFalse(renderer.obsBatchBuffers[0] === renderer.obsBatchBuffers[1])
        XCTAssertFalse(renderer.scoreRenderBatchBuffers[0] === renderer.scoreRenderBatchBuffers[1])
        XCTAssertFalse(renderer.obsBatchBuffers[0] === renderer.scoreObsBatchBuffers[0])

        let ply = """
        ply
        format ascii 1.0
        element vertex 8
        property float x
        property float y
        property float z
        property float nx
        property float ny
        property float nz
        element face 12
        property list uchar int vertex_indices
        end_header
        -0.05 -0.05 -0.05 0 0 1
         0.05 -0.05 -0.05 0 0 1
         0.05  0.05 -0.05 0 0 1
        -0.05  0.05 -0.05 0 0 1
        -0.05 -0.05  0.05 0 0 1
         0.05 -0.05  0.05 0 0 1
         0.05  0.05  0.05 0 0 1
        -0.05  0.05  0.05 0 0 1
        3 0 1 2
        3 0 2 3
        3 4 6 5
        3 4 7 6
        3 0 5 1
        3 0 4 5
        3 2 6 7
        3 2 7 3
        3 0 3 7
        3 0 7 4
        3 1 5 6
        3 1 6 2
        """
        let tmp = FileManager.default.temporaryDirectory
            .appendingPathComponent("pipeline-overlap-\(UUID().uuidString).ply")
        try ply.write(to: tmp, atomically: true, encoding: .utf8)
        defer { try? FileManager.default.removeItem(at: tmp) }
        let mesh = try CADTrackingMesh(plyURL: tmp, device: device)

        func constantTexture(_ value: Float) throws -> MTLTexture {
            let desc = MTLTextureDescriptor.texture2DDescriptor(
                pixelFormat: .r32Float, width: 1, height: 1, mipmapped: false
            )
            let texture = try XCTUnwrap(device.makeTexture(descriptor: desc))
            var pixel = value
            texture.replace(
                region: MTLRegionMake2D(0, 0, 1, 1), mipmapLevel: 0,
                withBytes: &pixel, bytesPerRow: MemoryLayout<Float>.stride
            )
            return texture
        }
        let blackDesc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .r8Unorm, width: 1, height: 1, mipmapped: false
        )
        let black = try XCTUnwrap(device.makeTexture(descriptor: blackDesc))
        var luma: UInt8 = 128
        black.replace(region: MTLRegionMake2D(0, 0, 1, 1), mipmapLevel: 0, withBytes: &luma, bytesPerRow: 1)
        var k = matrix_identity_float3x3
        k.columns.2 = SIMD3(0.5, 0.5, 1)
        let frame = GPUFrameSnapshot(
            yTex: black, cbcrTex: black, depthTex: try constantTexture(0.5),
            obsWidth: 1, obsHeight: 1, depthWidth: 1, depthHeight: 1, K: k,
            arkitWorldFromCam: matrix_identity_float4x4, timestamp: 0
        )
        var poseA = matrix_identity_float4x4
        poseA.columns.3 = SIMD4<Float>(0, 0, 0.5, 1)
        let rotation = simd_float4x4(simd_quatf(angle: 0.25, axis: SIMD3<Float>(0, 1, 0)))
        var poseB = rotation
        poseB.columns.3 = SIMD4<Float>(0.004, -0.003, 0.505, 1)

        func checksum(_ buffer: MTLBuffer) -> Double {
            let count = buffer.length / MemoryLayout<Float>.stride
            let ptr = buffer.contents().assumingMemoryBound(to: Float.self)
            var sum = 0.0
            for i in stride(from: 0, to: count, by: 17) {
                sum += Double(ptr[i])
            }
            return sum
        }

        // Slot isolation: encoding pose B into slot 1 must not modify slot 0.
        let handleA = try renderer.startPackBatch(
            mesh: mesh, frame: frame, posesCentered: [poseA],
            cropRatio: 1.1, zInvalidThreshold: 0.1, bufferSet: .refine, slot: 0
        )
        try renderer.waitForPackBatch(handleA)
        let slot0AfterA = checksum(renderer.renderBatchBuffers[0])
        let handleB = try renderer.startPackBatch(
            mesh: mesh, frame: frame, posesCentered: [poseB],
            cropRatio: 1.1, zInvalidThreshold: 0.1, bufferSet: .refine, slot: 1
        )
        try renderer.waitForPackBatch(handleB)
        XCTAssertEqual(checksum(renderer.renderBatchBuffers[0]), slot0AfterA, accuracy: 1e-6)
        XCTAssertNotEqual(checksum(renderer.renderBatchBuffers[1]), slot0AfterA)

        // Fused render+pack+rerank in one command buffer matches the separate two-wait path.
        let poses = [poseA, poseB]
        try renderer.renderAndPackBatch(
            mesh: mesh, frame: frame, posesCentered: poses,
            cropRatio: 1.1, zInvalidThreshold: 0.1
        )
        let separate = try renderer.rerankPackedBatch(
            mesh: mesh, frame: frame, posesCentered: poses[...], cropRatio: 1.1
        )
        let fused = try renderer.renderAndPackBatchFusedRerank(
            mesh: mesh, frame: frame, posesCentered: poses,
            cropRatio: 1.1, zInvalidThreshold: 0.1,
            rerankPoses: poses, rerankCropRatio: 1.1
        )
        XCTAssertEqual(separate.count, fused.count)
        for (lhs, rhs) in zip(separate, fused) {
            XCTAssertEqual(lhs.depthScore, rhs.depthScore, accuracy: 1e-6)
            XCTAssertEqual(lhs.edgeScore, rhs.edgeScore, accuracy: 1e-6)
            XCTAssertEqual(lhs.inlierFraction, rhs.inlierFraction, accuracy: 1e-6)
            XCTAssertEqual(lhs.violationFraction, rhs.violationFraction, accuracy: 1e-6)
            XCTAssertEqual(lhs.validFraction, rhs.validFraction, accuracy: 1e-6)
            XCTAssertEqual(lhs.tz, rhs.tz, accuracy: 1e-6)
            XCTAssertEqual(lhs.foregroundCoverage, rhs.foregroundCoverage, accuracy: 1e-6)
        }
    }

    func testGPUFeatureJobPropagatesFailureWithoutDeadlock() {
        let failed = GPUFeatureJob()
        let failure = NSError(domain: "PipelineOverlapTests", code: 7)
        failed.complete(.failure(failure))
        let expectation = XCTestExpectation(description: "failure propagates twice")
        DispatchQueue.global().async {
            do {
                _ = try failed.waitOnce()
                XCTFail("Expected first waitOnce to throw")
            } catch {
                XCTAssertEqual((error as NSError).code, 7)
            }
            do {
                _ = try failed.waitOnce()
                XCTFail("Expected second waitOnce to throw")
            } catch {
                XCTAssertEqual((error as NSError).code, 7)
            }
            expectation.fulfill()
        }
        wait(for: [expectation], timeout: 2.0)

        let succeeded = GPUFeatureJob()
        succeeded.complete(.success([1, 2, 3]))
        XCTAssertEqual(try? succeeded.waitOnce(), [1, 2, 3])
        XCTAssertEqual(try? succeeded.waitOnce(), [1, 2, 3])
    }

    func testStage1ChunkRangesPreserveOriginalPoseOrder() {
        for count in [0, 1, 3, 15, 16, 17, 31, 32, 33, 96, 180, 192, 193] {
            let ranges = FoundationPoseEngine.stage1ChunkRanges(count: count)
            XCTAssertEqual(ranges.reduce(0) { $0 + $1.count }, count)
            if count == 0 {
                XCTAssertTrue(ranges.isEmpty)
                continue
            }
            var expectedOffset = 0
            for range in ranges {
                XCTAssertEqual(range.offset, expectedOffset)
                XCTAssertGreaterThan(range.count, 0)
                XCTAssertLessThanOrEqual(range.count, 16)
                expectedOffset += range.count
            }
            XCTAssertEqual(expectedOffset, count)
            XCTAssertEqual(ranges.count, (count + 15) / 16)
        }
        XCTAssertEqual(FoundationPoseEngine.stage1ChunkRanges(count: 96).first?.offset, 0)
        XCTAssertEqual(FoundationPoseEngine.stage1ChunkRanges(count: 180).last?.offset, 176)
        XCTAssertEqual(FoundationPoseEngine.stage1ChunkRanges(count: 180).last?.count, 4)
    }
}
