import Metal
import simd
import XCTest
@testable import MeshLockKit

final class LocalRelockTests: XCTestCase {
    func testLocalRecoveryBankContainsSixteenRigidLocalHypotheses() {
        let poses = FoundationPoseEngine.generateLocalRecoveryHypotheses(
            around: matrix_identity_float4x4,
            lidarCentroid: nil,
            meshRadius: 0.1
        )
        XCTAssertEqual(poses.count, 16)
        XCTAssertEqual(poses[0], matrix_identity_float4x4)

        for pose in poses {
            let x = SIMD3(pose.columns.0.x, pose.columns.0.y, pose.columns.0.z)
            let y = SIMD3(pose.columns.1.x, pose.columns.1.y, pose.columns.1.z)
            let z = SIMD3(pose.columns.2.x, pose.columns.2.y, pose.columns.2.z)
            XCTAssertEqual(simd_length(x), 1, accuracy: 1e-5)
            XCTAssertEqual(simd_length(y), 1, accuracy: 1e-5)
            XCTAssertEqual(simd_length(z), 1, accuracy: 1e-5)
            XCTAssertEqual(simd_dot(x, y), 0, accuracy: 1e-5)
            XCTAssertEqual(simd_dot(x, z), 0, accuracy: 1e-5)
            XCTAssertEqual(simd_dot(y, z), 0, accuracy: 1e-5)
            XCTAssertEqual(simd_dot(simd_cross(x, y), z), 1, accuracy: 1e-5)
            XCTAssertEqual(pose.columns.3.w, 1, accuracy: 1e-6)
        }

        let principalAxes: [SIMD3<Float>] = [
            SIMD3(1, 0, 0), SIMD3(0, 1, 0), SIMD3(0, 0, 1),
        ]
        for axis in 0..<3 {
            XCTAssertEqual(signedRotationDegrees(poses[1 + axis], around: principalAxes[axis]), 18, accuracy: 0.02)
            XCTAssertEqual(signedRotationDegrees(poses[4 + axis], around: principalAxes[axis]), -18, accuracy: 0.02)
            XCTAssertEqual(signedRotationDegrees(poses[7 + axis], around: principalAxes[axis]), 38, accuracy: 0.02)
            XCTAssertEqual(signedRotationDegrees(poses[10 + axis], around: principalAxes[axis]), -38, accuracy: 0.02)
        }
        let diagonalAxes = [
            simd_normalize(SIMD3<Float>(1, 1, 1)),
            simd_normalize(SIMD3<Float>(1, 1, 1)),
            simd_normalize(SIMD3<Float>(1, -1, 1)),
        ]
        XCTAssertEqual(signedRotationDegrees(poses[13], around: diagonalAxes[0]), 25, accuracy: 0.02)
        XCTAssertEqual(signedRotationDegrees(poses[14], around: diagonalAxes[1]), -25, accuracy: 0.02)
        XCTAssertEqual(signedRotationDegrees(poses[15], around: diagonalAxes[2]), 25, accuracy: 0.02)
    }

    func testLocalRecoveryTranslationMovesTowardOnlyNearbyLidarCentroid() {
        let nearby = SIMD3<Float>(0.12, -0.02, 0.54)
        var seed = matrix_identity_float4x4
        seed.columns.3 = SIMD4<Float>(0, 0, 0.5, 1)
        let diagonalAxes = [
            simd_normalize(SIMD3<Float>(1, 1, 1)),
            simd_normalize(SIMD3<Float>(1, 1, 1)),
            simd_normalize(SIMD3<Float>(1, -1, 1)),
        ]
        let pulled = FoundationPoseEngine.generateLocalRecoveryHypotheses(
            around: seed,
            lidarCentroid: nearby,
            meshRadius: 0.1
        )
        XCTAssertEqual(pulled.count, 16)
        XCTAssertEqual(pulled[13].columns.3.x, nearby.x * 0.5, accuracy: 1e-6)
        XCTAssertEqual(pulled[13].columns.3.y, nearby.y * 0.5, accuracy: 1e-6)
        XCTAssertEqual(pulled[13].columns.3.z, 0.52, accuracy: 1e-6)
        XCTAssertEqual(rotationDegrees(pulled[13]), 0, accuracy: 0.02)
        XCTAssertEqual(signedRotationDegrees(pulled[14], around: SIMD3(0, 0, 1)), 25, accuracy: 0.02)
        XCTAssertEqual(signedRotationDegrees(pulled[15], around: SIMD3(0, 0, 1)), -25, accuracy: 0.02)

        let outOfRange = FoundationPoseEngine.generateLocalRecoveryHypotheses(
            around: seed,
            lidarCentroid: SIMD3<Float>(0.5, 0, 0),
            meshRadius: 0.1
        )
        XCTAssertEqual(outOfRange[13].columns.3.x, 0, accuracy: 1e-6)
        XCTAssertEqual(outOfRange[13].columns.3.y, 0, accuracy: 1e-6)
        XCTAssertEqual(outOfRange[13].columns.3.z, 0.5, accuracy: 1e-6)
        XCTAssertEqual(signedRotationDegrees(outOfRange[13], around: diagonalAxes[0]), 25, accuracy: 0.02)
        XCTAssertEqual(signedRotationDegrees(outOfRange[14], around: diagonalAxes[1]), -25, accuracy: 0.02)
        XCTAssertEqual(signedRotationDegrees(outOfRange[15], around: diagonalAxes[2]), 25, accuracy: 0.02)
    }

    func testRerankerPrefersEdgesAlignedWithRenderedSilhouetteNormal() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Metal unavailable") }
        let renderer = try MetalCropRenderer(device: device, size: 160, maxBatch: 1)
        let mesh = try makeTestMesh(device: device)
        let plane = 160 * 160
        let render = renderer.renderBatchBuffer.contents().assumingMemoryBound(to: Float.self)
        let observed = renderer.obsBatchBuffer.contents().assumingMemoryBound(to: Float.self)
        let depth = try makeFloatTexture(device: device, width: 160, height: 160, fill: 0.5)
        let k = simd_float3x3(rows: [
            SIMD3<Float>(400, 0, 80),
            SIMD3<Float>(0, 400, 80),
            SIMD3<Float>(0, 0, 1),
        ])
        let frame = GPUFrameSnapshot(
            yTex: depth, cbcrTex: depth, depthTex: depth,
            obsWidth: 160, obsHeight: 160, depthWidth: 160, depthHeight: 160,
            K: k, arkitWorldFromCam: matrix_identity_float4x4, timestamp: 0
        )
        var pose = matrix_identity_float4x4
        pose.columns.3 = SIMD4<Float>(0, 0, 0.5, 1)

        func score(gradientAxis: Int) throws -> Float {
            memset(renderer.renderBatchBuffer.contents(), 0, renderer.renderBatchBuffer.length)
            memset(renderer.obsBatchBuffer.contents(), 0, renderer.obsBatchBuffer.length)
            for y in 28..<128 {
                for x in 68..<92 {
                    let index = y * 160 + x
                    render[3 * plane + index] = 0.01
                    observed[3 * plane + index] = 0.01
                }
            }
            for y in 0..<160 {
                for x in 0..<160 {
                    let coordinate = Float(gradientAxis == 0 ? x : y)
                    let luma = 0.25 + 0.003 * coordinate
                    let index = y * 160 + x
                    observed[index] = luma
                    observed[plane + index] = luma
                    observed[2 * plane + index] = luma
                    observed[3 * plane + index] = 0.01
                }
            }
            return try renderer.rerankPackedBatch(
                mesh: mesh, frame: frame, posesCentered: [pose][...], cropRatio: 1.1
            )[0].edgeScore
        }

        let aligned = try score(gradientAxis: 0)
        let perpendicular = try score(gradientAxis: 1)
        XCTAssertGreaterThan(aligned, 0.003)
        XCTAssertGreaterThan(aligned, perpendicular * 1.35)
    }

    private func rotationDegrees(_ pose: simd_float4x4) -> Float {
        let trace = pose.columns.0.x + pose.columns.1.y + pose.columns.2.z
        return acos(min(1, max(-1, (trace - 1) * 0.5))) * 180 / Float.pi
    }

    private func signedRotationDegrees(_ pose: simd_float4x4, around axis: SIMD3<Float>) -> Float {
        let rotation = simd_float3x3(
            SIMD3(pose.columns.0.x, pose.columns.0.y, pose.columns.0.z),
            SIMD3(pose.columns.1.x, pose.columns.1.y, pose.columns.1.z),
            SIMD3(pose.columns.2.x, pose.columns.2.y, pose.columns.2.z)
        )
        let trace = rotation[0][0] + rotation[1][1] + rotation[2][2]
        let magnitude = acos(min(1, max(-1, (trace - 1) * 0.5))) * 180 / Float.pi
        let skew = SIMD3(
            rotation[1][2] - rotation[2][1],
            rotation[2][0] - rotation[0][2],
            rotation[0][1] - rotation[1][0]
        )
        return magnitude * (simd_dot(skew, axis) >= 0 ? 1 : -1)
    }

    private func makeTestMesh(device: MTLDevice) throws -> CADTrackingMesh {
        let ply = """
        ply
        format ascii 1.0
        element vertex 3
        property float x
        property float y
        property float z
        property float nx
        property float ny
        property float nz
        element face 1
        property list uchar int vertex_indices
        end_header
        -0.1 0 0 0 0 1
         0.1 0 0 0 0 1
         0 0.1 0 0 0 1
        3 0 1 2
        """
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("local-relock-\(UUID().uuidString).ply")
        try ply.write(to: url, atomically: true, encoding: .utf8)
        defer { try? FileManager.default.removeItem(at: url) }
        return try CADTrackingMesh(plyURL: url, device: device)
    }

    private func makeFloatTexture(
        device: MTLDevice, width: Int, height: Int, fill value: Float
    ) throws -> MTLTexture {
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .r32Float, width: width, height: height, mipmapped: false
        )
        let texture = try XCTUnwrap(device.makeTexture(descriptor: descriptor))
        var pixels = [Float](repeating: value, count: width * height)
        texture.replace(
            region: MTLRegionMake2D(0, 0, width, height),
            mipmapLevel: 0,
            withBytes: &pixels,
            bytesPerRow: width * MemoryLayout<Float>.stride
        )
        return texture
    }
}
