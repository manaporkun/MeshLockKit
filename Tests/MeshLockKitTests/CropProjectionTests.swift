import Metal
import simd
import XCTest
@testable import MeshLockKit

final class CropProjectionTests: XCTestCase {
    func testClosestSurfaceUsesPerspectiveDepthRegardlessOfDrawOrder() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Metal unavailable") }
        guard let library = try? device.makeDefaultLibrary(bundle: .module) else {
            throw XCTSkip("Requires compiled MeshLockKit Metal shaders")
        }
        XCTAssertNotNil(library.makeFunction(name: "fp_crop_vertex"))
        let renderer = try MetalCropRenderer(device: device, size: 160, maxBatch: 1)
        let k = simd_float3x3(rows: [SIMD3(220, 0, 160), SIMD3(0, 220, 160), SIMD3(0, 0, 1)])
        let desc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .r32Float, width: 1, height: 1, mipmapped: false
        )
        let texture = try XCTUnwrap(device.makeTexture(descriptor: desc))
        var blank: Float = 0
        texture.replace(region: MTLRegionMake2D(0, 0, 1, 1), mipmapLevel: 0,
                        withBytes: &blank, bytesPerRow: MemoryLayout<Float>.size)
        let frame = GPUFrameSnapshot(
            yTex: texture, cbcrTex: texture, depthTex: texture,
            obsWidth: 1, obsHeight: 1, depthWidth: 1, depthHeight: 1, K: k,
            arkitWorldFromCam: matrix_identity_float4x4, timestamp: 0
        )

        // These two triangles project to the same pixels. The left vertex of the
        // red one is 30 cm away, the right edge is 90 cm away. At the optical axis
        // its true depth is 45 cm, in front of the green plane at 52 cm. Linear
        // interpolation of camera Z in screen space would give 60 cm and hide it.
        let rays: [SIMD3<Float>] = [SIMD3(-0.16, 0, 1), SIMD3(0.16, -0.18, 1), SIMD3(0.16, 0.18, 1)]
        let vertices = [rays[0] * 0.3, rays[1] * 0.9, rays[2] * 0.9] + rays.map { $0 * 0.52 }
        let red = SIMD3<Float>(1, 0, 0), green = SIMD3<Float>(0, 1, 0)
        for indices: [UInt32] in [[0, 1, 2, 3, 4, 5], [3, 4, 5, 0, 1, 2]] {
            let mesh = try CADTrackingMesh(
                vertices: vertices, normals: Array(repeating: SIMD3(0, 0, -1), count: 6),
                colors: [red, red, red, green, green, green], indices: indices, device: device
            )
            let pose = PoseMath.centeredPose(fromOriginal: matrix_identity_float4x4,
                                             modelCenter: mesh.modelCenter)
            try renderer.renderAndPackBatch(
                mesh: mesh, frame: frame, posesCentered: [pose], cropRatio: 1.1, zInvalidThreshold: 0.1
            )
            let box = PoseMath.computeCropWindow(
                poseCentered: pose, K: k, meshDiameter: mesh.diameter, cropRatio: 1.1
            ).renderBBox
            let packed = renderer.renderBatchBuffer.contents().assumingMemoryBound(to: Float.self)
            for x: Float in [0, 0.10] {
                let col = Int((160 + 220 * x - box.x) * 160 / (box.z - box.x))
                let row = Int((160 - box.y) * 160 / (box.w - box.y))
                let i = row * 160 + col
                let rayX = (box.x + (Float(col) + 0.5) * (box.z - box.x) / 160 - 160) / 220
                let leftWeight = (0.16 - rayX) / 0.32
                let tiltedZ = 1 / (leftWeight / 0.3 + (1 - leftWeight) / 0.9)
                let measuredZ = packed[5 * 160 * 160 + i] * mesh.radius + mesh.modelCenter.z
                XCTAssertEqual(measuredZ, min(tiltedZ, 0.52), accuracy: 0.0001)
                XCTAssertEqual(packed[i], tiltedZ < 0.52 ? 1 : 0)
                XCTAssertEqual(packed[160 * 160 + i], tiltedZ < 0.52 ? 0 : 1)
            }
        }
    }
}
