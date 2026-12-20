import Metal
import simd
import XCTest
@testable import MeshLockKit

final class CADTrackingMeshTests: XCTestCase {
    private var device: MTLDevice!

    override func setUpWithError() throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal device unavailable on this system")
        }
        self.device = device
    }

    private func cubeData() -> (
        vertices: [SIMD3<Float>], normals: [SIMD3<Float>],
        colors: [SIMD3<Float>], indices: [UInt32]
    ) {
        let vertices: [SIMD3<Float>] = [
            SIMD3(-0.5, -0.5, -0.5), SIMD3(0.5, -0.5, -0.5),
            SIMD3(0.5, 0.5, -0.5), SIMD3(-0.5, 0.5, -0.5),
            SIMD3(-0.5, -0.5, 0.5), SIMD3(0.5, -0.5, 0.5),
            SIMD3(0.5, 0.5, 0.5), SIMD3(-0.5, 0.5, 0.5),
        ]
        let indices: [UInt32] = [
            0, 1, 2, 0, 2, 3,
            4, 6, 5, 4, 7, 6,
            0, 4, 5, 0, 5, 1,
            2, 6, 7, 2, 7, 3,
            0, 3, 7, 0, 7, 4,
            1, 5, 6, 1, 6, 2,
        ]
        let normals = vertices.map { simd_normalize($0) }
        let colors = [SIMD3<Float>](repeating: SIMD3(0.72, 0.72, 0.72), count: vertices.count)
        return (vertices, normals, colors, indices)
    }

    private func assertMeshError(
        _ expression: @autoclosure () throws -> CADTrackingMesh,
        contains expected: String,
        file: StaticString = #filePath,
        line: UInt = #line
    ) {
        XCTAssertThrowsError(try expression(), file: file, line: line) { error in
            let nsError = error as NSError
            XCTAssertEqual(nsError.domain, "CADTrackingMesh", file: file, line: line)
            XCTAssertTrue(
                nsError.localizedDescription.contains(expected),
                "Expected \(expected) in \(nsError.localizedDescription)",
                file: file, line: line
            )
        }
    }

    func testValidCubePassesDirectInitializer() throws {
        let data = cubeData()
        let mesh = try CADTrackingMesh(
            vertices: data.vertices,
            normals: data.normals,
            colors: data.colors,
            indices: data.indices,
            device: device
        )
        XCTAssertEqual(mesh.vertices.count, 8)
        XCTAssertEqual(mesh.normals.count, 8)
        XCTAssertEqual(mesh.colors.count, 8)
        XCTAssertEqual(mesh.triangleCount, 12)
        XCTAssertEqual(mesh.diameter, sqrt(3.0), accuracy: 1e-5)
    }

    func testDirectInitializerRejectsMismatchedNormalAndColorCounts() {
        let data = cubeData()
        assertMeshError(
            try CADTrackingMesh(
                vertices: data.vertices,
                normals: Array(data.normals.dropLast()),
                colors: data.colors,
                indices: data.indices,
                device: device
            ),
            contains: "normals count"
        )
        assertMeshError(
            try CADTrackingMesh(
                vertices: data.vertices,
                normals: data.normals,
                colors: Array(data.colors.dropLast()),
                indices: data.indices,
                device: device
            ),
            contains: "colors count"
        )
    }

    func testDirectInitializerRejectsNonTriangleIndicesAndOutOfRangeIndex() {
        let data = cubeData()
        var partialIndices = data.indices
        partialIndices.append(0)
        assertMeshError(
            try CADTrackingMesh(
                vertices: data.vertices,
                normals: data.normals,
                colors: data.colors,
                indices: partialIndices,
                device: device
            ),
            contains: "multiple of 3"
        )
        var badIndex = data.indices
        badIndex[2] = UInt32(data.vertices.count)
        assertMeshError(
            try CADTrackingMesh(
                vertices: data.vertices,
                normals: data.normals,
                colors: data.colors,
                indices: badIndex,
                device: device
            ),
            contains: "out of range"
        )
    }

    func testDirectInitializerRejectsNonFiniteVertexNormalAndColor() {
        let data = cubeData()
        var badVertices = data.vertices
        badVertices[3] = SIMD3(Float.nan, 0, 0)
        assertMeshError(
            try CADTrackingMesh(
                vertices: badVertices,
                normals: data.normals,
                colors: data.colors,
                indices: data.indices,
                device: device
            ),
            contains: "vertex[3]"
        )

        var badNormals = data.normals
        badNormals[2] = SIMD3(0, Float.infinity, 0)
        assertMeshError(
            try CADTrackingMesh(
                vertices: data.vertices,
                normals: badNormals,
                colors: data.colors,
                indices: data.indices,
                device: device
            ),
            contains: "normal[2]"
        )

        var badColors = data.colors
        badColors[5] = SIMD3(0, 0, -Float.infinity)
        assertMeshError(
            try CADTrackingMesh(
                vertices: data.vertices,
                normals: data.normals,
                colors: badColors,
                indices: data.indices,
                device: device
            ),
            contains: "color[5]"
        )
    }

    func testDirectInitializerRejectsDegenerateZeroExtentVertices() {
        let vertices = [SIMD3<Float>](repeating: SIMD3(0.1, 0.2, 0.3), count: 3)
        let normals = [SIMD3<Float>](repeating: SIMD3(0, 0, 1), count: 3)
        let colors = [SIMD3<Float>](repeating: SIMD3(0.5, 0.5, 0.5), count: 3)
        assertMeshError(
            try CADTrackingMesh(
                vertices: vertices,
                normals: normals,
                colors: colors,
                indices: [0, 1, 2],
                device: device
            ),
            contains: "degenerate"
        )
    }
}
