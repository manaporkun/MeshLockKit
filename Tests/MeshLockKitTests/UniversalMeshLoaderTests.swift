import Foundation
import Metal
import simd
import XCTest
@testable import MeshLockKit

final class UniversalMeshLoaderTests: XCTestCase {
    private var device: MTLDevice!

    override func setUpWithError() throws {
        device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
    }

    // MARK: - Synthetic raw geometry helpers

    /// Unit cube as raw geometry (8 verts, 12 tris), corners at `lo...hi`.
    private func cubeRaw(lo: SIMD3<Float>, hi: SIMD3<Float>) -> UniversalMeshLoader.RawGeometry {
        let v: [SIMD3<Float>] = [
            SIMD3(lo.x, lo.y, lo.z), SIMD3(hi.x, lo.y, lo.z), SIMD3(hi.x, hi.y, lo.z), SIMD3(lo.x, hi.y, lo.z),
            SIMD3(lo.x, lo.y, hi.z), SIMD3(hi.x, lo.y, hi.z), SIMD3(hi.x, hi.y, hi.z), SIMD3(lo.x, hi.y, hi.z),
        ]
        let idx: [UInt32] = [
            0, 1, 2, 0, 2, 3, 4, 6, 5, 4, 7, 6,
            0, 4, 5, 0, 5, 1, 1, 5, 6, 1, 6, 2,
            2, 6, 7, 2, 7, 3, 3, 7, 4, 3, 4, 0,
        ]
        return UniversalMeshLoader.RawGeometry(
            vertices: v,
            normals: [SIMD3<Float>](repeating: .zero, count: v.count),
            colors: [],
            indices: idx
        )
    }

    private func writeTemp(_ data: Data, ext: String) throws -> URL {
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent(UUID().uuidString)
            .appendingPathExtension(ext)
        try data.write(to: url)
        return url
    }

    // MARK: - Unit scaling & up-axis normalization

    func testUnitScalingMillimetersVsMeters() throws {
        // 160-unit cube: mm -> 0.160 m, m -> 160 m, auto (>4 units) -> mm.
        let raw = cubeRaw(lo: SIMD3<Float>(0, 0, 0), hi: SIMD3<Float>(160, 160, 160))
        let mm = try UniversalMeshLoader.normalizeAndBuildMesh(
            raw: raw, fileExtension: "stl", unitMode: .millimeters, upAxisMode: .zUp, device: device
        )
        XCTAssertEqual(mm.dimensionsMeters.x, 0.160, accuracy: 1e-5)
        let m = try UniversalMeshLoader.normalizeAndBuildMesh(
            raw: raw, fileExtension: "stl", unitMode: .meters, upAxisMode: .zUp, device: device
        )
        XCTAssertEqual(m.dimensionsMeters.x, 160, accuracy: 1e-3)
        let auto = try UniversalMeshLoader.normalizeAndBuildMesh(
            raw: raw, fileExtension: "stl", unitMode: .auto, upAxisMode: .zUp, device: device
        )
        XCTAssertEqual(auto.dimensionsMeters.x, 0.160, accuracy: 1e-5)
        // XY-centered, Z resting on 0.
        XCTAssertEqual(mm.minBounds.x, -0.08, accuracy: 1e-5)
        XCTAssertEqual(mm.minBounds.z, 0, accuracy: 1e-6)
        XCTAssertEqual(mm.maxBounds.z, 0.160, accuracy: 1e-5)
    }

    func testScaleFactors() {
        XCTAssertEqual(CADUnitMode.meters.scaleFactor(rawMaxExtent: 1), 1)
        XCTAssertEqual(CADUnitMode.centimeters.scaleFactor(rawMaxExtent: 1), 0.01)
        XCTAssertEqual(CADUnitMode.millimeters.scaleFactor(rawMaxExtent: 1), 0.001)
        XCTAssertEqual(CADUnitMode.inches.scaleFactor(rawMaxExtent: 1), 0.0254, accuracy: 1e-6)
        XCTAssertEqual(CADUnitMode.auto.scaleFactor(rawMaxExtent: 160), 0.001)
        XCTAssertEqual(CADUnitMode.auto.scaleFactor(rawMaxExtent: 0.16), 1)
    }

    func testUpAxisRotationYUpToZUp() throws {
        // Tall-in-Y box (Y-up source): after Y-Up conversion the height must be in Z.
        let raw = cubeRaw(lo: SIMD3<Float>(0, 0, 0), hi: SIMD3<Float>(0.1, 0.4, 0.1))
        let mesh = try UniversalMeshLoader.normalizeAndBuildMesh(
            raw: raw, fileExtension: "obj", unitMode: .meters, upAxisMode: .yUp, device: device
        )
        XCTAssertEqual(mesh.dimensionsMeters.z, 0.4, accuracy: 1e-5)
        XCTAssertEqual(mesh.dimensionsMeters.y, 0.1, accuracy: 1e-5)
        // Z-Up leaves it tall in Y.
        let zUp = try UniversalMeshLoader.normalizeAndBuildMesh(
            raw: raw, fileExtension: "ply", unitMode: .meters, upAxisMode: .zUp, device: device
        )
        XCTAssertEqual(zUp.dimensionsMeters.y, 0.4, accuracy: 1e-5)
        // Auto: .obj/.usdz default to Y-Up, .ply/.stl default to Z-Up.
        XCTAssertEqual(
            CADUpAxisMode.auto.rotationToZUp(fileExtension: "obj"),
            CADUpAxisMode.yUp.rotationToZUp(fileExtension: "obj")
        )
        XCTAssertEqual(
            CADUpAxisMode.auto.rotationToZUp(fileExtension: "usdz"),
            CADUpAxisMode.yUp.rotationToZUp(fileExtension: "usdz")
        )
        XCTAssertEqual(
            CADUpAxisMode.auto.rotationToZUp(fileExtension: "ply"),
            matrix_identity_float3x3
        )
        XCTAssertEqual(
            CADUpAxisMode.auto.rotationToZUp(fileExtension: "stl"),
            matrix_identity_float3x3
        )
    }

    func testSupportedExtensionsAreCoreOpenFormatsOnly() {
        for ext in ["usdz", "usd", "usda", "usdc", "obj", "stl", "ply"] {
            XCTAssertTrue(UniversalMeshLoader.supportedExtensions.contains(ext), "Missing .\(ext)")
        }
        for ext in ["fbx", "glb", "3mf", "sldprt", "catpart", "cgr"] {
            XCTAssertFalse(UniversalMeshLoader.supportedExtensions.contains(ext), "Unexpected .\(ext)")
        }
    }

    // MARK: - ModelIO (.obj / .stl) round-trip tests

    func testLoadWavefrontOBJViaModelIO() throws {
        let obj = """
        v 0 0 0
        v 200 0 0
        v 0 100 0
        v 0 0 50
        f 1 3 2
        f 1 2 4
        f 2 3 4
        f 1 4 3
        """
        let url = try writeTemp(Data(obj.utf8), ext: "obj")
        defer { try? FileManager.default.removeItem(at: url) }

        let mesh = try UniversalMeshLoader.loadTrackingMesh(
            from: url, unitMode: .auto, upAxisMode: .auto, device: device
        )
        XCTAssertEqual(mesh.triangleCount, 4)
        // OBJ defaults to Y-up -> Z-up, 200 > 4 -> mm -> metres.
        XCTAssertEqual(mesh.dimensionsMeters.x, 0.200, accuracy: 1e-4)
        XCTAssertEqual(mesh.dimensionsMeters.z, 0.100, accuracy: 1e-4)
        XCTAssertEqual(mesh.dimensionsMeters.y, 0.050, accuracy: 1e-4)
        XCTAssertEqual(mesh.minBounds.z, 0, accuracy: 1e-5)
        XCTAssertEqual(mesh.modelCenter.x, 0, accuracy: 1e-5)
        XCTAssertEqual(mesh.modelCenter.y, 0, accuracy: 1e-5)
    }

    func testLoadASCIISTLViaModelIO() throws {
        let stl = """
        solid tetra
          facet normal 0 0 -1
            outer loop
              vertex 0 0 0
              vertex 0 80 0
              vertex 100 0 0
            endloop
          endfacet
          facet normal 0 -1 0
            outer loop
              vertex 0 0 0
              vertex 100 0 0
              vertex 0 0 40
            endloop
          endfacet
          facet normal -1 0 0
            outer loop
              vertex 0 0 0
              vertex 0 0 40
              vertex 0 80 0
            endloop
          endfacet
          facet normal 1 1 1
            outer loop
              vertex 100 0 0
              vertex 0 80 0
              vertex 0 0 40
            endloop
          endfacet
        endsolid tetra
        """
        let url = try writeTemp(Data(stl.utf8), ext: "stl")
        defer { try? FileManager.default.removeItem(at: url) }

        let mesh = try UniversalMeshLoader.loadTrackingMesh(
            from: url, unitMode: .millimeters, upAxisMode: .zUp, device: device
        )
        XCTAssertEqual(mesh.triangleCount, 4)
        XCTAssertEqual(mesh.dimensionsMeters.x, 0.100, accuracy: 1e-4)
        XCTAssertEqual(mesh.dimensionsMeters.y, 0.080, accuracy: 1e-4)
        XCTAssertEqual(mesh.dimensionsMeters.z, 0.040, accuracy: 1e-4)
        XCTAssertEqual(mesh.minBounds.z, 0, accuracy: 1e-5)
    }

    func testUnsupportedExtensionThrowsActionableError() throws {
        let url = try writeTemp(Data([0, 1, 2, 3]), ext: "sldprt")
        defer { try? FileManager.default.removeItem(at: url) }

        XCTAssertThrowsError(try UniversalMeshLoader.loadTrackingMesh(
            from: url, unitMode: .auto, upAxisMode: .auto, device: device
        )) { error in
            let nsError = error as NSError
            XCTAssertEqual(nsError.domain, "UniversalMeshLoader")
            XCTAssertTrue(nsError.localizedDescription.contains("makePreparedMesh"))
        }
    }

    // MARK: - Binary PLY robustness tests

    private func appendU32LE(_ data: inout Data, _ value: UInt32) {
        var le = value.littleEndian
        withUnsafeBytes(of: &le) { data.append(contentsOf: $0) }
    }

    private func appendF32LE(_ data: inout Data, _ value: Float) {
        var bits = value.bitPattern.littleEndian
        withUnsafeBytes(of: &bits) { data.append(contentsOf: $0) }
    }

    private func makeBinaryPLY(headerLines: [String], body: Data) -> Data {
        var data = Data((headerLines + ["end_header"]).joined(separator: "\n").utf8)
        data.append(0x0A)
        data.append(body)
        return data
    }

    private func plyError(
        _ expression: @autoclosure () throws -> UniversalMeshLoader.RawGeometry?,
        contains text: String? = nil
    ) -> NSError? {
        var captured: NSError?
        XCTAssertThrowsError(try expression()) { error in
            captured = error as NSError
        }
        if let text, let captured {
            XCTAssertTrue(
                captured.localizedDescription.contains(text),
                "Expected '\(text)' in '\(captured.localizedDescription)'"
            )
        }
        return captured
    }

    func testBinaryPLYValidTriangleLoads() throws {
        var body = Data()
        for p: SIMD3<Float> in [SIMD3(0, 0, 0), SIMD3(0.1, 0, 0), SIMD3(0, 0.1, 0)] {
            appendF32LE(&body, p.x); appendF32LE(&body, p.y); appendF32LE(&body, p.z)
        }
        body.append(3)
        appendU32LE(&body, 0); appendU32LE(&body, 1); appendU32LE(&body, 2)
        let data = makeBinaryPLY(
            headerLines: [
                "ply",
                "format binary_little_endian 1.0",
                "element vertex 3",
                "property float x",
                "property float y",
                "property float z",
                "element face 1",
                "property list uchar int vertex_indices",
            ],
            body: body
        )
        let url = try writeTemp(data, ext: "ply")
        defer { try? FileManager.default.removeItem(at: url) }
        let mesh = try CADTrackingMesh(plyURL: url, device: device)
        XCTAssertEqual(mesh.triangleCount, 1)
        XCTAssertEqual(mesh.vertices.count, 3)
        XCTAssertEqual(mesh.dimensionsMeters.x, 0.1, accuracy: 1e-5)
        XCTAssertEqual(mesh.dimensionsMeters.y, 0.1, accuracy: 1e-5)
    }

    func testBinaryPLYTruncatedVertexDataThrows() throws {
        var body = Data()
        appendF32LE(&body, 0); appendF32LE(&body, 0)
        let data = makeBinaryPLY(
            headerLines: [
                "ply",
                "format binary_little_endian 1.0",
                "element vertex 3",
                "property float x",
                "property float y",
                "property float z",
                "element face 1",
                "property list uchar int vertex_indices",
            ],
            body: body
        )
        let url = try writeTemp(data, ext: "ply")
        defer { try? FileManager.default.removeItem(at: url) }
        let error = plyError(try {
            _ = try CADTrackingMesh(plyURL: url, device: device)
            return nil as UniversalMeshLoader.RawGeometry?
        }(), contains: "Truncated")
        XCTAssertEqual(error?.domain, "CADTrackingMesh")
    }

    func testBinaryPLYTruncatedFaceDataThrows() throws {
        var vertexBody = Data()
        for p: SIMD3<Float> in [SIMD3(0, 0, 0), SIMD3(0.1, 0, 0), SIMD3(0, 0.1, 0)] {
            appendF32LE(&vertexBody, p.x); appendF32LE(&vertexBody, p.y); appendF32LE(&vertexBody, p.z)
        }
        let header = [
            "ply",
            "format binary_little_endian 1.0",
            "element vertex 3",
            "property float x",
            "property float y",
            "property float z",
            "element face 1",
            "property list uchar int vertex_indices",
        ]
        let missingCountURL = try writeTemp(makeBinaryPLY(headerLines: header, body: vertexBody), ext: "ply")
        defer { try? FileManager.default.removeItem(at: missingCountURL) }
        let missingCountError = plyError(try {
            _ = try CADTrackingMesh(plyURL: missingCountURL, device: device)
            return nil as UniversalMeshLoader.RawGeometry?
        }(), contains: "Truncated")
        XCTAssertEqual(missingCountError?.domain, "CADTrackingMesh")

        var partialFaceBody = vertexBody
        partialFaceBody.append(3)
        appendU32LE(&partialFaceBody, 0); appendU32LE(&partialFaceBody, 1)
        let partialIndicesURL = try writeTemp(makeBinaryPLY(headerLines: header, body: partialFaceBody), ext: "ply")
        defer { try? FileManager.default.removeItem(at: partialIndicesURL) }
        let partialIndicesError = plyError(try {
            _ = try CADTrackingMesh(plyURL: partialIndicesURL, device: device)
            return nil as UniversalMeshLoader.RawGeometry?
        }(), contains: "Truncated")
        XCTAssertEqual(partialIndicesError?.domain, "CADTrackingMesh")
    }

    func testBinaryPLYMissingZPropertyThrows() throws {
        var body = Data()
        for p: SIMD2<Float> in [SIMD2(0, 0), SIMD2(0.1, 0), SIMD2(0, 0.1)] {
            appendF32LE(&body, p.x); appendF32LE(&body, p.y)
        }
        let data = makeBinaryPLY(
            headerLines: [
                "ply",
                "format binary_little_endian 1.0",
                "element vertex 3",
                "property float x",
                "property float y",
                "element face 0",
                "property list uchar int vertex_indices",
            ],
            body: body
        )
        let url = try writeTemp(data, ext: "ply")
        defer { try? FileManager.default.removeItem(at: url) }
        let error = plyError(try {
            _ = try CADTrackingMesh(plyURL: url, device: device)
            return nil as UniversalMeshLoader.RawGeometry?
        }(), contains: "x/y/z")
        XCTAssertEqual(error?.domain, "CADTrackingMesh")
    }

    func testBinaryPLYOutOfBoundsFaceIndexThrows() throws {
        var body = Data()
        for p: SIMD3<Float> in [SIMD3(0, 0, 0), SIMD3(0.1, 0, 0), SIMD3(0, 0.1, 0)] {
            appendF32LE(&body, p.x); appendF32LE(&body, p.y); appendF32LE(&body, p.z)
        }
        let header = [
            "ply",
            "format binary_little_endian 1.0",
            "element vertex 3",
            "property float x",
            "property float y",
            "property float z",
            "element face 1",
            "property list uchar int vertex_indices",
        ]
        var outOfRangeBody = body
        outOfRangeBody.append(3)
        appendU32LE(&outOfRangeBody, 0)
        appendU32LE(&outOfRangeBody, 1)
        appendU32LE(&outOfRangeBody, 5)
        let url = try writeTemp(makeBinaryPLY(headerLines: header, body: outOfRangeBody), ext: "ply")
        defer { try? FileManager.default.removeItem(at: url) }
        let error = plyError(try {
            _ = try CADTrackingMesh(plyURL: url, device: device)
            return nil as UniversalMeshLoader.RawGeometry?
        }(), contains: "out of range")
        XCTAssertEqual(error?.domain, "CADTrackingMesh")

        var negativeBody = body
        negativeBody.append(3)
        appendU32LE(&negativeBody, 0)
        appendU32LE(&negativeBody, 1)
        appendU32LE(&negativeBody, UInt32.max)
        let negativeURL = try writeTemp(makeBinaryPLY(headerLines: header, body: negativeBody), ext: "ply")
        defer { try? FileManager.default.removeItem(at: negativeURL) }
        let negativeError = plyError(try {
            _ = try CADTrackingMesh(plyURL: negativeURL, device: device)
            return nil as UniversalMeshLoader.RawGeometry?
        }(), contains: "out of range")
        XCTAssertEqual(negativeError?.domain, "CADTrackingMesh")
    }

    private func appendI32LE(_ data: inout Data, _ value: Int32) {
        var le = value.littleEndian
        withUnsafeBytes(of: &le) { data.append(contentsOf: $0) }
    }

    func testASCIIPLYNegativeElementCountsThrowCleanly() throws {
        let negativeVertices = """
        ply
        format ascii 1.0
        element vertex -1
        property float x
        property float y
        property float z
        element face 0
        property list uchar int vertex_indices
        end_header
        """
        let vertexURL = try writeTemp(Data((negativeVertices + "\n").utf8), ext: "ply")
        defer { try? FileManager.default.removeItem(at: vertexURL) }
        XCTAssertThrowsError(try CADTrackingMesh(plyURL: vertexURL, device: device)) { error in
            let nsError = error as NSError
            XCTAssertEqual(nsError.domain, "CADTrackingMesh")
            XCTAssertEqual(nsError.code, 17)
        }

        let negativeFaces = """
        ply
        format ascii 1.0
        element vertex 3
        property float x
        property float y
        property float z
        element face -1
        property list uchar int vertex_indices
        end_header
        0 0 0
        0.1 0 0
        0 0.1 0
        """
        let faceURL = try writeTemp(Data(negativeFaces.utf8), ext: "ply")
        defer { try? FileManager.default.removeItem(at: faceURL) }
        XCTAssertThrowsError(try CADTrackingMesh(plyURL: faceURL, device: device)) { error in
            let nsError = error as NSError
            XCTAssertEqual(nsError.domain, "CADTrackingMesh")
            XCTAssertEqual(nsError.code, 17)
        }
    }

    func testASCIIPLYHugeFaceCountAndMalformedFacesDoNotTrap() throws {
        let overflowingFaceCount = """
        ply
        format ascii 1.0
        element vertex 3
        property float x
        property float y
        property float z
        element face 3074457345618258603
        property list uchar int vertex_indices
        end_header
        0 0 0
        0.1 0 0
        0 0.1 0
        3 0 1 2
        """
        let overflowURL = try writeTemp(Data(overflowingFaceCount.utf8), ext: "ply")
        defer { try? FileManager.default.removeItem(at: overflowURL) }
        let overflowMesh = try CADTrackingMesh(plyURL: overflowURL, device: device)
        XCTAssertEqual(overflowMesh.triangleCount, 1)
        XCTAssertEqual(overflowMesh.vertices.count, 3)

        let malformedFaces = """
        ply
        format ascii 1.0
        element vertex 3
        property float x
        property float y
        property float z
        element face 4
        property list uchar int vertex_indices
        end_header
        0 0 0
        0.1 0 0
        0 0.1 0
        9223372036854775807 0 1 2
        3 0 1 99
        3 -1 0 1
        3 0 1 2
        """
        let malformedURL = try writeTemp(Data(malformedFaces.utf8), ext: "ply")
        defer { try? FileManager.default.removeItem(at: malformedURL) }
        let malformedMesh = try CADTrackingMesh(plyURL: malformedURL, device: device)
        XCTAssertEqual(malformedMesh.triangleCount, 1)
        XCTAssertEqual(malformedMesh.vertices.count, 3)
        XCTAssertEqual(Array(malformedMesh.indices.prefix(3)), [0, 1, 2])
    }

    func testASCIIPLYOutOfBoundsPropertyColumnsAreSkipped() throws {
        let ascii = """
        ply
        format ascii 1.0
        element vertex 4
        property float a
        property float b
        property float c
        property float x
        property float y
        property float z
        element face 1
        property list uchar int vertex_indices
        end_header
        0 0 0
        0 0 0 0.1 0 0
        0 0 0 0 0.1 0
        0 0 0 0 0 0.05
        3 0 1 2
        """
        let url = try writeTemp(Data(ascii.utf8), ext: "ply")
        defer { try? FileManager.default.removeItem(at: url) }
        let mesh = try CADTrackingMesh(plyURL: url, device: device)
        XCTAssertEqual(mesh.vertices.count, 3)
        XCTAssertEqual(mesh.triangleCount, 1)
        XCTAssertEqual(mesh.dimensionsMeters.x, 0.1, accuracy: 1e-5)
        XCTAssertEqual(mesh.dimensionsMeters.y, 0.1, accuracy: 1e-5)
        XCTAssertEqual(mesh.dimensionsMeters.z, 0.05, accuracy: 1e-5)
    }

    func testBinaryPLYIntegerCoordinatePropertiesLoad() throws {
        var body = Data()
        let points: [(Int32, Int32, Int32)] = [(-10, 0, 0), (90, 0, 0), (-10, 40, 0)]
        for p in points {
            appendI32LE(&body, p.0)
            appendI32LE(&body, p.1)
            appendI32LE(&body, p.2)
        }
        body.append(3)
        appendU32LE(&body, 0)
        appendU32LE(&body, 1)
        appendU32LE(&body, 2)
        let data = makeBinaryPLY(
            headerLines: [
                "ply",
                "format binary_little_endian 1.0",
                "element vertex 3",
                "property int x",
                "property int y",
                "property int z",
                "element face 1",
                "property list uchar int vertex_indices",
            ],
            body: body
        )
        let url = try writeTemp(data, ext: "ply")
        defer { try? FileManager.default.removeItem(at: url) }
        let mesh = try CADTrackingMesh(plyURL: url, device: device)
        XCTAssertEqual(mesh.triangleCount, 1)
        XCTAssertEqual(mesh.vertices.count, 3)
        XCTAssertEqual(mesh.vertices[0].x, -10, accuracy: 1e-5)
        XCTAssertEqual(mesh.vertices[1].x, 90, accuracy: 1e-5)
        XCTAssertEqual(mesh.vertices[2].y, 40, accuracy: 1e-5)
        XCTAssertEqual(mesh.dimensionsMeters.x, 100, accuracy: 1e-4)
        XCTAssertEqual(mesh.dimensionsMeters.y, 40, accuracy: 1e-4)
    }

    func testBinaryPLYUnsignedCharCoordinatesAreNotColorScaled() throws {
        var body = Data([
            0, 0, 0,
            100, 0, 0,
            0, 50, 0,
            3,
        ])
        appendU32LE(&body, 0)
        appendU32LE(&body, 1)
        appendU32LE(&body, 2)
        let data = makeBinaryPLY(
            headerLines: [
                "ply",
                "format binary_little_endian 1.0",
                "element vertex 3",
                "property uchar x",
                "property uchar y",
                "property uchar z",
                "element face 1",
                "property list uchar int vertex_indices",
            ],
            body: body
        )
        let url = try writeTemp(data, ext: "ply")
        defer { try? FileManager.default.removeItem(at: url) }
        let mesh = try CADTrackingMesh(plyURL: url, device: device)
        XCTAssertEqual(mesh.triangleCount, 1)
        XCTAssertEqual(mesh.dimensionsMeters.x, 100, accuracy: 1e-4)
        XCTAssertEqual(mesh.dimensionsMeters.y, 50, accuracy: 1e-4)
    }

    func testBinaryPLYNonZeroDataSliceParsesCorrectly() throws {
        var body = Data()
        for p: SIMD3<Float> in [SIMD3(1, 2, 3), SIMD3(4, 5, 6), SIMD3(7, 8, 9)] {
            appendF32LE(&body, p.x); appendF32LE(&body, p.y); appendF32LE(&body, p.z)
        }
        body.append(contentsOf: [3, 0, 1, 2])
        let ply = makeBinaryPLY(
            headerLines: [
                "ply",
                "format binary_little_endian 1.0",
                "element vertex 3",
                "property float x",
                "property float y",
                "property float z",
                "element face 1",
                "property list uchar uchar vertex_indices",
            ],
            body: body
        )
        var padded = Data(repeating: 0xAA, count: 17)
        padded.append(ply)
        let slice = padded[17...]
        XCTAssertEqual(slice.startIndex, 17)

        let parsed = try CADTrackingMesh.parseBinaryOrAsciiPLY(data: slice)
        XCTAssertEqual(parsed.vertices.count, 3)
        XCTAssertEqual(parsed.vertices[0], SIMD3<Float>(1, 2, 3))
        XCTAssertEqual(parsed.vertices[2], SIMD3<Float>(7, 8, 9))
        XCTAssertEqual(parsed.indices, [0, 1, 2])

        // Truncated slice still throws cleanly without offset misalignment.
        let truncatedSlice = padded[17..<(padded.count - 1)]
        XCTAssertThrowsError(try CADTrackingMesh.parseBinaryOrAsciiPLY(data: truncatedSlice)) { error in
            let nsError = error as NSError
            XCTAssertEqual(nsError.domain, "CADTrackingMesh")
            XCTAssertTrue(nsError.localizedDescription.contains("Truncated"))
        }
    }

    func testASCIIPLYSkippedVertexRowRejectsOutOfRangeFaceIndex() throws {
        let ascii = """
        ply
        format ascii 1.0
        element vertex 4
        property float x
        property float y
        property float z
        element face 2
        property list uchar int vertex_indices
        end_header
        0 0
        0 0 0
        0.1 0 0
        0 0.1 0
        3 0 1 3
        3 0 1 2
        """
        let parsed = try CADTrackingMesh.parseBinaryOrAsciiPLY(data: Data(ascii.utf8))
        XCTAssertEqual(parsed.vertices.count, 3)
        // First face references index 3 (< declared vertexCount 4, but >= parsed vertices.count 3) and must be skipped.
        XCTAssertEqual(parsed.indices, [0, 1, 2])
    }

    func testBinaryPLYRejectsFloatingPointFaceListTypes() {
        var vertexBody = Data()
        for p: SIMD3<Float> in [SIMD3(0, 0, 0), SIMD3(0.1, 0, 0), SIMD3(0, 0.1, 0)] {
            appendF32LE(&vertexBody, p.x); appendF32LE(&vertexBody, p.y); appendF32LE(&vertexBody, p.z)
        }
        let cases: [(countType: String, indexType: String, expected: String)] = [
            ("float", "int", "Unsupported PLY face count type"),
            ("float32", "int", "Unsupported PLY face count type"),
            ("double", "int", "Unsupported PLY face count type"),
            ("float64", "int", "Unsupported PLY face count type"),
            ("uchar", "float", "Unsupported PLY face index type"),
            ("uchar", "float32", "Unsupported PLY face index type"),
            ("uchar", "double", "Unsupported PLY face index type"),
            ("uchar", "float64", "Unsupported PLY face index type"),
        ]
        for testCase in cases {
            let data = makeBinaryPLY(
                headerLines: [
                    "ply",
                    "format binary_little_endian 1.0",
                    "element vertex 3",
                    "property float x",
                    "property float y",
                    "property float z",
                    "element face 0",
                    "property list \(testCase.countType) \(testCase.indexType) vertex_indices",
                ],
                body: vertexBody
            )
            XCTAssertThrowsError(try CADTrackingMesh.parseBinaryOrAsciiPLY(data: data)) { error in
                let nsError = error as NSError
                XCTAssertEqual(nsError.domain, "CADTrackingMesh")
                XCTAssertEqual(nsError.code, 18)
                XCTAssertTrue(
                    nsError.localizedDescription.contains(testCase.expected),
                    "Expected '\(testCase.expected)' in '\(nsError.localizedDescription)'"
                )
            }
        }
    }

    func testPLYRejectsMalformedNonNumericAndOverflowingCounts() {
        let cases: [(vertex: String, face: String, expected: String)] = [
            ("abc", "0", "Invalid PLY vertex count"),
            ("3", "xyz", "Invalid PLY face count"),
            ("999999999999999999999999", "0", "Invalid PLY vertex count"),
            ("3", "999999999999999999999999", "Invalid PLY face count"),
            ("\(Int(UInt32.max) + 1)", "0", "UInt32 index limit"),
        ]
        for format in ["binary_little_endian 1.0", "ascii 1.0"] {
            for testCase in cases {
                let data = makeBinaryPLY(
                    headerLines: [
                        "ply",
                        "format \(format)",
                        "element vertex \(testCase.vertex)",
                        "property float x",
                        "property float y",
                        "property float z",
                        "element face \(testCase.face)",
                    ],
                    body: Data()
                )
                XCTAssertThrowsError(try CADTrackingMesh.parseBinaryOrAsciiPLY(data: data)) { error in
                    let nsError = error as NSError
                    XCTAssertEqual(nsError.domain, "CADTrackingMesh")
                    XCTAssertEqual(nsError.code, 17)
                    XCTAssertTrue(
                        nsError.localizedDescription.contains(testCase.expected),
                        "Expected '\(testCase.expected)' in '\(nsError.localizedDescription)'"
                    )
                }
            }
        }
    }

    func testModelIONegativeScaleFlipsWindingAndNormalUsesInverseTranspose() throws {
        let usda = """
        #usda 1.0
        (
            defaultPrim = "Root"
        )

        def Xform "Root"
        {
            float3 xformOp:scale = (-2, 1, 1)
            uniform token[] xformOpOrder = ["xformOp:scale"]

            def Mesh "Triangle"
            {
                int[] faceVertexCounts = [3]
                int[] faceVertexIndices = [0, 1, 2]
                point3f[] points = [(0, 0, 0), (0.2, 0, 0), (0, 0.1, 0)]
                normal3f[] normals = [(0.70710678, 0.70710678, 0), (0.70710678, 0.70710678, 0), (0.70710678, 0.70710678, 0)] (
                    interpolation = "vertex"
                )
            }
        }
        """
        let url = try writeTemp(Data(usda.utf8), ext: "usda")
        defer { try? FileManager.default.removeItem(at: url) }
        let mesh = try UniversalMeshLoader.loadTrackingMesh(
            from: url, unitMode: .meters, upAxisMode: .zUp, device: device
        )
        XCTAssertEqual(mesh.triangleCount, 1)
        XCTAssertEqual(mesh.vertices.count, 3)
        XCTAssertEqual(Array(mesh.indices.prefix(3)), [0, 2, 1])
        XCTAssertEqual(mesh.normals[0].x, -0.4472136, accuracy: 1e-4)
        XCTAssertEqual(mesh.normals[0].y, 0.8944272, accuracy: 1e-4)
        XCTAssertEqual(mesh.dimensionsMeters.x, 0.4, accuracy: 1e-5)
        XCTAssertEqual(mesh.dimensionsMeters.y, 0.1, accuracy: 1e-5)
    }

    func testNormalizeFiniteSafeNormals() throws {
        let raw = cubeRaw(lo: SIMD3<Float>(0, 0, 0), hi: SIMD3<Float>(0.1, 0.1, 0.1))
        let huge = SIMD3<Float>(3e38, 3e38, 3e38)
        let rawWithHugeNormals = UniversalMeshLoader.RawGeometry(
            vertices: raw.vertices,
            normals: [SIMD3<Float>](repeating: huge, count: raw.vertices.count),
            colors: [],
            indices: raw.indices
        )
        let normalized = try UniversalMeshLoader.normalize(
            raw: rawWithHugeNormals,
            fileExtension: "stl",
            unitMode: .meters,
            upAxisMode: .zUp
        )
        XCTAssertEqual(normalized.normals.count, normalized.vertices.count)
        for normal in normalized.normals {
            XCTAssertTrue(normal.x.isFinite && normal.y.isFinite && normal.z.isFinite)
            let length = simd_length(normal)
            XCTAssertEqual(length, 1, accuracy: 1e-4)
        }
    }

    // MARK: - USD / USDZ Stage Metadata Parsing

    private func makeUSDAMesh(
        headerMetadata: String,
        size: SIMD3<Float>
    ) -> String {
        """
        #usda 1.0
        (
            \(headerMetadata)
        )

        def Mesh "Tetra"
        {
            int[] faceVertexCounts = [3, 3, 3, 3]
            int[] faceVertexIndices = [0, 2, 1, 0, 1, 3, 1, 2, 3, 0, 3, 2]
            point3f[] points = [(0, 0, 0), (\(size.x), 0, 0), (0, \(size.y), 0), (0, 0, \(size.z))]
        }
        """
    }

    private func makeStoredZip(filename: String, payload: Data, comment: Data = Data()) -> Data {
        let nameData = Data(filename.utf8)
        var crc: UInt32 = 0xFFFFFFFF
        for byte in payload {
            crc ^= UInt32(byte)
            for _ in 0..<8 {
                crc = (crc & 1) != 0 ? ((crc >> 1) ^ 0xEDB88320) : (crc >> 1)
            }
        }
        crc = ~crc

        func appendU16(_ d: inout Data, _ v: UInt16) {
            var le = v.littleEndian
            withUnsafeBytes(of: &le) { d.append(contentsOf: $0) }
        }
        func appendU32(_ d: inout Data, _ v: UInt32) {
            var le = v.littleEndian
            withUnsafeBytes(of: &le) { d.append(contentsOf: $0) }
        }

        var zip = Data()
        // Local file header
        appendU32(&zip, 0x04034B50)
        appendU16(&zip, 20) // version needed
        appendU16(&zip, 0)  // flags
        appendU16(&zip, 0)  // method: store
        appendU16(&zip, 0)  // mod time
        appendU16(&zip, 0)  // mod date
        appendU32(&zip, crc)
        appendU32(&zip, UInt32(payload.count))
        appendU32(&zip, UInt32(payload.count))
        appendU16(&zip, UInt16(nameData.count))
        appendU16(&zip, 0)  // extra len
        zip.append(nameData)
        zip.append(payload)

        let cdOffset = zip.count
        // Central directory header
        appendU32(&zip, 0x02014B50)
        appendU16(&zip, 20)
        appendU16(&zip, 20)
        appendU16(&zip, 0)
        appendU16(&zip, 0)
        appendU16(&zip, 0)
        appendU16(&zip, 0)
        appendU32(&zip, crc)
        appendU32(&zip, UInt32(payload.count))
        appendU32(&zip, UInt32(payload.count))
        appendU16(&zip, UInt16(nameData.count))
        appendU16(&zip, 0)
        appendU16(&zip, 0)
        appendU16(&zip, 0)
        appendU16(&zip, 0)
        appendU32(&zip, 0)
        appendU32(&zip, 0) // local header offset
        zip.append(nameData)
        let cdSize = zip.count - cdOffset

        // End of central directory
        appendU32(&zip, 0x06054B50)
        appendU16(&zip, 0)
        appendU16(&zip, 0)
        appendU16(&zip, 1)
        appendU16(&zip, 1)
        appendU32(&zip, UInt32(cdSize))
        appendU32(&zip, UInt32(cdOffset))
        appendU16(&zip, UInt16(comment.count))
        zip.append(comment)
        return zip
    }

    func testUSDAMetersPerUnitCentimetersAndInchesUnderAuto() throws {
        // 16 x 10 x 5 cm part (Y-up): rawMax = 16 > 4 would have shrunk by 0.001 without metadata.
        let cmUSDA = makeUSDAMesh(
            headerMetadata: """
            defaultPrim = "Tetra"
            metersPerUnit = 0.01
            upAxis = "Y"
            """,
            size: SIMD3<Float>(16, 10, 5)
        )
        let cmURL = try writeTemp(Data(cmUSDA.utf8), ext: "usda")
        defer { try? FileManager.default.removeItem(at: cmURL) }

        let cmMesh = try UniversalMeshLoader.loadTrackingMesh(
            from: cmURL, unitMode: .auto, upAxisMode: .auto, device: device
        )
        XCTAssertEqual(cmMesh.dimensionsMeters.x, 0.16, accuracy: 1e-4)
        XCTAssertEqual(cmMesh.dimensionsMeters.z, 0.10, accuracy: 1e-4)
        XCTAssertEqual(cmMesh.dimensionsMeters.y, 0.05, accuracy: 1e-4)

        // 6 x 4 x 2 inch part (Z-up)
        let inUSDA = makeUSDAMesh(
            headerMetadata: """
            defaultPrim = "Tetra"
            metersPerUnit = 0.0254
            upAxis = "Z"
            """,
            size: SIMD3<Float>(6, 4, 2)
        )
        let inURL = try writeTemp(Data(inUSDA.utf8), ext: "usda")
        defer { try? FileManager.default.removeItem(at: inURL) }

        let inMesh = try UniversalMeshLoader.loadTrackingMesh(
            from: inURL, unitMode: .auto, upAxisMode: .auto, device: device
        )
        XCTAssertEqual(inMesh.dimensionsMeters.x, 6.0 * 0.0254, accuracy: 1e-4)
        XCTAssertEqual(inMesh.dimensionsMeters.y, 4.0 * 0.0254, accuracy: 1e-4)
        XCTAssertEqual(inMesh.dimensionsMeters.z, 2.0 * 0.0254, accuracy: 1e-4)
    }

    func testUSDAMetersPerUnitOnePreservesLargeMetricMeshAndExplicitModeOverrides() throws {
        let usda = makeUSDAMesh(
            headerMetadata: """
            defaultPrim = "Tetra"
            # metersPerUnit = 999
            customLayerData = {
                double metersPerUnit = 999
                string upAxis = "Y"
            }
            metersPerUnit = 1.0
            upAxis = "Z"
            """,
            size: SIMD3<Float>(6.0, 2.0, 1.0)
        )
        let url = try writeTemp(Data(usda.utf8), ext: "usda")
        defer { try? FileManager.default.removeItem(at: url) }

        let autoMesh = try UniversalMeshLoader.loadTrackingMesh(
            from: url, unitMode: .auto, upAxisMode: .auto, device: device
        )
        XCTAssertEqual(autoMesh.dimensionsMeters.x, 6.0, accuracy: 1e-4)
        XCTAssertEqual(autoMesh.dimensionsMeters.y, 2.0, accuracy: 1e-4)
        XCTAssertEqual(autoMesh.dimensionsMeters.z, 1.0, accuracy: 1e-4)

        // Explicit unitMode and upAxisMode must override stage metadata.
        let overrideMesh = try UniversalMeshLoader.loadTrackingMesh(
            from: url, unitMode: .millimeters, upAxisMode: .yUp, device: device
        )
        XCTAssertEqual(overrideMesh.dimensionsMeters.x, 0.006, accuracy: 1e-5)
        XCTAssertEqual(overrideMesh.dimensionsMeters.z, 0.002, accuracy: 1e-5)
        XCTAssertEqual(overrideMesh.dimensionsMeters.y, 0.001, accuracy: 1e-5)
    }

    func testUSDZArchiveReadsEmbeddedUSDAMetadataUnderAuto() throws {
        let usda = makeUSDAMesh(
            headerMetadata: """
            defaultPrim = "Tetra"
            metersPerUnit = 0.01
            upAxis = "Z"
            """,
            size: SIMD3<Float>(16, 8, 4)
        )
        let usdzData = makeStoredZip(filename: "part.usda", payload: Data(usda.utf8))
        let url = try writeTemp(usdzData, ext: "usdz")
        defer { try? FileManager.default.removeItem(at: url) }

        let metadata = UniversalMeshLoader.readUSDStageMetadata(from: url)
        XCTAssertEqual(metadata.metersPerUnit ?? -1, 0.01, accuracy: 1e-6)
        XCTAssertEqual(metadata.upAxis, .zUp)

        let mesh = try UniversalMeshLoader.loadTrackingMesh(
            from: url, unitMode: .auto, upAxisMode: .auto, device: device
        )
        XCTAssertEqual(mesh.dimensionsMeters.x, 0.16, accuracy: 1e-4)
        XCTAssertEqual(mesh.dimensionsMeters.y, 0.08, accuracy: 1e-4)
        XCTAssertEqual(mesh.dimensionsMeters.z, 0.04, accuracy: 1e-4)
    }

    private func wrapLiteralUSDLZ4(_ raw: [UInt8]) -> Data {
        // nChunks = 0 (single raw LZ4 block with literal-only sequence)
        var out = Data([0])
        let len = raw.count
        if len < 15 {
            out.append(UInt8(len << 4))
        } else {
            out.append(0xF0)
            var rem = len - 15
            while rem >= 255 {
                out.append(255)
                rem -= 255
            }
            out.append(UInt8(rem))
        }
        out.append(contentsOf: raw)
        return out
    }

    private func encodeCrateInts(_ values: [Int32]) -> Data {
        // Encode all deltas as 4-byte Int32 (code = 3) with commonValue = 0.
        let count = values.count
        let codesBytes = (count + 3) / 4
        var encoded = [UInt8](repeating: 0, count: 4 + codesBytes)
        for i in 0..<count {
            encoded[4 + (i >> 2)] |= UInt8(3 << ((i & 3) * 2))
        }
        var prev: Int32 = 0
        for v in values {
            let delta = v &- prev
            prev = v
            var le = delta.littleEndian
            withUnsafeBytes(of: &le) { encoded.append(contentsOf: $0) }
        }
        let comp = wrapLiteralUSDLZ4(encoded)
        var section = Data()
        var compSize = UInt64(comp.count).littleEndian
        withUnsafeBytes(of: &compSize) { section.append(contentsOf: $0) }
        section.append(comp)
        return section
    }

    private func makeSyntheticCrate(
        metersPerUnit: Double,
        inlineMetersPerUnit: Bool,
        upAxisToken: String
    ) -> Data {
        func appendU64(_ d: inout Data, _ v: UInt64) {
            var le = v.littleEndian
            withUnsafeBytes(of: &le) { d.append(contentsOf: $0) }
        }

        // Header (88 bytes): "PXR-USDC", version 0.8.0, tocOffset placeholder at 16..24
        var file = Data("PXR-USDC".utf8)
        file.append(contentsOf: [0, 8, 0, 0, 0, 0, 0, 0])
        file.append(Data(count: 72))

        // Out-of-line Double value for metersPerUnit at offset 88
        let mpuOffset = UInt64(file.count)
        var mpuBits = metersPerUnit.bitPattern.littleEndian
        withUnsafeBytes(of: &mpuBits) { file.append(contentsOf: $0) }

        // TOKENS: ["metersPerUnit", "upAxis", upAxisToken]
        let tokensStart = file.count
        var tokenBytes: [UInt8] = []
        for tok in ["metersPerUnit", "upAxis", upAxisToken] {
            tokenBytes.append(contentsOf: tok.utf8)
            tokenBytes.append(0)
        }
        let tokensComp = wrapLiteralUSDLZ4(tokenBytes)
        appendU64(&file, 3)
        appendU64(&file, UInt64(tokenBytes.count))
        appendU64(&file, UInt64(tokensComp.count))
        file.append(tokensComp)
        let tokensSize = file.count - tokensStart

        // FIELDS: 2 fields -> (token 0, double metersPerUnit), (token 1, inlined token 2)
        let fieldsStart = file.count
        appendU64(&file, 2)
        file.append(encodeCrateInts([0, 1]))
        let mpuRep: UInt64
        if inlineMetersPerUnit {
            let fBits = UInt64(Float(metersPerUnit).bitPattern)
            mpuRep = (UInt64(1) << 62) | (UInt64(9) << 48) | fBits
        } else {
            mpuRep = (UInt64(9) << 48) | mpuOffset
        }
        let upRep: UInt64 = (UInt64(1) << 62) | (UInt64(11) << 48) | 2
        var repsBytes: [UInt8] = []
        for rep in [mpuRep, upRep] {
            var le = rep.littleEndian
            withUnsafeBytes(of: &le) { repsBytes.append(contentsOf: $0) }
        }
        let repsComp = wrapLiteralUSDLZ4(repsBytes)
        appendU64(&file, UInt64(repsComp.count))
        file.append(repsComp)
        let fieldsSize = file.count - fieldsStart

        // FIELDSETS: [0, 1, -1]
        let fieldSetsStart = file.count
        appendU64(&file, 3)
        file.append(encodeCrateInts([0, 1, -1]))
        let fieldSetsSize = file.count - fieldSetsStart

        // SPECS: 1 pseudo-root spec (pathIndex=0, fieldSetIndex=0, specType=7)
        let specsStart = file.count
        appendU64(&file, 1)
        file.append(encodeCrateInts([0]))
        file.append(encodeCrateInts([0]))
        file.append(encodeCrateInts([7]))
        let specsSize = file.count - specsStart

        // TOC
        let tocOffset = UInt64(file.count)
        let sections: [(String, Int, Int)] = [
            ("TOKENS", tokensStart, tokensSize),
            ("FIELDS", fieldsStart, fieldsSize),
            ("FIELDSETS", fieldSetsStart, fieldSetsSize),
            ("SPECS", specsStart, specsSize),
        ]
        appendU64(&file, UInt64(sections.count))
        for (name, start, size) in sections {
            var nameBytes = Array(name.utf8)
            while nameBytes.count < 16 { nameBytes.append(0) }
            file.append(contentsOf: nameBytes.prefix(16))
            appendU64(&file, UInt64(start))
            appendU64(&file, UInt64(size))
        }

        var tocLE = tocOffset.littleEndian
        file.replaceSubrange(16..<24, with: Data(bytes: &tocLE, count: 8))
        return file
    }

    func testUSDCCrateBinaryMetadataParserReadsMetersPerUnitAndUpAxis() {
        let inchZ = makeSyntheticCrate(metersPerUnit: 0.0254, inlineMetersPerUnit: false, upAxisToken: "Z")
        let metaInchZ = UniversalMeshLoader.readUSDStageMetadata(data: inchZ)
        XCTAssertEqual(metaInchZ.metersPerUnit ?? -1, 0.0254, accuracy: 1e-6)
        XCTAssertEqual(metaInchZ.upAxis, .zUp)

        let meterY = makeSyntheticCrate(metersPerUnit: 1.0, inlineMetersPerUnit: true, upAxisToken: "Y")
        let metaMeterY = UniversalMeshLoader.readUSDStageMetadata(data: meterY)
        XCTAssertEqual(metaMeterY.metersPerUnit ?? -1, 1.0, accuracy: 1e-6)
        XCTAssertEqual(metaMeterY.upAxis, .yUp)

        // Also verify USDZ wrapping a binary USDC root layer.
        let usdzCrate = makeStoredZip(filename: "assembly.usdc", payload: inchZ)
        let metaUSDZ = UniversalMeshLoader.readUSDStageMetadata(data: usdzCrate)
        XCTAssertEqual(metaUSDZ.metersPerUnit ?? -1, 0.0254, accuracy: 1e-6)
        XCTAssertEqual(metaUSDZ.upAxis, .zUp)
    }

    func testRealAppleUSDCCrateFixtureAndHardeningGuards() throws {
        // Real Crate 0.8.0 .usdc generated by Apple /usr/bin/usdcat:
        // metersPerUnit = 0.01, upAxis = "Z", Tetra (16 x 8 x 4 cm -> 0.16 x 0.08 x 0.04 m).
        let b64 = "UFhSLVVTREMACAAAAAAAAAwDAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAHsUrkfheoQ/AQAAAAAAAAACAAAAAwAAAAAAAAAMAAAADQAAAA4AAAAEAAAAAAAAAAMAAAADAAAAAwAAAAMAAAAMAAAAAAAAAAAAAAACAAAAAQAAAAAAAAABAAAAAwAAAAEAAAACAAAAAwAAAAAAAAADAAAAAgAAAAQAAAAAAAAAAAAAAAAAAAAAAAAAAACAQQAAAAAAAAAAAAAAAAAAAEEAAAAAAAAAAAAAAAAAAIBAFAAAAAAAAACzAAAAAAAAALEAAAAAAAAAAPSROy0pAGRlZmF1bHRQcmltAFRldHJhAG1ldGVyc1BlclVuaXQAdXBBeGlzAFoAcHJpbUNoaWxkcmVuAABzcGVjaWZpZXIAdHlwZU5hbWUATWVzaABwcm9wZXJ0aWVzAGZhY2VWZXJ0ZXhDb3VudHMAZmFjZVZlcnRleEluZGljZXMAcG9pbnRzAGN1c3RvbQBpbnRbXQB2YXJpYWJpbGl0eZ0AsABwb2ludDNmW10AAAAAAAAAAAAOAAAAAAAAABUAAAAAAAAAAPADAgAAABFEVQUBAQEE+ggBAPcJVgAAAAAAAAAAIAIAAQAwC0BYBwBBAAkABQgAMQtAYAgAESkGAFAAACpACgcAQQALQGwIAAQYADEBQBAQACELQAcAQQAsQIAJADMDgJgIABETCACgC0DQAAAAAAAYgBgAAAAAAAAAGwAAAAAAAAAA8AkBAAAAAQUFFFRVAPwF+Qj1CAL0CAX9BPIFAAAAAAAAAAUAAAAAAAAACQAAAAAAAAAAcAEAAAABAAALAAAAAAAAAACQ/////xUAB/vyCwAAAAAAAAAAkAAAAAARAf8B/gUAAAAAAAAACQAAAAAAAAAAcAEAAAABAAAKAAAAAAAAAACABQAAABEAAAQLAAAAAAAAAACQAAAAABUAB//7BgAAAAAAAABUT0tFTlMAAAAAAAAAAAAACAEAAAAAAADJAAAAAAAAAFNUUklOR1MAAAAAAAAAAADRAQAAAAAAAAgAAAAAAAAARklFTERTAAAAAAAAAAAAANkBAAAAAAAAgwAAAAAAAABGSUVMRFNFVFMAAAAAAAAAXAIAAAAAAAArAAAAAAAAAFBBVEhTAAAAAAAAAAAAAACHAgAAAAAAAEcAAAAAAAAAU1BFQ1MAAAAAAAAAAAAAAM4CAAAAAAAAPgAAAAAAAAA="
        let usdcData = try XCTUnwrap(Data(base64Encoded: b64))

        let meta = UniversalMeshLoader.readUSDStageMetadata(data: usdcData)
        XCTAssertEqual(meta.metersPerUnit ?? -1, 0.01, accuracy: 1e-6)
        XCTAssertEqual(meta.upAxis, .zUp)

        let usdcURL = try writeTemp(usdcData, ext: "usdc")
        defer { try? FileManager.default.removeItem(at: usdcURL) }
        let mesh = try UniversalMeshLoader.loadTrackingMesh(
            from: usdcURL, unitMode: .auto, upAxisMode: .auto, device: device
        )
        XCTAssertEqual(mesh.dimensionsMeters.x, 0.16, accuracy: 1e-4)
        XCTAssertEqual(mesh.dimensionsMeters.y, 0.08, accuracy: 1e-4)
        XCTAssertEqual(mesh.dimensionsMeters.z, 0.04, accuracy: 1e-4)

        // EOCD fallback must skip a false 0x06054B50 signature inside the ZIP comment.
        var fakeSigComment = Data([0x50, 0x4B, 0x05, 0x06])
        fakeSigComment.append(Data(repeating: 0xAA, count: 24))
        var ddZip = makeStoredZip(filename: "part.usdc", payload: usdcData, comment: fakeSigComment)
        // Set bit 3 (data descriptor) in local header flags so fast path yields to EOCD fallback.
        ddZip[6] |= 0x08
        let ddMeta = UniversalMeshLoader.readUSDStageMetadata(data: ddZip)
        XCTAssertEqual(ddMeta.metersPerUnit ?? -1, 0.01, accuracy: 1e-6)
        XCTAssertEqual(ddMeta.upAxis, .zUp)

        // Truncated LZ4 literal extension byte (255 at EOF) must fail cleanly instead of hanging/passing.
        let truncatedLiteral: [UInt8] = [0x00, 0xF0, 0xFF]
        truncatedLiteral.withUnsafeBytes { buf in
            XCTAssertNil(UniversalMeshLoader.decompressUSDLZ4(
                buf, offset: 0, compressedSize: buf.count, maxOutputSize: 1024
            ))
        }

        // Multi-chunk LZ4 must not allow chunk 2 to back-reference bytes from chunk 1.
        // Chunk 1: 4 literals "ABCD" (token 0x40 + 4 bytes = 5 bytes).
        // Chunk 2: 0 literals + match offset=2 (reaching into chunk 1) + matchLen=4 (token 0x00, off=2).
        let crossChunkRef: [UInt8] = [
            0x02,                   // nChunks = 2
            5, 0, 0, 0,             // chunk 1 len = 5
            0x40, 0x41, 0x42, 0x43, 0x44,
            3, 0, 0, 0,             // chunk 2 len = 3
            0x00, 0x02, 0x00,
        ]
        crossChunkRef.withUnsafeBytes { buf in
            XCTAssertNil(UniversalMeshLoader.decompressUSDLZ4(
                buf, offset: 0, compressedSize: buf.count, maxOutputSize: 64
            ))
        }
    }
}
