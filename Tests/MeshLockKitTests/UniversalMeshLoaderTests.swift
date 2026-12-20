import Compression
import XCTest
import Metal
import simd
@testable import MeshLockKit

final class UniversalMeshLoaderTests: XCTestCase {
    private var device: MTLDevice!

    override func setUpWithError() throws {
        device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
    }

    // Self-contained GLB format test. Real-part checks use explicit local fixtures.
    func testLoadIndexedGLB() throws {
        var json = Data("""
        {"asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0]}],
         "nodes":[{"mesh":0}],"meshes":[{"primitives":[{"attributes":{"POSITION":0},"indices":1}]}],
         "buffers":[{"byteLength":48}],
         "bufferViews":[{"buffer":0,"byteLength":36},{"buffer":0,"byteOffset":36,"byteLength":12}],
         "accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3","min":[0,0,0],"max":[0.2,0.1,0]},
                      {"bufferView":1,"componentType":5125,"count":3,"type":"SCALAR"}]}
        """.utf8)
        while json.count % 4 != 0 { json.append(0x20) }
        var data = Data()
        func word(_ value: UInt32) {
            var bytes = value.littleEndian
            withUnsafeBytes(of: &bytes) { data.append(contentsOf: $0) }
        }
        word(0x46546C67); word(2); word(UInt32(28 + json.count + 48))
        word(UInt32(json.count)); word(0x4E4F534A); data.append(json)
        word(48); word(0x004E4942)
        for v: Float in [0, 0, 0, 0.2, 0, 0, 0, 0.1, 0] { word(v.bitPattern) }
        word(0); word(1); word(2)
        let url = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString + ".glb")
        try data.write(to: url)
        defer { try? FileManager.default.removeItem(at: url) }
        let mesh = try UniversalMeshLoader.loadTrackingMesh(
            from: url, unitMode: .meters, upAxisMode: .auto, device: device
        )
        XCTAssertEqual(mesh.triangleCount, 1)
        XCTAssertEqual(mesh.vertices.count, 3)
        XCTAssertEqual(mesh.normals.count, 3)
        XCTAssertEqual(mesh.colors.count, 3)
        XCTAssertEqual(mesh.dimensionsMeters.x, 0.2, accuracy: 1e-5)
        XCTAssertEqual(mesh.dimensionsMeters.z, 0.1, accuracy: 1e-5)
        XCTAssertEqual(mesh.modelCenter.x, 0, accuracy: 1e-5)
        XCTAssertEqual(mesh.minBounds.z, 0, accuracy: 1e-5)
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
            raw: raw, fileExtension: "glb", unitMode: .meters, upAxisMode: .yUp, device: device
        )
        XCTAssertEqual(mesh.dimensionsMeters.z, 0.4, accuracy: 1e-5)
        XCTAssertEqual(mesh.dimensionsMeters.y, 0.1, accuracy: 1e-5)
        // Z-Up leaves it tall in Y.
        let zUp = try UniversalMeshLoader.normalizeAndBuildMesh(
            raw: raw, fileExtension: "ply", unitMode: .meters, upAxisMode: .zUp, device: device
        )
        XCTAssertEqual(zUp.dimensionsMeters.y, 0.4, accuracy: 1e-5)
        // Auto: .glb defaults to Y-Up, .ply defaults to Z-Up.
        XCTAssertEqual(
            CADUpAxisMode.auto.rotationToZUp(fileExtension: "glb"),
            CADUpAxisMode.yUp.rotationToZUp(fileExtension: "glb")
        )
        XCTAssertEqual(
            CADUpAxisMode.auto.rotationToZUp(fileExtension: "ply"),
            matrix_identity_float3x3
        )
    }

    // MARK: - Decimation guard

    /// Dense subdivided grid sheet: `(n-1)^2 * 2` triangles over `size x size`.
    private func gridRaw(n: Int, size: Float) -> UniversalMeshLoader.RawGeometry {
        var verts: [SIMD3<Float>] = []
        verts.reserveCapacity(n * n)
        for j in 0..<n {
            for i in 0..<n {
                let x = size * Float(i) / Float(n - 1)
                let y = size * Float(j) / Float(n - 1)
                let z = 0.01 * sin(x * 20) * cos(y * 20)
                verts.append(SIMD3<Float>(x, y, z))
            }
        }
        var idx: [UInt32] = []
        idx.reserveCapacity((n - 1) * (n - 1) * 6)
        for j in 0..<(n - 1) {
            for i in 0..<(n - 1) {
                let a = UInt32(j * n + i), b = a + 1, c = a + UInt32(n), d = c + 1
                idx.append(contentsOf: [a, b, c, b, d, c])
            }
        }
        return UniversalMeshLoader.RawGeometry(
            vertices: verts,
            normals: [SIMD3<Float>](repeating: SIMD3<Float>(0, 0, 1), count: verts.count),
            colors: [SIMD3<Float>](repeating: SIMD3<Float>(0.5, 0.5, 0.5), count: verts.count),
            indices: idx
        )
    }

    func testDecimationReducesHighPolyGrid() throws {
        // 230x230 grid = 229^2*2 = 104,882 triangles (> 30k threshold).
        let raw = gridRaw(n: 230, size: 0.2)
        let inputTris = raw.indices.count / 3
        XCTAssertGreaterThan(inputTris, UniversalMeshLoader.decimationTriangleThreshold)

        let mesh = try UniversalMeshLoader.normalizeAndBuildMesh(
            raw: raw, fileExtension: "stl", unitMode: .meters, upAxisMode: .zUp, device: device,
            decimationThreshold: UniversalMeshLoader.decimationTriangleThreshold,
            decimationMaxTriangles: UniversalMeshLoader.decimationMaxTriangles
        )
        XCTAssertLessThanOrEqual(mesh.triangleCount, UniversalMeshLoader.decimationMaxTriangles)
        XCTAssertGreaterThan(mesh.triangleCount, 5_000)
        XCTAssertLessThan(mesh.vertices.count, raw.vertices.count)
        // Geometry stays sane: full XY extent preserved, indices in range.
        XCTAssertEqual(mesh.dimensionsMeters.x, 0.2, accuracy: 0.01)
        XCTAssertEqual(mesh.normals.count, mesh.vertices.count)
        XCTAssertTrue(mesh.indices.allSatisfy { Int($0) < mesh.vertices.count })
        // Normals recomputed to unit length.
        for nrm in mesh.normals {
            XCTAssertEqual(simd_length(nrm), 1, accuracy: 1e-3)
        }
    }

    func testHighPolyGridPassesThroughUntouchedByDefault() throws {
        let raw = gridRaw(n: 230, size: 0.2)
        let inputTris = raw.indices.count / 3
        XCTAssertGreaterThan(inputTris, UniversalMeshLoader.decimationTriangleThreshold)

        let mesh = try UniversalMeshLoader.normalizeAndBuildMesh(
            raw: raw, fileExtension: "stl", unitMode: .meters, upAxisMode: .zUp, device: device
        )
        XCTAssertEqual(mesh.triangleCount, inputTris)
        XCTAssertEqual(mesh.vertices.count, raw.vertices.count)
        XCTAssertEqual(mesh.indices, raw.indices)
    }

    func testDecimationIsDeterministic() {
        let raw = gridRaw(n: 200, size: 0.2)
        let a = UniversalMeshLoader.decimateQuadric(
            vertices: raw.vertices, normals: raw.normals, colors: raw.colors,
            indices: raw.indices, maxTriangles: 25_000
        )
        let b = UniversalMeshLoader.decimateQuadric(
            vertices: raw.vertices, normals: raw.normals, colors: raw.colors,
            indices: raw.indices, maxTriangles: 25_000
        )
        XCTAssertEqual(a.indices, b.indices)
        XCTAssertEqual(a.vertices, b.vertices)
    }

    func testDecimationPreservesThinLayersAndFaceColors() throws {
        // Two 100x100 parallel sheets separated by a gap smaller than a vertex-cluster
        // grid cell (~0.2 / 64 = 3.1 mm). Quadric decimation must keep them distinct.
        let n = 100
        let size: Float = 0.2
        let gap: Float = 0.001
        var verts: [SIMD3<Float>] = []
        var normals: [SIMD3<Float>] = []
        var colors: [SIMD3<Float>] = []
        var idx: [UInt32] = []
        func appendSheet(z: Float, normal: SIMD3<Float>, color: SIMD3<Float>) {
            let base = UInt32(verts.count)
            for j in 0..<n {
                for i in 0..<n {
                    let x = size * Float(i) / Float(n - 1)
                    let y = size * Float(j) / Float(n - 1)
                    verts.append(SIMD3<Float>(x, y, z))
                    normals.append(normal)
                    colors.append(color)
                }
            }
            for j in 0..<(n - 1) {
                for i in 0..<(n - 1) {
                    let a = base + UInt32(j * n + i)
                    let b = a + 1
                    let c = a + UInt32(n)
                    let d = c + 1
                    idx.append(contentsOf: [a, b, c, b, d, c])
                }
            }
        }
        appendSheet(z: 0, normal: SIMD3<Float>(0, 0, -1), color: SIMD3<Float>(0, 0, 1))
        appendSheet(z: gap, normal: SIMD3<Float>(0, 0, 1), color: SIMD3<Float>(1, 0, 0))
        let raw = UniversalMeshLoader.RawGeometry(
            vertices: verts, normals: normals, colors: colors, indices: idx
        )
        XCTAssertGreaterThan(raw.indices.count / 3, UniversalMeshLoader.decimationTriangleThreshold)

        let mesh = try UniversalMeshLoader.normalizeAndBuildMesh(
            raw: raw, fileExtension: "stl", unitMode: .meters, upAxisMode: .zUp, device: device,
            decimationThreshold: UniversalMeshLoader.decimationTriangleThreshold,
            decimationMaxTriangles: UniversalMeshLoader.decimationMaxTriangles
        )
        XCTAssertLessThanOrEqual(mesh.triangleCount, UniversalMeshLoader.decimationMaxTriangles)
        XCTAssertGreaterThan(mesh.triangleCount, 5_000)
        XCTAssertEqual(mesh.dimensionsMeters.x, 0.2, accuracy: 0.01)
        XCTAssertEqual(mesh.dimensionsMeters.y, 0.2, accuracy: 0.01)
        XCTAssertEqual(mesh.dimensionsMeters.z, gap, accuracy: 0.0002)
        XCTAssertTrue(mesh.colors.contains { $0.x > 0.9 && $0.z < 0.1 })
        XCTAssertTrue(mesh.colors.contains { $0.z > 0.9 && $0.x < 0.1 })
        XCTAssertTrue(mesh.normals.contains { $0.z > 0.9 })
        XCTAssertTrue(mesh.normals.contains { $0.z < -0.9 })
    }

    func testMeshBelowThresholdUntouched() throws {
        // 100x100 grid = 19,602 triangles (<= 30k): must pass through untouched.
        let raw = gridRaw(n: 100, size: 0.2)
        XCTAssertLessThanOrEqual(raw.indices.count / 3, UniversalMeshLoader.decimationTriangleThreshold)
        let mesh = try UniversalMeshLoader.normalizeAndBuildMesh(
            raw: raw, fileExtension: "stl", unitMode: .meters, upAxisMode: .zUp, device: device
        )
        XCTAssertEqual(mesh.triangleCount, raw.indices.count / 3)
        XCTAssertEqual(mesh.vertices.count, raw.vertices.count)
        XCTAssertEqual(mesh.indices, raw.indices)
    }

    func testSupportedExtensions() {
        for ext in ["usdz", "glb", "obj", "stl", "ply", "3mf", "sldprt", "catpart", "cgr"] {
            XCTAssertTrue(UniversalMeshLoader.supportedExtensions.contains(ext))
        }
        XCTAssertFalse(UniversalMeshLoader.supportedExtensions.contains("fbx"))
    }

    // MARK: - Pure-Swift SolidWorks .SLDPRT tests

    private func makeDisplayStripPayload() -> Data {
        var payload = Data()
        func appendU32(_ v: UInt32) {
            var le = v.littleEndian
            payload.append(Data(bytes: &le, count: 4))
        }
        func appendF32(_ v: Float) {
            var bits = v.bitPattern.littleEndian
            payload.append(Data(bytes: &bits, count: 4))
        }
        // Prefix padding
        payload.append(Data([0xAA, 0xBB, 0xCC, 0xDD]))
        // _TAG_STRIPS = (4, 8, 2), k = 2 strips (one 4-vert quad strip + one 3-vert tri)
        appendU32(4); appendU32(8); appendU32(2)
        appendU32(2) // 2 strips
        appendU32(4) // strip 0: 4 verts -> 2 tris
        appendU32(3) // strip 1: 3 verts -> 1 tri (shares edge to test welding)
        // _TAG_POINTS = (12, 0x64, 2), count = 7
        appendU32(12); appendU32(0x64); appendU32(2)
        appendU32(7)
        // Dimensions in SolidWorks Y-up metres: X=0.160, Y=0.066 (height), Z=0.106
        let pts: [SIMD3<Float>] = [
            SIMD3(0.0, 0.0, 0.0),
            SIMD3(0.160, 0.0, 0.0),
            SIMD3(0.0, 0.0, 0.106),
            SIMD3(0.160, 0.0, 0.106),
            // Second strip shares (0,0,0) and (0.160,0,0) with top apex at Y=0.066
            SIMD3(0.0, 0.0, 0.0),
            SIMD3(0.160, 0.0, 0.0),
            SIMD3(0.080, 0.066, 0.053),
        ]
        for p in pts {
            appendF32(p.x); appendF32(p.y); appendF32(p.z)
        }
        return payload
    }

    private func rawDeflate(_ src: Data) throws -> Data {
        let dstCap = max(src.count + 128, 256)
        var dst = Data(count: dstCap)
        let encoded = src.withUnsafeBytes { sRaw in
            dst.withUnsafeMutableBytes { dRaw in
                compression_encode_buffer(
                    dRaw.baseAddress!.assumingMemoryBound(to: UInt8.self), dstCap,
                    sRaw.baseAddress!.assumingMemoryBound(to: UInt8.self), src.count,
                    nil, COMPRESSION_ZLIB
                )
            }
        }
        XCTAssertGreaterThan(encoded, 0)
        dst.count = encoded
        return dst
    }

    func testSLDPRTSyntheticSW3DContainer() throws {
        let rawPayload = makeDisplayStripPayload()
        let compressed = try rawDeflate(rawPayload)
        let nameData = "DisplayLists__Zip".data(using: .utf16LittleEndian)!

        var container = Data([0x00, 0x01, 0x02, 0x03]) // leading noise
        // SW3D marker (6 bytes) + 8 unknown header bytes
        container.append(contentsOf: [0x14, 0x00, 0x06, 0x00, 0x08, 0x00])
        container.append(Data(count: 8))
        func appendU32(_ v: UInt32) {
            var le = v.littleEndian
            container.append(Data(bytes: &le, count: 4))
        }
        appendU32(UInt32(compressed.count))
        appendU32(UInt32(rawPayload.count))
        appendU32(UInt32(nameData.count))
        container.append(nameData)
        container.append(compressed)

        let raw = try SLDPRTMeshLoader.parseSLDPRT(data: container, filename: "synthetic.sldprt")
        XCTAssertEqual(raw.indices.count / 3, 3)
        // 7 input vertices with 2 duplicates welded -> 5 unique vertices
        XCTAssertEqual(raw.vertices.count, 5)

        let mesh = try UniversalMeshLoader.normalizeAndBuildMesh(
            raw: raw, fileExtension: "sldprt", unitMode: .auto, upAxisMode: .auto, device: device
        )
        // Auto Y-up -> Z-up puts Y=0.066 along Z
        XCTAssertEqual(mesh.dimensionsMeters.x, 0.160, accuracy: 1e-4)
        XCTAssertEqual(mesh.dimensionsMeters.y, 0.106, accuracy: 1e-4)
        XCTAssertEqual(mesh.dimensionsMeters.z, 0.066, accuracy: 1e-4)
        XCTAssertEqual(mesh.minBounds.z, 0, accuracy: 1e-5)
    }

    func testSLDPRTSyntheticOLE2Container() throws {
        let payload = makeDisplayStripPayload()
        let secSize = 512
        // Sector layout: header (512B), sec 0 = FAT, sec 1 = Directory, sec 2 = DisplayLists stream
        var file = Data(count: secSize * 4)
        func writeU16(_ off: Int, _ v: UInt16) {
            var le = v.littleEndian
            file.replaceSubrange(off..<(off + 2), with: Data(bytes: &le, count: 2))
        }
        func writeU32(_ off: Int, _ v: UInt32) {
            var le = v.littleEndian
            file.replaceSubrange(off..<(off + 4), with: Data(bytes: &le, count: 4))
        }
        // OLE2 header
        file.replaceSubrange(0..<8, with: Data([0xD0, 0xCF, 0x11, 0xE0, 0xA1, 0xB1, 0x1A, 0xE1]))
        writeU16(30, 9) // sectorShift -> 512 bytes
        writeU32(48, 1) // firstDir = sector 1
        writeU32(56, 0) // miniCutoff = 0 (keep small test stream in regular FAT)
        for i in 0..<109 { writeU32(76 + i * 4, 0xFFFFFFFF) }
        writeU32(76, 0) // DIFAT[0] = FAT at sector 0

        // Sector 0 (FAT): sec0=FATSEC, sec1=ENDOFCHAIN, sec2=ENDOFCHAIN
        let fatOff = secSize
        writeU32(fatOff + 0, 0xFFFFFFFD)
        writeU32(fatOff + 4, 0xFFFFFFFE)
        writeU32(fatOff + 8, 0xFFFFFFFE)

        // Sector 1 (Directory): entry 0 = DisplayLists stream (type=2, startSec=2, size=payload.count)
        let dirOff = secSize * 2
        let streamName = ("DisplayLists\0").data(using: .utf16LittleEndian)!
        file.replaceSubrange(dirOff..<(dirOff + streamName.count), with: streamName)
        writeU16(dirOff + 64, UInt16(streamName.count))
        file[dirOff + 66] = 2 // Stream object
        writeU32(dirOff + 116, 2) // start sector
        writeU32(dirOff + 120, UInt32(payload.count))

        // Sector 2: payload bytes
        let streamOff = secSize * 3
        file.replaceSubrange(streamOff..<(streamOff + payload.count), with: payload)

        let raw = try SLDPRTMeshLoader.parseSLDPRT(data: file, filename: "legacy.sldprt")
        XCTAssertEqual(raw.indices.count / 3, 3)
        XCTAssertEqual(raw.vertices.count, 5)
    }

    func testSLDPRTRealPartIfPresent() throws {
        guard let path = ProcessInfo.processInfo.environment["MESHLOCK_TEST_SLDPRT"],
              FileManager.default.fileExists(atPath: path) else {
            throw XCTSkip("Optional local SLDPRT fixture not set via MESHLOCK_TEST_SLDPRT")
        }
        let url = URL(fileURLWithPath: path)
        let mesh = try UniversalMeshLoader.loadTrackingMesh(
            from: url, unitMode: .auto, upAxisMode: .auto, device: device,
            decimationThreshold: UniversalMeshLoader.decimationTriangleThreshold,
            decimationMaxTriangles: UniversalMeshLoader.decimationMaxTriangles
        )
        // Opt-in auto-decimation from ~906k triangles down to <= 25k.
        XCTAssertLessThanOrEqual(mesh.triangleCount, UniversalMeshLoader.decimationMaxTriangles)
        XCTAssertGreaterThan(mesh.triangleCount, 5_000)
        // Real DualSense dimensions (~160.5 x 105.9 x 66.0 mm, sorted to be orientation-agnostic on XY)
        let dims = [mesh.dimensionsMeters.x, mesh.dimensionsMeters.y, mesh.dimensionsMeters.z].sorted()
        XCTAssertEqual(dims[0], 0.066, accuracy: 0.004)
        XCTAssertEqual(dims[1], 0.106, accuracy: 0.004)
        XCTAssertEqual(dims[2], 0.1605, accuracy: 0.004)
        XCTAssertEqual(mesh.minBounds.z, 0, accuracy: 0.002)
        XCTAssertEqual(mesh.modelCenter.x, 0, accuracy: 0.002)
        XCTAssertEqual(mesh.modelCenter.y, 0, accuracy: 0.002)
    }

    // MARK: - Pure-Swift CATIA V5 .CATPart / .cgr tests

    private func buildSyntheticCFV2Container(mainDataStream: Data, splitIntoTwoExtents: Bool) -> Data {
        func appendU32BE(_ d: inout Data, _ v: UInt32) {
            var be = v.bigEndian
            withUnsafeBytes(of: &be) { d.append(contentsOf: $0) }
        }

        var container = Data(count: 0x40)
        container.replaceSubrange(0..<8, with: Data("V5_CFV2\0".utf8))

        var extents: [(physOff: Int, physLen: Int, logOff: Int)] = []
        if splitIntoTwoExtents && mainDataStream.count >= 16 {
            let mid = mainDataStream.count / 2
            let part0 = mainDataStream.prefix(mid)
            let part1 = mainDataStream.dropFirst(mid)
            let off0 = container.count
            container.append(part0)
            container.append(Data(repeating: 0xAA, count: 17)) // interleaved gap
            let off1 = container.count
            container.append(part1)
            extents = [(off0, part0.count, 0), (off1, part1.count, mid)]
        } else {
            let off0 = container.count
            container.append(mainDataStream)
            extents = [(off0, mainDataStream.count, 0)]
        }

        let dirOffset = container.count
        var dir = Data("CATIA_V5 CB0001\0".utf8)
        dir.append(Data(count: 16))
        // UTF-16BE "MainDataStream\0"
        let nameBytes: [UInt8] = [
            0x00, 0x4D, 0x00, 0x61, 0x00, 0x69, 0x00, 0x6E,
            0x00, 0x44, 0x00, 0x61, 0x00, 0x74, 0x00, 0x61,
            0x00, 0x53, 0x00, 0x74, 0x00, 0x72, 0x00, 0x65,
            0x00, 0x61, 0x00, 0x6D, 0x00, 0x00,
        ]
        dir.append(contentsOf: nameBytes)
        // 2-byte prefix before descriptor start `ds`
        dir.append(contentsOf: [0x00, 0x00])
        var desc = Data(count: 0x54)
        var logLenBE = UInt32(mainDataStream.count).bigEndian
        desc.replaceSubrange(0x0C..<0x10, with: Data(bytes: &logLenBE, count: 4))
        var extCntBE = UInt32(extents.count).bigEndian
        desc.replaceSubrange(0x50..<0x54, with: Data(bytes: &extCntBE, count: 4))
        for ext in extents {
            appendU32BE(&desc, UInt32(ext.physOff))
            appendU32BE(&desc, UInt32(ext.physLen))
            appendU32BE(&desc, UInt32(ext.physLen))
            appendU32BE(&desc, UInt32(ext.logOff))
            appendU32BE(&desc, 0)
        }
        dir.append(desc)
        dir.append(Data("CB__END\0".utf8))

        var dirOffBE = UInt32(dirOffset).bigEndian
        var dirLenBE = UInt32(dir.count).bigEndian
        container.replaceSubrange(8..<12, with: Data(bytes: &dirOffBE, count: 4))
        container.replaceSubrange(12..<16, with: Data(bytes: &dirLenBE, count: 4))
        container.append(dir)
        return container
    }

    func testCATPartSyntheticNestedV5CFV2Mode0() throws {
        func appendU32LE(_ d: inout Data, _ v: UInt32) {
            var le = v.littleEndian
            withUnsafeBytes(of: &le) { d.append(contentsOf: $0) }
        }
        func appendF32LE(_ d: inout Data, _ v: Float) {
            var le = v.bitPattern.littleEndian
            withUnsafeBytes(of: &le) { d.append(contentsOf: $0) }
        }
        func appendU16BE(_ d: inout Data, _ v: UInt16) {
            var be = v.bigEndian
            withUnsafeBytes(of: &be) { d.append(contentsOf: $0) }
        }

        // 8 vertices (including 1 exact duplicate via code 1) forming a 100 x 60 x 40 mm box corner
        // in automotive vehicle coordinates (3000, -500, 700 mm), testing all 4 Mode-0 opcodes (0,1,2,3).
        var stream = Data(repeating: 0x00, count: 16)
        stream.append(contentsOf: [0xFF, 0xFF, 0x02, 0x00, 0x01, 0xFF])
        appendU32LE(&stream, 8) // entryCount
        stream.append(0xFF)
        appendU32LE(&stream, 8) // secondaryCount
        stream.append(contentsOf: [0x00, 0x00, 0x00, 0x00]) // mode = 0

        // Codes:
        // v0: code 0 -> (3000, -500, 700)
        // v1: code 2 -> (3000, -500, 740)  [repeat XY, read Z]
        // v2: code 3 -> (3000, -440, 700)  [repeat X, read YZ]
        // v3: code 2 -> (3000, -440, 740)  [repeat XY, read Z]
        // v4: code 0 -> (3100, -500, 700)
        // v5: code 1 -> (3100, -500, 700)  [duplicate of v4 -> welded]
        // v6: code 2 -> (3100, -500, 740)
        // v7: code 3 -> (3100, -440, 700)
        let ctrl0: UInt8 = 0 | (2 << 2) | (3 << 4) | (2 << 6)
        let ctrl1: UInt8 = 0 | (1 << 2) | (2 << 4) | (3 << 6)
        stream.append(contentsOf: [ctrl0, ctrl1, 0xFF])
        let scalars: [Float] = [
            3000, -500, 700, // v0 (3)
            740,             // v1 (1)
            -440, 700,       // v2 (2)
            740,             // v3 (1)
            3100, -500, 700, // v4 (3)
                             // v5 (0)
            740,             // v6 (1)
            -440, 700,       // v7 (2)
        ]
        appendU32LE(&stream, UInt32(scalars.count))
        for s in scalars { appendF32LE(&stream, s) }

        // Arbitrary normal/attribute payload gap, then standard `04 02 0a <faceCount=2>` header
        stream.append(Data(repeating: 0x11, count: 24))
        stream.append(contentsOf: [0x04, 0x02, 0x0A, 0x02])

        // Face 0: 0x42 packed 2-strip (B=2, N=6, K=[3,3]) -> 2 triangles
        stream.append(contentsOf: [0x01, 0x42, 0x02, 0xFF])
        appendU32LE(&stream, 6)
        stream.append(contentsOf: [0x03, 0x03])
        for h: UInt16 in [0, 1, 2, 1, 3, 2] { appendU16BE(&stream, h) }

        // Face 1: 0x41 independent triangles (A=2, N=6) -> 2 triangles using v4/v5/v6/v7
        stream.append(contentsOf: [0x01, 0x41, 0x02, 0xFF])
        appendU32LE(&stream, 6)
        for h: UInt16 in [0, 4, 6, 5, 7, 2] { appendU16BE(&stream, h) }

        // FBB spine: 2 stride-8 rows (`30 04 04 ff <4 bytes>`)
        stream.append(contentsOf: [0x30, 0x04, 0x04, 0xFF, 0x00, 0x00, 0x00, 0x01])
        stream.append(contentsOf: [0x30, 0x04, 0x04, 0xFF, 0x00, 0x00, 0x00, 0x02])

        let innerCGR = buildSyntheticCFV2Container(mainDataStream: stream, splitIntoTwoExtents: true)
        // Wrap inside an outer CATPart V5_CFV2 envelope
        var catPart = Data("V5_CFV2\0".utf8)
        catPart.append(Data(repeating: 0x00, count: 64))
        catPart.append(innerCGR)

        let raw = try CATPartMeshLoader.parseCATPart(data: catPart, filename: "synthetic.CATPart")
        XCTAssertEqual(raw.vertices.count, 7) // 8 entries with v4 == v5 welded -> 7 unique
        XCTAssertEqual(raw.indices.count / 3, 4)

        let mesh = try UniversalMeshLoader.normalizeAndBuildMesh(
            raw: raw, fileExtension: "catpart", unitMode: .auto, upAxisMode: .auto, device: device
        )
        XCTAssertEqual(mesh.dimensionsMeters.x, 0.100, accuracy: 1e-4)
        XCTAssertEqual(mesh.dimensionsMeters.y, 0.060, accuracy: 1e-4)
        XCTAssertEqual(mesh.dimensionsMeters.z, 0.040, accuracy: 1e-4)
        XCTAssertEqual(mesh.minBounds.z, 0, accuracy: 1e-5)
        XCTAssertEqual(mesh.modelCenter.x, 0, accuracy: 1e-5)
        XCTAssertEqual(mesh.modelCenter.y, 0, accuracy: 1e-5)
    }

    func testCGRSyntheticTopLevelMode1AndDPFallback() throws {
        func appendU32LE(_ d: inout Data, _ v: UInt32) {
            var le = v.littleEndian
            withUnsafeBytes(of: &le) { d.append(contentsOf: $0) }
        }
        func appendF32LE(_ d: inout Data, _ v: Float) {
            var le = v.bitPattern.littleEndian
            withUnsafeBytes(of: &le) { d.append(contentsOf: $0) }
        }

        // Mode 1 raw vertices (in mm) + triangle fan (0x44) + frame normal triangle (0x49),
        // WITHOUT the `04 02 0a` marker to exercise the backward-DP fallback path.
        var stream = Data(repeating: 0x00, count: 8)
        stream.append(contentsOf: [0xFF, 0xFF, 0x02, 0x00, 0x01, 0xFF])
        appendU32LE(&stream, 5)
        stream.append(0xFF)
        appendU32LE(&stream, 5)
        stream.append(contentsOf: [0x00, 0x00, 0x00, 0x01]) // mode = 1
        let pts: [SIMD3<Float>] = [
            SIMD3(0, 0, 0), SIMD3(80, 0, 0), SIMD3(80, 50, 0), SIMD3(0, 50, 0), SIMD3(40, 25, 30),
        ]
        for p in pts {
            appendF32LE(&stream, p.x); appendF32LE(&stream, p.y); appendF32LE(&stream, p.z)
        }
        stream.append(Data(repeating: 0x22, count: 12)) // gap with NO `04 02 0a` header

        // Face 0: 0x44 triangle fan (C=1, N=4, K=[4], width=1 handles [0,1,2,3]) -> 2 tris
        stream.append(contentsOf: [0x01, 0x44, 0x01, 0xFF])
        appendU32LE(&stream, 4)
        stream.append(0x04)
        stream.append(contentsOf: [0, 1, 2, 3])

        // Face 1: 0x49 independent tri + frame normal (A=1, N=3, normal=(0,0,1), width=1 handles [0,1,4]) -> 1 tri
        stream.append(contentsOf: [0x01, 0x49, 0x01, 0xFF])
        appendU32LE(&stream, 3)
        appendF32LE(&stream, 0); appendF32LE(&stream, 0); appendF32LE(&stream, 1)
        stream.append(contentsOf: [0, 1, 4])

        // FBB spine: 2 rows (one using 0xB0 form flag)
        stream.append(contentsOf: [0x30, 0x04, 0x04, 0xFF, 0, 0, 0, 0])
        stream.append(contentsOf: [0xB0, 0x04, 0x04, 0xFF, 0, 0, 0, 0])

        let cgr = buildSyntheticCFV2Container(mainDataStream: stream, splitIntoTwoExtents: false)
        let raw = try CATPartMeshLoader.parseCATPart(data: cgr, filename: "standalone.cgr")
        XCTAssertEqual(raw.vertices.count, 5)
        XCTAssertEqual(raw.indices.count / 3, 3)
    }

    func testCATPartRejectsInvalidData() {
        XCTAssertThrowsError(try CATPartMeshLoader.parseCATPart(data: Data("not a catpart".utf8)))
    }

    func testCATPartRealAutomotiveBracketIfPresent() throws {
        guard let path = ProcessInfo.processInfo.environment["MESHLOCK_TEST_CATPART"],
              FileManager.default.fileExists(atPath: path) else {
            throw XCTSkip("Optional local CATPart fixture not set via MESHLOCK_TEST_CATPART")
        }
        let mesh = try UniversalMeshLoader.loadTrackingMesh(
            from: URL(fileURLWithPath: path), unitMode: .auto, upAxisMode: .auto, device: device
        )
        XCTAssertEqual(mesh.triangleCount, 6_350)
        XCTAssertEqual(mesh.vertices.count, 3_173)
        XCTAssertEqual(mesh.dimensionsMeters.x, 0.1693, accuracy: 0.001)
        XCTAssertEqual(mesh.dimensionsMeters.y, 0.0886, accuracy: 0.001)
        XCTAssertEqual(mesh.dimensionsMeters.z, 0.1365, accuracy: 0.001)
        XCTAssertEqual(mesh.minBounds.z, 0, accuracy: 1e-5)
        XCTAssertEqual(mesh.modelCenter.x, 0, accuracy: 1e-5)
        XCTAssertEqual(mesh.modelCenter.y, 0, accuracy: 1e-5)
    }

    // MARK: - Pure-Swift 3MF (.3mf) tests

    private func appendU16LE(_ data: inout Data, _ value: UInt16) {
        var le = value.littleEndian
        withUnsafeBytes(of: &le) { data.append(contentsOf: $0) }
    }

    private func appendU32LE(_ data: inout Data, _ value: UInt32) {
        var le = value.littleEndian
        withUnsafeBytes(of: &le) { data.append(contentsOf: $0) }
    }

    private func appendF32LE(_ data: inout Data, _ value: Float) {
        var bits = value.bitPattern.littleEndian
        withUnsafeBytes(of: &bits) { data.append(contentsOf: $0) }
    }

    private func crc32(_ data: Data) -> UInt32 {
        var crc: UInt32 = 0xFFFF_FFFF
        for byte in data {
            crc ^= UInt32(byte)
            for _ in 0..<8 {
                crc = (crc & 1) != 0 ? (crc >> 1) ^ 0xEDB8_8320 : crc >> 1
            }
        }
        return crc ^ 0xFFFF_FFFF
    }

    private func buildZip(
        entries: [(name: String, data: Data, deflate: Bool, dataDescriptor: Bool)]
    ) -> Data {
        var archive = Data()
        var centralDirectory = Data()
        for entry in entries {
            let nameData = Data(entry.name.utf8)
            let payload: Data
            if entry.deflate {
                payload = try! rawDeflate(entry.data)
            } else {
                payload = entry.data
            }
            let crc = crc32(entry.data)
            let method: UInt16 = entry.deflate ? 8 : 0
            let flags: UInt16 = entry.dataDescriptor ? 0x0008 : 0
            let localOffset = UInt32(archive.count)

            appendU32LE(&archive, 0x0403_4B50)
            appendU16LE(&archive, 20)
            appendU16LE(&archive, flags)
            appendU16LE(&archive, method)
            appendU16LE(&archive, 0)
            appendU16LE(&archive, 0)
            if entry.dataDescriptor {
                appendU32LE(&archive, 0)
                appendU32LE(&archive, 0)
                appendU32LE(&archive, 0)
            } else {
                appendU32LE(&archive, crc)
                appendU32LE(&archive, UInt32(payload.count))
                appendU32LE(&archive, UInt32(entry.data.count))
            }
            appendU16LE(&archive, UInt16(nameData.count))
            appendU16LE(&archive, 0)
            archive.append(nameData)
            archive.append(payload)
            if entry.dataDescriptor {
                appendU32LE(&archive, 0x0807_4B50)
                appendU32LE(&archive, crc)
                appendU32LE(&archive, UInt32(payload.count))
                appendU32LE(&archive, UInt32(entry.data.count))
            }

            appendU32LE(&centralDirectory, 0x0201_4B50)
            appendU16LE(&centralDirectory, 20)
            appendU16LE(&centralDirectory, 20)
            appendU16LE(&centralDirectory, flags)
            appendU16LE(&centralDirectory, method)
            appendU16LE(&centralDirectory, 0)
            appendU16LE(&centralDirectory, 0)
            appendU32LE(&centralDirectory, crc)
            appendU32LE(&centralDirectory, UInt32(payload.count))
            appendU32LE(&centralDirectory, UInt32(entry.data.count))
            appendU16LE(&centralDirectory, UInt16(nameData.count))
            appendU16LE(&centralDirectory, 0)
            appendU16LE(&centralDirectory, 0)
            appendU16LE(&centralDirectory, 0)
            appendU16LE(&centralDirectory, 0)
            appendU32LE(&centralDirectory, 0)
            appendU32LE(&centralDirectory, localOffset)
            centralDirectory.append(nameData)
        }
        let centralOffset = UInt32(archive.count)
        archive.append(centralDirectory)
        appendU32LE(&archive, 0x0605_4B50)
        appendU16LE(&archive, 0)
        appendU16LE(&archive, 0)
        appendU16LE(&archive, UInt16(entries.count))
        appendU16LE(&archive, UInt16(entries.count))
        appendU32LE(&archive, UInt32(centralDirectory.count))
        appendU32LE(&archive, centralOffset)
        appendU16LE(&archive, 0)
        return archive
    }

    private func threeMFCubeXML(
        unit: String,
        min lo: SIMD3<Float>,
        max hi: SIMD3<Float>,
        objectID: String = "1"
    ) -> String {
        let vertices: [SIMD3<Float>] = [
            SIMD3(lo.x, lo.y, lo.z), SIMD3(hi.x, lo.y, lo.z),
            SIMD3(hi.x, hi.y, lo.z), SIMD3(lo.x, hi.y, lo.z),
            SIMD3(lo.x, lo.y, hi.z), SIMD3(hi.x, lo.y, hi.z),
            SIMD3(hi.x, hi.y, hi.z), SIMD3(lo.x, hi.y, hi.z),
        ]
        let triangles: [(Int, Int, Int)] = [
            (0, 1, 2), (0, 2, 3), (4, 6, 5), (4, 7, 6),
            (0, 4, 5), (0, 5, 1), (1, 5, 6), (1, 6, 2),
            (2, 6, 7), (2, 7, 3), (3, 7, 4), (3, 4, 0),
        ]
        let vertexXML = vertices.map { v in
            String(format: "        <vertex x=\"%.6f\" y=\"%.6f\" z=\"%.6f\"/>", v.x, v.y, v.z)
        }.joined(separator: "\n")
        let triangleXML = triangles.map { t in
            "        <triangle v1=\"\(t.0)\" v2=\"\(t.1)\" v3=\"\(t.2)\"/>"
        }.joined(separator: "\n")
        return """
        <?xml version="1.0" encoding="UTF-8"?>
        <model unit="\(unit)" xml:lang="en-US" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">
          <resources>
            <object id="\(objectID)" type="model">
              <mesh>
                <vertices>
        \(vertexXML)
                </vertices>
                <triangles>
        \(triangleXML)
                </triangles>
              </mesh>
            </object>
          </resources>
          <build>
            <item objectid="\(objectID)"/>
          </build>
        </model>
        """
    }

    private func makeThreeMFArchive(
        xml: String,
        entryName: String = "3D/3dmodel.model",
        deflate: Bool,
        dataDescriptor: Bool = false
    ) -> Data {
        let contentTypes = Data("""
        <?xml version="1.0" encoding="UTF-8"?>
        <Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
          <Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/>
        </Types>
        """.utf8)
        return buildZip(entries: [
            (name: "[Content_Types].xml", data: contentTypes, deflate: false, dataDescriptor: false),
            (name: entryName, data: Data(xml.utf8), deflate: deflate, dataDescriptor: dataDescriptor),
        ])
    }

    private func writeTemp(_ data: Data, ext: String) throws -> URL {
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent(UUID().uuidString)
            .appendingPathExtension(ext)
        try data.write(to: url)
        return url
    }

    func testLoadThreeMFStoredMillimeterCube() throws {
        let xml = threeMFCubeXML(
            unit: "millimeter",
            min: SIMD3<Float>(0, 0, 0),
            max: SIMD3<Float>(40, 40, 40)
        )
        let archive = makeThreeMFArchive(xml: xml, deflate: false)
        let url = try writeTemp(archive, ext: "3mf")
        defer { try? FileManager.default.removeItem(at: url) }

        let mesh = try UniversalMeshLoader.loadTrackingMesh(
            from: url, unitMode: .auto, upAxisMode: .auto, device: device
        )
        XCTAssertEqual(mesh.triangleCount, 12)
        XCTAssertEqual(mesh.vertices.count, 8)
        XCTAssertEqual(mesh.normals.count, 8)
        XCTAssertEqual(mesh.colors.count, 8)
        XCTAssertEqual(mesh.dimensionsMeters.x, 0.040, accuracy: 1e-5)
        XCTAssertEqual(mesh.dimensionsMeters.y, 0.040, accuracy: 1e-5)
        XCTAssertEqual(mesh.dimensionsMeters.z, 0.040, accuracy: 1e-5)
        XCTAssertEqual(mesh.minBounds.z, 0, accuracy: 1e-6)
        XCTAssertEqual(mesh.modelCenter.x, 0, accuracy: 1e-6)
        XCTAssertEqual(mesh.modelCenter.y, 0, accuracy: 1e-6)
        for normal in mesh.normals {
            XCTAssertEqual(simd_length(normal), 1, accuracy: 1e-4)
        }
    }

    func testLoadThreeMFDeflatedCentimeterCubeWithDataDescriptor() throws {
        let xml = threeMFCubeXML(
            unit: "centimeter",
            min: SIMD3<Float>(0, 0, 0),
            max: SIMD3<Float>(5, 5, 5)
        )
        let archive = makeThreeMFArchive(
            xml: xml,
            entryName: "3d/3DMODEL.MODEL",
            deflate: true,
            dataDescriptor: true
        )
        let url = try writeTemp(archive, ext: "3mf")
        defer { try? FileManager.default.removeItem(at: url) }

        let mesh = try UniversalMeshLoader.loadTrackingMesh(
            from: url, unitMode: .auto, upAxisMode: .auto, device: device
        )
        XCTAssertEqual(mesh.triangleCount, 12)
        XCTAssertEqual(mesh.vertices.count, 8)
        XCTAssertEqual(mesh.dimensionsMeters.x, 0.05, accuracy: 1e-5)
        XCTAssertEqual(mesh.dimensionsMeters.y, 0.05, accuracy: 1e-5)
        XCTAssertEqual(mesh.dimensionsMeters.z, 0.05, accuracy: 1e-5)
        XCTAssertEqual(mesh.minBounds.z, 0, accuracy: 1e-6)
    }

    func testLoadThreeMFAppliesBuildTransformAndMultipleObjects() throws {
        let xml = """
        <?xml version="1.0" encoding="UTF-8"?>
        <model unit="millimeter" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">
          <resources>
            <object id="1" type="model">
              <mesh>
                <vertices>
                  <vertex x="0" y="0" z="0"/>
                  <vertex x="10" y="0" z="0"/>
                  <vertex x="0" y="10" z="0"/>
                  <vertex x="0" y="0" z="10"/>
                </vertices>
                <triangles>
                  <triangle v1="0" v2="2" v3="1"/>
                  <triangle v1="0" v2="1" v3="3"/>
                  <triangle v1="1" v2="2" v3="3"/>
                  <triangle v1="0" v2="3" v3="2"/>
                </triangles>
              </mesh>
            </object>
            <object id="2" type="model">
              <mesh>
                <vertices>
                  <vertex x="0" y="0" z="0"/>
                  <vertex x="10" y="0" z="0"/>
                  <vertex x="0" y="10" z="0"/>
                  <vertex x="0" y="0" z="10"/>
                </vertices>
                <triangles>
                  <triangle v1="0" v2="2" v3="1"/>
                  <triangle v1="0" v2="1" v3="3"/>
                  <triangle v1="1" v2="2" v3="3"/>
                  <triangle v1="0" v2="3" v3="2"/>
                </triangles>
              </mesh>
            </object>
          </resources>
          <build>
            <item objectid="1"/>
            <item objectid="2" transform="1 0 0 0 1 0 0 0 1 20 0 0"/>
          </build>
        </model>
        """
        let archive = makeThreeMFArchive(xml: xml, deflate: true)
        let url = try writeTemp(archive, ext: "3mf")
        defer { try? FileManager.default.removeItem(at: url) }

        let mesh = try UniversalMeshLoader.loadTrackingMesh(
            from: url, unitMode: .auto, upAxisMode: .auto, device: device
        )
        XCTAssertEqual(mesh.triangleCount, 8)
        XCTAssertEqual(mesh.vertices.count, 8)
        XCTAssertEqual(mesh.dimensionsMeters.x, 0.030, accuracy: 1e-5)
        XCTAssertEqual(mesh.dimensionsMeters.y, 0.010, accuracy: 1e-5)
        XCTAssertEqual(mesh.dimensionsMeters.z, 0.010, accuracy: 1e-5)
    }

    func testLoadThreeMFRejectsOutOfRangeTriangleIndex() throws {
        let xml = """
        <?xml version="1.0" encoding="UTF-8"?>
        <model unit="millimeter" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">
          <resources>
            <object id="1" type="model">
              <mesh>
                <vertices>
                  <vertex x="0" y="0" z="0"/>
                  <vertex x="10" y="0" z="0"/>
                  <vertex x="0" y="10" z="0"/>
                </vertices>
                <triangles>
                  <triangle v1="0" v2="1" v3="7"/>
                </triangles>
              </mesh>
            </object>
          </resources>
          <build><item objectid="1"/></build>
        </model>
        """
        let archive = makeThreeMFArchive(xml: xml, deflate: true)
        let url = try writeTemp(archive, ext: "3mf")
        defer { try? FileManager.default.removeItem(at: url) }
        XCTAssertThrowsError(try UniversalMeshLoader.loadTrackingMesh(
            from: url, unitMode: .auto, upAxisMode: .auto, device: device
        )) { error in
            let nsError = error as NSError
            XCTAssertEqual(nsError.domain, "UniversalMeshLoader")
            XCTAssertTrue(nsError.localizedDescription.contains("out of range"))
        }
    }

    // MARK: - Binary PLY robustness tests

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
        // Missing face count byte entirely.
        let missingCountURL = try writeTemp(makeBinaryPLY(headerLines: header, body: vertexBody), ext: "ply")
        defer { try? FileManager.default.removeItem(at: missingCountURL) }
        let missingCountError = plyError(try {
            _ = try CADTrackingMesh(plyURL: missingCountURL, device: device)
            return nil as UniversalMeshLoader.RawGeometry?
        }(), contains: "Truncated")
        XCTAssertEqual(missingCountError?.domain, "CADTrackingMesh")

        // Face declares 3 indices but only 2 are present.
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

        // Negative signed face index (0xFFFFFFFF as UInt32) must also throw cleanly.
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
}
