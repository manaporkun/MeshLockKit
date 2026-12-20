import CMeshOptimizer
import Compression
import Foundation
import Metal
import ModelIO
import simd

/// Unit scaling preset for user-imported 3D models (CAD files often export in mm, cm, or metres).
public enum CADUnitMode: String, CaseIterable, Codable, Identifiable, Sendable {
    case auto = "Auto"
    case meters = "m"
    case centimeters = "cm"
    case millimeters = "mm"
    case inches = "in"

    public var id: String { rawValue }

    public func scaleFactor(rawMaxExtent: Float) -> Float {
        switch self {
        case .meters: return 1.0
        case .centimeters: return 0.01
        case .millimeters: return 0.001
        case .inches: return 0.0254
        case .auto:
            // CAD exports > 4.0 units are almost always mm (e.g. 160 mm DualSense, 390 mm PS5 Pro).
            if rawMaxExtent > 4.0 { return 0.001 }
            return 1.0
        }
    }
}

/// Source up-axis convention converted into our canonical right-handed Z-up CAD frame.
public enum CADUpAxisMode: String, CaseIterable, Codable, Identifiable, Sendable {
    case auto = "Auto"
    case zUp = "Z-Up"
    case yUp = "Y-Up"

    public var id: String { rawValue }

    public func rotationToZUp(fileExtension ext: String) -> simd_float3x3 {
        let resolved: CADUpAxisMode
        if self == .auto {
            switch ext.lowercased() {
            case "usdz", "usd", "usda", "usdc", "glb", "obj", "sldprt":
                resolved = .yUp
            default:
                resolved = .zUp
            }
        } else {
            resolved = self
        }
        switch resolved {
        case .yUp:
            // Standard Y-up -> Z-up: (x, y, z) -> (x, -z, y)
            return simd_float3x3(columns: (
                SIMD3<Float>(1, 0, 0),
                SIMD3<Float>(0, 0, 1),
                SIMD3<Float>(0, -1, 0)
            ))
        case .zUp, .auto:
            return matrix_identity_float3x3
        }
    }
}

/// 100% on-device 3D mesh loader supporting `.usdz`, `.usd`, `.glb`, `.obj`, `.stl`, `.ply`, `.3mf`, SolidWorks `.sldprt`, and CATIA V5 `.CATPart`/`.cgr`.
/// Produces a normalized right-handed Z-up metric `CADTrackingMesh` (XY-centered, resting on Z = 0).
public enum UniversalMeshLoader {
    public static let supportedExtensions: Set<String> = [
        "usdz", "usd", "usda", "usdc", "glb", "obj", "stl", "ply", "3mf", "sldprt", "catpart", "cgr",
    ]

    /// Triangle count at which opt-in quadric decimation begins.
    /// Pass this threshold explicitly to `loadTrackingMesh` or enable
    /// `MeshLockConfig.meshDecimationEnabled`; loading leaves meshes untouched by default.
    public static let decimationTriangleThreshold = 30_000
    /// Decimation stops once the triangle count is at or below this bound (~15k-25k band).
    public static let decimationMaxTriangles = 25_000

    struct RawGeometry {
        var vertices: [SIMD3<Float>]
        var normals: [SIMD3<Float>]
        var colors: [SIMD3<Float>]
        var indices: [UInt32]
    }

    public static func loadTrackingMesh(
        from url: URL,
        unitMode: CADUnitMode,
        upAxisMode: CADUpAxisMode,
        device: MTLDevice,
        decimationThreshold: Int? = nil,
        decimationMaxTriangles: Int = UniversalMeshLoader.decimationMaxTriangles
    ) throws -> CADTrackingMesh {
        let ext = url.pathExtension.lowercased()
        let raw: RawGeometry
        var effectiveUnitMode = unitMode
        switch ext {
        case "ply":
            let plyMesh = try CADTrackingMesh(plyURL: url, device: device)
            raw = RawGeometry(
                vertices: plyMesh.vertices,
                normals: plyMesh.normals,
                colors: plyMesh.colors,
                indices: plyMesh.indices
            )
        case "3mf":
            let parsed = try ThreeMFLoader.parse(url: url)
            if unitMode == .auto {
                let scale = parsed.unitToMeters
                if abs(scale - 1.0) > 1e-12 {
                    raw = RawGeometry(
                        vertices: parsed.raw.vertices.map { $0 * scale },
                        normals: parsed.raw.normals,
                        colors: parsed.raw.colors,
                        indices: parsed.raw.indices
                    )
                } else {
                    raw = parsed.raw
                }
                effectiveUnitMode = .meters
            } else {
                raw = parsed.raw
            }
        case "glb":
            raw = try parseGLB(url: url)
        case "sldprt":
            raw = try SLDPRTMeshLoader.parseSLDPRT(url: url)
        case "catpart", "cgr":
            raw = try CATPartMeshLoader.parseCATPart(url: url)
        case "usdz", "usd", "usda", "usdc", "obj", "stl":
            raw = try parseWithModelIO(url: url)
        default:
            throw NSError(
                domain: "UniversalMeshLoader",
                code: 1,
                userInfo: [NSLocalizedDescriptionKey: "Unsupported 3D format '.\(ext)'. Use USDZ, GLB, OBJ, STL, PLY, 3MF, SLDPRT, CATPart, or CGR."]
            )
        }

        return try normalizeAndBuildMesh(
            raw: raw,
            fileExtension: ext,
            unitMode: effectiveUnitMode,
            upAxisMode: upAxisMode,
            device: device,
            decimationThreshold: decimationThreshold,
            decimationMaxTriangles: decimationMaxTriangles
        )
    }

    // MARK: - Normalization (Metric Z-up, XY-centered, Z = 0)

    static func normalizeAndBuildMesh(
        raw: RawGeometry,
        fileExtension ext: String,
        unitMode: CADUnitMode,
        upAxisMode: CADUpAxisMode,
        device: MTLDevice,
        decimationThreshold: Int? = nil,
        decimationMaxTriangles: Int = UniversalMeshLoader.decimationMaxTriangles
    ) throws -> CADTrackingMesh {
        guard !raw.vertices.isEmpty, raw.indices.count >= 3 else {
            throw NSError(domain: "UniversalMeshLoader", code: 2, userInfo: [NSLocalizedDescriptionKey: "Model contains no triangle geometry"])
        }
        let rot = upAxisMode.rotationToZUp(fileExtension: ext)

        var rotatedVerts = [SIMD3<Float>]()
        rotatedVerts.reserveCapacity(raw.vertices.count)
        var lo = SIMD3<Float>(repeating: .greatestFiniteMagnitude)
        var hi = SIMD3<Float>(repeating: -.greatestFiniteMagnitude)
        for v in raw.vertices {
            let rv = rot * v
            guard rv.x.isFinite && rv.y.isFinite && rv.z.isFinite else { continue }
            rotatedVerts.append(rv)
            lo = simd_min(lo, rv)
            hi = simd_max(hi, rv)
        }
        guard rotatedVerts.count == raw.vertices.count else {
            throw NSError(domain: "UniversalMeshLoader", code: 3, userInfo: [NSLocalizedDescriptionKey: "Model contains non-finite vertices"])
        }

        let extent = hi - lo
        let rawMax = max(extent.x, max(extent.y, extent.z))
        guard rawMax > 1e-6 else {
            throw NSError(domain: "UniversalMeshLoader", code: 4, userInfo: [NSLocalizedDescriptionKey: "Model has zero size"])
        }

        let scale = unitMode.scaleFactor(rawMaxExtent: rawMax)
        let shift = SIMD3<Float>((lo.x + hi.x) * 0.5, (lo.y + hi.y) * 0.5, lo.z)

        var finalVerts = [SIMD3<Float>]()
        finalVerts.reserveCapacity(rotatedVerts.count)
        for rv in rotatedVerts {
            finalVerts.append((rv - shift) * scale)
        }

        var finalNormals = [SIMD3<Float>]()
        finalNormals.reserveCapacity(finalVerts.count)
        let hasValidNormals = raw.normals.count == raw.vertices.count
            && raw.normals.contains(where: { simd_length_squared($0) > 1e-6 })
        if hasValidNormals {
            for n in raw.normals {
                let rn = rot * n
                let len = simd_length(rn)
                finalNormals.append(len > 1e-6 ? rn / len : SIMD3<Float>(0, 0, 1))
            }
        } else {
            var acc = [SIMD3<Float>](repeating: .zero, count: finalVerts.count)
            for f in stride(from: 0, to: raw.indices.count - 2, by: 3) {
                let i0 = Int(raw.indices[f]), i1 = Int(raw.indices[f + 1]), i2 = Int(raw.indices[f + 2])
                guard i0 < finalVerts.count, i1 < finalVerts.count, i2 < finalVerts.count else { continue }
                let n = simd_cross(finalVerts[i1] - finalVerts[i0], finalVerts[i2] - finalVerts[i0])
                acc[i0] += n; acc[i1] += n; acc[i2] += n
            }
            for a in acc {
                let len = simd_length(a)
                finalNormals.append(len > 1e-7 ? a / len : SIMD3<Float>(0, 0, 1))
            }
        }

        let finalColors: [SIMD3<Float>]
        if raw.colors.count == finalVerts.count {
            finalColors = raw.colors
        } else {
            finalColors = [SIMD3<Float>](repeating: SIMD3<Float>(0.85, 0.86, 0.88), count: finalVerts.count)
        }

        // Optional decimation guard: opt in by passing a finite `decimationThreshold`.
        // Off by default; meshes are passed through untouched unless the caller requests it.
        var meshVerts = finalVerts
        var meshNormals = finalNormals
        var meshColors = finalColors
        var meshIndices = raw.indices
        if let decimationThreshold, raw.indices.count / 3 > decimationThreshold {
            let decimated = decimateQuadric(
                vertices: finalVerts, normals: finalNormals, colors: finalColors,
                indices: raw.indices, maxTriangles: decimationMaxTriangles
            )
            meshVerts = decimated.vertices
            meshNormals = decimated.normals
            meshColors = decimated.colors
            meshIndices = decimated.indices
        }

        return try CADTrackingMesh(
            vertices: meshVerts,
            normals: meshNormals,
            colors: meshColors,
            indices: meshIndices,
            device: device
        )
    }

// MARK: - Quadric Edge-Collapse Decimation

    /// Deterministic quadric-error-metric (QEM) decimation backed by meshoptimizer.
    ///
    /// Collapses edges in error order, preserving topology, borders, sharp creases and
    /// the original vertex positions/normals/colors. Vertices are welded by identical
    /// position/normal/color first so CAD triangle soups simplify as connected surfaces.
    static func decimateQuadric(
        vertices: [SIMD3<Float>],
        normals: [SIMD3<Float>],
        colors: [SIMD3<Float>],
        indices: [UInt32],
        maxTriangles: Int
    ) -> RawGeometry {
        let input = RawGeometry(vertices: vertices, normals: normals, colors: colors, indices: indices)
        let inputTriangleCount = indices.count / 3
        guard inputTriangleCount > maxTriangles, maxTriangles > 0, !vertices.isEmpty, indices.count >= 3 else {
            return input
        }

        // Compact to referenced vertices as interleaved [pos xyz, normal xyz, color xyz],
        // then weld binary-identical vertices. Imported GLB triangle soups can contain
        // many duplicate/unreferenced corners; welding is required for meshoptimizer
        // to recover adjacency across neighbouring triangles.
        let floatStride = MemoryLayout<Float>.stride
        let vertexFloats = 9
        let vertexBytes = vertexFloats * floatStride
        var oldToCompact = [Int32](repeating: -1, count: vertices.count)
        var interleaved: [Float] = []
        interleaved.reserveCapacity(min(vertices.count, indices.count) * vertexFloats)
        var compactIndices: [UInt32] = []
        compactIndices.reserveCapacity(indices.count)
        var compactVertexCount = 0
        let defaultNormal = SIMD3<Float>(0, 0, 1)
        let defaultColor = SIMD3<Float>(0.85, 0.86, 0.88)

        for rawIndex in indices {
            let oldIndex = Int(rawIndex)
            guard oldIndex < vertices.count else { return input }
            var compact = oldToCompact[oldIndex]
            if compact < 0 {
                compact = Int32(compactVertexCount)
                oldToCompact[oldIndex] = compact
                compactVertexCount += 1
                let p = vertices[oldIndex]
                let n = oldIndex < normals.count ? normals[oldIndex] : defaultNormal
                let c = oldIndex < colors.count ? colors[oldIndex] : defaultColor
                interleaved.append(p.x); interleaved.append(p.y); interleaved.append(p.z)
                interleaved.append(n.x); interleaved.append(n.y); interleaved.append(n.z)
                interleaved.append(c.x); interleaved.append(c.y); interleaved.append(c.z)
            }
            compactIndices.append(UInt32(compact))
        }
        guard compactVertexCount > 0, compactIndices.count >= 3 else { return input }

        var remap = [UInt32](repeating: 0, count: compactVertexCount)
        var weldedIndices = [UInt32](repeating: 0, count: compactIndices.count)
        var welded: [Float] = []
        let uniqueVertexCount: Int = interleaved.withUnsafeBufferPointer { vertexPtr in
            guard let vBase = vertexPtr.baseAddress else { return 0 }
            return compactIndices.withUnsafeBufferPointer { indexPtr in
                guard let iBase = indexPtr.baseAddress else { return 0 }
                return remap.withUnsafeMutableBufferPointer { remapPtr in
                    guard let rBase = remapPtr.baseAddress else { return 0 }
                    return meshopt_generateVertexRemap(
                        rBase, iBase, indexPtr.count, vBase, compactVertexCount, vertexBytes
                    )
                }
            }
        }
        guard uniqueVertexCount > 0, uniqueVertexCount <= compactVertexCount else { return input }

        welded = [Float](repeating: 0, count: uniqueVertexCount * vertexFloats)
        interleaved.withUnsafeBufferPointer { src in
            remap.withUnsafeBufferPointer { remapPtr in
                welded.withUnsafeMutableBufferPointer { dst in
                    guard let s = src.baseAddress, let r = remapPtr.baseAddress, let d = dst.baseAddress else { return }
                    meshopt_remapVertexBuffer(d, s, compactVertexCount, vertexBytes, r)
                }
            }
        }
        compactIndices.withUnsafeBufferPointer { src in
            remap.withUnsafeBufferPointer { remapPtr in
                weldedIndices.withUnsafeMutableBufferPointer { dst in
                    guard let s = src.baseAddress, let r = remapPtr.baseAddress, let d = dst.baseAddress else { return }
                    meshopt_remapIndexBuffer(d, s, src.count, r)
                }
            }
        }

        let targetIndexCount = maxTriangles * 3
        guard targetIndexCount < weldedIndices.count else { return input }

        var simplified = [UInt32](repeating: 0, count: weldedIndices.count)
        var resultError: Float = 0
        let outputIndexCount: Int = welded.withUnsafeBufferPointer { vertexPtr in
            weldedIndices.withUnsafeBufferPointer { inputPtr in
                simplified.withUnsafeMutableBufferPointer { outputPtr in
                    guard let vBase = vertexPtr.baseAddress,
                          let iBase = inputPtr.baseAddress,
                          let oBase = outputPtr.baseAddress else { return 0 }
                    return meshopt_simplify(
                        oBase,
                        iBase,
                        inputPtr.count,
                        vBase,
                        uniqueVertexCount,
                        vertexBytes,
                        targetIndexCount,
                        0.02,
                        UInt32(meshopt_SimplifyPermissive),
                        &resultError
                    )
                }
            }
        }
        guard outputIndexCount >= 3, outputIndexCount < weldedIndices.count else { return input }
        let outputIndexLimit = outputIndexCount - (outputIndexCount % 3)

        var weldedToOutput = [Int32](repeating: -1, count: uniqueVertexCount)
        var outVertices: [SIMD3<Float>] = []
        var outNormals: [SIMD3<Float>] = []
        var outColors: [SIMD3<Float>] = []
        var outIndices: [UInt32] = []
        outVertices.reserveCapacity(min(uniqueVertexCount, outputIndexLimit / 2 + 1))
        outNormals.reserveCapacity(outVertices.capacity)
        outColors.reserveCapacity(outVertices.capacity)
        outIndices.reserveCapacity(outputIndexLimit)

        for i in 0..<outputIndexLimit {
            let weldedIndex = Int(simplified[i])
            guard weldedIndex < uniqueVertexCount else { continue }
            var output = weldedToOutput[weldedIndex]
            if output < 0 {
                output = Int32(outVertices.count)
                weldedToOutput[weldedIndex] = output
                let b = weldedIndex * vertexFloats
                outVertices.append(SIMD3<Float>(welded[b], welded[b + 1], welded[b + 2]))
                outNormals.append(SIMD3<Float>(welded[b + 3], welded[b + 4], welded[b + 5]))
                outColors.append(SIMD3<Float>(welded[b + 6], welded[b + 7], welded[b + 8]))
            }
            outIndices.append(UInt32(output))
        }
        guard outIndices.count >= 3 else { return input }
        return RawGeometry(
            vertices: outVertices,
            normals: outNormals,
            colors: outColors,
            indices: outIndices
        )
    }

    // MARK: - Apple ModelIO Loader (USDZ / USD / OBJ / STL)

    private static func parseWithModelIO(url: URL) throws -> RawGeometry {
        let asset = MDLAsset(url: url)
        guard asset.count > 0 else {
            throw NSError(domain: "UniversalMeshLoader", code: 5, userInfo: [NSLocalizedDescriptionKey: "ModelIO could not read geometry from \(url.lastPathComponent)"])
        }

        var outVerts: [SIMD3<Float>] = []
        var outNormals: [SIMD3<Float>] = []
        var outColors: [SIMD3<Float>] = []
        var outIndices: [UInt32] = []

        func walk(_ obj: MDLObject, parentMatrix: simd_float4x4) {
            let local = obj.transform?.matrix ?? matrix_identity_float4x4
            let world = parentMatrix * local
            let normalMat = simd_float3x3(columns: (
                SIMD3<Float>(world.columns.0.x, world.columns.0.y, world.columns.0.z),
                SIMD3<Float>(world.columns.1.x, world.columns.1.y, world.columns.1.z),
                SIMD3<Float>(world.columns.2.x, world.columns.2.y, world.columns.2.z)
            ))

            if let mesh = obj as? MDLMesh {
                appendMDLMesh(
                    mesh,
                    worldMatrix: world,
                    normalMatrix: normalMat,
                    outVerts: &outVerts,
                    outNormals: &outNormals,
                    outColors: &outColors,
                    outIndices: &outIndices
                )
            }
            for child in obj.children.objects {
                walk(child, parentMatrix: world)
            }
        }

        for i in 0..<asset.count {
            walk(asset.object(at: i), parentMatrix: matrix_identity_float4x4)
        }

        return RawGeometry(vertices: outVerts, normals: outNormals, colors: outColors, indices: outIndices)
    }

    private static func appendMDLMesh(
        _ mesh: MDLMesh,
        worldMatrix: simd_float4x4,
        normalMatrix: simd_float3x3,
        outVerts: inout [SIMD3<Float>],
        outNormals: inout [SIMD3<Float>],
        outColors: inout [SIMD3<Float>],
        outIndices: inout [UInt32]
    ) {
        guard let posAttr = mesh.vertexAttributeData(forAttributeNamed: MDLVertexAttributePosition, as: .float3) else {
            return
        }
        let normAttr = mesh.vertexAttributeData(forAttributeNamed: MDLVertexAttributeNormal, as: .float3)
        let colorAttr = mesh.vertexAttributeData(forAttributeNamed: MDLVertexAttributeColor, as: .float3)

        let vCount = mesh.vertexCount
        guard vCount > 0 else { return }

        // Default tint from first submesh material if available
        var defaultColor = SIMD3<Float>(0.85, 0.86, 0.88)
        if let firstSub = mesh.submeshes?.firstObject as? MDLSubmesh,
           let mat = firstSub.material,
           let prop = mat.property(with: .baseColor) {
            if prop.type == .float3 {
                let c = prop.float3Value
                defaultColor = SIMD3<Float>(min(max(c.x, 0.05), 1.0), min(max(c.y, 0.05), 1.0), min(max(c.z, 0.05), 1.0))
            } else if prop.type == .float4 {
                let c = prop.float4Value
                defaultColor = SIMD3<Float>(min(max(c.x, 0.05), 1.0), min(max(c.y, 0.05), 1.0), min(max(c.z, 0.05), 1.0))
            }
        }

        let baseVertex = UInt32(outVerts.count)
        let posPtr = posAttr.dataStart
        let posStride = posAttr.stride

        for i in 0..<vCount {
            var p = SIMD3<Float>(0, 0, 0)
            memcpy(&p, posPtr.advanced(by: i * posStride), MemoryLayout<SIMD3<Float>>.size)
            let pw = worldMatrix * SIMD4<Float>(p.x, p.y, p.z, 1.0)
            outVerts.append(SIMD3<Float>(pw.x, pw.y, pw.z))

            if let normAttr {
                var n = SIMD3<Float>(0, 0, 1)
                memcpy(&n, normAttr.dataStart.advanced(by: i * normAttr.stride), MemoryLayout<SIMD3<Float>>.size)
                let nw = normalMatrix * n
                let l = simd_length(nw)
                outNormals.append(l > 1e-6 ? nw / l : SIMD3<Float>(0, 0, 1))
            } else {
                outNormals.append(.zero)
            }

            if let colorAttr {
                var c = defaultColor
                memcpy(&c, colorAttr.dataStart.advanced(by: i * colorAttr.stride), MemoryLayout<SIMD3<Float>>.size)
                outColors.append(SIMD3<Float>(min(max(c.x, 0), 1), min(max(c.y, 0), 1), min(max(c.z, 0), 1)))
            } else {
                outColors.append(defaultColor)
            }
        }

        guard let submeshes = mesh.submeshes else { return }
        for case let sub as MDLSubmesh in submeshes {
            let idxCount = sub.indexCount
            guard idxCount >= 3 else { continue }
            let idxMap = sub.indexBuffer.map()
            let idxPtr = idxMap.bytes

            func readIdx(_ k: Int) -> UInt32 {
                switch sub.indexType {
                case .uInt8:
                    return UInt32(idxPtr.load(fromByteOffset: k, as: UInt8.self))
                case .uInt16:
                    var v: UInt16 = 0
                    memcpy(&v, idxPtr.advanced(by: k * 2), 2)
                    return UInt32(v)
                case .uInt32:
                    var v: UInt32 = 0
                    memcpy(&v, idxPtr.advanced(by: k * 4), 4)
                    return v
                default:
                    return 0
                }
            }

            switch sub.geometryType {
            case .triangles:
                for k in stride(from: 0, to: idxCount - 2, by: 3) {
                    let i0 = readIdx(k), i1 = readIdx(k + 1), i2 = readIdx(k + 2)
                    guard Int(i0) < vCount, Int(i1) < vCount, Int(i2) < vCount else { continue }
                    outIndices.append(baseVertex + i0)
                    outIndices.append(baseVertex + i1)
                    outIndices.append(baseVertex + i2)
                }
            case .quads:
                for k in stride(from: 0, to: idxCount - 3, by: 4) {
                    let i0 = readIdx(k), i1 = readIdx(k + 1), i2 = readIdx(k + 2), i3 = readIdx(k + 3)
                    guard Int(max(max(i0, i1), max(i2, i3))) < vCount else { continue }
                    outIndices.append(baseVertex + i0); outIndices.append(baseVertex + i1); outIndices.append(baseVertex + i2)
                    outIndices.append(baseVertex + i0); outIndices.append(baseVertex + i2); outIndices.append(baseVertex + i3)
                }
            case .triangleStrips:
                for k in 0..<(idxCount - 2) {
                    let i0 = readIdx(k), i1 = readIdx(k + 1), i2 = readIdx(k + 2)
                    guard Int(max(i0, max(i1, i2))) < vCount else { continue }
                    if k % 2 == 0 {
                        outIndices.append(baseVertex + i0); outIndices.append(baseVertex + i1); outIndices.append(baseVertex + i2)
                    } else {
                        outIndices.append(baseVertex + i1); outIndices.append(baseVertex + i0); outIndices.append(baseVertex + i2)
                    }
                }
            case .variableTopology:
                if let topo = sub.topology, let faceBuf = topo.faceTopology {
                    let fcMap = faceBuf.map()
                    let fcPtr = fcMap.bytes
                    var cursor = 0
                    for f in 0..<topo.faceCount {
                        let nv = Int(fcPtr.load(fromByteOffset: f, as: UInt8.self))
                        guard nv >= 3, cursor + nv <= idxCount else { cursor += nv; continue }
                        let v0 = readIdx(cursor)
                        for t in 1..<(nv - 1) {
                            let v1 = readIdx(cursor + t), v2 = readIdx(cursor + t + 1)
                            if Int(max(v0, max(v1, v2))) < vCount {
                                outIndices.append(baseVertex + v0)
                                outIndices.append(baseVertex + v1)
                                outIndices.append(baseVertex + v2)
                            }
                        }
                        cursor += nv
                    }
                }
            default:
                break
            }
        }
    }

    // MARK: - Pure-Swift Binary glTF 2.0 (.glb) Loader

    private static func parseGLB(url: URL) throws -> RawGeometry {
        let data = try Data(contentsOf: url)
        guard data.count >= 20 else {
            throw NSError(domain: "UniversalMeshLoader", code: 20, userInfo: [NSLocalizedDescriptionKey: "GLB file too small"])
        }
        func readU32(_ offset: Int) -> UInt32 {
            var v: UInt32 = 0
            _ = data.withUnsafeBytes { raw in
                memcpy(&v, raw.baseAddress!.advanced(by: offset), 4)
            }
            return UInt32(littleEndian: v)
        }
        guard readU32(0) == 0x46546C67 else { // "glTF"
            throw NSError(domain: "UniversalMeshLoader", code: 21, userInfo: [NSLocalizedDescriptionKey: "Invalid GLB magic header"])
        }

        var jsonData: Data?
        var binData: Data?
        var offset = 12
        while offset + 8 <= data.count {
            let chunkLen = Int(readU32(offset))
            let chunkType = readU32(offset + 4)
            let start = offset + 8
            let end = min(start + chunkLen, data.count)
            if chunkType == 0x4E4F534A { // "JSON"
                jsonData = data.subdata(in: start..<end)
            } else if chunkType == 0x004E4942 { // "BIN\0"
                binData = data.subdata(in: start..<end)
            }
            offset = end
        }
        guard let jsonData, let binData,
              let doc = try JSONSerialization.jsonObject(with: jsonData) as? [String: Any] else {
            throw NSError(domain: "UniversalMeshLoader", code: 22, userInfo: [NSLocalizedDescriptionKey: "Malformed GLB chunks"])
        }

        let accessors = doc["accessors"] as? [[String: Any]] ?? []
        let bufferViews = doc["bufferViews"] as? [[String: Any]] ?? []
        let meshes = doc["meshes"] as? [[String: Any]] ?? []
        let nodes = doc["nodes"] as? [[String: Any]] ?? []
        let materials = doc["materials"] as? [[String: Any]] ?? []
        let scenes = doc["scenes"] as? [[String: Any]] ?? []

        func readVec3Accessor(_ idx: Int) -> [SIMD3<Float>] {
            guard idx >= 0, idx < accessors.count else { return [] }
            let acc = accessors[idx]
            guard let bvIdx = acc["bufferView"] as? Int, bvIdx < bufferViews.count,
                  let count = acc["count"] as? Int else { return [] }
            let bv = bufferViews[bvIdx]
            let baseOff = (bv["byteOffset"] as? Int ?? 0) + (acc["byteOffset"] as? Int ?? 0)
            let stride = max(bv["byteStride"] as? Int ?? 12, 12)
            var out = [SIMD3<Float>]()
            out.reserveCapacity(count)
            binData.withUnsafeBytes { raw in
                guard let base = raw.baseAddress else { return }
                for i in 0..<count {
                    let o = baseOff + i * stride
                    guard o + 12 <= binData.count else { break }
                    var v = SIMD3<Float>(0, 0, 0)
                    memcpy(&v, base.advanced(by: o), 12)
                    out.append(v)
                }
            }
            return out
        }

        func readIndexAccessor(_ idx: Int) -> [UInt32] {
            guard idx >= 0, idx < accessors.count else { return [] }
            let acc = accessors[idx]
            guard let bvIdx = acc["bufferView"] as? Int, bvIdx < bufferViews.count,
                  let count = acc["count"] as? Int,
                  let compType = acc["componentType"] as? Int else { return [] }
            let bv = bufferViews[bvIdx]
            let baseOff = (bv["byteOffset"] as? Int ?? 0) + (acc["byteOffset"] as? Int ?? 0)
            let compBytes: Int = (compType == 5121) ? 1 : ((compType == 5123) ? 2 : 4)
            let stride = max(bv["byteStride"] as? Int ?? compBytes, compBytes)
            var out = [UInt32]()
            out.reserveCapacity(count)
            binData.withUnsafeBytes { raw in
                guard let base = raw.baseAddress else { return }
                for i in 0..<count {
                    let o = baseOff + i * stride
                    guard o + compBytes <= binData.count else { break }
                    if compType == 5121 {
                        out.append(UInt32(base.load(fromByteOffset: o, as: UInt8.self)))
                    } else if compType == 5123 {
                        var v: UInt16 = 0; memcpy(&v, base.advanced(by: o), 2); out.append(UInt32(UInt16(littleEndian: v)))
                    } else {
                        var v: UInt32 = 0; memcpy(&v, base.advanced(by: o), 4); out.append(UInt32(littleEndian: v))
                    }
                }
            }
            return out
        }

        func nodeLocalMatrix(_ node: [String: Any]) -> simd_float4x4 {
            if let m = node["matrix"] as? [NSNumber], m.count == 16 {
                let f = m.map { $0.floatValue }
                return simd_float4x4(columns: (
                    SIMD4<Float>(f[0], f[1], f[2], f[3]),
                    SIMD4<Float>(f[4], f[5], f[6], f[7]),
                    SIMD4<Float>(f[8], f[9], f[10], f[11]),
                    SIMD4<Float>(f[12], f[13], f[14], f[15])
                ))
            }
            var t = SIMD3<Float>(0, 0, 0)
            if let tv = node["translation"] as? [NSNumber], tv.count == 3 {
                t = SIMD3<Float>(tv[0].floatValue, tv[1].floatValue, tv[2].floatValue)
            }
            var q = simd_quatf(ix: 0, iy: 0, iz: 0, r: 1)
            if let rv = node["rotation"] as? [NSNumber], rv.count == 4 {
                q = simd_quatf(ix: rv[0].floatValue, iy: rv[1].floatValue, iz: rv[2].floatValue, r: rv[3].floatValue)
            }
            var s = SIMD3<Float>(1, 1, 1)
            if let sv = node["scale"] as? [NSNumber], sv.count == 3 {
                s = SIMD3<Float>(sv[0].floatValue, sv[1].floatValue, sv[2].floatValue)
            }
            let rMat = simd_float3x3(q)
            return simd_float4x4(columns: (
                SIMD4<Float>(rMat.columns.0 * s.x, 0),
                SIMD4<Float>(rMat.columns.1 * s.y, 0),
                SIMD4<Float>(rMat.columns.2 * s.z, 0),
                SIMD4<Float>(t, 1)
            ))
        }

        var outVerts: [SIMD3<Float>] = []
        var outNormals: [SIMD3<Float>] = []
        var outColors: [SIMD3<Float>] = []
        var outIndices: [UInt32] = []

        func appendMesh(_ meshIdx: Int, world: simd_float4x4) {
            guard meshIdx >= 0, meshIdx < meshes.count else { return }
            let prims = meshes[meshIdx]["primitives"] as? [[String: Any]] ?? []
            let nMat = simd_float3x3(columns: (
                SIMD3<Float>(world.columns.0.x, world.columns.0.y, world.columns.0.z),
                SIMD3<Float>(world.columns.1.x, world.columns.1.y, world.columns.1.z),
                SIMD3<Float>(world.columns.2.x, world.columns.2.y, world.columns.2.z)
            ))
            for prim in prims {
                let mode = prim["mode"] as? Int ?? 4 // 4 = TRIANGLES
                guard mode == 4,
                      let attrs = prim["attributes"] as? [String: Any],
                      let posAcc = attrs["POSITION"] as? Int else { continue }
                let pos = readVec3Accessor(posAcc)
                guard !pos.isEmpty else { continue }
                let nrm = (attrs["NORMAL"] as? Int).map(readVec3Accessor) ?? []

                var matTint = SIMD3<Float>(0.85, 0.86, 0.88)
                if let mIdx = prim["material"] as? Int, mIdx < materials.count,
                   let pbr = materials[mIdx]["pbrMetallicRoughness"] as? [String: Any],
                   let bc = pbr["baseColorFactor"] as? [NSNumber], bc.count >= 3 {
                    matTint = SIMD3<Float>(bc[0].floatValue, bc[1].floatValue, bc[2].floatValue)
                }

                let baseV = UInt32(outVerts.count)
                for i in 0..<pos.count {
                    let pw = world * SIMD4<Float>(pos[i].x, pos[i].y, pos[i].z, 1.0)
                    outVerts.append(SIMD3<Float>(pw.x, pw.y, pw.z))
                    if i < nrm.count {
                        let nw = nMat * nrm[i]
                        let l = simd_length(nw)
                        outNormals.append(l > 1e-6 ? nw / l : SIMD3<Float>(0, 0, 1))
                    } else {
                        outNormals.append(.zero)
                    }
                    outColors.append(matTint)
                }

                if let idxAcc = prim["indices"] as? Int {
                    let idx = readIndexAccessor(idxAcc)
                    for k in stride(from: 0, to: idx.count - 2, by: 3) {
                        let i0 = idx[k], i1 = idx[k + 1], i2 = idx[k + 2]
                        if Int(max(i0, max(i1, i2))) < pos.count {
                            outIndices.append(baseV + i0)
                            outIndices.append(baseV + i1)
                            outIndices.append(baseV + i2)
                        }
                    }
                } else {
                    for k in stride(from: 0, to: pos.count - 2, by: 3) {
                        outIndices.append(baseV + UInt32(k))
                        outIndices.append(baseV + UInt32(k + 1))
                        outIndices.append(baseV + UInt32(k + 2))
                    }
                }
            }
        }

        func walkNode(_ nodeIdx: Int, parent: simd_float4x4) {
            guard nodeIdx >= 0, nodeIdx < nodes.count else { return }
            let node = nodes[nodeIdx]
            let world = parent * nodeLocalMatrix(node)
            if let meshIdx = node["mesh"] as? Int {
                appendMesh(meshIdx, world: world)
            }
            if let children = node["children"] as? [Int] {
                for c in children { walkNode(c, parent: world) }
            }
        }

        let sceneIdx = doc["scene"] as? Int ?? 0
        if sceneIdx < scenes.count, let rootNodes = scenes[sceneIdx]["nodes"] as? [Int] {
            for r in rootNodes { walkNode(r, parent: matrix_identity_float4x4) }
        } else {
            for i in 0..<nodes.count { walkNode(i, parent: matrix_identity_float4x4) }
        }

        return RawGeometry(vertices: outVerts, normals: outNormals, colors: outColors, indices: outIndices)
    }
}

// MARK: - Pure-Swift 3MF (.3mf) Loader

private struct ThreeMFObject {
    var vertices: [SIMD3<Float>] = []
    var indices: [UInt32] = []
    var components: [ThreeMFComponent] = []
}

private struct ThreeMFComponent {
    let objectID: String
    let transform: simd_float4x4
}

private struct ThreeMFBuildItem {
    let objectID: String
    let transform: simd_float4x4
}

private final class ThreeMFXMLParserDelegate: NSObject, XMLParserDelegate {
    var unitToMeters: Float = 0.001
    var objects: [String: ThreeMFObject] = [:]
    var buildItems: [ThreeMFBuildItem] = []
    var failureMessage: String?

    private var currentObjectID: String?
    private var inObject = false
    private var inVertices = false
    private var inTriangles = false
    private var currentVertices: [SIMD3<Float>] = []
    private var currentIndices: [UInt32] = []
    private var currentComponents: [ThreeMFComponent] = []
    private var meshBaseVertex = 0
    private var pendingTriangles: [(Int, Int, Int)] = []

    private func fail(_ message: String, parser: XMLParser) {
        if failureMessage == nil { failureMessage = message }
        parser.abortParsing()
    }

    private func attribute(_ name: String, in attributes: [String: String]) -> String? {
        if let exact = attributes[name] { return exact }
        let target = name.lowercased()
        for (key, value) in attributes {
            let local = key.split(separator: ":").last.map(String.init)?.lowercased() ?? key.lowercased()
            if local == target { return value }
        }
        return nil
    }

    private func parseFloat(_ raw: String?) -> Float? {
        guard let raw else { return nil }
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard let value = Float(trimmed), value.isFinite else { return nil }
        return value
    }

    private func parseInt(_ raw: String?) -> Int? {
        guard let raw else { return nil }
        return Int(raw.trimmingCharacters(in: .whitespacesAndNewlines))
    }

    private func parseTransform(
        _ raw: String?,
        element: String,
        parser: XMLParser
    ) -> simd_float4x4? {
        guard let raw else { return matrix_identity_float4x4 }
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        if trimmed.isEmpty { return matrix_identity_float4x4 }
        let values = trimmed.split(whereSeparator: {
            $0 == " " || $0 == "\t" || $0 == "\n" || $0 == "\r" || $0 == ","
        }).compactMap { Float($0) }
        guard values.count == 12, values.allSatisfy({ $0.isFinite }) else {
            fail("3MF \(element) has an invalid transform attribute '\(raw)'", parser: parser)
            return nil
        }
        // 3MF stores a 4x3 affine matrix row-major (row-vector convention):
        // the first 3 rows are the linear basis and the last row is translation.
        return simd_float4x4(columns: (
            SIMD4<Float>(values[0], values[1], values[2], 0),
            SIMD4<Float>(values[3], values[4], values[5], 0),
            SIMD4<Float>(values[6], values[7], values[8], 0),
            SIMD4<Float>(values[9], values[10], values[11], 1)
        ))
    }

    private func unitScale(_ raw: String) -> Float {
        switch raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() {
        case "micron", "microns": return 0.000_001
        case "millimeter", "millimeters", "mm": return 0.001
        case "centimeter", "centimeters", "cm": return 0.01
        case "meter", "meters", "m": return 1.0
        case "inch", "inches", "in": return 0.0254
        case "foot", "feet", "ft": return 0.3048
        default: return 0.001
        }
    }

    private func localName(_ elementName: String) -> String {
        elementName.split(separator: ":").last.map(String.init) ?? elementName
    }

    func parser(
        _ parser: XMLParser,
        didStartElement elementName: String,
        namespaceURI: String?,
        qualifiedName qName: String?,
        attributes attributeDict: [String: String] = [:]
    ) {
        switch localName(elementName) {
        case "model":
            if let unit = attribute("unit", in: attributeDict) {
                unitToMeters = unitScale(unit)
            }
        case "object":
            guard let id = attribute("id", in: attributeDict)?.trimmingCharacters(in: .whitespacesAndNewlines),
                  !id.isEmpty else {
                fail("3MF <object> is missing its id attribute", parser: parser)
                return
            }
            currentObjectID = id
            inObject = true
            currentVertices.removeAll(keepingCapacity: true)
            currentIndices.removeAll(keepingCapacity: true)
            currentComponents.removeAll(keepingCapacity: true)
            pendingTriangles.removeAll(keepingCapacity: true)
        case "mesh":
            if inObject {
                meshBaseVertex = currentVertices.count
                pendingTriangles.removeAll(keepingCapacity: true)
            }
        case "vertices":
            inVertices = inObject
        case "triangles":
            inTriangles = inObject
        case "vertex":
            guard inObject, inVertices else { break }
            guard let x = parseFloat(attribute("x", in: attributeDict)),
                  let y = parseFloat(attribute("y", in: attributeDict)),
                  let z = parseFloat(attribute("z", in: attributeDict)) else {
                fail("3MF <vertex> has missing or non-finite x/y/z attributes", parser: parser)
                return
            }
            currentVertices.append(SIMD3<Float>(x, y, z))
        case "triangle":
            guard inObject, inTriangles else { break }
            guard let v1 = parseInt(attribute("v1", in: attributeDict)),
                  let v2 = parseInt(attribute("v2", in: attributeDict)),
                  let v3 = parseInt(attribute("v3", in: attributeDict)) else {
                fail("3MF <triangle> has missing or non-integer v1/v2/v3 attributes", parser: parser)
                return
            }
            pendingTriangles.append((v1, v2, v3))
        case "component":
            guard inObject else { break }
            guard let objectID = attribute("objectid", in: attributeDict)?
                .trimmingCharacters(in: .whitespacesAndNewlines), !objectID.isEmpty else {
                fail("3MF <component> is missing its objectid attribute", parser: parser)
                return
            }
            guard let transform = parseTransform(
                attribute("transform", in: attributeDict),
                element: "component",
                parser: parser
            ) else { return }
            currentComponents.append(ThreeMFComponent(objectID: objectID, transform: transform))
        case "item":
            guard let objectID = attribute("objectid", in: attributeDict)?
                .trimmingCharacters(in: .whitespacesAndNewlines), !objectID.isEmpty else {
                fail("3MF <item> is missing its objectid attribute", parser: parser)
                return
            }
            guard let transform = parseTransform(
                attribute("transform", in: attributeDict),
                element: "item",
                parser: parser
            ) else { return }
            buildItems.append(ThreeMFBuildItem(objectID: objectID, transform: transform))
        default:
            break
        }
    }

    func parser(
        _ parser: XMLParser,
        didEndElement elementName: String,
        namespaceURI: String?,
        qualifiedName qName: String?
    ) {
        switch localName(elementName) {
        case "vertices":
            inVertices = false
        case "triangles":
            inTriangles = false
        case "mesh":
            guard inObject else { break }
            let localVertexCount = currentVertices.count - meshBaseVertex
            for (v1, v2, v3) in pendingTriangles {
                guard v1 >= 0, v2 >= 0, v3 >= 0,
                      v1 < localVertexCount, v2 < localVertexCount, v3 < localVertexCount else {
                    fail(
                        "3MF triangle index out of range (v1=\(v1), v2=\(v2), v3=\(v3), vertexCount=\(localVertexCount))",
                        parser: parser
                    )
                    return
                }
                currentIndices.append(UInt32(meshBaseVertex + v1))
                currentIndices.append(UInt32(meshBaseVertex + v2))
                currentIndices.append(UInt32(meshBaseVertex + v3))
            }
            pendingTriangles.removeAll(keepingCapacity: true)
        case "object":
            if inObject, let id = currentObjectID {
                objects[id] = ThreeMFObject(
                    vertices: currentVertices,
                    indices: currentIndices,
                    components: currentComponents
                )
            }
            currentObjectID = nil
            inObject = false
            currentVertices.removeAll(keepingCapacity: true)
            currentIndices.removeAll(keepingCapacity: true)
            currentComponents.removeAll(keepingCapacity: true)
            pendingTriangles.removeAll(keepingCapacity: true)
        default:
            break
        }
    }
}

private enum ThreeMFLoader {
    struct Parsed {
        let raw: UniversalMeshLoader.RawGeometry
        let unitToMeters: Float
    }

    private struct ZipEntry {
        let name: String
        let method: UInt16
        let flags: UInt16
        let compressedSize: Int
        let uncompressedSize: Int
        let localHeaderOffset: Int
    }

    private static func makeError(_ code: Int, _ message: String) -> NSError {
        NSError(domain: "UniversalMeshLoader", code: code, userInfo: [NSLocalizedDescriptionKey: message])
    }

    static func parse(url: URL) throws -> Parsed {
        let data = try Data(contentsOf: url)
        guard data.count >= 22 else {
            throw makeError(30, "3MF file is too small to be a valid ZIP archive")
        }
        guard let entries = readZipEntries(data), !entries.isEmpty else {
            throw makeError(31, "Invalid or unsupported 3MF ZIP archive")
        }

        var modelEntries: [(entry: ZipEntry, path: String)] = []
        for entry in entries {
            let path = normalizedPath(entry.name)
            let lower = path.lowercased()
            if lower.hasPrefix("3d/") && lower.hasSuffix(".model") {
                modelEntries.append((entry: entry, path: path))
            }
        }
        if modelEntries.isEmpty {
            for entry in entries {
                let path = normalizedPath(entry.name)
                if path.lowercased().hasSuffix(".model") {
                    modelEntries.append((entry: entry, path: path))
                }
            }
        }
        guard !modelEntries.isEmpty else {
            throw makeError(32, "3MF archive does not contain a 3D model part (3D/3dmodel.model)")
        }
        if let exactIndex = modelEntries.firstIndex(where: { $0.path.lowercased() == "3d/3dmodel.model" }),
           exactIndex != 0 {
            let exact = modelEntries.remove(at: exactIndex)
            modelEntries.insert(exact, at: 0)
        }

        var objects: [String: ThreeMFObject] = [:]
        var buildItems: [ThreeMFBuildItem] = []
        var unitToMeters: Float = 0.001

        for (index, modelEntry) in modelEntries.enumerated() {
            let xmlData = try extractEntry(modelEntry.entry, from: data)
            let delegate = ThreeMFXMLParserDelegate()
            let parser = XMLParser(data: xmlData)
            parser.delegate = delegate
            parser.shouldResolveExternalEntities = false
            let parsedOK = parser.parse()
            if let failure = delegate.failureMessage {
                throw makeError(33, "Invalid 3MF model XML in \(modelEntry.path): \(failure)")
            }
            guard parsedOK else {
                throw makeError(
                    33,
                    "Invalid 3MF model XML in \(modelEntry.path): \(parser.parserError?.localizedDescription ?? "parse error")"
                )
            }
            if index == 0 {
                unitToMeters = delegate.unitToMeters
                buildItems = delegate.buildItems
            } else if buildItems.isEmpty && !delegate.buildItems.isEmpty {
                buildItems = delegate.buildItems
            }
            for (id, object) in delegate.objects where objects[id] == nil {
                objects[id] = object
            }
        }

        var outVertices: [SIMD3<Float>] = []
        var outIndices: [UInt32] = []
        var visiting = Set<String>()

        func appendObject(_ id: String, world: simd_float4x4, depth: Int) throws {
            guard depth <= 64 else {
                throw makeError(35, "3MF object hierarchy exceeds maximum depth")
            }
            guard let object = objects[id] else {
                throw makeError(36, "3MF build item references missing object id '\(id)'")
            }
            guard visiting.insert(id).inserted else {
                throw makeError(37, "3MF object hierarchy contains a cycle at id '\(id)'")
            }
            defer { visiting.remove(id) }

            guard outVertices.count + object.vertices.count <= Int(UInt32.max) else {
                throw makeError(38, "3MF mesh exceeds UInt32 vertex limit")
            }
            let base = UInt32(outVertices.count)
            for v in object.vertices {
                let transformed = world * SIMD4<Float>(v, 1)
                outVertices.append(SIMD3<Float>(transformed.x, transformed.y, transformed.z))
            }
            for index in object.indices {
                guard Int(index) < object.vertices.count else {
                    throw makeError(
                        39,
                        "3MF triangle vertex index \(index) is out of range 0..<\(object.vertices.count)"
                    )
                }
                outIndices.append(base + index)
            }
            for component in object.components {
                try appendObject(
                    component.objectID,
                    world: world * component.transform,
                    depth: depth + 1
                )
            }
        }

        if buildItems.isEmpty {
            for id in objects.keys.sorted() {
                if let object = objects[id], !object.vertices.isEmpty, !object.indices.isEmpty {
                    try appendObject(id, world: matrix_identity_float4x4, depth: 0)
                }
            }
        } else {
            for item in buildItems {
                try appendObject(item.objectID, world: item.transform, depth: 0)
            }
        }

        guard !outVertices.isEmpty, outIndices.count >= 3 else {
            throw makeError(40, "3MF model contains no triangle geometry")
        }
        for (index, vertex) in outVertices.enumerated()
            where !(vertex.x.isFinite && vertex.y.isFinite && vertex.z.isFinite) {
            throw makeError(41, "3MF vertex[\(index)] contains non-finite values")
        }

        let normals = computeVertexNormals(vertices: outVertices, indices: outIndices)
        let colors = [SIMD3<Float>](repeating: SIMD3<Float>(0.85, 0.86, 0.88), count: outVertices.count)
        let raw = UniversalMeshLoader.RawGeometry(
            vertices: outVertices,
            normals: normals,
            colors: colors,
            indices: outIndices
        )
        return Parsed(raw: raw, unitToMeters: unitToMeters)
    }

    private static func normalizedPath(_ name: String) -> String {
        var path = name.replacingOccurrences(of: "\\", with: "/")
        while path.hasPrefix("/") { path.removeFirst() }
        return path
    }

    private static func computeVertexNormals(
        vertices: [SIMD3<Float>],
        indices: [UInt32]
    ) -> [SIMD3<Float>] {
        var accumulated = [SIMD3<Float>](repeating: .zero, count: vertices.count)
        if indices.count >= 3 {
            for f in stride(from: 0, to: indices.count - 2, by: 3) {
                let i0 = Int(indices[f])
                let i1 = Int(indices[f + 1])
                let i2 = Int(indices[f + 2])
                guard i0 < vertices.count, i1 < vertices.count, i2 < vertices.count else { continue }
                let n = simd_cross(vertices[i1] - vertices[i0], vertices[i2] - vertices[i0])
                accumulated[i0] += n
                accumulated[i1] += n
                accumulated[i2] += n
            }
        }
        return accumulated.map { value in
            let length = simd_length(value)
            return length > 1e-7 ? value / length : SIMD3<Float>(0, 0, 1)
        }
    }

    // MARK: - Minimal ZIP reader (stored + raw deflate, data-descriptor aware)

    private static func readZipEntries(_ data: Data) -> [ZipEntry]? {
        guard data.count >= 22 else { return nil }
        return data.withUnsafeBytes { raw -> [ZipEntry]? in
            guard let base = raw.baseAddress else { return nil }
            let count = raw.count

            func u16(_ offset: Int) -> UInt16? {
                guard offset >= 0, offset <= count - 2 else { return nil }
                var v: UInt16 = 0
                memcpy(&v, base.advanced(by: offset), 2)
                return UInt16(littleEndian: v)
            }
            func u32(_ offset: Int) -> UInt32? {
                guard offset >= 0, offset <= count - 4 else { return nil }
                var v: UInt32 = 0
                memcpy(&v, base.advanced(by: offset), 4)
                return UInt32(littleEndian: v)
            }
            func matches(_ offset: Int, _ signature: [UInt8]) -> Bool {
                guard offset >= 0, offset <= count - signature.count else { return false }
                for i in 0..<signature.count {
                    if base.load(fromByteOffset: offset + i, as: UInt8.self) != signature[i] {
                        return false
                    }
                }
                return true
            }
            func nameString(at offset: Int, length: Int) -> String? {
                guard offset >= 0, length >= 0, offset <= count - length else { return nil }
                let nameData = Data(bytes: base.advanced(by: offset), count: length)
                return String(data: nameData, encoding: .utf8)
                    ?? String(data: nameData, encoding: .isoLatin1)
            }

            let eocdSignature: [UInt8] = [0x50, 0x4B, 0x05, 0x06]
            let centralSignature: [UInt8] = [0x50, 0x4B, 0x01, 0x02]
            let localSignature: [UInt8] = [0x50, 0x4B, 0x03, 0x04]
            let dataDescriptorSignature: [UInt8] = [0x50, 0x4B, 0x07, 0x08]

            // Primary path: locate End Of Central Directory and walk central directory
            // records. Central directory sizes are authoritative even when local headers
            // use bit-3 data descriptors with zeroed sizes.
            var eocdOffset: Int?
            let minProbe = max(0, count - 22 - 65_535)
            var probe = count - 22
            while probe >= minProbe {
                if matches(probe, eocdSignature),
                   let commentLength = u16(probe + 20),
                   probe + 22 + Int(commentLength) <= count {
                    eocdOffset = probe
                    break
                }
                probe -= 1
            }

            if let eocdOffset,
               let totalEntries = u16(eocdOffset + 10),
               totalEntries != 0xFFFF,
               let centralDirectorySize = u32(eocdOffset + 12),
               let centralDirectoryOffset = u32(eocdOffset + 16) {
                let cdOffset = Int(centralDirectoryOffset)
                let cdSize = Int(centralDirectorySize)
                if cdOffset >= 0, cdSize >= 0, cdOffset <= count, cdSize <= count - cdOffset {
                    let cdEnd = cdOffset + cdSize
                    var entries: [ZipEntry] = []
                    entries.reserveCapacity(Int(totalEntries))
                    var cursor = cdOffset
                    for _ in 0..<Int(totalEntries) {
                        guard cursor >= cdOffset, cursor + 46 <= cdEnd,
                              matches(cursor, centralSignature) else { break }
                        guard let flags = u16(cursor + 8),
                              let method = u16(cursor + 10),
                              let compressedSize = u32(cursor + 20),
                              let uncompressedSize = u32(cursor + 24),
                              let nameLength = u16(cursor + 28),
                              let extraLength = u16(cursor + 30),
                              let commentLength = u16(cursor + 32),
                              let localOffset = u32(cursor + 42) else { break }
                        let recordLength = 46 + Int(nameLength) + Int(extraLength) + Int(commentLength)
                        guard recordLength >= 46, cursor + recordLength <= cdEnd,
                              let name = nameString(at: cursor + 46, length: Int(nameLength)) else { break }
                        guard compressedSize != 0xFFFF_FFFF,
                              uncompressedSize != 0xFFFF_FFFF,
                              localOffset != 0xFFFF_FFFF else { break } // ZIP64 unsupported
                        entries.append(ZipEntry(
                            name: name,
                            method: method,
                            flags: flags,
                            compressedSize: Int(compressedSize),
                            uncompressedSize: Int(uncompressedSize),
                            localHeaderOffset: Int(localOffset)
                        ))
                        cursor += recordLength
                    }
                    if !entries.isEmpty {
                        return entries
                    }
                }
            }

            // Fallback path: scan local file headers directly. This also handles data
            // descriptors when the archive omits the central directory.
            var entries: [ZipEntry] = []
            var offset = 0
            while offset + 30 <= count, matches(offset, localSignature) {
                guard let flags = u16(offset + 6),
                      let method = u16(offset + 8),
                      let compressedSize = u32(offset + 18),
                      let uncompressedSize = u32(offset + 22),
                      let nameLength = u16(offset + 26),
                      let extraLength = u16(offset + 28),
                      let name = nameString(at: offset + 30, length: Int(nameLength)) else { break }
                let dataStart = offset + 30 + Int(nameLength) + Int(extraLength)
                guard dataStart <= count else { break }
                var compressed = Int(compressedSize)
                var uncompressed = Int(uncompressedSize)
                guard compressed != 0xFFFF_FFFF, uncompressed != 0xFFFF_FFFF else { break }
                var nextOffset = dataStart + compressed
                if (flags & 0x0008) != 0 && compressed == 0 {
                    var scan = dataStart
                    var foundNext: Int?
                    while scan + 4 <= count {
                        if matches(scan, localSignature) || matches(scan, centralSignature) {
                            foundNext = scan
                            break
                        }
                        scan += 1
                    }
                    guard let boundary = foundNext else { break }
                    if boundary - dataStart >= 16 && matches(boundary - 16, dataDescriptorSignature) {
                        let descriptor = boundary - 16
                        compressed = descriptor - dataStart
                        if let size = u32(descriptor + 8) { uncompressed = Int(size) }
                    } else if boundary - dataStart >= 12 {
                        let descriptor = boundary - 12
                        compressed = descriptor - dataStart
                        if let size = u32(descriptor + 8) { uncompressed = Int(size) }
                    } else {
                        break
                    }
                    nextOffset = boundary
                }
                guard compressed >= 0, dataStart + compressed <= count else { break }
                entries.append(ZipEntry(
                    name: name,
                    method: method,
                    flags: flags,
                    compressedSize: compressed,
                    uncompressedSize: uncompressed,
                    localHeaderOffset: offset
                ))
                if nextOffset <= offset { break }
                offset = nextOffset
            }
            return entries.isEmpty ? nil : entries
        }
    }

    private static func extractEntry(_ entry: ZipEntry, from data: Data) throws -> Data {
        guard entry.localHeaderOffset >= 0, entry.localHeaderOffset <= data.count - 30 else {
            throw makeError(42, "3MF ZIP local file header for '\(entry.name)' is out of bounds")
        }
        let headerInfo: (dataStart: Int, flags: UInt16)? = data.withUnsafeBytes { raw -> (Int, UInt16)? in
            guard let base = raw.baseAddress else { return nil }
            let count = raw.count
            let offset = entry.localHeaderOffset
            guard offset >= 0, offset <= count - 30 else { return nil }
            let signature: [UInt8] = [0x50, 0x4B, 0x03, 0x04]
            for i in 0..<4 where base.load(fromByteOffset: offset + i, as: UInt8.self) != signature[i] {
                return nil
            }
            var flags: UInt16 = 0
            memcpy(&flags, base.advanced(by: offset + 6), 2)
            var nameLength: UInt16 = 0
            memcpy(&nameLength, base.advanced(by: offset + 26), 2)
            var extraLength: UInt16 = 0
            memcpy(&extraLength, base.advanced(by: offset + 28), 2)
            let dataStart = offset + 30 + Int(UInt16(littleEndian: nameLength)) + Int(UInt16(littleEndian: extraLength))
            return (dataStart, UInt16(littleEndian: flags))
        }
        guard let headerInfo else {
            throw makeError(42, "3MF ZIP local file header for '\(entry.name)' is invalid")
        }

        let combinedFlags = headerInfo.flags | entry.flags
        guard (combinedFlags & 0x0001) == 0 else {
            throw makeError(43, "Encrypted 3MF ZIP entry '\(entry.name)' is not supported")
        }
        let dataStart = headerInfo.dataStart
        guard dataStart >= 0, dataStart <= data.count else {
            throw makeError(44, "3MF ZIP entry '\(entry.name)' data offset is out of bounds")
        }
        let compressedSize = entry.compressedSize
        let uncompressedSize = entry.uncompressedSize
        guard compressedSize >= 0, compressedSize <= data.count - dataStart else {
            throw makeError(44, "3MF ZIP entry '\(entry.name)' is truncated")
        }

        switch entry.method {
        case 0: // stored
            guard uncompressedSize == 0 || compressedSize == uncompressedSize else {
                throw makeError(45, "3MF stored ZIP entry '\(entry.name)' has mismatched sizes")
            }
            return data.subdata(in: dataStart..<(dataStart + compressedSize))

        case 8: // deflate (raw RFC-1951, matching Apple COMPRESSION_ZLIB)
            guard uncompressedSize >= 0 else {
                throw makeError(45, "3MF ZIP entry '\(entry.name)' has invalid uncompressed size")
            }
            if uncompressedSize == 0 {
                if compressedSize == 0 { return Data() }
                throw makeError(45, "3MF deflated ZIP entry '\(entry.name)' has unknown uncompressed size")
            }
            guard uncompressedSize <= 512 * 1024 * 1024 else {
                throw makeError(45, "3MF ZIP entry '\(entry.name)' exceeds maximum supported size")
            }
            var output = Data(count: uncompressedSize)
            let decodedCount: Int = data.withUnsafeBytes { srcRaw in
                output.withUnsafeMutableBytes { dstRaw in
                    guard let srcBase = srcRaw.baseAddress, let dstBase = dstRaw.baseAddress else { return 0 }
                    let srcPtr = srcBase.advanced(by: dataStart).assumingMemoryBound(to: UInt8.self)
                    let dstPtr = dstBase.assumingMemoryBound(to: UInt8.self)
                    return compression_decode_buffer(
                        dstPtr,
                        uncompressedSize,
                        srcPtr,
                        compressedSize,
                        nil,
                        COMPRESSION_ZLIB
                    )
                }
            }
            guard decodedCount == uncompressedSize else {
                throw makeError(
                    45,
                    "Failed to inflate 3MF ZIP entry '\(entry.name)' (\(decodedCount)/\(uncompressedSize) bytes)"
                )
            }
            return output

        default:
            throw makeError(46, "Unsupported 3MF ZIP compression method \(entry.method) for '\(entry.name)'")
        }
    }
}
