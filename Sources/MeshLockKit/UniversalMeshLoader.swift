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
            let parsed = try ThreeMFMeshLoader.load(from: url)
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
            raw = try GLBMeshLoader.load(from: url)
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
}
