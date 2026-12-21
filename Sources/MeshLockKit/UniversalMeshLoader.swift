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
            // CAD exports > 4.0 units are almost always mm (e.g. 160 mm part, 390 mm enclosure).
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
            case "usdz", "usd", "usda", "usdc", "obj":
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

/// On-device 3D mesh loader for standard open formats (`.usdz`, `.usd`, `.obj`, `.stl`, `.ply`).
/// Produces a normalized right-handed Z-up metric `CADTrackingMesh` (XY-centered, resting on Z = 0).
/// For custom or proprietary CAD formats, parse into `RawGeometry` and call `normalizeAndBuildMesh`
/// or pass metric Z-up buffers directly to `MeshLockAligner.makePreparedMesh(...)`.
public enum UniversalMeshLoader {
    public static let supportedExtensions: Set<String> = [
        "usdz", "usd", "usda", "usdc", "obj", "stl", "ply",
    ]

    public struct RawGeometry: Sendable {
        public var vertices: [SIMD3<Float>]
        public var normals: [SIMD3<Float>]
        public var colors: [SIMD3<Float>]
        public var indices: [UInt32]

        public init(
            vertices: [SIMD3<Float>],
            normals: [SIMD3<Float>] = [],
            colors: [SIMD3<Float>] = [],
            indices: [UInt32]
        ) {
            self.vertices = vertices
            self.normals = normals
            self.colors = colors
            self.indices = indices
        }
    }

    public static func loadTrackingMesh(
        from url: URL,
        unitMode: CADUnitMode = .auto,
        upAxisMode: CADUpAxisMode = .auto,
        device: MTLDevice
    ) throws -> CADTrackingMesh {
        let ext = url.pathExtension.lowercased()
        let raw: RawGeometry
        var explicitScaleFactor: Float?
        var effectiveUpAxisMode = upAxisMode
        switch ext {
        case "ply":
            let plyMesh = try CADTrackingMesh(plyURL: url, device: device)
            raw = RawGeometry(
                vertices: plyMesh.vertices,
                normals: plyMesh.normals,
                colors: plyMesh.colors,
                indices: plyMesh.indices
            )
        case "usdz", "usd", "usda", "usdc":
            var metadata = readUSDStageMetadata(from: url)
            let parsed = try parseWithModelIO(url: url, inspectUpAxis: metadata.upAxis == nil)
            raw = parsed.raw
            if metadata.upAxis == nil, let assetUpAxis = parsed.assetUpAxis {
                metadata.upAxis = assetUpAxis
            }
            if unitMode == .auto, let mpu = metadata.metersPerUnit, mpu.isFinite, mpu > 0 {
                explicitScaleFactor = mpu
            }
            if effectiveUpAxisMode == .auto, let metaUp = metadata.upAxis {
                effectiveUpAxisMode = metaUp
            }
        case "obj", "stl":
            raw = try parseWithModelIO(url: url, inspectUpAxis: false).raw
        default:
            throw NSError(
                domain: "UniversalMeshLoader",
                code: 1,
                userInfo: [NSLocalizedDescriptionKey: "Unsupported 3D format '.\(ext)'. Use USDZ, USD, OBJ, STL, or PLY, or supply custom geometry via MeshLockAligner.makePreparedMesh(...)."]
            )
        }

        let normalized = try normalize(
            raw: raw,
            fileExtension: ext,
            unitMode: unitMode,
            upAxisMode: effectiveUpAxisMode,
            explicitScaleFactor: explicitScaleFactor
        )
        return try CADTrackingMesh(
            vertices: normalized.vertices,
            normals: normalized.normals,
            colors: normalized.colors,
            indices: normalized.indices,
            device: device
        )
    }

    // MARK: - Normalization (Metric Z-up, XY-centered, Z = 0)

    /// Rotate, scale to metres, XY-center, rest on Z = 0, and synthesize missing normals/colors.
    public static func normalize(
        raw: RawGeometry,
        fileExtension ext: String = "",
        unitMode: CADUnitMode,
        upAxisMode: CADUpAxisMode
    ) throws -> RawGeometry {
        try normalize(
            raw: raw,
            fileExtension: ext,
            unitMode: unitMode,
            upAxisMode: upAxisMode,
            explicitScaleFactor: nil
        )
    }

    private static func normalize(
        raw: RawGeometry,
        fileExtension ext: String,
        unitMode: CADUnitMode,
        upAxisMode: CADUpAxisMode,
        explicitScaleFactor: Float?
    ) throws -> RawGeometry {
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

        let scale = explicitScaleFactor ?? unitMode.scaleFactor(rawMaxExtent: rawMax)
        let shift = SIMD3<Float>((lo.x + hi.x) * 0.5, (lo.y + hi.y) * 0.5, lo.z)

        var finalVerts = [SIMD3<Float>]()
        finalVerts.reserveCapacity(rotatedVerts.count)
        for rv in rotatedVerts {
            finalVerts.append((rv - shift) * scale)
        }

        var finalNormals = [SIMD3<Float>]()
        finalNormals.reserveCapacity(finalVerts.count)
        let hasValidNormals = raw.normals.count == raw.vertices.count
            && raw.normals.allSatisfy { $0.x.isFinite && $0.y.isFinite && $0.z.isFinite }
            && raw.normals.contains(where: { $0.x != 0 || $0.y != 0 || $0.z != 0 })
        if hasValidNormals {
            for n in raw.normals {
                let rn = rot * n
                finalNormals.append(safeNormalize(rn))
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
                finalNormals.append(safeNormalize(a))
            }
        }

        let finalColors: [SIMD3<Float>]
        if raw.colors.count == finalVerts.count {
            finalColors = raw.colors
        } else {
            finalColors = [SIMD3<Float>](repeating: SIMD3<Float>(0.85, 0.86, 0.88), count: finalVerts.count)
        }

        return RawGeometry(
            vertices: finalVerts,
            normals: finalNormals,
            colors: finalColors,
            indices: raw.indices
        )
    }

    public static func normalizeAndBuildMesh(
        raw: RawGeometry,
        fileExtension ext: String = "",
        unitMode: CADUnitMode,
        upAxisMode: CADUpAxisMode,
        device: MTLDevice
    ) throws -> CADTrackingMesh {
        let normalized = try normalize(
            raw: raw,
            fileExtension: ext,
            unitMode: unitMode,
            upAxisMode: upAxisMode
        )
        return try CADTrackingMesh(
            vertices: normalized.vertices,
            normals: normalized.normals,
            colors: normalized.colors,
            indices: normalized.indices,
            device: device
        )
    }

    // MARK: - Apple ModelIO Loader (USDZ / USD / OBJ / STL)

    private static func safeNormalize(_ v: SIMD3<Float>) -> SIMD3<Float> {
        guard v.x.isFinite, v.y.isFinite, v.z.isFinite else {
            return SIMD3<Float>(0, 0, 1)
        }
        let maxAbs = max(abs(v.x), max(abs(v.y), abs(v.z)))
        guard maxAbs.isFinite, maxAbs > 0 else {
            return SIMD3<Float>(0, 0, 1)
        }
        let scaled = v / maxAbs
        let len = simd_length(scaled)
        guard len.isFinite, len > 1e-6 else {
            return SIMD3<Float>(0, 0, 1)
        }
        return scaled / len
    }

    @inline(__always)
    private static func appendTriangle(
        _ a: UInt32,
        _ b: UInt32,
        _ c: UInt32,
        flipped: Bool,
        into indices: inout [UInt32]
    ) {
        indices.append(a)
        if flipped {
            indices.append(c)
            indices.append(b)
        } else {
            indices.append(b)
            indices.append(c)
        }
    }

    private static func parseWithModelIO(
        url: URL,
        inspectUpAxis: Bool
    ) throws -> (raw: RawGeometry, assetUpAxis: CADUpAxisMode?) {
        let asset = MDLAsset(url: url)
        guard asset.count > 0 else {
            throw NSError(domain: "UniversalMeshLoader", code: 5, userInfo: [NSLocalizedDescriptionKey: "ModelIO could not read geometry from \(url.lastPathComponent)"])
        }

        var assetUpAxis: CADUpAxisMode?
        if inspectUpAxis {
            let up = asset.upAxis
            if abs(up.z) > 0.5 && abs(up.y) < 0.5 && abs(up.x) < 0.5 {
                assetUpAxis = .zUp
            } else if abs(up.y) > 0.5 && abs(up.z) < 0.5 && abs(up.x) < 0.5 {
                assetUpAxis = .yUp
            }
        }

        var outVerts: [SIMD3<Float>] = []
        var outNormals: [SIMD3<Float>] = []
        var outColors: [SIMD3<Float>] = []
        var outIndices: [UInt32] = []

        struct PendingNode {
            let object: MDLObject
            let parentMatrix: simd_float4x4
            let depth: Int
        }

        let maxNodes = 10_000
        let maxDepth = 256
        var stack: [PendingNode] = []
        for i in stride(from: asset.count - 1, through: 0, by: -1) {
            stack.append(PendingNode(
                object: asset.object(at: i),
                parentMatrix: matrix_identity_float4x4,
                depth: 0
            ))
        }
        var visitedNodes = 0

        while let pending = stack.popLast() {
            visitedNodes += 1
            guard visitedNodes <= maxNodes else {
                throw NSError(
                    domain: "UniversalMeshLoader", code: 6,
                    userInfo: [NSLocalizedDescriptionKey: "Model scene hierarchy exceeds maximum node count (\(maxNodes))"]
                )
            }
            let obj = pending.object
            let local = obj.transform?.matrix ?? matrix_identity_float4x4
            let world = pending.parentMatrix * local
            let world3x3 = simd_float3x3(columns: (
                SIMD3<Float>(world.columns.0.x, world.columns.0.y, world.columns.0.z),
                SIMD3<Float>(world.columns.1.x, world.columns.1.y, world.columns.1.z),
                SIMD3<Float>(world.columns.2.x, world.columns.2.y, world.columns.2.z)
            ))
            let det = simd_determinant(world3x3)
            let flipWinding = det < 0
            var normalMat = world3x3
            if det.isFinite, abs(det) > 1e-30 {
                let candidate = simd_transpose(simd_inverse(world3x3))
                let allFinite = candidate.columns.0.x.isFinite && candidate.columns.0.y.isFinite && candidate.columns.0.z.isFinite
                    && candidate.columns.1.x.isFinite && candidate.columns.1.y.isFinite && candidate.columns.1.z.isFinite
                    && candidate.columns.2.x.isFinite && candidate.columns.2.y.isFinite && candidate.columns.2.z.isFinite
                if allFinite {
                    normalMat = candidate
                }
            }

            if let mesh = obj as? MDLMesh {
                appendMDLMesh(
                    mesh,
                    worldMatrix: world,
                    normalMatrix: normalMat,
                    flipWinding: flipWinding,
                    outVerts: &outVerts,
                    outNormals: &outNormals,
                    outColors: &outColors,
                    outIndices: &outIndices
                )
            }
            let children = obj.children.objects
            guard pending.depth < maxDepth else {
                if !children.isEmpty {
                    throw NSError(
                        domain: "UniversalMeshLoader", code: 7,
                        userInfo: [NSLocalizedDescriptionKey: "Model scene hierarchy exceeds maximum depth (\(maxDepth))"]
                    )
                }
                continue
            }
            for child in children.reversed() {
                stack.append(PendingNode(
                    object: child,
                    parentMatrix: world,
                    depth: pending.depth + 1
                ))
            }
        }

        return (
            RawGeometry(vertices: outVerts, normals: outNormals, colors: outColors, indices: outIndices),
            assetUpAxis
        )
    }

    private static func appendMDLMesh(
        _ mesh: MDLMesh,
        worldMatrix: simd_float4x4,
        normalMatrix: simd_float3x3,
        flipWinding: Bool,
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
        let vertexStart = outVerts.count
        let normalStart = outNormals.count
        let colorStart = outColors.count
        let indexStart = outIndices.count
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
                outNormals.append(safeNormalize(nw))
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

        if let submeshes = mesh.submeshes {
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
                        appendTriangle(baseVertex + i0, baseVertex + i1, baseVertex + i2, flipped: flipWinding, into: &outIndices)
                    }
                case .quads:
                    for k in stride(from: 0, to: idxCount - 3, by: 4) {
                        let i0 = readIdx(k), i1 = readIdx(k + 1), i2 = readIdx(k + 2), i3 = readIdx(k + 3)
                        guard Int(max(max(i0, i1), max(i2, i3))) < vCount else { continue }
                        appendTriangle(baseVertex + i0, baseVertex + i1, baseVertex + i2, flipped: flipWinding, into: &outIndices)
                        appendTriangle(baseVertex + i0, baseVertex + i2, baseVertex + i3, flipped: flipWinding, into: &outIndices)
                    }
                case .triangleStrips:
                    for k in 0..<(idxCount - 2) {
                        let i0 = readIdx(k), i1 = readIdx(k + 1), i2 = readIdx(k + 2)
                        guard Int(max(i0, max(i1, i2))) < vCount else { continue }
                        if k % 2 == 0 {
                            appendTriangle(baseVertex + i0, baseVertex + i1, baseVertex + i2, flipped: flipWinding, into: &outIndices)
                        } else {
                            appendTriangle(baseVertex + i1, baseVertex + i0, baseVertex + i2, flipped: flipWinding, into: &outIndices)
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
                                    appendTriangle(baseVertex + v0, baseVertex + v1, baseVertex + v2, flipped: flipWinding, into: &outIndices)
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

        if outIndices.count == indexStart {
            if outVerts.count > vertexStart {
                outVerts.removeSubrange(vertexStart...)
            }
            if outNormals.count > normalStart {
                outNormals.removeSubrange(normalStart...)
            }
            if outColors.count > colorStart {
                outColors.removeSubrange(colorStart...)
            }
        }
    }
}
