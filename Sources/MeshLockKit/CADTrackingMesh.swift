import Foundation
import Metal
import simd

struct VertexPCN {
    var position: SIMD3<Float>
    var normal: SIMD3<Float>
    var color: SIMD3<Float>
}

public final class CADTrackingMesh: @unchecked Sendable {
    public let vertices: [SIMD3<Float>]
    public let normals: [SIMD3<Float>]
    public let colors: [SIMD3<Float>]
    public let indices: [UInt32]
    public let minBounds: SIMD3<Float>
    public let maxBounds: SIMD3<Float>
    /// Bounding-box center (matches upstream FoundationPose `to_origin` / `model_center`).
    public let modelCenter: SIMD3<Float>
    /// Bounding-box diagonal / max pairwise extent (used for crop scaling & depth normalization).
    public let diameter: Float
    public let radius: Float

    @_spi(MeshLockTracking) public let vertexBuffer: MTLBuffer
    @_spi(MeshLockTracking) public let indexBuffer: MTLBuffer
    @_spi(MeshLockTracking) public let indexCount: Int

    /// Number of triangles in the tracking mesh.
    public var triangleCount: Int { indices.count / 3 }

    /// Physical dimensions `(X, Y, Z)` in metres.
    public var dimensionsMeters: SIMD3<Float> { maxBounds - minBounds }

    public init(
        vertices: [SIMD3<Float>],
        normals: [SIMD3<Float>],
        colors: [SIMD3<Float>],
        indices: [UInt32],
        device: MTLDevice
    ) throws {
        guard !vertices.isEmpty, indices.count >= 3 else {
            throw NSError(domain: "CADTrackingMesh", code: 10, userInfo: [NSLocalizedDescriptionKey: "Mesh contains no triangles"])
        }
        guard normals.count == vertices.count else {
            throw NSError(
                domain: "CADTrackingMesh", code: 11,
                userInfo: [NSLocalizedDescriptionKey: "Mesh normals count \(normals.count) does not match vertices count \(vertices.count)"]
            )
        }
        guard colors.count == vertices.count else {
            throw NSError(
                domain: "CADTrackingMesh", code: 12,
                userInfo: [NSLocalizedDescriptionKey: "Mesh colors count \(colors.count) does not match vertices count \(vertices.count)"]
            )
        }
        guard indices.count % 3 == 0 else {
            throw NSError(
                domain: "CADTrackingMesh", code: 13,
                userInfo: [NSLocalizedDescriptionKey: "Mesh indices count \(indices.count) is not a multiple of 3"]
            )
        }
        for index in indices where Int(index) >= vertices.count {
            throw NSError(
                domain: "CADTrackingMesh", code: 14,
                userInfo: [NSLocalizedDescriptionKey: "Mesh index \(index) is out of range 0..<\(vertices.count)"]
            )
        }
        for (index, vertex) in vertices.enumerated()
            where !(vertex.x.isFinite && vertex.y.isFinite && vertex.z.isFinite) {
            throw NSError(
                domain: "CADTrackingMesh", code: 15,
                userInfo: [NSLocalizedDescriptionKey: "Mesh vertex[\(index)] contains non-finite values"]
            )
        }
        for (index, normal) in normals.enumerated()
            where !(normal.x.isFinite && normal.y.isFinite && normal.z.isFinite) {
            throw NSError(
                domain: "CADTrackingMesh", code: 15,
                userInfo: [NSLocalizedDescriptionKey: "Mesh normal[\(index)] contains non-finite values"]
            )
        }
        for (index, color) in colors.enumerated()
            where !(color.x.isFinite && color.y.isFinite && color.z.isFinite) {
            throw NSError(
                domain: "CADTrackingMesh", code: 15,
                userInfo: [NSLocalizedDescriptionKey: "Mesh color[\(index)] contains non-finite values"]
            )
        }

        var lo = SIMD3<Float>(repeating: .greatestFiniteMagnitude)
        var hi = SIMD3<Float>(repeating: -.greatestFiniteMagnitude)
        for v in vertices {
            lo = simd_min(lo, v)
            hi = simd_max(hi, v)
        }
        let extent = hi - lo
        let diagonal = simd_length(extent)
        let center = lo + (hi - lo) * 0.5
        guard diagonal.isFinite, diagonal > 1e-4 else {
            throw NSError(
                domain: "CADTrackingMesh", code: 16,
                userInfo: [NSLocalizedDescriptionKey: "Mesh is degenerate: bounding-box diagonal \(diagonal) must be finite and > 1e-4 m"]
            )
        }
        guard center.x.isFinite, center.y.isFinite, center.z.isFinite else {
            throw NSError(
                domain: "CADTrackingMesh", code: 16,
                userInfo: [NSLocalizedDescriptionKey: "Mesh is degenerate: bounding-box center is not finite"]
            )
        }
        self.vertices = vertices
        self.normals = normals
        self.colors = colors
        self.indices = indices
        self.minBounds = lo
        self.maxBounds = hi
        self.modelCenter = center
        self.diameter = diagonal
        self.radius = diagonal * 0.5

        var packed = [VertexPCN]()
        packed.reserveCapacity(vertices.count)
        for i in 0..<vertices.count {
            packed.append(VertexPCN(
                position: vertices[i] - modelCenter,
                normal: normals[i],
                color: colors[i]
            ))
        }
        guard let vb = device.makeBuffer(
            bytes: packed,
            length: packed.count * MemoryLayout<VertexPCN>.stride,
            options: .storageModeShared
        ),
        let ib = device.makeBuffer(
            bytes: indices,
            length: indices.count * MemoryLayout<UInt32>.stride,
            options: .storageModeShared
        ) else {
            throw NSError(domain: "CADTrackingMesh", code: 1, userInfo: [NSLocalizedDescriptionKey: "Failed to allocate Metal buffers"])
        }
        self.vertexBuffer = vb
        self.indexBuffer = ib
        self.indexCount = indices.count
    }

    public convenience init(plyURL: URL, device: MTLDevice) throws {
        let data = try Data(contentsOf: plyURL)
        let parsed = try Self.parseBinaryOrAsciiPLY(data: data)
        try self.init(
            vertices: parsed.vertices,
            normals: parsed.normals,
            colors: parsed.colors,
            indices: parsed.indices,
            device: device
        )
    }

    struct ParsedPLY {
        var vertices: [SIMD3<Float>]
        var normals: [SIMD3<Float>]
        var colors: [SIMD3<Float>]
        var indices: [UInt32]
    }

    private struct PropSpec {
        let name: String
        let type: String
        let byteSize: Int
    }

    private static func typeByteSize(_ t: String) -> Int? {
        switch t {
        case "char", "uchar", "int8", "uint8": return 1
        case "short", "ushort", "int16", "uint16": return 2
        case "int", "uint", "int32", "uint32", "float", "float32": return 4
        case "double", "float64", "int64", "uint64": return 8
        default: return nil
        }
    }

    private static func integerTypeByteSize(_ t: String) -> Int? {
        switch t {
        case "char", "uchar", "int8", "uint8": return 1
        case "short", "ushort", "int16", "uint16": return 2
        case "int", "uint", "int32", "uint32": return 4
        default: return nil
        }
    }

    static func parseBinaryOrAsciiPLY(data: Data) throws -> ParsedPLY {
        let endMarker = Data("end_header\n".utf8)
        let crlfMarker = Data("end_header\r\n".utf8)
        let headerRange: Range<Data.Index>
        if let r = data.range(of: endMarker) {
            headerRange = r
        } else if let r = data.range(of: crlfMarker) {
            headerRange = r
        } else {
            throw NSError(domain: "CADTrackingMesh", code: 2, userInfo: [NSLocalizedDescriptionKey: "Invalid PLY header"])
        }
        guard let headerText = String(data: data[..<headerRange.upperBound], encoding: .ascii) else {
            throw NSError(domain: "CADTrackingMesh", code: 3, userInfo: [NSLocalizedDescriptionKey: "Non-ASCII PLY header"])
        }

        var isBinaryLE = false
        var isAscii = false
        var vertexCount = 0
        var faceCount = 0
        var currentElement = ""
        var vertexProps: [PropSpec] = []
        var faceCountType = "uchar"
        var faceIndexType = "int"

        for rawLine in headerText.split(whereSeparator: \.isNewline) {
            let tokens = rawLine.split(separator: " ").map(String.init)
            guard !tokens.isEmpty else { continue }
            switch tokens[0] {
            case "format":
                if tokens.count >= 2 && tokens[1] == "binary_little_endian" {
                    isBinaryLE = true
                } else if tokens.count >= 2 && tokens[1] == "ascii" {
                    isAscii = true
                }
            case "element":
                if tokens.count >= 3 {
                    currentElement = tokens[1]
                    if currentElement == "vertex" {
                        guard let count = Int(tokens[2]) else {
                            throw NSError(
                                domain: "CADTrackingMesh", code: 17,
                                userInfo: [NSLocalizedDescriptionKey: "Invalid PLY vertex count '\(tokens[2])'"]
                            )
                        }
                        vertexCount = count
                    }
                    if currentElement == "face" {
                        guard let count = Int(tokens[2]) else {
                            throw NSError(
                                domain: "CADTrackingMesh", code: 17,
                                userInfo: [NSLocalizedDescriptionKey: "Invalid PLY face count '\(tokens[2])'"]
                            )
                        }
                        faceCount = count
                    }
                }
            case "property":
                if currentElement == "vertex" && tokens.count >= 3 && tokens[1] != "list" {
                    guard let byteSize = typeByteSize(tokens[1]) else {
                        throw NSError(
                            domain: "CADTrackingMesh", code: 18,
                            userInfo: [NSLocalizedDescriptionKey: "Unsupported PLY vertex property type '\(tokens[1])' for '\(tokens[2])'"]
                        )
                    }
                    vertexProps.append(PropSpec(name: tokens[2], type: tokens[1], byteSize: byteSize))
                } else if currentElement == "face" && tokens.count >= 5 && tokens[1] == "list" {
                    faceCountType = tokens[2]
                    faceIndexType = tokens[3]
                }
            default:
                break
            }
        }

        guard isBinaryLE || isAscii else {
            throw NSError(domain: "CADTrackingMesh", code: 4, userInfo: [NSLocalizedDescriptionKey: "Only binary_little_endian or ascii PLY is supported"])
        }
        guard vertexCount >= 0, faceCount >= 0 else {
            throw NSError(
                domain: "CADTrackingMesh", code: 17,
                userInfo: [NSLocalizedDescriptionKey: "PLY element counts must be non-negative"]
            )
        }
        guard vertexCount <= Int(UInt32.max) else {
            throw NSError(
                domain: "CADTrackingMesh", code: 17,
                userInfo: [NSLocalizedDescriptionKey: "PLY vertex count \(vertexCount) exceeds UInt32 index limit"]
            )
        }

        if isAscii {
            return try parseAsciiPLYBody(
                data: data[headerRange.upperBound...],
                vertexCount: vertexCount,
                faceCount: faceCount,
                vertexProps: vertexProps
            )
        }

        var vertices = [SIMD3<Float>]()
        var normals = [SIMD3<Float>]()
        var colors = [SIMD3<Float>]()

        var propOffsets: [String: (Int, String)] = [:]
        var vertexStride = 0
        for p in vertexProps {
            guard p.byteSize > 0 else {
                throw NSError(
                    domain: "CADTrackingMesh", code: 18,
                    userInfo: [NSLocalizedDescriptionKey: "Unsupported PLY vertex property type '\(p.type)' for '\(p.name)'"]
                )
            }
            propOffsets[p.name] = (vertexStride, p.type)
            let (nextStride, strideOverflow) = vertexStride.addingReportingOverflow(p.byteSize)
            guard !strideOverflow else {
                throw NSError(
                    domain: "CADTrackingMesh", code: 18,
                    userInfo: [NSLocalizedDescriptionKey: "PLY vertex stride overflow"]
                )
            }
            vertexStride = nextStride
        }

        guard let xSpec = propOffsets["x"],
              let ySpec = propOffsets["y"],
              let zSpec = propOffsets["z"] else {
            throw NSError(
                domain: "CADTrackingMesh", code: 7,
                userInfo: [NSLocalizedDescriptionKey: "Binary PLY missing required x/y/z vertex properties"]
            )
        }
        guard let countSize = integerTypeByteSize(faceCountType) else {
            throw NSError(
                domain: "CADTrackingMesh", code: 18,
                userInfo: [NSLocalizedDescriptionKey: "Unsupported PLY face count type '\(faceCountType)'"]
            )
        }
        guard let idxSize = integerTypeByteSize(faceIndexType) else {
            throw NSError(
                domain: "CADTrackingMesh", code: 18,
                userInfo: [NSLocalizedDescriptionKey: "Unsupported PLY face index type '\(faceIndexType)'"]
            )
        }
        let nxSpec = propOffsets["nx"]
        let nySpec = propOffsets["ny"]
        let nzSpec = propOffsets["nz"]
        let rSpec = propOffsets["red"] ?? propOffsets["r"]
        let gSpec = propOffsets["green"] ?? propOffsets["g"]
        let bSpec = propOffsets["blue"] ?? propOffsets["b"]
        let hasNormals = nxSpec != nil && nySpec != nil && nzSpec != nil
        let hasColors = rSpec != nil && gSpec != nil && bSpec != nil

        let bodyOffset = headerRange.upperBound - data.startIndex
        guard bodyOffset >= 0, bodyOffset <= data.count else {
            throw NSError(
                domain: "CADTrackingMesh", code: 8,
                userInfo: [NSLocalizedDescriptionKey: "PLY file is truncated before binary body"]
            )
        }
        let availableBodyBytes = data.count - bodyOffset
        let (vertexBytes, vertexMulOverflow) = vertexCount.multipliedReportingOverflow(by: vertexStride)
        let (verticesEndOffset, vertexEndOverflow) = bodyOffset.addingReportingOverflow(vertexBytes)
        guard !vertexMulOverflow, !vertexEndOverflow, verticesEndOffset <= data.count else {
            throw NSError(
                domain: "CADTrackingMesh", code: 8,
                userInfo: [NSLocalizedDescriptionKey: "Truncated binary PLY vertex data: \(vertexCount) vertices need \(vertexStride) bytes each, only \(availableBodyBytes) bytes available"]
            )
        }
        vertices.reserveCapacity(vertexCount)
        normals.reserveCapacity(vertexCount)
        colors.reserveCapacity(vertexCount)

        var indices = [UInt32]()
        let availableFaceBytes = data.count - verticesEndOffset
        let maxPossibleIndices = availableFaceBytes / idxSize
        let (faceTimesThree, faceMulOverflow) = faceCount.multipliedReportingOverflow(by: 3)
        let requestedIndexReserve = faceMulOverflow ? maxPossibleIndices : faceTimesThree
        indices.reserveCapacity(min(requestedIndexReserve, maxPossibleIndices))

        try data.withUnsafeBytes { rawBuf in
            guard let base = rawBuf.baseAddress else {
                throw NSError(
                    domain: "CADTrackingMesh", code: 8,
                    userInfo: [NSLocalizedDescriptionKey: "Binary PLY body is empty"]
                )
            }
            let totalBytes = rawBuf.count
            func readFloat(_ offset: Int, _ type: String, isColorChannel: Bool = false) throws -> Float {
                switch type {
                case "float", "float32":
                    var val: Float = 0
                    memcpy(&val, base.advanced(by: offset), 4)
                    return val
                case "double", "float64":
                    var val: Double = 0
                    memcpy(&val, base.advanced(by: offset), 8)
                    return Float(val)
                case "char", "int8":
                    return Float(Int8(bitPattern: base.load(fromByteOffset: offset, as: UInt8.self)))
                case "uchar", "uint8":
                    let value = Float(base.load(fromByteOffset: offset, as: UInt8.self))
                    return isColorChannel ? value / 255.0 : value
                case "short", "int16":
                    var val: Int16 = 0
                    memcpy(&val, base.advanced(by: offset), 2)
                    return Float(Int16(littleEndian: val))
                case "ushort", "uint16":
                    var val: UInt16 = 0
                    memcpy(&val, base.advanced(by: offset), 2)
                    let value = Float(UInt16(littleEndian: val))
                    return isColorChannel ? value / 65535.0 : value
                case "int", "int32":
                    var val: Int32 = 0
                    memcpy(&val, base.advanced(by: offset), 4)
                    return Float(Int32(littleEndian: val))
                case "uint", "uint32":
                    var val: UInt32 = 0
                    memcpy(&val, base.advanced(by: offset), 4)
                    return Float(UInt32(littleEndian: val))
                case "int64":
                    var val: Int64 = 0
                    memcpy(&val, base.advanced(by: offset), 8)
                    return Float(Int64(littleEndian: val))
                case "uint64":
                    var val: UInt64 = 0
                    memcpy(&val, base.advanced(by: offset), 8)
                    return Float(UInt64(littleEndian: val))
                default:
                    throw NSError(
                        domain: "CADTrackingMesh", code: 18,
                        userInfo: [NSLocalizedDescriptionKey: "Unsupported PLY scalar type '\(type)'"]
                    )
                }
            }

            var cursor = bodyOffset
            for _ in 0..<vertexCount {
                guard cursor >= bodyOffset, cursor <= totalBytes,
                      vertexStride >= 0, vertexStride <= totalBytes - cursor else {
                    throw NSError(
                        domain: "CADTrackingMesh", code: 8,
                        userInfo: [NSLocalizedDescriptionKey: "Truncated binary PLY vertex record at offset \(cursor) (need \(vertexStride) bytes)"]
                    )
                }
                let x = try readFloat(cursor + xSpec.0, xSpec.1)
                let y = try readFloat(cursor + ySpec.0, ySpec.1)
                let z = try readFloat(cursor + zSpec.0, zSpec.1)
                vertices.append(SIMD3<Float>(x, y, z))

                if hasNormals, let nx = nxSpec, let ny = nySpec, let nz = nzSpec {
                    let n = SIMD3<Float>(
                        try readFloat(cursor + nx.0, nx.1),
                        try readFloat(cursor + ny.0, ny.1),
                        try readFloat(cursor + nz.0, nz.1)
                    )
                    let len = simd_length(n)
                    normals.append(len > 1e-6 ? n / len : SIMD3<Float>(0, 0, 1))
                } else {
                    normals.append(SIMD3<Float>(0, 0, 0))
                }

                if hasColors, let r = rSpec, let g = gSpec, let b = bSpec {
                    colors.append(SIMD3<Float>(
                        try readFloat(cursor + r.0, r.1, isColorChannel: true),
                        try readFloat(cursor + g.0, g.1, isColorChannel: true),
                        try readFloat(cursor + b.0, b.1, isColorChannel: true)
                    ))
                } else {
                    colors.append(SIMD3<Float>(0.88, 0.89, 0.91))
                }
                cursor += vertexStride
            }

            for _ in 0..<faceCount {
                guard cursor >= 0, cursor <= totalBytes, countSize <= totalBytes - cursor else {
                    throw NSError(
                        domain: "CADTrackingMesh", code: 9,
                        userInfo: [NSLocalizedDescriptionKey: "Truncated binary PLY face vertex count at offset \(cursor) (need \(countSize) bytes)"]
                    )
                }
                let nVerts: Int
                switch countSize {
                case 1:
                    nVerts = Int(base.load(fromByteOffset: cursor, as: UInt8.self))
                case 2:
                    var v: UInt16 = 0
                    memcpy(&v, base.advanced(by: cursor), 2)
                    nVerts = Int(UInt16(littleEndian: v))
                default:
                    var v: UInt32 = 0
                    memcpy(&v, base.advanced(by: cursor), 4)
                    nVerts = Int(UInt32(littleEndian: v))
                }
                cursor += countSize

                guard nVerts >= 0 else {
                    throw NSError(
                        domain: "CADTrackingMesh", code: 9,
                        userInfo: [NSLocalizedDescriptionKey: "Binary PLY face has negative vertex count \(nVerts)"]
                    )
                }
                guard cursor <= totalBytes, nVerts <= (totalBytes - cursor) / idxSize else {
                    throw NSError(
                        domain: "CADTrackingMesh", code: 9,
                        userInfo: [NSLocalizedDescriptionKey: "Truncated binary PLY face indices: face declares \(nVerts) vertices but only \(totalBytes - cursor) bytes remain"]
                    )
                }

                var faceIdx = [UInt32]()
                faceIdx.reserveCapacity(nVerts)
                for _ in 0..<nVerts {
                    guard cursor >= 0, cursor <= totalBytes, idxSize <= totalBytes - cursor else {
                        throw NSError(
                            domain: "CADTrackingMesh", code: 9,
                            userInfo: [NSLocalizedDescriptionKey: "Truncated binary PLY face index at offset \(cursor) (need \(idxSize) bytes)"]
                        )
                    }
                    let idxVal: UInt32
                    switch idxSize {
                    case 1:
                        idxVal = UInt32(base.load(fromByteOffset: cursor, as: UInt8.self))
                    case 2:
                        var v: UInt16 = 0
                        memcpy(&v, base.advanced(by: cursor), 2)
                        idxVal = UInt32(UInt16(littleEndian: v))
                    default:
                        var v: UInt32 = 0
                        memcpy(&v, base.advanced(by: cursor), 4)
                        idxVal = UInt32(littleEndian: v)
                    }
                    guard Int(idxVal) < vertexCount else {
                        throw NSError(
                            domain: "CADTrackingMesh", code: 9,
                            userInfo: [NSLocalizedDescriptionKey: "Binary PLY face vertex index \(idxVal) is out of range 0..<\(vertexCount)"]
                        )
                    }
                    faceIdx.append(idxVal)
                    cursor += idxSize
                }
                if faceIdx.count >= 3 {
                    for t in 1..<(faceIdx.count - 1) {
                        indices.append(faceIdx[0])
                        indices.append(faceIdx[t])
                        indices.append(faceIdx[t + 1])
                    }
                }
            }
        }

        // Compute smooth vertex normals if absent from PLY
        if !hasNormals {
            var acc = Array(repeating: SIMD3<Float>(0, 0, 0), count: vertices.count)
            for f in stride(from: 0, to: indices.count, by: 3) {
                let i0 = Int(indices[f]), i1 = Int(indices[f + 1]), i2 = Int(indices[f + 2])
                guard i0 < vertices.count, i1 < vertices.count, i2 < vertices.count else { continue }
                let n = simd_cross(vertices[i1] - vertices[i0], vertices[i2] - vertices[i0])
                acc[i0] += n; acc[i1] += n; acc[i2] += n
            }
            for i in 0..<acc.count {
                let len = simd_length(acc[i])
                normals[i] = len > 1e-7 ? acc[i] / len : SIMD3<Float>(0, 0, 1)
            }
        }

        return ParsedPLY(vertices: vertices, normals: normals, colors: colors, indices: indices)
    }

    private static func parseAsciiPLYBody(
        data: Data,
        vertexCount: Int,
        faceCount: Int,
        vertexProps: [PropSpec]
    ) throws -> ParsedPLY {
        guard let body = String(data: data, encoding: .ascii) else {
            throw NSError(domain: "CADTrackingMesh", code: 5, userInfo: [NSLocalizedDescriptionKey: "Invalid ASCII PLY body"])
        }
        var propIndex: [String: (Int, String)] = [:]
        for (i, p) in vertexProps.enumerated() { propIndex[p.name] = (i, p.type) }
        guard let xi = propIndex["x"], let yi = propIndex["y"], let zi = propIndex["z"] else {
            throw NSError(domain: "CADTrackingMesh", code: 6, userInfo: [NSLocalizedDescriptionKey: "PLY missing x/y/z vertex properties"])
        }
        let nxi = propIndex["nx"], nyi = propIndex["ny"], nzi = propIndex["nz"]
        let ri = propIndex["red"] ?? propIndex["r"]
        let gi = propIndex["green"] ?? propIndex["g"]
        let bi = propIndex["blue"] ?? propIndex["b"]
        let hasNormals = (nxi != nil && nyi != nil && nzi != nil)
        let hasColors = (ri != nil && gi != nil && bi != nil)

        let lines = body.split(whereSeparator: \.isNewline)
        let vertexReserve = min(vertexCount, lines.count)
        let remainingLines = max(0, lines.count - vertexReserve)
        let (faceTimesThree, faceOverflow) = faceCount.multipliedReportingOverflow(by: 3)
        let (remTimesThree, remOverflow) = remainingLines.multipliedReportingOverflow(by: 3)
        let maxFaceReserve = remOverflow ? Int.max : remTimesThree
        let indexReserve = faceOverflow ? maxFaceReserve : min(faceTimesThree, maxFaceReserve)

        var vertices: [SIMD3<Float>] = []
        var normals: [SIMD3<Float>] = []
        var colors: [SIMD3<Float>] = []
        var indices: [UInt32] = []
        vertices.reserveCapacity(vertexReserve)
        normals.reserveCapacity(vertexReserve)
        colors.reserveCapacity(vertexReserve)
        indices.reserveCapacity(indexReserve)

        var lineIdx = 0
        for _ in 0..<vertexCount {
            guard lineIdx < lines.count else { break }
            let cols = lines[lineIdx].split(separator: " ")
            lineIdx += 1
            guard cols.count >= 3, cols.count > max(xi.0, max(yi.0, zi.0)) else { continue }
            let x = Float(cols[xi.0]) ?? 0
            let y = Float(cols[yi.0]) ?? 0
            let z = Float(cols[zi.0]) ?? 0
            vertices.append(SIMD3<Float>(x, y, z))
            if hasNormals, let nxi, let nyi, let nzi, cols.count > max(nxi.0, max(nyi.0, nzi.0)) {
                let n = SIMD3<Float>(Float(cols[nxi.0]) ?? 0, Float(cols[nyi.0]) ?? 0, Float(cols[nzi.0]) ?? 1)
                let l = simd_length(n)
                normals.append(l > 1e-6 ? n / l : SIMD3<Float>(0, 0, 1))
            } else {
                normals.append(.zero)
            }
            if hasColors, let ri, let gi, let bi, cols.count > max(ri.0, max(gi.0, bi.0)) {
                let scale: Float = (ri.1 == "uchar" || ri.1 == "uint8") ? (1.0 / 255.0) : 1.0
                colors.append(SIMD3<Float>(
                    (Float(cols[ri.0]) ?? 0.85) * scale,
                    (Float(cols[gi.0]) ?? 0.85) * scale,
                    (Float(cols[bi.0]) ?? 0.85) * scale
                ))
            } else {
                colors.append(SIMD3<Float>(0.88, 0.89, 0.91))
            }
        }
        for _ in 0..<faceCount {
            guard lineIdx < lines.count else { break }
            let cols = lines[lineIdx].split(separator: " ")
            lineIdx += 1
            guard let nVerts = cols.first.flatMap({ Int($0) }), nVerts >= 3, cols.count > 0, nVerts <= cols.count - 1 else { continue }
            var faceVerts = [UInt32]()
            faceVerts.reserveCapacity(nVerts)
            var validFace = true
            for t in 0..<nVerts {
                guard let idx = UInt32(cols[1 + t]), Int(idx) < vertices.count else {
                    validFace = false
                    break
                }
                faceVerts.append(idx)
            }
            guard validFace else { continue }
            let base = faceVerts[0]
            for t in 1..<(nVerts - 1) {
                indices.append(base)
                indices.append(faceVerts[t])
                indices.append(faceVerts[t + 1])
            }
        }
        if !hasNormals {
            var acc = Array(repeating: SIMD3<Float>(0, 0, 0), count: vertices.count)
            for f in stride(from: 0, to: indices.count, by: 3) {
                let i0 = Int(indices[f]), i1 = Int(indices[f + 1]), i2 = Int(indices[f + 2])
                guard i0 < vertices.count, i1 < vertices.count, i2 < vertices.count else { continue }
                let n = simd_cross(vertices[i1] - vertices[i0], vertices[i2] - vertices[i0])
                acc[i0] += n; acc[i1] += n; acc[i2] += n
            }
            for i in 0..<acc.count {
                let l = simd_length(acc[i])
                normals[i] = l > 1e-7 ? acc[i] / l : SIMD3<Float>(0, 0, 1)
            }
        }
        return ParsedPLY(vertices: vertices, normals: normals, colors: colors, indices: indices)
    }
}
