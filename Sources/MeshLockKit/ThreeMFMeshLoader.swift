import Compression
import Foundation
import simd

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

enum ThreeMFMeshLoader {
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

    static func load(from url: URL) throws -> Parsed {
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
