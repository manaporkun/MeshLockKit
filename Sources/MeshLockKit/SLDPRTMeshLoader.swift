import Compression
import Foundation
import simd

/// Pure-Swift SolidWorks `.SLDPRT` display-mesh extractor (zero SolidWorks/CAD kernel required).
///
/// Format notes:
/// - SolidWorks 2015+ SW3D raw-deflate section containers (`14 00 06 00 08 00` marker)
/// - Legacy SolidWorks <=2014 OLE2 CFBF compound document containers (`D0 CF 11 E0 A1 B1 1A E1`)
/// - Parses SolidWorks OpenGL triangle-strip display lists (`_TAG_STRIPS = (4, 8, 2)`,
///   `_TAG_POINTS = (12, 0x64, 2)`) directly into welded triangle geometry in metres.
enum SLDPRTMeshLoader {
    private static let sw3dMarker: [UInt8] = [0x14, 0x00, 0x06, 0x00, 0x08, 0x00]
    private static let sw3dHeaderSize = 26
    private static let ole2Magic: [UInt8] = [0xD0, 0xCF, 0x11, 0xE0, 0xA1, 0xB1, 0x1A, 0xE1]
    private static let tagStrips: [UInt8] = [4, 0, 0, 0, 8, 0, 0, 0, 2, 0, 0, 0]
    private static let tagPoints: [UInt8] = [12, 0, 0, 0, 0x64, 0, 0, 0, 2, 0, 0, 0]

    static func parseSLDPRT(url: URL, dedupePrecisionMeters: Float = 1e-6) throws -> UniversalMeshLoader.RawGeometry {
        let data = try Data(contentsOf: url)
        return try parseSLDPRT(data: data, filename: url.lastPathComponent, dedupePrecisionMeters: dedupePrecisionMeters)
    }

    static func parseSLDPRT(data: Data, filename: String = "part.sldprt", dedupePrecisionMeters: Float = 1e-6) throws -> UniversalMeshLoader.RawGeometry {
        var streams: [(String, Data)] = []
        if data.count >= 8 && data.prefix(8).elementsEqual(ole2Magic) {
            streams = readOLE2Streams(data: data, wantedSubstrings: ["displaylists", "facetessellations"])
        } else {
            for (name, payload) in extractSW3DSections(data: data) {
                if name.lowercased().contains("displaylists") || payload.count > 1_000_000 {
                    streams.append((name, payload))
                }
            }
        }

        var bestVerts: [SIMD3<Float>] = []
        var bestIndices: [UInt32] = []
        for (_, payload) in streams {
            let (verts, indices) = parseDisplayStrips(data: payload)
            if indices.count > bestIndices.count {
                bestVerts = verts
                bestIndices = indices
            }
        }

        guard !bestVerts.isEmpty, bestIndices.count >= 3 else {
            throw NSError(
                domain: "SLDPRTMeshLoader",
                code: 1,
                userInfo: [NSLocalizedDescriptionKey: "No SolidWorks display mesh strips found in \(filename)"]
            )
        }

        let (weldedVerts, weldedIndices): ([SIMD3<Float>], [UInt32])
        if dedupePrecisionMeters > 0 {
            (weldedVerts, weldedIndices) = weldVertices(
                vertices: bestVerts,
                indices: bestIndices,
                precision: dedupePrecisionMeters
            )
        } else {
            (weldedVerts, weldedIndices) = (bestVerts, bestIndices)
        }

        let neutralColor = SIMD3<Float>(225.0 / 255.0, 228.0 / 255.0, 232.0 / 255.0)
        return UniversalMeshLoader.RawGeometry(
            vertices: weldedVerts,
            normals: [SIMD3<Float>](repeating: .zero, count: weldedVerts.count),
            colors: [SIMD3<Float>](repeating: neutralColor, count: weldedVerts.count),
            indices: weldedIndices
        )
    }

    // MARK: - Little-Endian Unaligned Readers

    private static func readU16(_ base: UnsafeRawPointer, _ offset: Int) -> UInt16 {
        var v: UInt16 = 0
        memcpy(&v, base.advanced(by: offset), 2)
        return UInt16(littleEndian: v)
    }

    private static func readU32(_ base: UnsafeRawPointer, _ offset: Int) -> UInt32 {
        var v: UInt32 = 0
        memcpy(&v, base.advanced(by: offset), 4)
        return UInt32(littleEndian: v)
    }

    private static func readF32(_ base: UnsafeRawPointer, _ offset: Int) -> Float {
        var bits: UInt32 = 0
        memcpy(&bits, base.advanced(by: offset), 4)
        return Float(bitPattern: UInt32(littleEndian: bits))
    }

    // MARK: - SolidWorks 2015+ SW3D Raw-Deflate Sections

    private static func extractSW3DSections(data: Data) -> [(String, Data)] {
        var results: [(String, Data)] = []
        let n = data.count
        guard n >= sw3dHeaderSize else { return results }

        let markerData = Data(sw3dMarker)
        var idx = 0
        while idx + sw3dHeaderSize <= n {
            guard let found = data.range(of: markerData, in: idx..<n) else { break }
            let pos = found.lowerBound
            guard pos + sw3dHeaderSize <= n else { break }

            let (csz, dsz, nameLen): (Int, Int, Int) = data.withUnsafeBytes { raw in
                let b = raw.baseAddress!
                return (
                    Int(readU32(b, pos + 14)),
                    Int(readU32(b, pos + 18)),
                    Int(readU32(b, pos + 22))
                )
            }

            if nameLen > 0 && nameLen < 1024 && csz > 4 && csz < n && dsz > 4 && dsz < 250_000_000 {
                let nameStart = pos + sw3dHeaderSize
                let payloadStart = nameStart + nameLen
                let payloadEnd = payloadStart + csz
                if payloadEnd <= n {
                    let rawName = data.subdata(in: nameStart..<payloadStart)
                    var name = String(data: rawName, encoding: .utf16LittleEndian)?
                        .trimmingCharacters(in: CharacterSet(charactersIn: "\0")) ?? ""
                    let isPrintableASCII = !name.isEmpty && name.unicodeScalars.allSatisfy { $0.value >= 32 && $0.value < 127 }
                    if !isPrintableASCII {
                        name = String(data: rawName, encoding: .ascii)?
                            .trimmingCharacters(in: CharacterSet(charactersIn: "\0")) ?? ""
                    }
                    if let decompressed = inflateRawDeflate(data: data, range: payloadStart..<payloadEnd, expectedSize: dsz) {
                        results.append((name, decompressed))
                        idx = payloadEnd
                        continue
                    }
                }
            }
            idx = pos + 1
        }
        return results
    }

    /// Raw RFC-1951 deflate decompression (Apple `COMPRESSION_ZLIB` is raw deflate, matching Python `wbits=-15`).
    private static func inflateRawDeflate(data: Data, range: Range<Int>, expectedSize: Int) -> Data? {
        let cap = max(expectedSize + 64, 1024)
        var out = Data(count: cap)
        let decodedCount: Int = data.withUnsafeBytes { srcRaw in
            guard let srcBase = srcRaw.baseAddress else { return 0 }
            let srcPtr = srcBase.advanced(by: range.lowerBound).assumingMemoryBound(to: UInt8.self)
            return out.withUnsafeMutableBytes { dstRaw in
                guard let dstBase = dstRaw.baseAddress else { return 0 }
                let dstPtr = dstBase.assumingMemoryBound(to: UInt8.self)
                return compression_decode_buffer(dstPtr, cap, srcPtr, range.count, nil, COMPRESSION_ZLIB)
            }
        }
        guard decodedCount > 0 else { return nil }
        out.count = decodedCount
        return out
    }

    // MARK: - Legacy SolidWorks <=2014 OLE2 CFBF Reader

    private static func readOLE2Streams(data: Data, wantedSubstrings: [String]) -> [(String, Data)] {
        guard data.count >= 512 else { return [] }
        return data.withUnsafeBytes { raw in
            guard let base = raw.baseAddress else { return [] }
            let sectorShift = Int(readU16(base, 30))
            guard sectorShift >= 6 && sectorShift <= 16 else { return [] }
            let sectorSize = 1 << sectorShift
            let firstDir = Int(readU32(base, 48))
            let miniCutoff = Int(readU32(base, 56))

            var fat: [UInt32] = []
            for i in 0..<109 {
                let s = readU32(base, 76 + i * 4)
                if s >= 0xFFFFFFFC { continue }
                let off = (Int(s) + 1) * sectorSize
                if off + sectorSize <= data.count {
                    for k in 0..<(sectorSize / 4) {
                        fat.append(readU32(base, off + k * 4))
                    }
                }
            }

            func readChain(start: Int, size: Int) -> Data {
                var out = Data()
                out.reserveCapacity(min(size, data.count))
                var sec = start
                var seen = Set<Int>()
                var remaining = size
                while sec >= 0 && sec < 0xFFFFFFFC && !seen.contains(sec) && remaining > 0 {
                    seen.insert(sec)
                    let off = (sec + 1) * sectorSize
                    if off >= data.count { break }
                    let take = min(sectorSize, min(remaining, data.count - off))
                    out.append(base.advanced(by: off).assumingMemoryBound(to: UInt8.self), count: take)
                    remaining -= take
                    sec = sec < fat.count ? Int(fat[sec]) : 0xFFFFFFFE
                }
                return out
            }

            let dirData = readChain(start: firstDir, size: data.count)
            var results: [(String, Data)] = []
            dirData.withUnsafeBytes { dirRaw in
                guard let dirBase = dirRaw.baseAddress else { return }
                var off = 0
                while off + 128 <= dirData.count {
                    let nameLen = Int(readU16(dirBase, off + 64))
                    let objType = dirBase.load(fromByteOffset: off + 66, as: UInt8.self)
                    if objType == 2 && nameLen >= 2 && nameLen <= 64 {
                        let nameData = dirData.subdata(in: off..<(off + nameLen - 2))
                        let name = String(data: nameData, encoding: .utf16LittleEndian) ?? ""
                        let startSec = Int(readU32(dirBase, off + 116))
                        let size = Int(readU32(dirBase, off + 120))
                        let lower = name.lowercased()
                        if size >= miniCutoff && wantedSubstrings.contains(where: { lower.contains($0) }) {
                            results.append((name, readChain(start: startSec, size: size)))
                        }
                    }
                    off += 128
                }
            }
            return results
        }
    }

    // MARK: - DisplayLists Triangle-Strip Parser

    private static func parseDisplayStrips(data: Data) -> ([SIMD3<Float>], [UInt32]) {
        let n = data.count
        guard n >= 32 else { return ([], []) }

        let markerData = Data(tagStrips)
        let ptsHeaderData = Data(tagPoints)

        var vertices: [SIMD3<Float>] = []
        var indices: [UInt32] = []
        var vertOffset: UInt32 = 0

        data.withUnsafeBytes { raw in
            guard let base = raw.baseAddress else { return }
            var pos = 0
            while pos + 16 <= n {
                guard let found = data.range(of: markerData, in: pos..<n) else { break }
                let mPos = found.lowerBound
                guard mPos + 16 <= n else { break }

                let k = Int(readU32(base, mPos + 12))
                let j = mPos + 16 + 4 * k
                if k < 1 || k > 100_000 || j + 16 > n {
                    pos = mPos + 4
                    continue
                }

                var lengths = [Int]()
                lengths.reserveCapacity(k)
                var minLen = Int.max
                var totalVerts = 0
                for i in 0..<k {
                    let l = Int(readU32(base, mPos + 16 + i * 4))
                    lengths.append(l)
                    if l < minLen { minLen = l }
                    totalVerts += l
                }
                if minLen < 3 || totalVerts <= 0 || totalVerts > 10_000_000 {
                    pos = mPos + 4
                    continue
                }

                // Validate points header
                var headerOK = true
                for b in 0..<12 {
                    if base.load(fromByteOffset: j + b, as: UInt8.self) != ptsHeaderData[b] {
                        headerOK = false
                        break
                    }
                }
                if !headerOK {
                    pos = mPos + 4
                    continue
                }

                let declaredPts = Int(readU32(base, j + 12))
                let endPts = j + 16 + 12 * totalVerts
                if declaredPts != totalVerts || endPts > n {
                    pos = mPos + 4
                    continue
                }

                var blockVerts = [SIMD3<Float>]()
                blockVerts.reserveCapacity(totalVerts)
                var allFinite = true
                for v in 0..<totalVerts {
                    let vo = j + 16 + v * 12
                    let x = readF32(base, vo)
                    let y = readF32(base, vo + 4)
                    let z = readF32(base, vo + 8)
                    if !(x.isFinite && y.isFinite && z.isFinite) {
                        allFinite = false
                        break
                    }
                    blockVerts.append(SIMD3<Float>(x, y, z))
                }
                if !allFinite {
                    pos = endPts
                    continue
                }

                vertices.append(contentsOf: blockVerts)
                var o = vertOffset
                for l in lengths {
                    let triCount = l - 2
                    for a in 0..<triCount {
                        let p = o + UInt32(a)
                        let q = p + 1
                        let r = p + 2
                        if (a & 1) == 0 {
                            indices.append(p); indices.append(q); indices.append(r)
                        } else {
                            indices.append(q); indices.append(p); indices.append(r)
                        }
                    }
                    o += UInt32(l)
                }
                vertOffset += UInt32(totalVerts)
                pos = endPts
            }
        }
        return (vertices, indices)
    }

    // MARK: - Vertex Welding

    private struct QuantKey: Hashable {
        let x: Int64
        let y: Int64
        let z: Int64
    }

    private static func weldVertices(
        vertices: [SIMD3<Float>],
        indices: [UInt32],
        precision: Float
    ) -> ([SIMD3<Float>], [UInt32]) {
        let invPrec = Double(1.0 / precision)
        var map = [QuantKey: UInt32]()
        map.reserveCapacity(vertices.count / 2)
        var newVerts: [SIMD3<Float>] = []
        newVerts.reserveCapacity(vertices.count / 2)
        var remap = [UInt32](repeating: 0, count: vertices.count)

        for i in 0..<vertices.count {
            let v = vertices[i]
            let key = QuantKey(
                x: Int64((Double(v.x) * invPrec).rounded()),
                y: Int64((Double(v.y) * invPrec).rounded()),
                z: Int64((Double(v.z) * invPrec).rounded())
            )
            if let existing = map[key] {
                remap[i] = existing
            } else {
                let id = UInt32(newVerts.count)
                map[key] = id
                newVerts.append(v)
                remap[i] = id
            }
        }

        var newIndices: [UInt32] = []
        newIndices.reserveCapacity(indices.count)
        for f in stride(from: 0, to: indices.count - 2, by: 3) {
            let a = remap[Int(indices[f])]
            let b = remap[Int(indices[f + 1])]
            let c = remap[Int(indices[f + 2])]
            if a != b && b != c && a != c {
                newIndices.append(a)
                newIndices.append(b)
                newIndices.append(c)
            }
        }
        return (newVerts, newIndices)
    }
}
