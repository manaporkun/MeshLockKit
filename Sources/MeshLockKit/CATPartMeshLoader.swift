import Foundation
import simd

/// Pure-Swift CATIA V5 `.CATPart` and `.cgr` display-mesh extractor (zero CATIA/CAD kernel required).
///
/// Format layout based on the open CC-BY-4.0 `cadmpeg` CATIA V5 specification:
/// - Locates the `V5_CFV2` graphics container (nested inside `.CATPart` or top-level in `.cgr`)
/// - Parses the `CATIA_V5 CB0001` stream directory and reconstructs fragmented `MainDataStream` extents
/// - Decodes indexed visualization-point coordinate tables (`ff ff 02 00 01 ff`, Mode 0 2-bit prefix
///   compression and Mode 1 raw `f32le` coordinates in millimetres)
/// - Decodes `0x4x` indexed triangle-mesh trim packets (independent triangles, alternating-winding
///   triangle strips including `0x42` packed 2-strip form, and triangle fans) landing on each FBB
///   face spine (`(30|b0) 04 04 ff`), converts mm -> metres, and welds seam vertices.
enum CATPartMeshLoader {
    private static let cfv2Magic: [UInt8] = Array("V5_CFV2\0".utf8)
    private static let cb0001Magic: [UInt8] = Array("CATIA_V5 CB0001\0".utf8)
    private static let visPointHeader: [UInt8] = [0xFF, 0xFF, 0x02, 0x00, 0x01, 0xFF]
    private static let trimHeaderPrefix: [UInt8] = [0x04, 0x02, 0x0A]
    private static let mainDataStreamUTF16BE: [UInt8] = [
        0x00, 0x4D, 0x00, 0x61, 0x00, 0x69, 0x00, 0x6E,
        0x00, 0x44, 0x00, 0x61, 0x00, 0x74, 0x00, 0x61,
        0x00, 0x53, 0x00, 0x74, 0x00, 0x72, 0x00, 0x65,
        0x00, 0x61, 0x00, 0x6D, 0x00, 0x00,
    ]

    static func parseCATPart(url: URL, dedupePrecisionMeters: Float = 1e-6) throws -> UniversalMeshLoader.RawGeometry {
        let data = try Data(contentsOf: url)
        return try parseCATPart(data: data, filename: url.lastPathComponent, dedupePrecisionMeters: dedupePrecisionMeters)
    }

    static func parseCATPart(
        data: Data,
        filename: String = "part.CATPart",
        dedupePrecisionMeters: Float = 1e-6
    ) throws -> UniversalMeshLoader.RawGeometry {
        let candidates = candidateMainDataStreams(in: data)
        guard !candidates.isEmpty else {
            throw NSError(
                domain: "CATPartMeshLoader",
                code: 1,
                userInfo: [NSLocalizedDescriptionKey: "No CATIA V5 CGR MainDataStream found in \(filename)"]
            )
        }

        var bestVerts: [SIMD3<Float>] = []
        var bestIndices: [UInt32] = []
        for stream in candidates {
            let (verts, indices) = extractReps(from: stream)
            if indices.count > bestIndices.count {
                bestVerts = verts
                bestIndices = indices
            }
        }

        guard !bestVerts.isEmpty, bestIndices.count >= 3 else {
            throw NSError(
                domain: "CATPartMeshLoader",
                code: 2,
                userInfo: [NSLocalizedDescriptionKey: "No CATIA V5 tessellated mesh geometry found in \(filename)"]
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

        let neutralColor = SIMD3<Float>(210.0 / 255.0, 214.0 / 255.0, 220.0 / 255.0)
        return UniversalMeshLoader.RawGeometry(
            vertices: weldedVerts,
            normals: [SIMD3<Float>](repeating: .zero, count: weldedVerts.count),
            colors: [SIMD3<Float>](repeating: neutralColor, count: weldedVerts.count),
            indices: weldedIndices
        )
    }

    // MARK: - Unaligned Primitive Readers

    private static func readU16BE(_ base: UnsafeRawPointer, _ offset: Int) -> UInt16 {
        var v: UInt16 = 0
        memcpy(&v, base.advanced(by: offset), 2)
        return UInt16(bigEndian: v)
    }

    private static func readU32BE(_ base: UnsafeRawPointer, _ offset: Int) -> UInt32 {
        var v: UInt32 = 0
        memcpy(&v, base.advanced(by: offset), 4)
        return UInt32(bigEndian: v)
    }

    private static func readU32LE(_ base: UnsafeRawPointer, _ offset: Int) -> UInt32 {
        var v: UInt32 = 0
        memcpy(&v, base.advanced(by: offset), 4)
        return UInt32(littleEndian: v)
    }

    private static func readF32LE(_ base: UnsafeRawPointer, _ offset: Int) -> Float {
        var bits: UInt32 = 0
        memcpy(&bits, base.advanced(by: offset), 4)
        return Float(bitPattern: UInt32(littleEndian: bits))
    }

    private static func findBytes(
        _ needle: [UInt8],
        in ptr: UnsafePointer<UInt8>,
        count: Int,
        startingAt start: Int
    ) -> Int? {
        let m = needle.count
        guard m > 0, start >= 0, start + m <= count else { return nil }
        let first = needle[0]
        let limit = count - m
        var i = start
        while i <= limit {
            if ptr[i] == first {
                var match = true
                for j in 1..<m where ptr[i + j] != needle[j] {
                    match = false
                    break
                }
                if match { return i }
            }
            i += 1
        }
        return nil
    }

    // MARK: - V5_CFV2 + CATIA_V5 CB0001 Stream Extraction

    /// Locate embedded `.CATPart` CGR containers (past byte 8) and top-level `.cgr` containers (at byte 0),
    /// returning the largest valid `MainDataStream` reconstructed from each.
    private static func candidateMainDataStreams(in data: Data) -> [Data] {
        var results: [Data] = []
        let n = data.count
        guard n >= 32 else { return results }

        data.withUnsafeBytes { raw in
            guard let base = raw.baseAddress else { return }
            let bytes = base.assumingMemoryBound(to: UInt8.self)

            var containerOffsets: [Int] = []
            // Prefer nested V5_CFV2 containers (CATPart embedded CGR) first, then top-level (standalone CGR).
            var search = 8
            while let hit = findBytes(cfv2Magic, in: bytes, count: n, startingAt: search) {
                containerOffsets.append(hit)
                search = hit + 8
            }
            if let top = findBytes(cfv2Magic, in: bytes, count: min(n, 8), startingAt: 0), top == 0 {
                containerOffsets.append(0)
            }

            for cOff in containerOffsets {
                guard cOff + 16 <= n else { continue }
                let dirDelta = Int(readU32BE(base, cOff + 8))
                let dirLen = Int(readU32BE(base, cOff + 12))
                guard dirDelta >= 0x40, dirLen >= 64,
                      cOff + dirDelta + dirLen <= n else { continue }

                let dirOff = cOff + dirDelta
                guard findBytes(cb0001Magic, in: bytes, count: dirOff + 16, startingAt: dirOff) == dirOff else {
                    continue
                }

                if let mainStream = extractLargestMainDataStream(
                    bytes: bytes,
                    base: base,
                    containerOffset: cOff,
                    dirDelta: dirDelta,
                    dirOffset: dirOff,
                    dirLen: dirLen
                ) {
                    results.append(mainStream)
                }
            }
        }
        return results
    }

    private static func extractLargestMainDataStream(
        bytes: UnsafePointer<UInt8>,
        base: UnsafeRawPointer,
        containerOffset: Int,
        dirDelta: Int,
        dirOffset: Int,
        dirLen: Int
    ) -> Data? {
        let dirEnd = dirOffset + dirLen
        var bestExtents: [(logOff: Int, physOff: Int, physLen: Int)] = []
        var bestLength = 0

        var search = dirOffset
        while let nameHit = findBytes(mainDataStreamUTF16BE, in: bytes, count: dirEnd, startingAt: search) {
            let nameEnd = nameHit + mainDataStreamUTF16BE.count
            search = nameEnd

            // CB0001 descriptor header follows the UTF-16BE name + alignment/record-length prefix.
            for shift in [2, 4, 0, 6] {
                let ds = nameEnd + shift
                guard ds + 0x54 <= dirEnd else { continue }
                let logLen = Int(readU32BE(base, ds + 0x0C))
                let extCount = Int(readU32BE(base, ds + 0x50))
                guard logLen > 0, (1...512).contains(extCount),
                      ds + 0x54 + extCount * 20 <= dirEnd else { continue }

                var extents: [(logOff: Int, physOff: Int, physLen: Int)] = []
                extents.reserveCapacity(extCount)
                var totalLen = 0
                var valid = true
                for k in 0..<extCount {
                    let eo = ds + 0x54 + k * 20
                    let physOff = Int(readU32BE(base, eo))
                    let physLen = Int(readU32BE(base, eo + 4))
                    let extLogLen = Int(readU32BE(base, eo + 8))
                    let extLogOff = Int(readU32BE(base, eo + 12))
                    guard physOff >= 0x40, physLen > 0, physLen == extLogLen,
                          physOff + physLen <= dirDelta, extLogOff >= 0 else {
                        valid = false
                        break
                    }
                    extents.append((extLogOff, physOff, physLen))
                    totalLen += physLen
                }
                if valid && totalLen == logLen {
                    if logLen > bestLength {
                        bestLength = logLen
                        bestExtents = extents
                    }
                    break
                }
            }
        }

        guard bestLength > 0 else { return nil }
        bestExtents.sort { $0.logOff < $1.logOff }
        var out = Data()
        out.reserveCapacity(bestLength)
        for ext in bestExtents {
            let start = containerOffset + ext.physOff
            out.append(bytes.advanced(by: start), count: ext.physLen)
        }
        return out
    }

    // MARK: - MainDataStream Visualization Reps -> Triangles

    private static func extractReps(from stream: Data) -> ([SIMD3<Float>], [UInt32]) {
        var allVerts: [SIMD3<Float>] = []
        var allIndices: [UInt32] = []
        let n = stream.count
        guard n >= 32 else { return (allVerts, allIndices) }

        stream.withUnsafeBytes { raw in
            guard let base = raw.baseAddress else { return }
            let bytes = base.assumingMemoryBound(to: UInt8.self)

            var search = 0
            while let hdr = findBytes(visPointHeader, in: bytes, count: n, startingAt: search) {
                guard let decoded = decodeVisualizationVertices(bytes: bytes, base: base, count: n, headerOffset: hdr) else {
                    search = hdr + visPointHeader.count
                    continue
                }
                let verts = decoded.vertices
                let vertEnd = decoded.endOffset

                // Limit FBB search to before the next visualization-point header (if any).
                let nextHdr = findBytes(visPointHeader, in: bytes, count: n, startingAt: vertEnd) ?? n
                guard let fbb = findFBBSpine(bytes: bytes, start: vertEnd, end: nextHdr) else {
                    search = max(vertEnd, hdr + visPointHeader.count)
                    continue
                }

                if let repIndices = decodeTrimChain(
                    bytes: bytes,
                    base: base,
                    rangeStart: vertEnd,
                    fbbOffset: fbb.offset,
                    faceCount: fbb.faceCount,
                    vertexCount: verts.count
                ) {
                    let baseVertex = UInt32(allVerts.count)
                    // CATIA V5 coordinates are natively in millimetres; normalize to metres.
                    for v in verts {
                        allVerts.append(v * 0.001)
                    }
                    allIndices.reserveCapacity(allIndices.count + repIndices.count)
                    for idx in repIndices {
                        allIndices.append(baseVertex + idx)
                    }
                }

                search = max(fbb.endOffset, vertEnd)
            }
        }

        return (allVerts, allIndices)
    }

    /// Decode `ff ff 02 00 01 ff` indexed visualization-point coordinates (Mode 0 compressed or Mode 1 raw).
    private static func decodeVisualizationVertices(
        bytes: UnsafePointer<UInt8>,
        base: UnsafeRawPointer,
        count: Int,
        headerOffset hdr: Int
    ) -> (vertices: [SIMD3<Float>], endOffset: Int)? {
        var cur = hdr + 6
        guard cur + 13 <= count else { return nil }

        let entryCount = Int(readU32LE(base, cur)); cur += 4
        guard entryCount > 0, entryCount <= 5_000_000 else { return nil }
        guard bytes[cur] == 0xFF else { return nil }; cur += 1
        _ = readU32LE(base, cur); cur += 4 // secondaryCount
        guard bytes[cur] == 0, bytes[cur + 1] == 0, bytes[cur + 2] == 0 else { return nil }; cur += 3
        let mode = bytes[cur]; cur += 1

        var verts = [SIMD3<Float>]()
        verts.reserveCapacity(entryCount)

        if mode == 1 {
            guard cur + entryCount * 12 <= count else { return nil }
            for _ in 0..<entryCount {
                let x = readF32LE(base, cur)
                let y = readF32LE(base, cur + 4)
                let z = readF32LE(base, cur + 8)
                guard x.isFinite && y.isFinite && z.isFinite else { return nil }
                verts.append(SIMD3<Float>(x, y, z))
                cur += 12
            }
            return (verts, cur)
        }

        if mode == 0 {
            let ctrlLen = (entryCount + 3) / 4
            guard cur + ctrlLen + 5 <= count else { return nil }
            let ctrlStart = cur
            cur += ctrlLen
            guard bytes[cur] == 0xFF else { return nil }; cur += 1
            let scalarCount = Int(readU32LE(base, cur)); cur += 4
            guard scalarCount >= 0, scalarCount <= entryCount * 3,
                  cur + scalarCount * 4 <= count else { return nil }
            let scalarStart = cur
            cur += scalarCount * 4

            var si = 0
            var px: Float = 0, py: Float = 0, pz: Float = 0
            for i in 0..<entryCount {
                let code = (bytes[ctrlStart + (i >> 2)] >> ((i & 3) * 2)) & 0x03
                switch code {
                case 0:
                    guard si + 3 <= scalarCount else { return nil }
                    px = readF32LE(base, scalarStart + si * 4)
                    py = readF32LE(base, scalarStart + (si + 1) * 4)
                    pz = readF32LE(base, scalarStart + (si + 2) * 4)
                    si += 3
                case 1:
                    break
                case 2:
                    guard si + 1 <= scalarCount else { return nil }
                    pz = readF32LE(base, scalarStart + si * 4)
                    si += 1
                default: // 3
                    guard si + 2 <= scalarCount else { return nil }
                    py = readF32LE(base, scalarStart + si * 4)
                    pz = readF32LE(base, scalarStart + (si + 1) * 4)
                    si += 2
                }
                guard px.isFinite && py.isFinite && pz.isFinite else { return nil }
                verts.append(SIMD3<Float>(px, py, pz))
            }
            guard si == scalarCount else { return nil }
            return (verts, cur)
        }

        return nil
    }

    private static func isFBBMarker(_ bytes: UnsafePointer<UInt8>, _ offset: Int) -> Bool {
        let b0 = bytes[offset]
        return (b0 == 0x30 || b0 == 0xB0)
            && bytes[offset + 1] == 0x04
            && bytes[offset + 2] == 0x04
            && bytes[offset + 3] == 0xFF
    }

    private static func findFBBSpine(
        bytes: UnsafePointer<UInt8>,
        start: Int,
        end: Int
    ) -> (offset: Int, faceCount: Int, endOffset: Int)? {
        guard start + 8 <= end else { return nil }
        var firstSingle: Int?
        var i = start
        while i + 8 <= end {
            if isFBBMarker(bytes, i) {
                if i + 16 <= end && isFBBMarker(bytes, i + 8) {
                    var cnt = 0
                    var cur = i
                    while cur + 8 <= end && isFBBMarker(bytes, cur) {
                        cnt += 1
                        cur += 8
                    }
                    return (i, cnt, cur)
                } else if firstSingle == nil {
                    firstSingle = i
                }
            }
            i += 1
        }
        if let single = firstSingle {
            return (single, 1, single + 8)
        }
        return nil
    }

    // MARK: - 0x4x Indexed Triangle-Mesh Trim Packet Decoder

    private static func readCount(
        _ bytes: UnsafePointer<UInt8>,
        _ base: UnsafeRawPointer,
        _ offset: Int,
        _ end: Int
    ) -> (Int, Int)? {
        guard offset < end else { return nil }
        let b = bytes[offset]
        if b == 0xFF {
            guard offset + 5 <= end else { return nil }
            return (Int(readU32LE(base, offset + 1)), offset + 5)
        }
        return (Int(b), offset + 1)
    }

    private static func parseOneTrimPacket(
        bytes: UnsafePointer<UInt8>,
        base: UnsafeRawPointer,
        start: Int,
        end: Int,
        width: Int,
        kU16: Bool,
        maxVertex: Int,
        emitIndices: inout [UInt32]?
    ) -> Int? {
        var cur = start
        guard cur + 2 <= end, bytes[cur] == 0x01 else { return nil }
        let kind = bytes[cur + 1]
        guard (0x40...0x4F).contains(kind) else { return nil }
        let mask = kind & 0x0F
        cur += 2

        var aCount = 0
        var bCount = 0
        var cCount = 0
        if (mask & 0x01) != 0 {
            guard let (v, next) = readCount(bytes, base, cur, end) else { return nil }
            aCount = v; cur = next
        }
        if (mask & 0x02) != 0 {
            guard let (v, next) = readCount(bytes, base, cur, end) else { return nil }
            bCount = v; cur = next
        }
        if (mask & 0x04) != 0 {
            guard let (v, next) = readCount(bytes, base, cur, end) else { return nil }
            cCount = v; cur = next
        }

        guard cur + 5 <= end, bytes[cur] == 0xFF else { return nil }
        let totalHandles = Int(readU32LE(base, cur + 1))
        cur += 5
        guard totalHandles > 0, totalHandles <= 500_000 else { return nil }

        if (mask & 0x08) != 0 {
            guard cur + 12 <= end else { return nil }
            let nx = readF32LE(base, cur)
            let ny = readF32LE(base, cur + 4)
            let nz = readF32LE(base, cur + 8)
            guard nx.isFinite && ny.isFinite && nz.isFinite else { return nil }
            cur += 12
        }

        let bcCount = bCount + cCount
        var kLengths = [Int]()
        kLengths.reserveCapacity(bcCount)
        var kSum = 0

        if kind == 0x42 && bCount == 2 && cCount == 0 && totalHandles <= 510
            && cur + 2 <= end
            && bytes[cur] >= 3 && bytes[cur + 1] >= 3
            && (Int(bytes[cur]) + Int(bytes[cur + 1]) == totalHandles)
        {
            let k0 = Int(bytes[cur])
            let k1 = Int(bytes[cur + 1])
            kLengths.append(k0)
            kLengths.append(k1)
            kSum = k0 + k1
            cur += 2
        } else {
            for _ in 0..<bcCount {
                let kv: Int
                if kU16 && width == 2 {
                    guard cur + 2 <= end else { return nil }
                    kv = Int(readU16BE(base, cur))
                    cur += 2
                } else {
                    guard let (v, next) = readCount(bytes, base, cur, end) else { return nil }
                    kv = v; cur = next
                }
                guard kv >= 3 else { return nil }
                kLengths.append(kv)
                kSum += kv
            }
        }

        guard 3 * aCount + kSum == totalHandles else { return nil }
        guard cur + totalHandles * width <= end else { return nil }

        let handlesStart = cur
        @inline(__always)
        func readHandle(_ idx: Int) -> Int {
            let o = handlesStart + idx * width
            switch width {
            case 1:
                return Int(bytes[o])
            case 2:
                return (Int(bytes[o]) << 8) | Int(bytes[o + 1])
            default:
                return (Int(bytes[o]) << 16) | (Int(bytes[o + 1]) << 8) | Int(bytes[o + 2])
            }
        }

        for i in 0..<totalHandles {
            if readHandle(i) >= maxVertex { return nil }
        }
        cur += totalHandles * width

        if var out = emitIndices {
            var hi = 0
            for _ in 0..<aCount {
                out.append(UInt32(readHandle(hi)))
                out.append(UInt32(readHandle(hi + 1)))
                out.append(UInt32(readHandle(hi + 2)))
                hi += 3
            }
            for sIdx in 0..<bCount {
                let sLen = kLengths[sIdx]
                for j in 0..<(sLen - 2) {
                    let a = UInt32(readHandle(hi + j))
                    let b = UInt32(readHandle(hi + j + 1))
                    let c = UInt32(readHandle(hi + j + 2))
                    if (j & 1) == 0 {
                        out.append(a); out.append(b); out.append(c)
                    } else {
                        out.append(a); out.append(c); out.append(b)
                    }
                }
                hi += sLen
            }
            for fIdx in 0..<cCount {
                let fLen = kLengths[bCount + fIdx]
                let p0 = UInt32(readHandle(hi))
                for j in 1..<(fLen - 1) {
                    out.append(p0)
                    out.append(UInt32(readHandle(hi + j)))
                    out.append(UInt32(readHandle(hi + j + 1)))
                }
                hi += fLen
            }
            emitIndices = out
        }

        return cur
    }

    private static func parseTrimChainFrom(
        bytes: UnsafePointer<UInt8>,
        base: UnsafeRawPointer,
        start: Int,
        fbbOffset: Int,
        faceCount: Int,
        width: Int,
        kU16: Bool,
        vertexCount: Int
    ) -> [UInt32]? {
        var cur = start
        var indices: [UInt32]? = []
        indices?.reserveCapacity(faceCount * 12)
        for _ in 0..<faceCount {
            guard let next = parseOneTrimPacket(
                bytes: bytes,
                base: base,
                start: cur,
                end: fbbOffset,
                width: width,
                kU16: kU16,
                maxVertex: vertexCount,
                emitIndices: &indices
            ) else {
                return nil
            }
            cur = next
        }
        guard cur == fbbOffset else { return nil }
        return indices
    }

    private static func decodeTrimChain(
        bytes: UnsafePointer<UInt8>,
        base: UnsafeRawPointer,
        rangeStart: Int,
        fbbOffset: Int,
        faceCount: Int,
        vertexCount: Int
    ) -> [UInt32]? {
        guard rangeStart < fbbOffset, faceCount > 0 else { return nil }

        // Fast path: match the standard `04 02 0a <count(faceCount)>` face-table header.
        var headerNeedle = trimHeaderPrefix
        if faceCount < 0xFF {
            headerNeedle.append(UInt8(faceCount))
        } else {
            headerNeedle.append(0xFF)
            var le = UInt32(faceCount).littleEndian
            withUnsafeBytes(of: &le) { headerNeedle.append(contentsOf: $0) }
        }

        var search = rangeStart
        while let hit = findBytes(headerNeedle, in: bytes, count: fbbOffset, startingAt: search) {
            let chainStart = hit + headerNeedle.count
            for width in [2, 1, 3] {
                for kU16 in (width == 2 ? [false, true] : [false]) {
                    if let indices = parseTrimChainFrom(
                        bytes: bytes,
                        base: base,
                        start: chainStart,
                        fbbOffset: fbbOffset,
                        faceCount: faceCount,
                        width: width,
                        kU16: kU16,
                        vertexCount: vertexCount
                    ) {
                        return indices
                    }
                }
            }
            search = hit + 1
        }

        // General fallback: backward-chaining DP over `[rangeStart ..< fbbOffset]` to locate the
        // unique chain of `faceCount` trim packets landing exactly on `fbbOffset`.
        let span = fbbOffset - rangeStart
        guard span > 0 else { return nil }
        for width in [2, 1, 3] {
            for kU16 in (width == 2 ? [false, true] : [false]) {
                var nextPos = [Int](repeating: -1, count: span)
                var sink: [UInt32]? = nil
                for pos in rangeStart..<(fbbOffset - 7) {
                    if bytes[pos] == 0x01 && (0x40...0x4F).contains(bytes[pos + 1]) {
                        if let nxt = parseOneTrimPacket(
                            bytes: bytes,
                            base: base,
                            start: pos,
                            end: fbbOffset,
                            width: width,
                            kU16: kU16,
                            maxVertex: vertexCount,
                            emitIndices: &sink
                        ) {
                            nextPos[pos - rangeStart] = nxt
                        }
                    }
                }

                // Compute exact packet steps to `fbbOffset` by backward sweep.
                var steps = [Int](repeating: -1, count: span + 1)
                steps[span] = 0
                for rel in stride(from: span - 1, through: 0, by: -1) {
                    let nxt = nextPos[rel]
                    if nxt >= rangeStart && nxt <= fbbOffset {
                        let d = steps[nxt - rangeStart]
                        if d >= 0 {
                            let s = d + 1
                            steps[rel] = s
                            if s == faceCount {
                                if let indices = parseTrimChainFrom(
                                    bytes: bytes,
                                    base: base,
                                    start: rangeStart + rel,
                                    fbbOffset: fbbOffset,
                                    faceCount: faceCount,
                                    width: width,
                                    kU16: kU16,
                                    vertexCount: vertexCount
                                ) {
                                    return indices
                                }
                            }
                        }
                    }
                }
            }
        }
        return nil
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
        map.reserveCapacity(vertices.count)
        var newVerts: [SIMD3<Float>] = []
        newVerts.reserveCapacity(vertices.count)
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
