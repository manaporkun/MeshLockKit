import Foundation

extension UniversalMeshLoader {
    // MARK: - Lightweight USD / USDZ Stage Metadata Reader (Internal)

    struct USDStageMetadata: Sendable, Equatable {
        var metersPerUnit: Float?
        var upAxis: CADUpAxisMode?
    }

    static func readUSDStageMetadata(from url: URL) -> USDStageMetadata {
        guard let data = try? Data(contentsOf: url, options: .mappedIfSafe), !data.isEmpty else {
            return USDStageMetadata()
        }
        return readUSDStageMetadata(data: data)
    }

    static func readUSDStageMetadata(data: Data) -> USDStageMetadata {
        guard data.count >= 4 else { return USDStageMetadata() }
        let isZip = data.withUnsafeBytes { buf -> Bool in
            guard buf.count >= 4 else { return false }
            return buf[0] == 0x50 && buf[1] == 0x4B && buf[2] == 0x03 && buf[3] == 0x04
        }
        if isZip {
            guard let layerSlice = extractRootUSDLayerSliceFromUSDZ(data: data) else {
                return USDStageMetadata()
            }
            return readUSDSingleLayerMetadata(data: layerSlice)
        }
        return readUSDSingleLayerMetadata(data: data)
    }

    private static func readUSDSingleLayerMetadata(data: Data) -> USDStageMetadata {
        let isCrate = data.withUnsafeBytes { buf -> Bool in
            guard buf.count >= 8 else { return false }
            // "PXR-USDC"
            return buf[0] == 0x50 && buf[1] == 0x58 && buf[2] == 0x52 && buf[3] == 0x2D
                && buf[4] == 0x55 && buf[5] == 0x53 && buf[6] == 0x44 && buf[7] == 0x43
        }
        if isCrate {
            return parseUSDCMetadata(data: data)
        }
        return parseUSDAMetadata(data: data)
    }

    // MARK: - USDZ (Uncompressed ZIP) Root Layer Extraction

    private static func isUSDLayerPath(_ path: String) -> Bool {
        let lower = path.lowercased()
        return lower.hasSuffix(".usdc") || lower.hasSuffix(".usda") || lower.hasSuffix(".usd")
    }

    private static func extractRootUSDLayerSliceFromUSDZ(data: Data) -> Data? {
        data.withUnsafeBytes { buf -> Data? in
            let count = buf.count
            // Fast path: scan local file headers (USDZ spec places the root uncompressed USD layer first).
            var offset = 0
            var entriesScanned = 0
            while offset + 30 <= count && entriesScanned < 64 {
                guard readUInt32LE(buf, at: offset) == 0x04034B50 else { break }
                entriesScanned += 1
                let flags = readUInt16LE(buf, at: offset + 6)
                let method = readUInt16LE(buf, at: offset + 8)
                let compSize = Int(readUInt32LE(buf, at: offset + 18))
                let uncompSize = Int(readUInt32LE(buf, at: offset + 22))
                let nameLen = Int(readUInt16LE(buf, at: offset + 26))
                let extraLen = Int(readUInt16LE(buf, at: offset + 28))
                let nameStart = offset + 30
                let dataStart = nameStart + nameLen + extraLen
                guard nameLen > 0, dataStart <= count else { break }
                let hasDataDescriptor = (flags & 0x0008) != 0
                if hasDataDescriptor || compSize == 0xFFFFFFFF || uncompSize == 0xFFFFFFFF {
                    break
                }
                let dataEnd = dataStart + compSize
                guard dataEnd <= count else { break }
                let nameBytes = buf[nameStart..<(nameStart + nameLen)]
                if let name = String(bytes: nameBytes, encoding: .utf8),
                   isUSDLayerPath(name),
                   method == 0 {
                    return data[(data.startIndex + dataStart)..<(data.startIndex + dataEnd)]
                }
                offset = dataEnd
            }

            // Fallback: End of Central Directory (handles data-descriptor ZIPs).
            let minEOCD = 22
            guard count >= minEOCD else { return nil }
            let searchStart = max(0, count - 65_557)
            var eocdOffset: Int?
            for pos in stride(from: count - minEOCD, through: searchStart, by: -1) {
                if readUInt32LE(buf, at: pos) == 0x06054B50 {
                    let commentLen = Int(readUInt16LE(buf, at: pos + 20))
                    if pos + minEOCD + commentLen == count {
                        eocdOffset = pos
                        break
                    }
                }
            }
            guard let eocd = eocdOffset else { return nil }
            let cdSize = Int(readUInt32LE(buf, at: eocd + 12))
            let cdOffset = Int(readUInt32LE(buf, at: eocd + 16))
            guard cdOffset >= 0, cdSize > 0, cdOffset + cdSize <= count else { return nil }

            var cur = cdOffset
            let cdEnd = cdOffset + cdSize
            while cur + 46 <= cdEnd {
                guard readUInt32LE(buf, at: cur) == 0x02014B50 else { break }
                let method = readUInt16LE(buf, at: cur + 10)
                let compSize = Int(readUInt32LE(buf, at: cur + 20))
                let nameLen = Int(readUInt16LE(buf, at: cur + 28))
                let extraLen = Int(readUInt16LE(buf, at: cur + 30))
                let commentLen = Int(readUInt16LE(buf, at: cur + 32))
                let localHeaderOffset = Int(readUInt32LE(buf, at: cur + 42))
                let nameStart = cur + 46
                let nextEntry = nameStart + nameLen + extraLen + commentLen
                guard nextEntry <= cdEnd else { break }
                let nameBytes = buf[nameStart..<(nameStart + nameLen)]
                if let name = String(bytes: nameBytes, encoding: .utf8),
                   isUSDLayerPath(name),
                   method == 0,
                   localHeaderOffset >= 0,
                   localHeaderOffset + 30 <= count,
                   readUInt32LE(buf, at: localHeaderOffset) == 0x04034B50 {
                    let localNameLen = Int(readUInt16LE(buf, at: localHeaderOffset + 26))
                    let localExtraLen = Int(readUInt16LE(buf, at: localHeaderOffset + 28))
                    let dataStart = localHeaderOffset + 30 + localNameLen + localExtraLen
                    let dataEnd = dataStart + compSize
                    if dataEnd <= count {
                        return data[(data.startIndex + dataStart)..<(data.startIndex + dataEnd)]
                    }
                }
                cur = nextEntry
            }
            return nil
        }
    }

    // MARK: - USDA (ASCII) Stage Metadata Parser

    private static func parseUSDAMetadata(data: Data) -> USDStageMetadata {
        // Stage metadata always appears at the very top of a USDA file; bound the header scan.
        let maxHeaderBytes = min(data.count, 64 * 1024)
        let prefix = data.prefix(maxHeaderBytes)
        guard var text = String(data: prefix, encoding: .utf8) ?? String(data: prefix, encoding: .isoLatin1) else {
            return USDStageMetadata()
        }
        if text.hasPrefix("\u{FEFF}") {
            text.removeFirst()
        }
        let chars = Array(text)
        let n = chars.count
        var i = 0

        func skipWhitespace() {
            while i < n && (chars[i] == " " || chars[i] == "\t" || chars[i] == "\r" || chars[i] == "\n") {
                i += 1
            }
        }

        func skipLineComment() {
            while i < n && chars[i] != "\n" {
                i += 1
            }
        }

        skipWhitespace()
        // Verify "#usda" header line
        guard i + 5 <= n,
              chars[i] == "#", chars[i + 1] == "u", chars[i + 2] == "s", chars[i + 3] == "d", chars[i + 4] == "a" else {
            return USDStageMetadata()
        }
        skipLineComment()

        // Find opening '(' of stage metadata block (skip whitespace and comments).
        while i < n {
            skipWhitespace()
            if i < n && chars[i] == "#" {
                skipLineComment()
                continue
            }
            break
        }
        guard i < n && chars[i] == "(" else {
            return USDStageMetadata()
        }
        i += 1 // consume '('

        func skipQuotedString(quote: Character) {
            // Check for triple-quoted string
            if i + 2 < n && chars[i] == quote && chars[i + 1] == quote && chars[i + 2] == quote {
                i += 3
                while i + 2 < n {
                    if chars[i] == "\\" {
                        i += 2
                        continue
                    }
                    if chars[i] == quote && chars[i + 1] == quote && chars[i + 2] == quote {
                        i += 3
                        return
                    }
                    i += 1
                }
                i = n
                return
            }
            i += 1 // opening quote
            while i < n {
                if chars[i] == "\\" {
                    i += 2
                    continue
                }
                if chars[i] == quote {
                    i += 1
                    return
                }
                i += 1
            }
        }

        func readQuotedString(quote: Character) -> String {
            i += 1 // opening quote
            var out = ""
            while i < n {
                if chars[i] == "\\" && i + 1 < n {
                    out.append(chars[i + 1])
                    i += 2
                    continue
                }
                if chars[i] == quote {
                    i += 1
                    return out
                }
                out.append(chars[i])
                i += 1
            }
            return out
        }

        var result = USDStageMetadata()
        var parenDepth = 1
        var braceDepth = 0
        var bracketDepth = 0

        while i < n && parenDepth > 0 {
            let c = chars[i]
            if c == "#" {
                skipLineComment()
                continue
            }
            if c == "\"" || c == "'" {
                skipQuotedString(quote: c)
                continue
            }
            if c == "(" {
                parenDepth += 1
                i += 1
                continue
            }
            if c == ")" {
                parenDepth -= 1
                i += 1
                continue
            }
            if c == "{" {
                braceDepth += 1
                i += 1
                continue
            }
            if c == "}" {
                braceDepth = max(0, braceDepth - 1)
                i += 1
                continue
            }
            if c == "[" {
                bracketDepth += 1
                i += 1
                continue
            }
            if c == "]" {
                bracketDepth = max(0, bracketDepth - 1)
                i += 1
                continue
            }

            if parenDepth == 1 && braceDepth == 0 && bracketDepth == 0 && (c.isLetter || c == "_") {
                let start = i
                while i < n && (chars[i].isLetter || chars[i].isNumber || chars[i] == "_" || chars[i] == ":") {
                    i += 1
                }
                let ident = String(chars[start..<i])
                if ident == "metersPerUnit" || ident == "upAxis" {
                    skipWhitespace()
                    if i < n && chars[i] == "=" {
                        i += 1
                        skipWhitespace()
                        if ident == "metersPerUnit" {
                            let valStart = i
                            while i < n && (chars[i].isNumber || chars[i] == "." || chars[i] == "+" || chars[i] == "-" || chars[i] == "e" || chars[i] == "E") {
                                i += 1
                            }
                            if let d = Double(String(chars[valStart..<i])), d.isFinite, d > 0 {
                                result.metersPerUnit = Float(d)
                            }
                        } else if ident == "upAxis" {
                            if i < n && (chars[i] == "\"" || chars[i] == "'") {
                                let axisStr = readQuotedString(quote: chars[i]).trimmingCharacters(in: .whitespacesAndNewlines).uppercased()
                                if axisStr == "Z" {
                                    result.upAxis = .zUp
                                } else if axisStr == "Y" {
                                    result.upAxis = .yUp
                                }
                            }
                        }
                    }
                }
                continue
            }
            i += 1
        }
        return result
    }

    // MARK: - USDC (Pixar Crate Binary) Stage Metadata Parser

    private static func parseUSDCMetadata(data: Data) -> USDStageMetadata {
        data.withUnsafeBytes { buf -> USDStageMetadata in
            let count = buf.count
            // Crate header: 8-byte magic + 8-byte version + 8-byte tocOffset
            guard count >= 24 else { return USDStageMetadata() }
            let major = buf[8]
            let minor = buf[9]
            // Compressed TOKENS/FIELDS/FIELDSETS/SPECS were introduced in Crate 0.4.0.
            guard major > 0 || minor >= 4 else { return USDStageMetadata() }

            let tocOffset64 = readUInt64LE(buf, at: 16)
            guard tocOffset64 <= UInt64(count - 8) else { return USDStageMetadata() }
            let tocOffset = Int(tocOffset64)
            let sectionCount64 = readUInt64LE(buf, at: tocOffset)
            guard sectionCount64 > 0, sectionCount64 <= 64 else { return USDStageMetadata() }
            let sectionCount = Int(sectionCount64)
            let tocEnd = tocOffset + 8 + sectionCount * 32
            guard tocEnd <= count else { return USDStageMetadata() }

            struct CrateSection {
                let start: Int
                let size: Int
            }
            var sections: [String: CrateSection] = [:]
            for s in 0..<sectionCount {
                let entryOff = tocOffset + 8 + s * 32
                var nameLen = 0
                while nameLen < 16 && buf[entryOff + nameLen] != 0 {
                    nameLen += 1
                }
                let name = String(bytes: buf[entryOff..<(entryOff + nameLen)], encoding: .ascii) ?? ""
                let start64 = readUInt64LE(buf, at: entryOff + 16)
                let size64 = readUInt64LE(buf, at: entryOff + 24)
                guard start64 <= UInt64(count), size64 <= UInt64(count) - start64 else { continue }
                sections[name] = CrateSection(start: Int(start64), size: Int(size64))
            }

            guard let tokensSec = sections["TOKENS"],
                  let fieldsSec = sections["FIELDS"],
                  let fieldSetsSec = sections["FIELDSETS"],
                  let specsSec = sections["SPECS"] else {
                return USDStageMetadata()
            }

            guard let tokens = readCrateTokens(buf, sectionStart: tokensSec.start, sectionSize: tokensSec.size) else {
                return USDStageMetadata()
            }
            let strings = sections["STRINGS"].flatMap {
                readCrateStrings(buf, sectionStart: $0.start, sectionSize: $0.size)
            } ?? []
            guard let fields = readCrateFields(buf, sectionStart: fieldsSec.start, sectionSize: fieldsSec.size),
                  let fieldSetIndices = readCrateFieldSets(buf, sectionStart: fieldSetsSec.start, sectionSize: fieldSetsSec.size),
                  let rootFieldSetIndex = readCratePseudoRootFieldSetIndex(buf, sectionStart: specsSec.start, sectionSize: specsSec.size) else {
                return USDStageMetadata()
            }

            var result = USDStageMetadata()
            var idx = rootFieldSetIndex
            while idx >= 0 && idx < fieldSetIndices.count {
                let fieldIndex = fieldSetIndices[idx]
                idx += 1
                if fieldIndex == UInt32.max { break }
                guard Int(fieldIndex) < fields.count else { break }
                let field = fields[Int(fieldIndex)]
                guard Int(field.tokenIndex) < tokens.count else { continue }
                let tokenName = tokens[Int(field.tokenIndex)]

                let rep = field.valueRep
                let isArray = (rep & (UInt64(1) << 63)) != 0
                let isInlined = (rep & (UInt64(1) << 62)) != 0
                let isCompressed = (rep & (UInt64(1) << 61)) != 0
                let typeEnum = (rep >> 48) & 0xFF
                let payload = rep & 0x0000_FFFF_FFFF_FFFF
                guard !isArray, !isCompressed else { continue }

                if tokenName == "metersPerUnit" {
                    if typeEnum == 9 { // Double
                        let value: Double?
                        if isInlined {
                            value = Double(Float(bitPattern: UInt32(payload & 0xFFFF_FFFF)))
                        } else if payload <= UInt64(count - 8) {
                            value = Double(bitPattern: readUInt64LE(buf, at: Int(payload)))
                        } else {
                            value = nil
                        }
                        if let value, value.isFinite, value > 0 {
                            result.metersPerUnit = Float(value)
                        }
                    } else if typeEnum == 8 { // Float
                        let value: Float?
                        if isInlined {
                            value = Float(bitPattern: UInt32(payload & 0xFFFF_FFFF))
                        } else if payload <= UInt64(count - 4) {
                            value = Float(bitPattern: readUInt32LE(buf, at: Int(payload)))
                        } else {
                            value = nil
                        }
                        if let value, value.isFinite, value > 0 {
                            result.metersPerUnit = value
                        }
                    }
                } else if tokenName == "upAxis" {
                    var axisString: String?
                    if typeEnum == 11 && isInlined { // Token
                        let tokIdx = Int(payload & 0xFFFF_FFFF)
                        if tokIdx < tokens.count {
                            axisString = tokens[tokIdx]
                        }
                    } else if typeEnum == 10 && isInlined { // String
                        let strIdx = Int(payload & 0xFFFF_FFFF)
                        if strIdx < strings.count {
                            let tokIdx = Int(strings[strIdx])
                            if tokIdx < tokens.count {
                                axisString = tokens[tokIdx]
                            }
                        }
                    }
                    if let axis = axisString?.trimmingCharacters(in: .whitespacesAndNewlines).uppercased() {
                        if axis == "Z" {
                            result.upAxis = .zUp
                        } else if axis == "Y" {
                            result.upAxis = .yUp
                        }
                    }
                }
            }
            return result
        }
    }

    private struct CrateField {
        let tokenIndex: UInt32
        let valueRep: UInt64
    }

    private static func readCrateTokens(
        _ buf: UnsafeRawBufferPointer,
        sectionStart: Int,
        sectionSize: Int
    ) -> [String]? {
        guard sectionSize >= 24 else { return nil }
        let numTokens64 = readUInt64LE(buf, at: sectionStart)
        let uncompressedSize64 = readUInt64LE(buf, at: sectionStart + 8)
        let compressedSize64 = readUInt64LE(buf, at: sectionStart + 16)
        let maxTokenBufferBytes: UInt64 = 16 * 1024 * 1024
        guard numTokens64 <= 1_000_000,
              uncompressedSize64 <= maxTokenBufferBytes,
              compressedSize64 <= UInt64(sectionSize - 24) else {
            return nil
        }
        guard let raw = decompressUSDLZ4(
            buf,
            offset: sectionStart + 24,
            compressedSize: Int(compressedSize64),
            maxOutputSize: Int(uncompressedSize64)
        ) else {
            return nil
        }
        var tokens: [String] = []
        tokens.reserveCapacity(Int(numTokens64))
        var start = 0
        for i in 0..<raw.count {
            if raw[i] == 0 {
                let s = String(bytes: raw[start..<i], encoding: .utf8) ?? ""
                tokens.append(s)
                start = i + 1
                if tokens.count == Int(numTokens64) { break }
            }
        }
        return tokens.count == Int(numTokens64) ? tokens : nil
    }

    private static func readCrateStrings(
        _ buf: UnsafeRawBufferPointer,
        sectionStart: Int,
        sectionSize: Int
    ) -> [UInt32]? {
        guard sectionSize >= 8 else { return nil }
        let numStrings64 = readUInt64LE(buf, at: sectionStart)
        guard numStrings64 <= 1_000_000,
              numStrings64 * 4 <= UInt64(sectionSize - 8) else {
            return nil
        }
        let numStrings = Int(numStrings64)
        var out: [UInt32] = []
        out.reserveCapacity(numStrings)
        for i in 0..<numStrings {
            out.append(readUInt32LE(buf, at: sectionStart + 8 + i * 4))
        }
        return out
    }

    private static func readCrateFields(
        _ buf: UnsafeRawBufferPointer,
        sectionStart: Int,
        sectionSize: Int
    ) -> [CrateField]? {
        let sectionEnd = sectionStart + sectionSize
        guard sectionSize >= 8 else { return nil }
        let numFields64 = readUInt64LE(buf, at: sectionStart)
        guard numFields64 <= 2_000_000 else { return nil }
        let numFields = Int(numFields64)
        var cursor = sectionStart + 8

        guard let tokenIndices = readCrateCompressedInts(
            buf,
            cursor: &cursor,
            limit: sectionEnd,
            count: numFields
        ) else {
            return nil
        }

        guard cursor + 8 <= sectionEnd else { return nil }
        let repsCompSize64 = readUInt64LE(buf, at: cursor)
        cursor += 8
        guard repsCompSize64 <= UInt64(sectionEnd - cursor) else { return nil }
        let repsExpectedBytes = numFields * 8
        guard repsExpectedBytes <= 32 * 1024 * 1024,
              let repsRaw = decompressUSDLZ4(
                buf,
                offset: cursor,
                compressedSize: Int(repsCompSize64),
                maxOutputSize: repsExpectedBytes
              ),
              repsRaw.count == repsExpectedBytes else {
            return nil
        }

        var fields: [CrateField] = []
        fields.reserveCapacity(numFields)
        repsRaw.withUnsafeBytes { rBuf in
            for i in 0..<numFields {
                fields.append(CrateField(
                    tokenIndex: tokenIndices[i],
                    valueRep: readUInt64LE(rBuf, at: i * 8)
                ))
            }
        }
        return fields
    }

    private static func readCrateFieldSets(
        _ buf: UnsafeRawBufferPointer,
        sectionStart: Int,
        sectionSize: Int
    ) -> [UInt32]? {
        let sectionEnd = sectionStart + sectionSize
        guard sectionSize >= 8 else { return nil }
        let numIndices64 = readUInt64LE(buf, at: sectionStart)
        guard numIndices64 <= 4_000_000 else { return nil }
        var cursor = sectionStart + 8
        return readCrateCompressedInts(
            buf,
            cursor: &cursor,
            limit: sectionEnd,
            count: Int(numIndices64)
        )
    }

    private static func readCratePseudoRootFieldSetIndex(
        _ buf: UnsafeRawBufferPointer,
        sectionStart: Int,
        sectionSize: Int
    ) -> Int? {
        let sectionEnd = sectionStart + sectionSize
        guard sectionSize >= 8 else { return nil }
        let numSpecs64 = readUInt64LE(buf, at: sectionStart)
        guard numSpecs64 > 0, numSpecs64 <= 2_000_000 else { return nil }
        let numSpecs = Int(numSpecs64)
        var cursor = sectionStart + 8

        guard let pathIndices = readCrateCompressedInts(buf, cursor: &cursor, limit: sectionEnd, count: numSpecs),
              let fieldSetIndices = readCrateCompressedInts(buf, cursor: &cursor, limit: sectionEnd, count: numSpecs),
              let specTypes = readCrateCompressedInts(buf, cursor: &cursor, limit: sectionEnd, count: numSpecs) else {
            return nil
        }

        // SdfSpecTypePseudoRoot == 7
        for i in 0..<numSpecs {
            if specTypes[i] == 7 {
                return Int(fieldSetIndices[i])
            }
        }
        for i in 0..<numSpecs {
            if pathIndices[i] == 0 {
                return Int(fieldSetIndices[i])
            }
        }
        return nil
    }

    private static func readCrateCompressedInts(
        _ buf: UnsafeRawBufferPointer,
        cursor: inout Int,
        limit: Int,
        count: Int
    ) -> [UInt32]? {
        if count == 0 { return [] }
        guard cursor + 8 <= limit else { return nil }
        let compressedSize64 = readUInt64LE(buf, at: cursor)
        cursor += 8
        guard compressedSize64 <= UInt64(limit - cursor) else { return nil }
        let compressedSize = Int(compressedSize64)
        let codesBytes = (count + 3) / 4
        let maxEncodedBytes = 4 + codesBytes + count * 4
        guard maxEncodedBytes <= 32 * 1024 * 1024,
              let encoded = decompressUSDLZ4(
                buf,
                offset: cursor,
                compressedSize: compressedSize,
                maxOutputSize: maxEncodedBytes
              ) else {
            return nil
        }
        cursor += compressedSize

        guard encoded.count >= 4 + codesBytes else { return nil }
        return encoded.withUnsafeBytes { eBuf -> [UInt32]? in
            let commonValue = Int32(bitPattern: readUInt32LE(eBuf, at: 0))
            let codesStart = 4
            var vintPos = codesStart + codesBytes
            var out: [UInt32] = []
            out.reserveCapacity(count)
            var prev: Int32 = 0

            for i in 0..<count {
                let code = (eBuf[codesStart + (i >> 2)] >> ((i & 3) * 2)) & 0x03
                let delta: Int32
                switch code {
                case 0:
                    delta = commonValue
                case 1:
                    guard vintPos + 1 <= eBuf.count else { return nil }
                    delta = Int32(Int8(bitPattern: eBuf[vintPos]))
                    vintPos += 1
                case 2:
                    guard vintPos + 2 <= eBuf.count else { return nil }
                    delta = Int32(Int16(bitPattern: readUInt16LE(eBuf, at: vintPos)))
                    vintPos += 2
                default:
                    guard vintPos + 4 <= eBuf.count else { return nil }
                    delta = Int32(bitPattern: readUInt32LE(eBuf, at: vintPos))
                    vintPos += 4
                }
                prev = prev &+ delta
                out.append(UInt32(bitPattern: prev))
            }
            return out
        }
    }

    /// Decompresses OpenUSD `TfFastCompression` (chunked raw LZ4 block) payloads.
    static func decompressUSDLZ4(
        _ buf: UnsafeRawBufferPointer,
        offset: Int,
        compressedSize: Int,
        maxOutputSize: Int
    ) -> [UInt8]? {
        guard compressedSize >= 1, offset >= 0, offset + compressedSize <= buf.count, maxOutputSize >= 0 else {
            return nil
        }
        let nChunks = Int(buf[offset])
        var out: [UInt8] = []
        out.reserveCapacity(min(maxOutputSize, 64 * 1024))
        let end = offset + compressedSize

        if nChunks == 0 {
            guard decompressRawLZ4Block(
                buf,
                start: offset + 1,
                end: end,
                maxOutputSize: maxOutputSize,
                into: &out
            ) else {
                return nil
            }
            return out
        }

        var pos = offset + 1
        for _ in 0..<nChunks {
            guard pos + 4 <= end else { return nil }
            let chunkLen = Int(Int32(bitPattern: readUInt32LE(buf, at: pos)))
            pos += 4
            guard chunkLen >= 0, pos + chunkLen <= end else { return nil }
            guard decompressRawLZ4Block(
                buf,
                start: pos,
                end: pos + chunkLen,
                maxOutputSize: maxOutputSize,
                into: &out
            ) else {
                return nil
            }
            pos += chunkLen
        }
        return out
    }

    private static func decompressRawLZ4Block(
        _ buf: UnsafeRawBufferPointer,
        start: Int,
        end: Int,
        maxOutputSize: Int,
        into out: inout [UInt8]
    ) -> Bool {
        let chunkStart = out.count
        var pos = start
        while pos < end {
            let token = Int(buf[pos])
            pos += 1

            var literalLen = token >> 4
            if literalLen == 15 {
                while true {
                    guard pos < end else { return false }
                    let b = Int(buf[pos])
                    pos += 1
                    literalLen += b
                    guard literalLen <= maxOutputSize else { return false }
                    if b != 255 { break }
                }
            }
            guard pos + literalLen <= end, out.count + literalLen <= maxOutputSize else { return false }
            if literalLen > 0 {
                out.append(contentsOf: buf[pos..<(pos + literalLen)])
                pos += literalLen
            }
            if pos >= end { break }

            guard pos + 2 <= end else { return false }
            let matchOffset = Int(readUInt16LE(buf, at: pos))
            pos += 2
            guard matchOffset > 0, matchOffset <= out.count - chunkStart else { return false }

            var matchLen = (token & 0x0F) + 4
            if (token & 0x0F) == 15 {
                while true {
                    guard pos < end else { return false }
                    let b = Int(buf[pos])
                    pos += 1
                    matchLen += b
                    guard matchLen <= maxOutputSize else { return false }
                    if b != 255 { break }
                }
            }
            guard out.count + matchLen <= maxOutputSize else { return false }
            var copyIdx = out.count - matchOffset
            for _ in 0..<matchLen {
                out.append(out[copyIdx])
                copyIdx += 1
            }
        }
        return true
    }

    @inline(__always)
    private static func readUInt16LE(_ buf: UnsafeRawBufferPointer, at offset: Int) -> UInt16 {
        UInt16(buf[offset]) | (UInt16(buf[offset + 1]) << 8)
    }

    @inline(__always)
    private static func readUInt32LE(_ buf: UnsafeRawBufferPointer, at offset: Int) -> UInt32 {
        UInt32(buf[offset])
            | (UInt32(buf[offset + 1]) << 8)
            | (UInt32(buf[offset + 2]) << 16)
            | (UInt32(buf[offset + 3]) << 24)
    }

    @inline(__always)
    private static func readUInt64LE(_ buf: UnsafeRawBufferPointer, at offset: Int) -> UInt64 {
        let lo = UInt64(readUInt32LE(buf, at: offset))
        let hi = UInt64(readUInt32LE(buf, at: offset + 4))
        return lo | (hi << 32)
    }
}
