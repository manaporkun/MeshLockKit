import CryptoKit
import Foundation
import simd

extension CADTemplateBank {
    private struct Manifest: Codable {
        let format_version: Int
        let detector_model_name: String
        let detector_adapter: String?
        let descriptor_dimension: Int
        let descriptor_storage_type: String
        let object_diameter: Float
        let view_count: Int
        let fg_count: Int
        let bg_count: Int
        let template_rotations: [[Float]]
        let template_metadata: [TemplateViewMetadata]
        let checksums: [String: String]
    }

    private static let manifestFileName = "manifest.json"
    private static let fgDescriptorsFileName = "fg_descriptors.bin"
    private static let bgDescriptorsFileName = "bg_descriptors.bin"
    private static let clsTokensFileName = "cls_tokens.bin"
    private static let fgViewIdsFileName = "fg_view_ids.bin"

    private static func sha256Hex(_ data: Data) -> String {
        SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
    }

    private static func encodeFloat32LittleEndian(_ values: [Float]) -> Data {
        var words = [UInt32](repeating: 0, count: values.count)
        for index in values.indices {
            words[index] = values[index].bitPattern.littleEndian
        }
        return words.withUnsafeBufferPointer { buffer in
            Data(bytes: buffer.baseAddress!, count: buffer.count * MemoryLayout<UInt32>.size)
        }
    }

    private static func encodeFloat16LittleEndian(_ values: [Float]) throws -> Data {
        var words = [UInt16](repeating: 0, count: values.count)
        for index in values.indices {
            let half = Float16(values[index])
            guard half.isFinite else {
                throw error(
                    20,
                    "Descriptor value \(values[index]) cannot be represented as finite IEEE-754 Float16; use .float32 storage"
                )
            }
            words[index] = half.bitPattern.littleEndian
        }
        return words.withUnsafeBufferPointer { buffer in
            Data(bytes: buffer.baseAddress!, count: buffer.count * MemoryLayout<UInt16>.size)
        }
    }

    private static func encodeInt32LittleEndian(_ values: [Int]) -> Data {
        var words = [UInt32](repeating: 0, count: values.count)
        for index in values.indices {
            words[index] = UInt32(bitPattern: Int32(values[index])).littleEndian
        }
        return words.withUnsafeBufferPointer { buffer in
            Data(bytes: buffer.baseAddress!, count: buffer.count * MemoryLayout<UInt32>.size)
        }
    }

    private static func decodeFloat32LittleEndian(_ data: Data, expectedCount: Int, fileName: String) throws -> [Float] {
        let (expectedBytes, overflow) = expectedCount.multipliedReportingOverflow(by: MemoryLayout<Float>.size)
        guard !overflow else {
            throw error(21, "\(fileName) expected byte count overflows Int for \(expectedCount) Float32 values")
        }
        guard expectedCount > 0, data.count == expectedBytes else {
            throw error(
                21,
                "\(fileName) has \(data.count) bytes; expected \(expectedBytes) bytes for \(expectedCount) Float32 values"
            )
        }
        var words = [UInt32](repeating: 0, count: expectedCount)
        data.withUnsafeBytes { raw in
            words.withUnsafeMutableBytes { dst in
                dst.copyMemory(from: raw)
            }
        }
        var out = [Float](repeating: 0, count: expectedCount)
        for index in 0..<expectedCount {
            out[index] = Float(bitPattern: UInt32(littleEndian: words[index]))
        }
        return out
    }

    private static func decodeFloat16LittleEndian(_ data: Data, expectedCount: Int, fileName: String) throws -> [Float] {
        let (expectedBytes, overflow) = expectedCount.multipliedReportingOverflow(by: MemoryLayout<UInt16>.size)
        guard !overflow else {
            throw error(22, "\(fileName) expected byte count overflows Int for \(expectedCount) Float16 values")
        }
        guard expectedCount > 0, data.count == expectedBytes else {
            throw error(
                22,
                "\(fileName) has \(data.count) bytes; expected \(expectedBytes) bytes for \(expectedCount) Float16 values"
            )
        }
        var words = [UInt16](repeating: 0, count: expectedCount)
        data.withUnsafeBytes { raw in
            words.withUnsafeMutableBytes { dst in
                dst.copyMemory(from: raw)
            }
        }
        var out = [Float](repeating: 0, count: expectedCount)
        for index in 0..<expectedCount {
            out[index] = Float(Float16(bitPattern: UInt16(littleEndian: words[index])))
        }
        return out
    }

    private static func decodeInt32LittleEndian(_ data: Data, expectedCount: Int, fileName: String) throws -> [Int] {
        let (expectedBytes, overflow) = expectedCount.multipliedReportingOverflow(by: MemoryLayout<Int32>.size)
        guard !overflow else {
            throw error(23, "\(fileName) expected byte count overflows Int for \(expectedCount) Int32 values")
        }
        guard expectedCount > 0, data.count == expectedBytes else {
            throw error(
                23,
                "\(fileName) has \(data.count) bytes; expected \(expectedBytes) bytes for \(expectedCount) Int32 values"
            )
        }
        var words = [UInt32](repeating: 0, count: expectedCount)
        data.withUnsafeBytes { raw in
            words.withUnsafeMutableBytes { dst in
                dst.copyMemory(from: raw)
            }
        }
        var out = [Int](repeating: 0, count: expectedCount)
        for index in 0..<expectedCount {
            out[index] = Int(Int32(bitPattern: UInt32(littleEndian: words[index])))
        }
        return out
    }

    /// Persist this bank as a portable directory bundle (`manifest.json` + binary payloads with
    /// SHA-256 checksums). Creates `directoryURL` if needed.
    public func save(to directoryURL: URL, storageType: DescriptorStorageType = .float32) throws {
        try validate()

        let fgData: Data
        let bgData: Data
        let clsData = Self.encodeFloat32LittleEndian(templateClsTokens.flatMap { $0 })
        let viewIdsData = Self.encodeInt32LittleEndian(fgViewIds)
        switch storageType {
        case .float32:
            fgData = Self.encodeFloat32LittleEndian(fgDescriptors)
            bgData = Self.encodeFloat32LittleEndian(bgDescriptors)
        case .float16:
            fgData = try Self.encodeFloat16LittleEndian(fgDescriptors)
            bgData = try Self.encodeFloat16LittleEndian(bgDescriptors)
        }

        let fm = FileManager.default
        try fm.createDirectory(at: directoryURL, withIntermediateDirectories: true)

        let payloads: [(String, Data)] = [
            (Self.fgDescriptorsFileName, fgData),
            (Self.bgDescriptorsFileName, bgData),
            (Self.clsTokensFileName, clsData),
            (Self.fgViewIdsFileName, viewIdsData),
        ]
        var checksums: [String: String] = [:]
        for (fileName, data) in payloads {
            try data.write(to: directoryURL.appendingPathComponent(fileName), options: .atomic)
            checksums[fileName] = Self.sha256Hex(data)
        }

        let rotations: [[Float]] = templateRotations.map { matrix in
            [
                matrix.columns.0.x, matrix.columns.0.y, matrix.columns.0.z,
                matrix.columns.1.x, matrix.columns.1.y, matrix.columns.1.z,
                matrix.columns.2.x, matrix.columns.2.y, matrix.columns.2.z,
            ]
        }
        let manifest = Manifest(
            format_version: formatVersion,
            detector_model_name: detectorModelName,
            detector_adapter: detectorAdapter,
            descriptor_dimension: descriptorDimension,
            descriptor_storage_type: storageType.rawValue,
            object_diameter: objectDiameter,
            view_count: viewCount,
            fg_count: fgCount,
            bg_count: bgCount,
            template_rotations: rotations,
            template_metadata: templateMetadata,
            checksums: checksums
        )
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        let manifestData = try encoder.encode(manifest)
        try manifestData.write(to: directoryURL.appendingPathComponent(Self.manifestFileName), options: .atomic)
    }

    /// Load and validate a portable directory bundle produced by `save(to:storageType:)`.
    public init(contentsOf directoryURL: URL) throws {
        let fm = FileManager.default
        let manifestURL = directoryURL.appendingPathComponent(Self.manifestFileName)
        guard fm.fileExists(atPath: manifestURL.path) else {
            throw Self.error(30, "Missing \(Self.manifestFileName) in template bank bundle \(directoryURL.path)")
        }
        let manifestData: Data
        do {
            manifestData = try Data(contentsOf: manifestURL)
        } catch {
            throw Self.error(31, "Unable to read \(Self.manifestFileName): \(error.localizedDescription)")
        }
        let manifest: Manifest
        do {
            manifest = try JSONDecoder().decode(Manifest.self, from: manifestData)
        } catch {
            throw Self.error(32, "Invalid \(Self.manifestFileName): \(error.localizedDescription)")
        }
        guard manifest.format_version == Self.currentFormatVersion else {
            throw Self.error(
                1,
                "Unsupported template bank format version \(manifest.format_version); expected \(Self.currentFormatVersion)"
            )
        }
        guard let storageType = DescriptorStorageType(rawValue: manifest.descriptor_storage_type) else {
            throw Self.error(
                33,
                "Unsupported descriptor_storage_type '\(manifest.descriptor_storage_type)' in \(Self.manifestFileName)"
            )
        }
        guard manifest.descriptor_dimension > 0 else {
            throw Self.error(2, "Template bank descriptorDimension must be positive; got \(manifest.descriptor_dimension)")
        }
        guard manifest.object_diameter.isFinite, manifest.object_diameter > 0 else {
            throw Self.error(4, "Template bank objectDiameter must be finite and positive; got \(manifest.object_diameter)")
        }
        guard manifest.view_count > 0 else {
            throw Self.error(5, "Template bank must contain at least one template view")
        }
        guard manifest.fg_count > 0 else {
            throw Self.error(8, "Template bank must contain at least one foreground descriptor")
        }
        guard manifest.bg_count > 0 else {
            throw Self.error(9, "Template bank must contain at least one background descriptor")
        }

        let fileNames = [
            Self.fgDescriptorsFileName,
            Self.bgDescriptorsFileName,
            Self.clsTokensFileName,
            Self.fgViewIdsFileName,
        ]
        var loadedData: [String: Data] = [:]
        for fileName in fileNames {
            guard let expectedChecksum = manifest.checksums[fileName] else {
                throw Self.error(34, "Manifest is missing SHA-256 checksum for \(fileName)")
            }
            let fileURL = directoryURL.appendingPathComponent(fileName)
            guard fm.fileExists(atPath: fileURL.path) else {
                throw Self.error(35, "Missing template bank payload \(fileName) in \(directoryURL.path)")
            }
            let data: Data
            do {
                data = try Data(contentsOf: fileURL)
            } catch {
                throw Self.error(36, "Unable to read \(fileName): \(error.localizedDescription)")
            }
            let actualChecksum = Self.sha256Hex(data)
            guard actualChecksum.lowercased() == expectedChecksum.lowercased() else {
                throw Self.error(
                    37,
                    "SHA-256 checksum mismatch for \(fileName): expected \(expectedChecksum), got \(actualChecksum)"
                )
            }
            loadedData[fileName] = data
        }

        guard manifest.template_rotations.count == manifest.view_count else {
            throw Self.error(
                38,
                "Manifest template_rotations count \(manifest.template_rotations.count) does not match view_count \(manifest.view_count)"
            )
        }
        var rotations: [simd_float3x3] = []
        rotations.reserveCapacity(manifest.view_count)
        for (index, values) in manifest.template_rotations.enumerated() {
            guard values.count == 9 else {
                throw Self.error(
                    39,
                    "Manifest template_rotations[\(index)] has \(values.count) values; expected 9 column-major floats"
                )
            }
            let matrix = simd_float3x3(columns: (
                SIMD3<Float>(values[0], values[1], values[2]),
                SIMD3<Float>(values[3], values[4], values[5]),
                SIMD3<Float>(values[6], values[7], values[8])
            ))
            try Self.validateTemplateRotation(matrix, index: index)
            rotations.append(matrix)
        }

        let dimension = manifest.descriptor_dimension
        let (fgElementCount, fgOverflow) = manifest.fg_count.multipliedReportingOverflow(by: dimension)
        guard !fgOverflow else {
            throw Self.error(
                10,
                "Manifest fg_count * descriptor_dimension overflows Int (fg_count \(manifest.fg_count), dimension \(dimension))"
            )
        }
        let (bgElementCount, bgOverflow) = manifest.bg_count.multipliedReportingOverflow(by: dimension)
        guard !bgOverflow else {
            throw Self.error(
                12,
                "Manifest bg_count * descriptor_dimension overflows Int (bg_count \(manifest.bg_count), dimension \(dimension))"
            )
        }
        let (clsElementCount, clsOverflow) = manifest.view_count.multipliedReportingOverflow(by: dimension)
        guard !clsOverflow else {
            throw Self.error(
                15,
                "Manifest view_count * descriptor_dimension overflows Int (view_count \(manifest.view_count), dimension \(dimension))"
            )
        }

        let fgDescriptors: [Float]
        let bgDescriptors: [Float]
        switch storageType {
        case .float32:
            fgDescriptors = try Self.decodeFloat32LittleEndian(
                try Self.requiredPayload(Self.fgDescriptorsFileName, from: loadedData),
                expectedCount: fgElementCount,
                fileName: Self.fgDescriptorsFileName
            )
            bgDescriptors = try Self.decodeFloat32LittleEndian(
                try Self.requiredPayload(Self.bgDescriptorsFileName, from: loadedData),
                expectedCount: bgElementCount,
                fileName: Self.bgDescriptorsFileName
            )
        case .float16:
            fgDescriptors = try Self.decodeFloat16LittleEndian(
                try Self.requiredPayload(Self.fgDescriptorsFileName, from: loadedData),
                expectedCount: fgElementCount,
                fileName: Self.fgDescriptorsFileName
            )
            bgDescriptors = try Self.decodeFloat16LittleEndian(
                try Self.requiredPayload(Self.bgDescriptorsFileName, from: loadedData),
                expectedCount: bgElementCount,
                fileName: Self.bgDescriptorsFileName
            )
        }
        let flatClsTokens = try Self.decodeFloat32LittleEndian(
            try Self.requiredPayload(Self.clsTokensFileName, from: loadedData),
            expectedCount: clsElementCount,
            fileName: Self.clsTokensFileName
        )
        let viewIds = try Self.decodeInt32LittleEndian(
            try Self.requiredPayload(Self.fgViewIdsFileName, from: loadedData),
            expectedCount: manifest.fg_count,
            fileName: Self.fgViewIdsFileName
        )
        var clsTokens: [[Float]] = []
        clsTokens.reserveCapacity(manifest.view_count)
        for viewIndex in 0..<manifest.view_count {
            let start = viewIndex * dimension
            clsTokens.append(Array(flatClsTokens[start..<(start + dimension)]))
        }

        self.init(
            formatVersion: manifest.format_version,
            detectorModelName: manifest.detector_model_name,
            detectorAdapter: manifest.detector_adapter,
            descriptorDimension: dimension,
            objectDiameter: manifest.object_diameter,
            templateRotations: rotations,
            templateMetadata: manifest.template_metadata,
            templateClsTokens: clsTokens,
            fgDescriptors: fgDescriptors,
            fgCount: manifest.fg_count,
            fgViewIds: viewIds,
            bgDescriptors: bgDescriptors,
            bgCount: manifest.bg_count
        )
        try validate()
    }

    private static func requiredPayload(_ fileName: String, from loaded: [String: Data]) throws -> Data {
        guard let data = loaded[fileName] else {
            throw error(35, "Missing template bank payload \(fileName)")
        }
        return data
    }
}
