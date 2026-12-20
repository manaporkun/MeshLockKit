import CoreML
import Foundation

/// Locates compiled CoreML models in a custom directory or `Bundle.main`.
enum CoreMLModelLocator {
    private static let cacheLock = NSLock()
    private static let cacheFolderName = "MeshLockCompiledModels"

    static func locate(named name: String, directory: URL?) -> URL? {
        let fm = FileManager.default
        if let directory {
            let compiled = directory.appendingPathComponent(name).appendingPathExtension("mlmodelc")
            if fm.fileExists(atPath: compiled.path) { return compiled }
            let package = directory.appendingPathComponent(name).appendingPathExtension("mlpackage")
            if fm.fileExists(atPath: package.path) {
                return compileCached(named: name, package: package)
            }
        }
        if let url = Bundle.main.url(forResource: name, withExtension: "mlmodelc") { return url }
        if let url = Bundle.main.url(forResource: name, withExtension: "mlmodelc", subdirectory: "CoreML") { return url }
        if let url = Bundle.main.url(forResource: name, withExtension: "mlpackage") {
            return compileCached(named: name, package: url)
        }
        if let url = Bundle.main.url(forResource: name, withExtension: "mlpackage", subdirectory: "CoreML") {
            return compileCached(named: name, package: url)
        }
        return nil
    }

    /// Compile an `.mlpackage` into a deterministic, reusable cache location instead of
    /// leaking a fresh `.mlmodelc` temp directory on every launch. Stale compiled versions
    /// for the same model stem are pruned after a successful compile/cache hit.
    private static func compileCached(named name: String, package: URL) -> URL? {
        let fm = FileManager.default
        cacheLock.lock()
        defer { cacheLock.unlock() }

        guard let cacheDirectory = ensureCacheDirectory() else { return nil }
        let fingerprint = packageFingerprint(package)
        let destination = cacheDirectory.appendingPathComponent(
            "\(name)-\(fingerprint.size)-\(fingerprint.mtime).mlmodelc",
            isDirectory: true
        )

        if fm.fileExists(atPath: destination.path) {
            pruneStaleCompiledModels(in: cacheDirectory, stem: name, keeping: destination)
            return destination
        }

        guard let compiledTemp = try? MLModel.compileModel(at: package) else { return nil }
        do {
            try fm.moveItem(at: compiledTemp, to: destination)
            pruneStaleCompiledModels(in: cacheDirectory, stem: name, keeping: destination)
            return destination
        } catch {
            // A parallel process may have populated the deterministic destination first.
            if fm.fileExists(atPath: destination.path) {
                try? fm.removeItem(at: compiledTemp)
                pruneStaleCompiledModels(in: cacheDirectory, stem: name, keeping: destination)
                return destination
            }
            // Cross-volume cache locations: stage next to the destination, then atomically move.
            let staging = cacheDirectory.appendingPathComponent(".staging-\(UUID().uuidString).mlmodelc")
            do {
                try fm.moveItem(at: compiledTemp, to: staging)
                try fm.moveItem(at: staging, to: destination)
                pruneStaleCompiledModels(in: cacheDirectory, stem: name, keeping: destination)
                return destination
            } catch {
                try? fm.removeItem(at: staging)
                try? fm.removeItem(at: compiledTemp)
                return nil
            }
        }
    }

    private static func ensureCacheDirectory() -> URL? {
        let fm = FileManager.default
        let base = fm.urls(for: .cachesDirectory, in: .userDomainMask).first ?? fm.temporaryDirectory
        let directory = base.appendingPathComponent(cacheFolderName, isDirectory: true)
        do {
            try fm.createDirectory(at: directory, withIntermediateDirectories: true)
            return directory
        } catch {
            let fallback = fm.temporaryDirectory.appendingPathComponent(cacheFolderName, isDirectory: true)
            do {
                try fm.createDirectory(at: fallback, withIntermediateDirectories: true)
                return fallback
            } catch {
                return nil
            }
        }
    }

    private static func packageFingerprint(_ package: URL) -> (size: Int64, mtime: Int64) {
        let fm = FileManager.default
        var totalSize: Int64 = 0
        var latestModification: TimeInterval = 0
        var isDirectory: ObjCBool = false
        if fm.fileExists(atPath: package.path, isDirectory: &isDirectory), isDirectory.boolValue {
            if let enumerator = fm.enumerator(
                at: package,
                includingPropertiesForKeys: [.isRegularFileKey, .fileSizeKey, .contentModificationDateKey],
                options: []
            ) {
                for case let fileURL as URL in enumerator {
                    guard let values = try? fileURL.resourceValues(
                        forKeys: [.isRegularFileKey, .fileSizeKey, .contentModificationDateKey]
                    ), values.isRegularFile == true else { continue }
                    totalSize += Int64(values.fileSize ?? 0)
                    if let date = values.contentModificationDate {
                        latestModification = max(latestModification, date.timeIntervalSince1970)
                    }
                }
            }
            if let attributes = try? fm.attributesOfItem(atPath: package.path),
               let date = attributes[.modificationDate] as? Date {
                latestModification = max(latestModification, date.timeIntervalSince1970)
            }
        } else if let values = try? package.resourceValues(forKeys: [.fileSizeKey, .contentModificationDateKey]) {
            totalSize = Int64(values.fileSize ?? 0)
            latestModification = values.contentModificationDate?.timeIntervalSince1970 ?? 0
        }
        let mtimeMicros = Int64((latestModification * 1_000_000).rounded())
        return (totalSize, mtimeMicros)
    }

    private static func pruneStaleCompiledModels(in cacheDirectory: URL, stem: String, keeping keep: URL) {
        let fm = FileManager.default
        let prefix = "\(stem)-"
        let suffix = ".mlmodelc"
        guard let contents = try? fm.contentsOfDirectory(at: cacheDirectory, includingPropertiesForKeys: nil) else {
            return
        }
        let keepPath = keep.standardizedFileURL.path
        for url in contents where url.pathExtension == "mlmodelc" {
            let fileName = url.lastPathComponent
            guard fileName.hasPrefix(prefix), fileName.hasSuffix(suffix),
                  url.standardizedFileURL.path != keepPath else { continue }
            let remainder = String(fileName.dropFirst(prefix.count).dropLast(suffix.count))
            let components = remainder.split(separator: "-", omittingEmptySubsequences: false)
            guard components.count == 2,
                  components.allSatisfy({ !$0.isEmpty && $0.allSatisfy(\.isNumber) }) else { continue }
            try? fm.removeItem(at: url)
        }
    }
}
