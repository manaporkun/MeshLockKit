import CoreML
import CryptoKit
import Foundation

/// Locates compiled CoreML models in a custom directory or `Bundle.main`.
enum CoreMLModelLocator {
    private static let cacheLock = NSLock()
    private static let cacheFolderName = "MeshLockCompiledModels"
    private static let pruneGraceInterval: TimeInterval = 24 * 60 * 60
    private static let maxRetainedRevisions = 4

    private struct ResolvedModel {
        let url: URL
        let package: URL?
        let isCachedCompiled: Bool
    }

    static func locate(named name: String, directory: URL?) -> URL? {
        resolve(named: name, directory: directory)?.url
    }

    /// Locate and load a model. Returns `nil` when no matching bundle is installed.
    /// If loading a cached compiled `.mlmodelc` fails, deletes the corrupt cache
    /// entry and recompiles it once from the source `.mlpackage`.
    static func loadModel(
        named name: String,
        in directory: URL?,
        configuration: MLModelConfiguration
    ) throws -> MLModel? {
        guard let resolved = resolve(named: name, directory: directory) else { return nil }
        do {
            return try MLModel(contentsOf: resolved.url, configuration: configuration)
        } catch {
            guard resolved.isCachedCompiled, let package = resolved.package else { throw error }
            removeCachedModel(at: resolved.url)
            guard let recompiled = compileCached(named: name, package: package) else { throw error }
            return try MLModel(contentsOf: recompiled, configuration: configuration)
        }
    }

    private static func resolve(named name: String, directory: URL?) -> ResolvedModel? {
        let fm = FileManager.default
        if let directory {
            let compiled = directory.appendingPathComponent(name).appendingPathExtension("mlmodelc")
            if fm.fileExists(atPath: compiled.path) {
                return ResolvedModel(url: compiled, package: nil, isCachedCompiled: false)
            }
            let package = directory.appendingPathComponent(name).appendingPathExtension("mlpackage")
            if fm.fileExists(atPath: package.path) {
                guard let url = compileCached(named: name, package: package) else { return nil }
                return ResolvedModel(url: url, package: package, isCachedCompiled: true)
            }
        }
        if let url = Bundle.main.url(forResource: name, withExtension: "mlmodelc") {
            return ResolvedModel(url: url, package: nil, isCachedCompiled: false)
        }
        if let url = Bundle.main.url(forResource: name, withExtension: "mlmodelc", subdirectory: "CoreML") {
            return ResolvedModel(url: url, package: nil, isCachedCompiled: false)
        }
        if let url = Bundle.main.url(forResource: name, withExtension: "mlpackage") {
            guard let compiled = compileCached(named: name, package: url) else { return nil }
            return ResolvedModel(url: compiled, package: url, isCachedCompiled: true)
        }
        if let url = Bundle.main.url(forResource: name, withExtension: "mlpackage", subdirectory: "CoreML") {
            guard let compiled = compileCached(named: name, package: url) else { return nil }
            return ResolvedModel(url: compiled, package: url, isCachedCompiled: true)
        }
        return nil
    }

    /// Compile an `.mlpackage` into a deterministic, reusable cache location instead of
    /// leaking a fresh `.mlmodelc` temp directory on every launch. The cache key includes
    /// a content/path fingerprint so two distinct bundles cannot collide.
    private static func compileCached(named name: String, package: URL) -> URL? {
        let fm = FileManager.default
        cacheLock.lock()
        defer { cacheLock.unlock() }

        guard let cacheDirectory = ensureCacheDirectory() else { return nil }
        let fingerprint = packageFingerprint(package)
        let destination = cacheDirectory.appendingPathComponent(
            "\(name)-\(fingerprint).mlmodelc",
            isDirectory: true
        )

        if fm.fileExists(atPath: destination.path) {
            if isValidCompiledModel(at: destination) {
                pruneStaleCompiledModels(in: cacheDirectory, stem: name, keeping: destination)
                return destination
            }
            try? fm.removeItem(at: destination)
        }

        guard let compiledTemp = try? MLModel.compileModel(at: package) else { return nil }
        do {
            try fm.moveItem(at: compiledTemp, to: destination)
            pruneStaleCompiledModels(in: cacheDirectory, stem: name, keeping: destination)
            return destination
        } catch {
            // A parallel process may have populated the deterministic destination first.
            if fm.fileExists(atPath: destination.path) {
                if isValidCompiledModel(at: destination) {
                    try? fm.removeItem(at: compiledTemp)
                    pruneStaleCompiledModels(in: cacheDirectory, stem: name, keeping: destination)
                    return destination
                }
                try? fm.removeItem(at: destination)
                if (try? fm.moveItem(at: compiledTemp, to: destination)) != nil {
                    pruneStaleCompiledModels(in: cacheDirectory, stem: name, keeping: destination)
                    return destination
                }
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

    private static func isValidCompiledModel(at url: URL) -> Bool {
        let fm = FileManager.default
        var isDirectory: ObjCBool = false
        guard fm.fileExists(atPath: url.path, isDirectory: &isDirectory), isDirectory.boolValue,
              let contents = try? fm.contentsOfDirectory(atPath: url.path) else {
            return false
        }
        return !contents.isEmpty
    }

    private static func removeCachedModel(at url: URL) {
        cacheLock.lock()
        defer { cacheLock.unlock() }
        try? FileManager.default.removeItem(at: url)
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

    /// SHA-256 over the canonical package path, every regular file's relative path,
    /// size and modification time, and the contents of any `Manifest.json`.
    static func packageFingerprint(_ package: URL) -> String {
        let fm = FileManager.default
        let canonicalRoot = package.standardizedFileURL.resolvingSymlinksInPath()
        var hasher = SHA256()

        func hash(_ string: String) {
            hasher.update(data: Data(string.utf8))
            hasher.update(data: Data([0]))
        }

        hash(canonicalRoot.path)

        struct Entry {
            let relativePath: String
            let size: Int64
            let mtimeMicros: Int64
            let manifestData: Data?
        }

        var entries: [Entry] = []
        var isDirectory: ObjCBool = false
        if fm.fileExists(atPath: canonicalRoot.path, isDirectory: &isDirectory), isDirectory.boolValue {
            let rootPath = canonicalRoot.path
            if let enumerator = fm.enumerator(
                at: canonicalRoot,
                includingPropertiesForKeys: [.isRegularFileKey, .fileSizeKey, .contentModificationDateKey],
                options: []
            ) {
                for case let fileURL as URL in enumerator {
                    guard let values = try? fileURL.resourceValues(
                        forKeys: [.isRegularFileKey, .fileSizeKey, .contentModificationDateKey]
                    ), values.isRegularFile == true else { continue }
                    let canonicalFile = fileURL.standardizedFileURL.resolvingSymlinksInPath()
                    var relative = canonicalFile.path
                    if relative.hasPrefix(rootPath + "/") {
                        relative = String(relative.dropFirst(rootPath.count + 1))
                    } else if relative.hasPrefix(rootPath) {
                        relative = String(relative.dropFirst(rootPath.count))
                    }
                    let size = Int64(values.fileSize ?? 0)
                    let mtimeMicros = Int64(
                        ((values.contentModificationDate?.timeIntervalSince1970 ?? 0) * 1_000_000).rounded()
                    )
                    let manifestData = fileURL.lastPathComponent == "Manifest.json"
                        ? try? Data(contentsOf: fileURL)
                        : nil
                    entries.append(Entry(
                        relativePath: relative,
                        size: size,
                        mtimeMicros: mtimeMicros,
                        manifestData: manifestData
                    ))
                }
            }
            if let attributes = try? fm.attributesOfItem(atPath: rootPath),
               let date = attributes[.modificationDate] as? Date {
                let mtimeMicros = Int64((date.timeIntervalSince1970 * 1_000_000).rounded())
                hash("root-mtime:\(mtimeMicros)")
            }
        } else if let values = try? canonicalRoot.resourceValues(
            forKeys: [.fileSizeKey, .contentModificationDateKey]
        ) {
            let size = Int64(values.fileSize ?? 0)
            let mtimeMicros = Int64(
                ((values.contentModificationDate?.timeIntervalSince1970 ?? 0) * 1_000_000).rounded()
            )
            entries.append(Entry(
                relativePath: canonicalRoot.lastPathComponent,
                size: size,
                mtimeMicros: mtimeMicros,
                manifestData: nil
            ))
        }

        entries.sort { $0.relativePath < $1.relativePath }
        for entry in entries {
            hash("\(entry.relativePath)|\(entry.size)|\(entry.mtimeMicros)")
            if let data = entry.manifestData {
                hash("manifest:\(data.count)")
                hasher.update(data: data)
                hasher.update(data: Data([0]))
            }
        }
        return hasher.finalize().map { String(format: "%02x", $0) }.joined()
    }

    private static func pruneStaleCompiledModels(in cacheDirectory: URL, stem: String, keeping keep: URL) {
        let fm = FileManager.default
        let prefix = "\(stem)-"
        guard let contents = try? fm.contentsOfDirectory(
            at: cacheDirectory,
            includingPropertiesForKeys: [.contentModificationDateKey],
            options: []
        ) else {
            return
        }
        let revisions = contents.filter { url in
            url.pathExtension == "mlmodelc" && url.lastPathComponent.hasPrefix(prefix)
        }
        guard revisions.count > maxRetainedRevisions else { return }
        let keepPath = keep.standardizedFileURL.path
        let cutoff = Date().addingTimeInterval(-pruneGraceInterval)
        for url in revisions where url.standardizedFileURL.path != keepPath {
            guard let values = try? url.resourceValues(forKeys: [.contentModificationDateKey]),
                  let modified = values.contentModificationDate,
                  modified < cutoff else { continue }
            try? fm.removeItem(at: url)
        }
    }
}
