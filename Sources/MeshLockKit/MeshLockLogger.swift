import Foundation
import OSLog

/// Verbosity level for optional `MeshLockKit` diagnostics.
public enum MeshLockLogLevel: Int, Comparable, Codable, CaseIterable, Identifiable, Sendable {
    case off = 0
    case error = 1
    case info = 2
    case debug = 3

    public var id: Int { rawValue }

    public var label: String {
        switch self {
        case .off: return "Off"
        case .error: return "Error"
        case .info: return "Info"
        case .debug: return "Debug"
        }
    }

    public static func < (lhs: MeshLockLogLevel, rhs: MeshLockLogLevel) -> Bool {
        lhs.rawValue < rhs.rawValue
    }
}

/// Functional subsystem tag for structured `MeshLockKit` logs.
public enum MeshLockLogCategory: String, Codable, CaseIterable, Sendable {
    case mesh
    case sensor
    case detect
    case register
    case handoff
    case track
    case session
}

/// Single structured diagnostic event emitted when optional logging is enabled.
public struct MeshLockLogEntry: Codable, Equatable, Identifiable, Sendable {
    public let id: UUID
    public let timestamp: TimeInterval
    public let level: MeshLockLogLevel
    public let category: MeshLockLogCategory
    public let message: String
    public let metrics: [String: Double]

    public init(
        id: UUID = UUID(),
        timestamp: TimeInterval = Date().timeIntervalSince1970,
        level: MeshLockLogLevel,
        category: MeshLockLogCategory,
        message: String,
        metrics: [String: Double] = [:]
    ) {
        self.id = id
        self.timestamp = timestamp
        self.level = level
        self.category = category
        self.message = message
        self.metrics = metrics
    }

    /// Concise single-line human-readable representation for on-device log inspection or plain-text export.
    public var formattedLine: String {
        let date = Date(timeIntervalSince1970: timestamp)
        let ts = Self.formatTime(date)
        let lvl = level.label.uppercased()
        let cat = category.rawValue.uppercased()
        if metrics.isEmpty {
            return "[\(ts)] [\(lvl)] [\(cat)] \(message)"
        }
        let kv = metrics.keys.sorted().map { k -> String in
            let v = metrics[k] ?? 0
            if abs(v.rounded() - v) < 1e-4 && abs(v) < 1e7 {
                return "\(k)=\(Int(v.rounded()))"
            }
            return String(format: "%@=%.3f", k, v)
        }.joined(separator: " ")
        return "[\(ts)] [\(lvl)] [\(cat)] \(message) | \(kv)"
    }

    private static let formatterLock = NSLock()
    private static let timeFormatter: DateFormatter = {
        let df = DateFormatter()
        df.locale = Locale(identifier: "en_US_POSIX")
        df.dateFormat = "HH:mm:ss.SSS"
        return df
    }()

    private static func formatTime(_ date: Date) -> String {
        formatterLock.withLock {
            timeFormatter.string(from: date)
        }
    }
}

/// Thread-safe, opt-in diagnostic sink for `MeshLockKit`.
///
/// Defaults to `.off` (zero formatting, zero disk I/O, zero allocations on the hot path).
/// Supports Apple `OSLog`, an in-memory bounded ring buffer, optional JSONL file persistence
/// (accessible via iOS Files / AirDrop), and a live observer closure.
public final class MeshLockLogSink: @unchecked Sendable {
    private let lock = NSLock()
    private var _level: MeshLockLogLevel
    private var _emitToOSLog: Bool
    private var _entries: [MeshLockLogEntry] = []
    private let maxEntries: Int
    private var fileHandle: FileHandle?
    private var _activeLogFileURL: URL?
    private var _onEntry: (@Sendable (MeshLockLogEntry) -> Void)?
    private let jsonEncoder: JSONEncoder = {
        let enc = JSONEncoder()
        enc.outputFormatting = [.sortedKeys]
        return enc
    }()
    private let osLoggers: [MeshLockLogCategory: Logger]

    public init(
        level: MeshLockLogLevel = .off,
        emitToOSLog: Bool = true,
        maxEntries: Int = 400
    ) {
        self._level = level
        self._emitToOSLog = emitToOSLog
        self.maxEntries = max(16, maxEntries)
        var map = [MeshLockLogCategory: Logger]()
        for cat in MeshLockLogCategory.allCases {
            map[cat] = Logger(subsystem: "com.meshlock.sdk", category: cat.rawValue)
        }
        self.osLoggers = map
    }

    deinit {
        try? fileHandle?.close()
    }

    /// Current minimum severity to record. Set to `.off` to silence all logging.
    public var level: MeshLockLogLevel {
        get { lock.withLock { _level } }
        set { lock.withLock { _level = newValue } }
    }

    public var isEnabled: Bool {
        level != .off
    }

    /// Forward recorded entries to Apple unified logging (`OSLog` / Console.app).
    public var emitToOSLog: Bool {
        get { lock.withLock { _emitToOSLog } }
        set { lock.withLock { _emitToOSLog = newValue } }
    }

    /// Active JSONL log file URL when file logging is enabled, otherwise `nil`.
    public var activeLogFileURL: URL? {
        lock.withLock { _activeLogFileURL }
    }

    /// Optional callback invoked on each accepted entry (called off the main queue).
    public var onEntry: (@Sendable (MeshLockLogEntry) -> Void)? {
        get { lock.withLock { _onEntry } }
        set { lock.withLock { _onEntry = newValue } }
    }

    /// Snapshot of buffered entries in chronological order.
    public var entries: [MeshLockLogEntry] {
        lock.withLock { _entries }
    }

    public func clear() {
        lock.withLock { _entries.removeAll(keepingCapacity: true) }
    }

    /// Start appending structured JSONL events to a new timestamped file in `directory`.
    @discardableResult
    public func enableFileLogging(in directory: URL) throws -> URL {
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let df = DateFormatter()
        df.locale = Locale(identifier: "en_US_POSIX")
        df.dateFormat = "yyyy-MM-dd_HH-mm-ss-SSS"
        let url = directory.appendingPathComponent("meshlock-\(df.string(from: Date())).jsonl")
        FileManager.default.createFile(atPath: url.path, contents: nil)
        let handle = try FileHandle(forWritingTo: url)
        lock.withLock {
            try? fileHandle?.close()
            fileHandle = handle
            _activeLogFileURL = url
        }
        return url
    }

    public func disableFileLogging() {
        lock.withLock {
            try? fileHandle?.close()
            fileHandle = nil
            _activeLogFileURL = nil
        }
    }

    /// Export all currently buffered entries as plain text.
    public func exportPlainText() -> String {
        entries.map(\.formattedLine).joined(separator: "\n")
    }

    /// Record a structured diagnostic event if `entryLevel <= level` and `level != .off`.
    public func log(
        _ entryLevel: MeshLockLogLevel,
        category: MeshLockLogCategory,
        _ message: @autoclosure () -> String,
        metrics: @autoclosure () -> [String: Double] = [:]
    ) {
        guard entryLevel != .off else { return }
        let currentLevel = lock.withLock { _level }
        guard currentLevel != .off, entryLevel <= currentLevel else { return }

        let entry = MeshLockLogEntry(
            level: entryLevel,
            category: category,
            message: message(),
            metrics: metrics()
        )

        let callback: (@Sendable (MeshLockLogEntry) -> Void)?
        let shouldOSLog: Bool
        lock.lock()
        _entries.append(entry)
        if _entries.count > maxEntries {
            _entries.removeFirst(_entries.count - maxEntries)
        }
        if let fh = fileHandle, let encoded = try? jsonEncoder.encode(entry) {
            var line = encoded
            line.append(0x0A)
            try? fh.write(contentsOf: line)
        }
        callback = _onEntry
        shouldOSLog = _emitToOSLog
        lock.unlock()

        if shouldOSLog, let osLog = osLoggers[category] {
            let text = entry.formattedLine
            switch entryLevel {
            case .error:
                osLog.error("\(text, privacy: .public)")
            case .info:
                osLog.info("\(text, privacy: .public)")
            case .debug:
                osLog.debug("\(text, privacy: .public)")
            case .off:
                break
            }
        }
        callback?(entry)
    }
}
