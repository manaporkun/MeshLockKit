import Foundation
import XCTest
@testable import MeshLockKit

private final class AtomicCounter: @unchecked Sendable {
    private let lock = NSLock()
    private var _value = 0
    var value: Int { lock.withLock { _value } }
    func increment() { lock.withLock { _value += 1 } }
}

final class MeshLockLoggerTests: XCTestCase {
    func testOffLevelEmitsNothingAndSkipsAutoclosure() {
        let sink = MeshLockLogSink(level: .off, emitToOSLog: false)
        var evaluated = false
        let callbackCount = AtomicCounter()
        sink.onEntry = { _ in callbackCount.increment() }

        func expensiveMessage() -> String {
            evaluated = true
            return "should never run"
        }

        sink.log(.error, category: .session, expensiveMessage())
        sink.log(.info, category: .register, expensiveMessage())
        sink.log(.debug, category: .track, expensiveMessage())

        XCTAssertFalse(sink.isEnabled)
        XCTAssertFalse(evaluated, "Message autoclosure must not evaluate when logging is .off")
        XCTAssertTrue(sink.entries.isEmpty)
        XCTAssertEqual(callbackCount.value, 0)
    }

    func testLevelFilteringRespectsThreshold() {
        let sink = MeshLockLogSink(level: .info, emitToOSLog: false)
        sink.log(.error, category: .sensor, "missing lidar")
        sink.log(.info, category: .handoff, "aligned", metrics: ["ms": 512.4, "fit": 6])
        sink.log(.debug, category: .track, "track frame", metrics: ["ms": 6.2])

        XCTAssertEqual(sink.entries.count, 2)
        XCTAssertEqual(sink.entries.map(\.level), [.error, .info])
        XCTAssertEqual(sink.entries[1].category, .handoff)
        XCTAssertTrue(sink.entries[1].formattedLine.contains("[INFO] [HANDOFF] aligned | fit=6 ms=512.400"))

        sink.level = .debug
        sink.log(.debug, category: .track, "track frame 2", metrics: ["ms": 5.8])
        XCTAssertEqual(sink.entries.count, 3)
        XCTAssertEqual(sink.entries.last?.level, .debug)
    }

    func testRingBufferCapsEntriesAndClearEmptiesBuffer() {
        let sink = MeshLockLogSink(level: .debug, emitToOSLog: false, maxEntries: 20)
        for i in 0..<45 {
            sink.log(.info, category: .detect, "event \(i)", metrics: ["idx": Double(i)])
        }

        XCTAssertEqual(sink.entries.count, 20)
        XCTAssertEqual(sink.entries.first?.message, "event 25")
        XCTAssertEqual(sink.entries.last?.message, "event 44")
        XCTAssertEqual(sink.exportPlainText().split(separator: "\n").count, 20)

        sink.clear()
        XCTAssertTrue(sink.entries.isEmpty)
    }

    func testFileLoggingWritesValidJSONLAndStopsOnDisable() throws {
        let tmpDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("meshlock-log-tests-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: tmpDir) }

        let sink = MeshLockLogSink(level: .debug, emitToOSLog: false)
        let logURL = try sink.enableFileLogging(in: tmpDir)
        XCTAssertEqual(sink.activeLogFileURL, logURL)

        sink.log(.info, category: .mesh, "loaded CAD", metrics: ["tris": 18420, "ms": 22.5])
        sink.log(.error, category: .register, "align failed", metrics: ["peak": 0.18])
        sink.disableFileLogging()
        XCTAssertNil(sink.activeLogFileURL)

        // Entries logged after disableFileLogging stay in memory only.
        sink.log(.info, category: .session, "memory only")
        XCTAssertEqual(sink.entries.count, 3)

        let raw = try String(contentsOf: logURL, encoding: .utf8)
        let lines = raw.split(separator: "\n").map(String.init)
        XCTAssertEqual(lines.count, 2)

        let decoder = JSONDecoder()
        let decoded = try lines.map { line -> MeshLockLogEntry in
            try decoder.decode(MeshLockLogEntry.self, from: Data(line.utf8))
        }
        XCTAssertEqual(decoded[0].category, .mesh)
        XCTAssertEqual(decoded[0].message, "loaded CAD")
        XCTAssertEqual(decoded[0].metrics["tris"], 18420)
        XCTAssertEqual(decoded[1].level, .error)
        XCTAssertEqual(decoded[1].category, .register)
    }

    func testConcurrentLoggingIsThreadSafe() {
        let sink = MeshLockLogSink(level: .debug, emitToOSLog: false, maxEntries: 200)
        let callbackCount = AtomicCounter()
        sink.onEntry = { _ in
            callbackCount.increment()
        }

        DispatchQueue.concurrentPerform(iterations: 120) { i in
            sink.log(.debug, category: .track, "worker \(i)", metrics: ["i": Double(i)])
            _ = sink.entries.last?.formattedLine
        }

        XCTAssertEqual(sink.entries.count, 120)
        XCTAssertEqual(callbackCount.value, 120)
    }

    func testLockQualityDiagnosticReasonsMatchHandoffGates() {
        let ready = LockQualityMetrics(
            scoreNetLogit: 12.0,
            dinoPeakScore: 0.48,
            visibleInlierFraction: 0.84,
            freeSpaceViolationFraction: 0.03,
            visibleEdgeScore: 0.38,
            validDepthFraction: 0.92,
            distanceMeters: 0.45,
            agreeingHypotheses: 6,
            burstAcceptedFrames: 3,
            burstTotalFrames: 3,
            burstMaxJitterMm: 1.4
        )
        XCTAssertEqual(ready.evaluateGrade(), .trackerReady)
        XCTAssertTrue(ready.diagnosticReasons.isEmpty)

        let multiFail = LockQualityMetrics(
            scoreNetLogit: -2.0,
            dinoPeakScore: 0.29,
            visibleInlierFraction: 0.41,
            freeSpaceViolationFraction: 0.39,
            visibleEdgeScore: 0.08,
            validDepthFraction: 0.11,
            distanceMeters: 0.50,
            agreeingHypotheses: 1,
            burstAcceptedFrames: 1,
            burstTotalFrames: 3,
            burstMaxJitterMm: 22.0
        )
        let reasons = multiFail.diagnosticReasons
        XCTAssertTrue(reasons.contains(where: { $0.hasPrefix("valid_depth ") }))
        XCTAssertTrue(reasons.contains(where: { $0.contains("(reject)") }))
        XCTAssertTrue(reasons.contains(where: { $0.hasPrefix("inlier ") }))
        XCTAssertTrue(reasons.contains(where: { $0.hasPrefix("edge ") }))
        XCTAssertTrue(reasons.contains("fit 1<3"))
        XCTAssertTrue(reasons.contains(where: { $0.hasPrefix("burst 1/3") }))
    }
}
