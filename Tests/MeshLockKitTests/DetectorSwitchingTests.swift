import Metal
import simd
import XCTest
@testable import MeshLockKit

final class DetectorSwitchingTests: XCTestCase {
    private func makeAligner(coreMLDirectory: URL? = nil) throws -> MeshLockAligner {
        guard MTLCreateSystemDefaultDevice() != nil else {
            throw XCTSkip("Metal device unavailable on this system")
        }
        return try MeshLockAligner(
            configuration: MeshLockConfig(
                coreMLDirectory: coreMLDirectory,
                preset: .pro
            )
        )
    }

    private func loadTestMesh(on aligner: MeshLockAligner) throws {
        if let path = ProcessInfo.processInfo.environment["MESHLOCK_TEST_CAD"],
           FileManager.default.fileExists(atPath: path) {
            _ = try aligner.loadCAD(from: URL(fileURLWithPath: path), unitMode: .auto, upAxisMode: .auto)
            return
        }
        // Fallback: synthetic 100 mm metric Z-up cube via makePreparedMesh.
        let lo = SIMD3<Float>(-0.05, -0.05, 0.0)
        let hi = SIMD3<Float>(0.05, 0.05, 0.10)
        let verts: [SIMD3<Float>] = [
            SIMD3(lo.x, lo.y, lo.z), SIMD3(hi.x, lo.y, lo.z), SIMD3(hi.x, hi.y, lo.z), SIMD3(lo.x, hi.y, lo.z),
            SIMD3(lo.x, lo.y, hi.z), SIMD3(hi.x, lo.y, hi.z), SIMD3(hi.x, hi.y, hi.z), SIMD3(lo.x, hi.y, hi.z),
        ]
        let normals = verts.map { simd_normalize($0 - SIMD3<Float>(0, 0, 0.05)) }
        let colors = [SIMD3<Float>](repeating: SIMD3<Float>(0.85, 0.86, 0.88), count: verts.count)
        let indices: [UInt32] = [
            0, 1, 2, 0, 2, 3, 4, 6, 5, 4, 7, 6,
            0, 4, 5, 0, 5, 1, 1, 5, 6, 1, 6, 2,
            2, 6, 7, 2, 7, 3, 3, 7, 4, 3, 4, 0,
        ]
        let mesh = try aligner.makePreparedMesh(vertices: verts, normals: normals, colors: colors, indices: indices)
        try aligner.loadPreparedMesh(mesh)
    }

    private func stagedCoreMLDirectory() throws -> URL {
        guard let path = ProcessInfo.processInfo.environment["MESHLOCK_TEST_COREML_DIR"],
              FileManager.default.fileExists(atPath: path) else {
            throw XCTSkip("Optional staged CoreML directory not set via MESHLOCK_TEST_COREML_DIR")
        }
        return URL(fileURLWithPath: path, isDirectory: true)
    }

    func testConfigDetectorModelNameDefaultsToDINOv2Small() {
        let defaultConfig = MeshLockConfig()
        XCTAssertEqual(defaultConfig.detectorModelName, "DINOv2Small")

        // Existing labeled call sites remain source-compatible and keep the default.
        let legacyCallSite = MeshLockConfig(
            coreMLDirectory: nil,
            preset: .balanced,
            minimumDetectionScore: 0.31,
            escalateOnMarginalFit: false,
            fastPoseCulling: .depthAndRGB,
            optimizeFastFallback: false,
            logger: nil
        )
        XCTAssertEqual(legacyCallSite.detectorModelName, "DINOv2Small")
        XCTAssertEqual(legacyCallSite.minimumDetectionScore, 0.31)
        XCTAssertEqual(legacyCallSite.fastPoseCulling, .depthAndRGB)

        var custom = MeshLockConfig(preset: .lite, detectorModelName: "DINOv3Base")
        XCTAssertEqual(custom.detectorModelName, "DINOv3Base")
        custom.detectorModelName = "DINOv3Small"
        XCTAssertEqual(custom.detectorModelName, "DINOv3Small")
    }

    func testSwitchDetectorBeforeLoadRecordsConfiguration() throws {
        let aligner = try makeAligner()
        XCTAssertEqual(aligner.activeDetectorName, "DINOv2Small")
        XCTAssertNil(aligner.activeDetectorDescriptorDim)
        XCTAssertNil(aligner.activeDetectorMinimumScore)
        XCTAssertNil(aligner.activeDetectorAdapter)

        try aligner.switchDetector(named: "DINOv3Base")
        XCTAssertEqual(aligner.configuration.detectorModelName, "DINOv3Base")
        XCTAssertEqual(aligner.activeDetectorName, "DINOv3Base")
        XCTAssertNil(aligner.activeDetectorDescriptorDim)

        try aligner.switchDetector(named: "DINOv2Small_stock")
        XCTAssertEqual(aligner.configuration.detectorModelName, "DINOv2Small_stock")
        XCTAssertEqual(aligner.activeDetectorName, "DINOv2Small_stock")
    }

    func testSwitchDetectorRejectsEmptyName() throws {
        let aligner = try makeAligner()
        XCTAssertThrowsError(try aligner.switchDetector(named: "   ")) { error in
            let nsError = error as NSError
            XCTAssertEqual(nsError.domain, "MeshLockAligner")
            XCTAssertTrue(nsError.localizedDescription.contains("cannot be empty"))
        }
        XCTAssertEqual(aligner.activeDetectorName, "DINOv2Small")
    }

    func testSwitchDetectorBeforeLoadPreservesNameDirectoryAndTemplates() throws {
        let initialDir = URL(fileURLWithPath: "/tmp/meshlock-initial-\(UUID().uuidString)", isDirectory: true)
        let requestedDir = URL(fileURLWithPath: "/tmp/meshlock-requested-\(UUID().uuidString)", isDirectory: true)
        let aligner = try makeAligner(coreMLDirectory: initialDir)
        XCTAssertEqual(aligner.activeDetectorDirectoryForTesting, initialDir)
        XCTAssertNil(aligner.pendingTemplateSourceForTesting)

        let templates = TemplateBankSource.autoGenerated(viewCount: 12, distanceScale: 1.3)
        try aligner.switchDetector(
            named: "DINOv3Base", in: requestedDir, templates: templates
        )
        XCTAssertEqual(aligner.configuration.detectorModelName, "DINOv3Base")
        XCTAssertEqual(aligner.activeDetectorName, "DINOv3Base")
        XCTAssertEqual(aligner.activeDetectorDirectoryForTesting, requestedDir)
        guard case let .autoGenerated(viewCount, distanceScale, _, _) = aligner.pendingTemplateSourceForTesting else {
            return XCTFail("Expected pending autoGenerated template source")
        }
        XCTAssertEqual(viewCount, 12)
        XCTAssertEqual(distanceScale, 1.3, accuracy: 1e-6)

        // A later switch with nil directory keeps the previously configured directory.
        try aligner.switchDetector(named: "DINOv3Small")
        XCTAssertEqual(aligner.configuration.detectorModelName, "DINOv3Small")
        XCTAssertEqual(aligner.activeDetectorDirectoryForTesting, requestedDir)
        // template argument omitted -> pending template source is preserved.
        guard case .autoGenerated = aligner.pendingTemplateSourceForTesting else {
            return XCTFail("Expected pending template source to be preserved")
        }
    }

    func testSwitchDetectorRollbackRestoresPreviousCustomDirectoryIfModelsPresent() throws {
        let coreMLDir = try stagedCoreMLDirectory()
        let bogusConfigDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("meshlock-bogus-config-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: bogusConfigDir) }

        // Initial configuration directory is bogus; switchDetector before load points the
        // active detector directory at the real staged CoreML directory A.
        let aligner = try makeAligner(coreMLDirectory: bogusConfigDir)
        try aligner.switchDetector(named: "DINOv2Small", in: coreMLDir)
        XCTAssertEqual(aligner.activeDetectorDirectoryForTesting, coreMLDir)

        try loadTestMesh(on: aligner)
        XCTAssertEqual(aligner.activeDetectorName, "DINOv2Small")
        XCTAssertEqual(aligner.activeDetectorDescriptorDim, 384)

        // Switching to bogus directory B / missing model must fail and roll back from
        // previous custom directory A (NOT configuration.coreMLDirectory = bogusConfigDir).
        let bogusB = FileManager.default.temporaryDirectory
            .appendingPathComponent("meshlock-missing-detector-dir-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: bogusB) }
        XCTAssertThrowsError(try aligner.switchDetector(named: "MissingDetector", in: bogusB)) { error in
            let nsError = error as NSError
            XCTAssertEqual(nsError.domain, "MeshLockAligner")
            XCTAssertTrue(nsError.localizedDescription.contains("MissingDetector"))
            XCTAssertFalse(nsError.localizedDescription.contains("rollback to DINOv2Small also failed"))
        }
        XCTAssertEqual(aligner.activeDetectorName, "DINOv2Small")
        XCTAssertEqual(aligner.configuration.detectorModelName, "DINOv2Small")
        XCTAssertEqual(aligner.activeDetectorDescriptorDim, 384)
        XCTAssertEqual(aligner.activeDetectorDirectoryForTesting, coreMLDir)
    }

    func testSwitchDetectorRejectsNonexistentModelAndKeepsPriorState() throws {
        let coreMLDir = try stagedCoreMLDirectory()
        let aligner = try makeAligner(coreMLDirectory: coreMLDir)
        try loadTestMesh(on: aligner)
        XCTAssertEqual(aligner.activeDetectorName, "DINOv2Small")
        XCTAssertEqual(aligner.activeDetectorDescriptorDim, 384)

        XCTAssertThrowsError(try aligner.switchDetector(named: "DefinitelyMissingDetector")) { error in
            let nsError = error as NSError
            XCTAssertEqual(nsError.domain, "MeshLockAligner")
            XCTAssertTrue(nsError.localizedDescription.contains("DefinitelyMissingDetector"))
        }
        // The failed load restores the previous detector/configuration cleanly.
        XCTAssertEqual(aligner.activeDetectorName, "DINOv2Small")
        XCTAssertEqual(aligner.configuration.detectorModelName, "DINOv2Small")
        XCTAssertEqual(aligner.activeDetectorDescriptorDim, 384)
    }

    func testLiveDetectorSwitchingAcrossStagedBundlesIfPresent() throws {
        let coreMLDir = try stagedCoreMLDirectory()
        let aligner = try makeAligner(coreMLDirectory: coreMLDir)
        try loadTestMesh(on: aligner)

        let candidates: [(name: String, dim: Int)] = [
            ("DINOv2Small", 384),
            ("DINOv2Small_stock", 384),
            ("DINOv3Small", 384),
            ("DINOv3Base", 768),
            ("DINOv3ConvNextTiny", 768),
        ]
        let fm = FileManager.default
        let sequence = candidates.filter { item in
            ["mlmodelc", "mlpackage"].contains { ext in
                fm.fileExists(atPath: coreMLDir.appendingPathComponent("\(item.name).\(ext)").path)
            }
        }
        guard sequence.count >= 2 else {
            throw XCTSkip("Need at least 2 staged detector bundles in \(coreMLDir.path) to test live switching")
        }

        for (name, expectedDim) in sequence {
            let start = CFAbsoluteTimeGetCurrent()
            try aligner.switchDetector(named: name)
            let elapsedMs = (CFAbsoluteTimeGetCurrent() - start) * 1000.0
            print(String(
                format: "SWITCH_TIMING %@ dim=%d switch_ms=%.1f adapter=%@ min_score=%@",
                name,
                aligner.activeDetectorDescriptorDim ?? -1,
                elapsedMs,
                aligner.activeDetectorAdapter ?? "nil",
                aligner.activeDetectorMinimumScore.map { String(format: "%.3f", $0) } ?? "nil"
            ))
            XCTAssertEqual(aligner.activeDetectorName, name)
            XCTAssertEqual(aligner.activeDetectorDescriptorDim, expectedDim, "Unexpected descriptor dim for \(name)")
            XCTAssertEqual(aligner.configuration.detectorModelName, name)
        }

        // Switching back to the primary 384-d bundle must also work.
        let start = CFAbsoluteTimeGetCurrent()
        try aligner.switchDetector(named: "DINOv2Small")
        let elapsedMs = (CFAbsoluteTimeGetCurrent() - start) * 1000.0
        print(String(format: "SWITCH_TIMING DINOv2Small (back) dim=%d switch_ms=%.1f", aligner.activeDetectorDescriptorDim ?? -1, elapsedMs))
        XCTAssertEqual(aligner.activeDetectorDescriptorDim, 384)
        XCTAssertEqual(aligner.activeDetectorName, "DINOv2Small")
    }
}
