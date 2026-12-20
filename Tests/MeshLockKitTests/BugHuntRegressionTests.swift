import CoreML
import Foundation
import Metal
import simd
import XCTest
@testable import MeshLockKit

final class BugHuntRegressionTests: XCTestCase {
    // MARK: - BH-02: hintSensorUV normalization

    func testValidHintSensorUVRejectsInvalidHints() {
        XCTAssertNil(DINOv2CadDetector.validHintSensorUV(nil))
        let invalid: [SIMD2<Float>] = [
            SIMD2<Float>(.nan, 0.5),
            SIMD2<Float>(0.5, .nan),
            SIMD2<Float>(.infinity, 0.5),
            SIMD2<Float>(0.5, -.infinity),
            SIMD2<Float>(-0.001, 0.5),
            SIMD2<Float>(0.5, -0.001),
            SIMD2<Float>(1.001, 0.5),
            SIMD2<Float>(0.5, 1.001),
        ]
        for hint in invalid {
            XCTAssertNil(DINOv2CadDetector.validHintSensorUV(hint), "Expected invalid hint \(hint)")
        }
    }

    func testValidHintSensorUVPreservesInRangeHints() {
        let valid: [SIMD2<Float>] = [
            SIMD2<Float>(0, 0),
            SIMD2<Float>(0.25, 0.75),
            SIMD2<Float>(1, 1),
        ]
        for hint in valid {
            XCTAssertEqual(DINOv2CadDetector.validHintSensorUV(hint), hint)
        }
    }

    // MARK: - BH-10: PoseMath.applyRefineDelta NaN/Inf guard

    func testApplyRefineDeltaRejectsNonFiniteDeltasAndPose() {
        let pose = simd_float4x4(columns: (
            SIMD4<Float>(1, 0, 0, 0),
            SIMD4<Float>(0, 1, 0, 0),
            SIMD4<Float>(0, 0, 1, 0),
            SIMD4<Float>(0.1, -0.2, 0.6, 1)
        ))
        func assertUnchanged(_ out: simd_float4x4, file: StaticString = #filePath, line: UInt = #line) {
            for c in 0..<4 {
                for r in 0..<4 {
                    XCTAssertEqual(out[c][r], pose[c][r], accuracy: 0, file: file, line: line)
                }
            }
        }

        let badDeltas: [(SIMD3<Float>, SIMD3<Float>)] = [
            (SIMD3<Float>(.nan, 0, 0), .zero),
            (SIMD3<Float>(0, .infinity, 0), .zero),
            (SIMD3<Float>(0, 0, -.infinity), .zero),
            (.zero, SIMD3<Float>(.nan, 0, 0)),
            (.zero, SIMD3<Float>(0, .infinity, 0)),
            (.zero, SIMD3<Float>(0, 0, -.infinity)),
        ]
        for (trans, rot) in badDeltas {
            let out = PoseMath.applyRefineDelta(
                poseCentered: pose, transOut: trans, rotOut: rot, meshDiameter: 0.2
            )
            assertUnchanged(out)
        }

        var nanPose = pose
        nanPose.columns.1.y = .nan
        let out = PoseMath.applyRefineDelta(
            poseCentered: nanPose, transOut: .zero, rotOut: .zero, meshDiameter: 0.2
        )
        XCTAssertTrue(out.columns.1.y.isNaN)

        let outBadDiameter = PoseMath.applyRefineDelta(
            poseCentered: pose, transOut: .zero, rotOut: .zero, meshDiameter: .nan
        )
        assertUnchanged(outBadDiameter)

        let valid = PoseMath.applyRefineDelta(
            poseCentered: pose,
            transOut: SIMD3<Float>(0.5, 0, 0),
            rotOut: .zero,
            meshDiameter: 0.2
        )
        XCTAssertEqual(valid.columns.3.x, 0.1 + 0.05, accuracy: 1e-5)
    }

    // MARK: - BH-09/BH-12: edge sample capacity clamping

    func testLoadEdgeSamplesClampsToSampleCapacity() throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal unavailable")
        }
        let renderer = try MetalCropRenderer(device: device, size: 160, maxBatch: 1)
        let capacity = SilhouetteEdgePolish.sampleCapacity
        let overflow = (0..<(capacity + 257)).map { i in
            EdgeSample(
                position: SIMD4<Float>(Float(i), 1, 2, 3),
                normal: SIMD4<Float>(0, 1, 0, 0)
            )
        }
        renderer.loadEdgeSamples(overflow)
        let count = renderer.edgeSampleCountBuffer.contents()
            .assumingMemoryBound(to: UInt32.self).pointee
        XCTAssertEqual(Int(count), capacity)
        let ptr = renderer.edgeSampleBuffer.contents()
            .assumingMemoryBound(to: EdgeSample.self)
        XCTAssertEqual(ptr[0].position.x, 0)
        XCTAssertEqual(ptr[capacity - 1].position.x, Float(capacity - 1))

        let fewer = Array(overflow.prefix(32))
        renderer.loadEdgeSamples(fewer)
        let updatedCount = renderer.edgeSampleCountBuffer.contents()
            .assumingMemoryBound(to: UInt32.self).pointee
        XCTAssertEqual(Int(updatedCount), 32)
    }

    // MARK: - BH-05: compiled model cache fingerprint

    private func makeModelPackage(
        at root: URL,
        manifest: String,
        weightData: Data,
        modificationDate: Date
    ) throws -> URL {
        let fm = FileManager.default
        let package = root.appendingPathComponent("Model.mlpackage", isDirectory: true)
        let dataDir = package.appendingPathComponent("Data/com.apple.CoreML", isDirectory: true)
        try fm.createDirectory(at: dataDir, withIntermediateDirectories: true)
        let manifestURL = package.appendingPathComponent("Manifest.json")
        let weightURL = dataDir.appendingPathComponent("model.mlmodel")
        try manifest.write(to: manifestURL, atomically: true, encoding: .utf8)
        try weightData.write(to: weightURL)
        for url in [package, dataDir, manifestURL, weightURL] {
            try fm.setAttributes([.modificationDate: modificationDate], ofItemAtPath: url.path)
        }
        return package
    }

    func testCoreMLModelLocatorFingerprintDistinguishesDistinctPaths() throws {
        let fm = FileManager.default
        let base = fm.temporaryDirectory.appendingPathComponent(
            "MeshLockFingerprintTests-\(UUID().uuidString)",
            isDirectory: true
        )
        try fm.createDirectory(at: base, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: base) }

        let date = Date(timeIntervalSince1970: 1_700_000_000)
        let manifest = "{\"fileFormatVersion\":\"1.0.0\"}"
        let weights = Data("identical-weight-bytes".utf8)
        let packageA = try makeModelPackage(
            at: base.appendingPathComponent("A", isDirectory: true),
            manifest: manifest,
            weightData: weights,
            modificationDate: date
        )
        let packageB = try makeModelPackage(
            at: base.appendingPathComponent("B", isDirectory: true),
            manifest: manifest,
            weightData: weights,
            modificationDate: date
        )
        let fingerprintA = CoreMLModelLocator.packageFingerprint(packageA)
        let fingerprintB = CoreMLModelLocator.packageFingerprint(packageB)
        XCTAssertEqual(fingerprintA.count, 64)
        XCTAssertNotEqual(fingerprintA, fingerprintB)

        let changedManifest = "{\"fileFormatVersion\":\"1.0.0\",\"rev\":2}"
        let packageC = try makeModelPackage(
            at: base.appendingPathComponent("C", isDirectory: true),
            manifest: changedManifest,
            weightData: weights,
            modificationDate: date
        )
        XCTAssertNotEqual(CoreMLModelLocator.packageFingerprint(packageC), fingerprintA)
    }
}
