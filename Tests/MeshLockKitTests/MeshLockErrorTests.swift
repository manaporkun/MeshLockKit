import CoreVideo
import Metal
import simd
import XCTest
@testable import MeshLockKit

final class MeshLockErrorTests: XCTestCase {
    private func cubeMesh(on aligner: MeshLockAligner) throws -> CADTrackingMesh {
        let verts: [SIMD3<Float>] = [
            SIMD3(-0.05, -0.05, 0.0), SIMD3(0.05, -0.05, 0.0),
            SIMD3(0.05, 0.05, 0.0), SIMD3(-0.05, 0.05, 0.0),
            SIMD3(-0.05, -0.05, 0.10), SIMD3(0.05, -0.05, 0.10),
            SIMD3(0.05, 0.05, 0.10), SIMD3(-0.05, 0.05, 0.10),
        ]
        let normals = verts.map { simd_normalize($0 - SIMD3<Float>(0, 0, 0.05)) }
        let colors = [SIMD3<Float>](repeating: SIMD3<Float>(0.8, 0.8, 0.8), count: verts.count)
        let indices: [UInt32] = [
            0, 1, 2, 0, 2, 3, 4, 6, 5, 4, 7, 6,
            0, 4, 5, 0, 5, 1, 1, 5, 6, 1, 6, 2,
            2, 6, 7, 2, 7, 3, 3, 7, 4, 3, 4, 0,
        ]
        return try aligner.makePreparedMesh(
            vertices: verts, normals: normals, colors: colors, indices: indices
        )
    }

    func testAllCasesHaveDescriptionsUniqueCodesAndLegacyDomain() {
        let cases: [MeshLockError] = [
            .metalUnavailable,
            .noActiveMesh,
            .invalidPreparedMesh("reason"),
            .coreMLModelMissing("DINOv2Small"),
            .coreMLLoadFailed(model: "DINOv2Small", underlying: "bad weights"),
            .gpuUploadFailed("nil snapshot"),
            .invalidInput("bad argument"),
        ]
        var names = Set<String>()
        var codes = Set<Int>()
        for error in cases {
            let description = error.errorDescription ?? ""
            XCTAssertFalse(description.isEmpty)
            XCTAssertTrue(names.insert(error.codeName).inserted, "Duplicate codeName \(error.codeName)")
            let nsError = error as NSError
            XCTAssertEqual(nsError.domain, "MeshLockAligner")
            XCTAssertTrue(codes.insert(nsError.code).inserted, "Duplicate NSError code \(nsError.code)")
            XCTAssertEqual(nsError.localizedDescription, description)
            XCTAssertEqual(nsError.userInfo["MeshLockErrorCode"] as? String, error.codeName)
            XCTAssertEqual(error, error)
        }
    }

    func testNSErrorUserInfoCarriesStructuredDetails() {
        let missing = MeshLockError.coreMLModelMissing("FoundationPoseRefine") as NSError
        XCTAssertEqual(missing.domain, "MeshLockAligner")
        XCTAssertEqual(missing.code, 7)
        XCTAssertTrue(missing.localizedDescription.contains("FoundationPoseRefine"))
        XCTAssertEqual(missing.userInfo["MeshLockErrorDetail"] as? String, "FoundationPoseRefine")

        let loadFailed = MeshLockError.coreMLLoadFailed(model: "DINOv3Base", underlying: "corrupt") as NSError
        XCTAssertEqual(loadFailed.code, 4)
        XCTAssertEqual(loadFailed.userInfo["MeshLockErrorModel"] as? String, "DINOv3Base")
        XCTAssertEqual(loadFailed.userInfo["MeshLockErrorUnderlying"] as? String, "corrupt")
        XCTAssertEqual(loadFailed.localizedDescription, "CoreML model 'DINOv3Base' failed to load: corrupt")
    }

    func testAlignerThrowsTypedPreparedMeshErrorsWithLegacyDomain() throws {
        guard MTLCreateSystemDefaultDevice() != nil else {
            throw XCTSkip("Metal device unavailable on this system")
        }
        let aligner = try MeshLockAligner()
        XCTAssertThrowsError(try aligner.makePreparedMesh(
            vertices: [],
            normals: [],
            colors: [],
            indices: []
        )) { error in
            XCTAssertEqual(error as? MeshLockError, .invalidPreparedMesh("vertices must not be empty"))
            let nsError = error as NSError
            XCTAssertEqual(nsError.domain, "MeshLockAligner")
            XCTAssertTrue(nsError.localizedDescription.contains("vertices must not be empty"))
        }
        XCTAssertThrowsError(try aligner.makePreparedMesh(
            vertices: [SIMD3(0, 0, 0), SIMD3(1, 0, 0), SIMD3(0, 1, 0)],
            normals: [SIMD3(0, 0, 1)],
            colors: [SIMD3(1, 1, 1), SIMD3(1, 1, 1), SIMD3(1, 1, 1)],
            indices: [0, 1, 2]
        )) { error in
            guard case let .invalidPreparedMesh(reason)? = error as? MeshLockError else {
                return XCTFail("Expected invalidPreparedMesh, got \(error)")
            }
            XCTAssertTrue(reason.contains("normals count 1 does not match vertices count 3"))
            XCTAssertEqual((error as NSError).domain, "MeshLockAligner")
        }
        XCTAssertThrowsError(try aligner.makePreparedMesh(
            vertices: [SIMD3(0, 0, 0), SIMD3(1, 0, 0), SIMD3(0, 1, 0)],
            normals: Array(repeating: SIMD3(0, 0, 1), count: 3),
            colors: Array(repeating: SIMD3(1, 1, 1), count: 3),
            indices: [0, 1, 3]
        )) { error in
            guard case let .invalidPreparedMesh(reason)? = error as? MeshLockError else {
                return XCTFail("Expected invalidPreparedMesh, got \(error)")
            }
            XCTAssertTrue(reason.contains("index 3 is out of range"))
        }
    }

    func testAlignerThrowsTypedNoActiveMeshAndInvalidInput() throws {
        guard MTLCreateSystemDefaultDevice() != nil else {
            throw XCTSkip("Metal device unavailable on this system")
        }
        let aligner = try MeshLockAligner()
        XCTAssertThrowsError(try aligner.exportActiveTemplateBank()) { error in
            XCTAssertEqual(error as? MeshLockError, .noActiveMesh)
        }
        XCTAssertThrowsError(try aligner.setTemplateBank(.autoGenerated())) { error in
            XCTAssertEqual(error as? MeshLockError, .noActiveMesh)
        }
        XCTAssertThrowsError(try aligner.alignMultiView(frames: [])) { error in
            XCTAssertEqual(
                error as? MeshLockError,
                .invalidInput("alignMultiView requires at least one positioned frame")
            )
        }
        XCTAssertThrowsError(try aligner.switchDetector(named: "   ")) { error in
            XCTAssertEqual(error as? MeshLockError, .invalidInput("Detector model name cannot be empty"))
            let nsError = error as NSError
            XCTAssertEqual(nsError.domain, "MeshLockAligner")
            XCTAssertTrue(nsError.localizedDescription.contains("cannot be empty"))
        }
    }

    func testMissingCoreMLThrowsAttributedCoreMLModelMissingOnLoadPreparedMesh() throws {
        guard MTLCreateSystemDefaultDevice() != nil else {
            throw XCTSkip("Metal device unavailable on this system")
        }
        let emptyDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("meshlock-no-models-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: emptyDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: emptyDir) }

        let aligner = try MeshLockAligner(
            configuration: MeshLockConfig(coreMLDirectory: emptyDir)
        )
        let mesh = try cubeMesh(on: aligner)
        XCTAssertThrowsError(try aligner.loadPreparedMesh(mesh)) { error in
            guard case let .coreMLModelMissing(modelName)? = error as? MeshLockError else {
                return XCTFail("Expected MeshLockError.coreMLModelMissing, got \(error)")
            }
            XCTAssertTrue(
                modelName.contains("FoundationPose"),
                "Missing FoundationPose bundle should attribute FoundationPose, not detector name: \(modelName)"
            )
            XCTAssertEqual((error as NSError).domain, "MeshLockAligner")
        }
        // The pipeline lock must be released after the failure.
        XCTAssertThrowsError(try aligner.alignMultiView(frames: [])) { error in
            XCTAssertEqual(
                error as? MeshLockError,
                .invalidInput("alignMultiView requires at least one positioned frame")
            )
        }
    }
}
