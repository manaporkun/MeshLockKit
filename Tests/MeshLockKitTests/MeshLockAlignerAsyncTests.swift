import CoreVideo
import Metal
import simd
import XCTest
@testable import MeshLockKit

final class MeshLockAlignerAsyncTests: XCTestCase {
    private func dummyFrame() -> RGBDInputFrame {
        var rgb: CVPixelBuffer?
        var depth: CVPixelBuffer?
        CVPixelBufferCreate(nil, 4, 4, kCVPixelFormatType_420YpCbCr8BiPlanarFullRange, nil, &rgb)
        CVPixelBufferCreate(nil, 4, 4, kCVPixelFormatType_DepthFloat32, nil, &depth)
        return RGBDInputFrame(
            rgbBuffer: rgb!,
            depthBuffer: depth!,
            intrinsics: simd_float3x3(diagonal: SIMD3<Float>(1, 1, 1)),
            gravityUpInCvCam: SIMD3<Float>(0, -1, 0),
            rotation90CW: 0,
            timestamp: 0
        )
    }

    private func positionedFrame(offsetX: Float = 0) -> PositionedRGBDFrame {
        var pose = matrix_identity_float4x4
        pose.columns.3 = SIMD4<Float>(offsetX, 0, 0, 1)
        return PositionedRGBDFrame(
            frame: dummyFrame(),
            arkitWorldFromCam: pose,
            timestamp: 0
        )
    }

    private func cancellationErrorForPrestartedTask(
        _ operation: @escaping @Sendable () async throws -> Void
    ) async -> Error? {
        let task = Task { () -> Error? in
            while !Task.isCancelled { await Task.yield() }
            do {
                try await operation()
                return nil
            } catch {
                return error
            }
        }
        task.cancel()
        return await task.value
    }

    func testCancelledTaskThrowsCancellationErrorBeforeWorkForAsyncWrappers() async throws {
        guard MTLCreateSystemDefaultDevice() != nil else {
            throw XCTSkip("Metal device unavailable on this system")
        }
        let aligner = try MeshLockAligner()
        let frame = dummyFrame()
        let seed = matrix_identity_float4x4
        let positioned = positionedFrame(offsetX: 0.05)

        let alignError = await cancellationErrorForPrestartedTask {
            _ = try await aligner.align(frame: frame, progress: { _ in })
        }
        XCTAssertTrue(alignError is CancellationError, "align error: \(String(describing: alignError))")

        let multiViewError = await cancellationErrorForPrestartedTask {
            _ = try await aligner.alignMultiView(frames: [positioned], progress: { _ in })
        }
        XCTAssertTrue(multiViewError is CancellationError, "alignMultiView error: \(String(describing: multiViewError))")

        let presenceError = await cancellationErrorForPrestartedTask {
            _ = try await aligner.quickPresenceCheck(frame: frame)
        }
        XCTAssertTrue(presenceError is CancellationError, "quickPresenceCheck error: \(String(describing: presenceError))")

        let trackError = await cancellationErrorForPrestartedTask {
            _ = try await aligner.trackOne(frame: frame, seedCvCamFromCAD: seed)
        }
        XCTAssertTrue(trackError is CancellationError, "trackOne error: \(String(describing: trackError))")

        let hybridError = await cancellationErrorForPrestartedTask {
            _ = try await aligner.trackHybrid(frame: frame, seedCvCamFromCAD: seed)
        }
        XCTAssertTrue(hybridError is CancellationError, "trackHybrid error: \(String(describing: hybridError))")

        let recoverError = await cancellationErrorForPrestartedTask {
            _ = try await aligner.recoverLocal(frame: frame, lastCvCamFromCAD: seed)
        }
        XCTAssertTrue(recoverError is CancellationError, "recoverLocal error: \(String(describing: recoverError))")
    }

    func testSyncCancellationCheckpointsThrowAndReleasePipelineLock() throws {
        guard MTLCreateSystemDefaultDevice() != nil else {
            throw XCTSkip("Metal device unavailable on this system")
        }
        let aligner = try MeshLockAligner()
        let frame = dummyFrame()
        let positioned = positionedFrame(offsetX: 0.05)
        let seed = matrix_identity_float4x4

        XCTAssertThrowsError(try aligner.align(frame: frame, shouldCancel: { true })) { error in
            XCTAssertTrue(error is CancellationError)
        }
        // The recursive pipeline lock must be released after cancellation.
        XCTAssertThrowsError(try aligner.align(frame: frame)) { error in
            XCTAssertEqual(error as? MeshLockError, .noActiveMesh)
        }

        XCTAssertThrowsError(try aligner.alignMultiView(
            frames: [positioned], shouldCancel: { true }
        )) { error in
            XCTAssertTrue(error is CancellationError)
        }
        XCTAssertThrowsError(try aligner.alignMultiView(frames: [positioned])) { error in
            XCTAssertEqual(error as? MeshLockError, .noActiveMesh)
        }

        XCTAssertThrowsError(try aligner.trackOne(
            frame: frame, seedCvCamFromCAD: seed, shouldCancel: { true }
        )) { error in
            XCTAssertTrue(error is CancellationError)
        }
        XCTAssertThrowsError(try aligner.trackOne(
            frame: frame, seedCvCamFromCAD: seed
        )) { error in
            XCTAssertEqual(error as? MeshLockError, .noActiveMesh)
        }

        XCTAssertThrowsError(try aligner.trackHybrid(
            frame: frame, seedCvCamFromCAD: seed, shouldCancel: { true }
        )) { error in
            XCTAssertTrue(error is CancellationError)
        }
        XCTAssertThrowsError(try aligner.trackHybrid(
            frame: frame, seedCvCamFromCAD: seed
        )) { error in
            XCTAssertEqual(error as? MeshLockError, .noActiveMesh)
        }

        XCTAssertThrowsError(try aligner.recoverLocal(
            frame: frame, lastCvCamFromCAD: seed, shouldCancel: { true }
        )) { error in
            XCTAssertTrue(error is CancellationError)
        }
        XCTAssertThrowsError(try aligner.recoverLocal(
            frame: frame, lastCvCamFromCAD: seed
        )) { error in
            XCTAssertEqual(error as? MeshLockError, .noActiveMesh)
        }

        XCTAssertThrowsError(try aligner.quickPresenceCheck(
            frame: frame, shouldCancel: { true }
        )) { error in
            XCTAssertTrue(error is CancellationError)
        }
        XCTAssertThrowsError(try aligner.quickPresenceCheck(frame: frame)) { error in
            XCTAssertEqual(error as? MeshLockError, .noActiveMesh)
        }
    }

    func testAsyncWrappersPropagateTypedErrorsOffCallerActor() async throws {
        guard MTLCreateSystemDefaultDevice() != nil else {
            throw XCTSkip("Metal device unavailable on this system")
        }
        let emptyDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("meshlock-async-no-models-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: emptyDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: emptyDir) }

        let aligner = try MeshLockAligner(configuration: MeshLockConfig(coreMLDirectory: emptyDir))
        let frame = dummyFrame()
        let seed = matrix_identity_float4x4

        do {
            _ = try await aligner.align(frame: frame)
            XCTFail("Expected noActiveMesh")
        } catch let error as MeshLockError {
            XCTAssertEqual(error, .noActiveMesh)
        }

        do {
            _ = try await aligner.quickPresenceCheck(frame: frame)
            XCTFail("Expected noActiveMesh")
        } catch let error as MeshLockError {
            XCTAssertEqual(error, .noActiveMesh)
        }

        do {
            _ = try await aligner.trackHybrid(frame: frame, seedCvCamFromCAD: seed)
            XCTFail("Expected noActiveMesh")
        } catch let error as MeshLockError {
            XCTAssertEqual(error, .noActiveMesh)
        }

        do {
            _ = try await aligner.recoverLocal(frame: frame, lastCvCamFromCAD: seed)
            XCTFail("Expected noActiveMesh")
        } catch let error as MeshLockError {
            XCTAssertEqual(error, .noActiveMesh)
        }

        do {
            _ = try await aligner.alignMultiView(frames: [])
            XCTFail("Expected invalidInput")
        } catch let error as MeshLockError {
            XCTAssertEqual(
                error,
                .invalidInput("alignMultiView requires at least one positioned frame")
            )
        }

        let verts: [SIMD3<Float>] = [
            SIMD3(-0.05, -0.05, 0.0), SIMD3(0.05, -0.05, 0.0),
            SIMD3(0.05, 0.05, 0.0), SIMD3(-0.05, 0.05, 0.0),
            SIMD3(-0.05, -0.05, 0.10), SIMD3(0.05, -0.05, 0.10),
            SIMD3(0.05, 0.05, 0.10), SIMD3(-0.05, 0.05, 0.10),
        ]
        let mesh = try aligner.makePreparedMesh(
            vertices: verts,
            normals: verts.map { simd_normalize($0 - SIMD3<Float>(0, 0, 0.05)) },
            colors: [SIMD3<Float>](repeating: SIMD3<Float>(0.8, 0.8, 0.8), count: verts.count),
            indices: [
                0, 1, 2, 0, 2, 3, 4, 6, 5, 4, 7, 6,
                0, 4, 5, 0, 5, 1, 1, 5, 6, 1, 6, 2,
                2, 6, 7, 2, 7, 3, 3, 7, 4, 3, 4, 0,
            ]
        )
        do {
            try await aligner.loadPreparedMesh(mesh)
            XCTFail("Expected missing CoreML error")
        } catch let error as MeshLockError {
            guard case .coreMLModelMissing = error else {
                return XCTFail("Unexpected MeshLockError \(error)")
            }
        }
        // Lock and async queue remain usable after an error.
        XCTAssertThrowsError(try aligner.exportActiveTemplateBank()) { error in
            XCTAssertEqual(error as? MeshLockError, .noActiveMesh)
        }
    }

    func testMultiViewReadinessTracksBaselineAndOrbitProgress() {
        let config = MultiViewAlignmentConfig(minBaselineMeters: 0.04, minOrbitDegrees: 5.0, maxViews: 3)
        let reference = positionedFrame(offsetX: 0)
        let single = config.readiness(for: [reference])
        XCTAssertEqual(single.frameCount, 1)
        XCTAssertEqual(single.supportingViewsAvailable, 0)
        XCTAssertFalse(single.isReady)
        XCTAssertEqual(single.baselineProgress, 0, accuracy: 1e-6)

        let halfBaseline = positionedFrame(offsetX: 0.02)
        let partial = config.readiness(for: [halfBaseline, reference])
        XCTAssertEqual(partial.bestBaselineMeters, 0.02, accuracy: 1e-5)
        XCTAssertEqual(partial.baselineProgress, 0.5, accuracy: 1e-5)
        XCTAssertFalse(partial.isReady)

        let enoughBaseline = positionedFrame(offsetX: 0.06)
        let ready = config.readiness(for: [enoughBaseline, reference])
        XCTAssertEqual(ready.bestBaselineMeters, 0.06, accuracy: 1e-5)
        XCTAssertEqual(ready.baselineProgress, 1.0, accuracy: 1e-5)
        XCTAssertEqual(ready.supportingViewsAvailable, 1)
        XCTAssertTrue(ready.isReady)

        // Orbit progress uses camera rotation around the reference.
        var rotated = matrix_identity_float4x4
        rotated.columns.0 = SIMD4<Float>(cos(3.0 * .pi / 180), 0, -sin(3.0 * .pi / 180), 0)
        rotated.columns.2 = SIMD4<Float>(sin(3.0 * .pi / 180), 0, cos(3.0 * .pi / 180), 0)
        let orbitFrame = PositionedRGBDFrame(
            frame: dummyFrame(), arkitWorldFromCam: rotated, timestamp: 0
        )
        let orbitProgress = config.readiness(for: [orbitFrame, reference])
        XCTAssertEqual(orbitProgress.bestOrbitDegrees, 3.0, accuracy: 0.2)
        XCTAssertEqual(orbitProgress.orbitProgress, 0.6, accuracy: 0.05)
        // Pure in-place rotation without baseline does not qualify as parallax.
        XCTAssertFalse(orbitProgress.isReady)
    }
}
