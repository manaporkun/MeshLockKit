import Foundation
import Metal
import simd
import XCTest
@testable import MeshLockKit

final class OrientationSearchTests: XCTestCase {
    func testFastPoseCullingIsOptIn() {
        XCTAssertEqual(MeshLockConfig().fastPoseCulling, .disabled)
        XCTAssertEqual(MeshLockConfig(fastPoseCulling: .depthAndRGB).fastPoseCulling, .depthAndRGB)
        XCTAssertEqual(MeshLockConfig(fastPoseCulling: .guided).fastPoseCulling, .guided)
    }

    func testGuidedFastKeepsTwoBatchesAndFallsBackOnInsufficientEvidence() {
        let originals = (0..<64).map { i in
            var pose = matrix_identity_float4x4
            pose.columns.3 = SIMD4(Float(i), 0, 0.6, 1)
            return pose
        }
        let guides = (0..<16).map { i in
            (pose: originals[63 - i], rank: Float(i + 1))
        }
        func select(_ candidates: [(pose: simd_float4x4, rank: Float)], perSeed: Int) -> [simd_float4x4] {
            FoundationPoseEngine.guidedFastStarts(
                candidates, original: originals, perSeed: perSeed, meshRadius: 0.1
            )
        }
        let starts = select(guides, perSeed: 32)
        XCTAssertEqual(starts.count, 32)
        XCTAssertEqual(Array(starts.prefix(16)), guides.reversed().map(\.pose))
        XCTAssertEqual(Array(starts.suffix(16)), stride(from: 0, to: 64, by: 4).map { originals[$0] })
        XCTAssertEqual(select(guides, perSeed: 64), starts)
        let few = Array(guides.dropLast())
        XCTAssertEqual(select(few + [guides[0]], perSeed: 32), originals)
        XCTAssertEqual(select(few + [(originals[0], .nan), (originals[1], 0)], perSeed: 32), originals)
        XCTAssertEqual(select([], perSeed: 64), originals)
        XCTAssertEqual(select(guides, perSeed: 0), originals)
    }

    func testCullingShortlistKeepsDistinctStartsAndLocalHalfTurns() {
        var lead = simd_float4x4(simd_quatf(angle: 0.6, axis: SIMD3(1, 0, 0)))
        lead.columns.3 = SIMD4(0.1, -0.2, 0.6, 1)
        let candidates = (0..<40).map { step in
            (pose: lead * simd_float4x4(simd_quatf(angle: Float(step) * .pi / 20, axis: SIMD3(0, 0, 1))),
             rank: 1 - Float(step) * 0.01)
        }
        let batch = FoundationPoseEngine.cullingShortlist([candidates[0]] + candidates)
        XCTAssertEqual(batch.count, 16)
        for axis in 0..<3 {
            let flipped = batch[axis + 1]
            XCTAssertEqual(flipped.columns.3, lead.columns.3)
            for i in 0..<3 {
                XCTAssertEqual(flipped[i], i == axis ? lead[i] : -lead[i])
            }
        }
        for (i, pose) in batch.enumerated() {
            for other in batch.prefix(i) {
                XCTAssertGreaterThan(simd_angle(simd_quatf(pose).inverse * simd_quatf(other)), 0.13)
            }
        }
    }

    func testCullingDoesNotFillABatchFromMissingOrDuplicateEvidence() {
        let pose = matrix_identity_float4x4
        for rank: Float in [0, -1, .nan, .infinity] {
            XCTAssertTrue(FoundationPoseEngine.cullingShortlist([(pose, rank)]).isEmpty)
        }
        let copies = Array(repeating: (pose: pose, rank: Float(1)), count: 32)
        XCTAssertLessThan(FoundationPoseEngine.cullingShortlist(copies).count, 16)
    }

    func testCulledWinnerNeedsPhysicalSupportAndALeadOverFlips() {
        let flip = simd_float4x4(diagonal: SIMD4<Float>(-1, -1, 1, 1))
        var fit = RerankComponents(
            depthScore: 0.6, edgeScore: 0.20, inlierFraction: 0.70, violationFraction: 0.06,
            validFraction: 0.90, tz: 0.5, foregroundCoverage: 0.55
        )
        func passes(score: Float = -20, margin: Float = 1, fusedMargin: Float = 2) -> Bool {
            FoundationPoseEngine.passesOrientationGate(
                fit, winner: 0, poses: [matrix_identity_float4x4, flip],
                scores: [score, score - margin], fused: [fusedMargin, 0], culled: true
            )
        }
        XCTAssertTrue(passes())
        XCTAssertFalse(passes(score: -4))
        XCTAssertFalse(passes(margin: 0.01))
        XCTAssertFalse(passes(fusedMargin: 0.9))
        fit.inlierFraction = 0.90
        XCTAssertTrue(passes(score: -4))
        XCTAssertFalse(passes(score: 10))
        fit.foregroundCoverage = 0.12
        XCTAssertFalse(passes())
        fit.foregroundCoverage = -1
        XCTAssertTrue(passes())
        fit.validFraction = 0.20
        XCTAssertFalse(passes())
    }

    func testFallbackStopsEarlyOnlyWhenEveryStartLacksSupport() {
        func comp(coverage: Float, edge: Float) -> RerankComponents {
            RerankComponents(
                depthScore: 0.4, edgeScore: edge, inlierFraction: 0.6, violationFraction: 0.05,
                validFraction: 0.8, tz: 0.5, foregroundCoverage: coverage
            )
        }
        XCTAssertFalse(FoundationPoseEngine.shouldStopAfterFirstRefinement([]))
        XCTAssertTrue(FoundationPoseEngine.shouldStopAfterFirstRefinement([comp(coverage: 0.20, edge: 0.30)]))
        XCTAssertTrue(FoundationPoseEngine.shouldStopAfterFirstRefinement([comp(coverage: 0.90, edge: 0.05)]))
        // Missing segmentation or borderline support is inconclusive, so continue.
        XCTAssertFalse(FoundationPoseEngine.shouldStopAfterFirstRefinement([comp(coverage: -1, edge: 0.05)]))
        XCTAssertFalse(FoundationPoseEngine.shouldStopAfterFirstRefinement([comp(coverage: 0.25, edge: 0.10)]))
        XCTAssertFalse(FoundationPoseEngine.shouldStopAfterFirstRefinement([
            comp(coverage: 0.20, edge: 0.30), comp(coverage: 0.90, edge: 0.25)
        ]))
    }

    func testCulledGateRequiresPlausibleBestCaseCandidate() {
        let fit = RerankComponents(
            depthScore: 0.6, edgeScore: 0.20, inlierFraction: 0.80, violationFraction: 0.05,
            validFraction: 0.85, tz: 0.5, foregroundCoverage: 0.60
        )
        XCTAssertTrue(FoundationPoseEngine.canPassCulledGate(fit))
        XCTAssertTrue(FoundationPoseEngine.canPassCulledGate(fit, score: -20))
        XCTAssertFalse(FoundationPoseEngine.canPassCulledGate(fit, score: 1))
        XCTAssertFalse(FoundationPoseEngine.canPassCulledGate(fit, score: .nan))
        XCTAssertFalse(FoundationPoseEngine.canPassCulledGate(fit, score: .infinity))

        var unknownCoverage = fit
        unknownCoverage.foregroundCoverage = -1
        XCTAssertTrue(FoundationPoseEngine.canPassCulledGate(unknownCoverage))
        var lowCoverage = fit
        lowCoverage.foregroundCoverage = 0.20
        XCTAssertFalse(FoundationPoseEngine.canPassCulledGate(lowCoverage))
        var sparseDepth = fit
        sparseDepth.validFraction = 0.49
        XCTAssertFalse(FoundationPoseEngine.canPassCulledGate(sparseDepth))
        var weakSurface = fit
        weakSurface.inlierFraction = 0.70
        weakSurface.violationFraction = 0.10
        weakSurface.edgeScore = 0.19
        weakSurface.validFraction = 0.70
        XCTAssertTrue(FoundationPoseEngine.canPassCulledGate(weakSurface, score: -12))
        XCTAssertTrue(FoundationPoseEngine.canPassCulledGate(weakSurface))
        XCTAssertFalse(FoundationPoseEngine.canPassCulledGate(weakSurface, score: -11.9))
        weakSurface.edgeScore = 0.16
        XCTAssertFalse(FoundationPoseEngine.canPassCulledGate(weakSurface, score: -20))
    }

    func testOrientationGateChecksCompetingPoseClusters() {
        let fit = RerankComponents(
            depthScore: 0.8, edgeScore: 0.25, inlierFraction: 0.90,
            violationFraction: 0.03, validFraction: 0.8, tz: 0.5
        )
        let near = simd_float4x4(simd_quatf(angle: 0.05, axis: SIMD3(1, 0, 0)))
        let flipped = simd_float4x4(simd_quatf(angle: .pi, axis: SIMD3(1, 0, 0)))
        let poses = [matrix_identity_float4x4, near, flipped]
        func passes(_ fit: RerankComponents, opposingScore: Float = 0, opposingFused: Float = 0) -> Bool {
            FoundationPoseEngine.passesOrientationGate(
                fit, winner: 0, poses: poses, scores: [-0.5, 0.5, opposingScore], fused: [2, 1.99, opposingFused]
            )
        }
        // A near tie within the winning cluster is fine. An opposing cluster
        // that is close under either scoring method needs the full search.
        XCTAssertTrue(passes(fit))
        XCTAssertFalse(passes(fit, opposingScore: 0.45))
        XCTAssertFalse(passes(fit, opposingFused: 1.01))
        XCTAssertFalse(passes(fit, opposingScore: .nan))
        XCTAssertFalse(passes(fit, opposingFused: .infinity))
        for (field, value) in [
            (\RerankComponents.edgeScore, Float(0.17)),
            (\RerankComponents.inlierFraction, 0.74),
            (\RerankComponents.violationFraction, 0.17),
            (\RerankComponents.validFraction, 0.49),
        ] {
            var weak = fit
            weak[keyPath: field] = value
            XCTAssertFalse(passes(weak))
        }
    }

    func testEarlyExitRequiresAllEvidence() {
        // Near range (tz <= 0.75 m, farRelax = 0.0):
        // Strong-depth branch (inlier >= 0.70, viol <= 0.12, edge >= 0.12)
        // OR balanced-surface branch (inlier >= 0.62, viol <= 0.15, edge >= 0.16).
        let nearStrongDepth = RerankComponents(
            depthScore: 0.88, edgeScore: 0.13, inlierFraction: 0.90,
            violationFraction: 0.01, validFraction: 0.80, tz: 0.55
        )
        XCTAssertTrue(FoundationPoseEngine.passesUprightGate(nearStrongDepth, agreement: 3))
        XCTAssertTrue(FoundationPoseEngine.passesUprightGate(nearStrongDepth, agreement: 3, score: -12.0, opposingFusedMargin: 0.6))
        XCTAssertFalse(FoundationPoseEngine.passesUprightGate(nearStrongDepth, agreement: 2))

        // Below edge floor 0.12 fails even with strong depth.
        var tooLowEdge = nearStrongDepth
        tooLowEdge.edgeScore = 0.119
        XCTAssertFalse(FoundationPoseEngine.passesUprightGate(tooLowEdge, agreement: 6))

        // Balanced-surface branch accepts inlier >= 0.62 & viol <= 0.15 when edge >= 0.16,
        // and rejects when edge drops below 0.16.
        let nearBalanced = RerankComponents(
            depthScore: 0.42, edgeScore: 0.16, inlierFraction: 0.63,
            violationFraction: 0.14, validFraction: 0.60, tz: 0.55
        )
        XCTAssertTrue(FoundationPoseEngine.passesUprightGate(nearBalanced, agreement: 3))
        var weakBalancedEdge = nearBalanced
        weakBalancedEdge.edgeScore = 0.15
        XCTAssertFalse(FoundationPoseEngine.passesUprightGate(weakBalancedEdge, agreement: 6))
        var weakBalancedInlier = nearBalanced
        weakBalancedInlier.inlierFraction = 0.61
        XCTAssertFalse(FoundationPoseEngine.passesUprightGate(weakBalancedInlier, agreement: 6))
        var weakBalancedViol = nearBalanced
        weakBalancedViol.violationFraction = 0.16
        XCTAssertFalse(FoundationPoseEngine.passesUprightGate(weakBalancedViol, agreement: 6))

        // Valid depth floor (0.25) always enforced.
        var sparseDepth = nearStrongDepth
        sparseDepth.validFraction = 0.24
        XCTAssertFalse(FoundationPoseEngine.passesUprightGate(sparseDepth, agreement: 6))

        // Far range (tz > 0.75 m, farRelax = 0.08):
        // Strong-depth relaxes to inlier >= 0.58, viol <= 0.20, edge >= 0.12;
        // balanced-surface relaxes to inlier >= 0.50, viol <= 0.23, edge >= 0.16.
        let farStrongDepth = RerankComponents(
            depthScore: 0.30, edgeScore: 0.12, inlierFraction: 0.59,
            violationFraction: 0.19, validFraction: 0.60, tz: 0.90
        )
        XCTAssertTrue(FoundationPoseEngine.passesUprightGate(farStrongDepth, agreement: 3))
        var sameMetricsNear = farStrongDepth
        sameMetricsNear.tz = 0.60
        XCTAssertFalse(FoundationPoseEngine.passesUprightGate(sameMetricsNear, agreement: 6))

        let farBalanced = RerankComponents(
            depthScore: 0.15, edgeScore: 0.16, inlierFraction: 0.51,
            violationFraction: 0.22, validFraction: 0.60, tz: 0.90
        )
        XCTAssertTrue(FoundationPoseEngine.passesUprightGate(farBalanced, agreement: 3))
        var farTooWeak = farBalanced
        farTooWeak.inlierFraction = 0.49
        XCTAssertFalse(FoundationPoseEngine.passesUprightGate(farTooWeak, agreement: 6))

        // OOD positive neural logits (> 6.0) and non-finite logits must be rejected.
        for oodScore: Float in [6.01, 15.0, 45.0, .nan, .infinity, -.infinity] {
            XCTAssertFalse(
                FoundationPoseEngine.passesUprightGate(nearStrongDepth, agreement: 6, score: oodScore),
                "score \(oodScore) must be rejected"
            )
        }
        XCTAssertTrue(FoundationPoseEngine.passesUprightGate(nearStrongDepth, agreement: 3, score: 6.0))

        // Opposing-cluster margin rejects ambiguous / symmetric near-ties.
        XCTAssertFalse(
            FoundationPoseEngine.passesUprightGate(nearStrongDepth, agreement: 6, score: -10.0, opposingFusedMargin: 0.49)
        )
        XCTAssertFalse(
            FoundationPoseEngine.passesUprightGate(nearStrongDepth, agreement: 6, score: -10.0, opposingFusedMargin: .nan)
        )
        XCTAssertTrue(
            FoundationPoseEngine.passesUprightGate(nearStrongDepth, agreement: 6, score: -10.0, opposingFusedMargin: nil)
        )
    }

    func testUprightShortlistBuilds16PosesWithDistinctYaws180FlipAndTiltProbes() {
        XCTAssertTrue(FoundationPoseEngine.uprightShortlist([]).isEmpty)

        var base = simd_float4x4(simd_quatf(angle: 0.3, axis: SIMD3<Float>(1, 0, 0)))
        base.columns.3 = SIMD4<Float>(0.04, -0.02, 0.65, 1)

        // Build 40 upright yaws every 9°, ranked monotonically from 0°..351° so the
        // 180° flip (index 20) would NOT naturally appear in the top 8 distinct yaws
        // unless uprightShortlist explicitly injects it.
        let ranked: [simd_float4x4] = (0..<40).map { step in
            let yaw = Float(step) * (2.0 * Float.pi / 40.0)
            return base * simd_float4x4(simd_quatf(angle: yaw, axis: SIMD3<Float>(0, 0, 1)))
        }

        let batch = FoundationPoseEngine.uprightShortlist(ranked)
        XCTAssertEqual(batch.count, 16)

        // First 8 slots are rotationally distinct yaws (>= 18° separation).
        let yaws = Array(batch.prefix(8))
        let minSepRad = 17.9 * Float.pi / 180.0
        for i in 0..<yaws.count {
            for j in 0..<i {
                let angle = simd_angle(simd_quatf(yaws[i]).inverse * simd_quatf(yaws[j]))
                XCTAssertGreaterThanOrEqual(angle, minSepRad, "yaws \(i) and \(j) too close")
            }
        }

        // The 180°-flipped yaw around #1 (local +Z half turn) is covered within <= 10°.
        let flippedLead = ranked[0] * FoundationPoseEngine.localHalfTurns[2]
        let hasFlip = yaws.contains { candidate in
            simd_angle(simd_quatf(candidate).inverse * simd_quatf(flippedLead)) <= 10.0 * Float.pi / 180.0
        }
        XCTAssertTrue(hasFlip, "upright shortlist must explicitly test 180° flip of #1 yaw")

        // When ranked contains only yaws in [0°, 153°] (no candidate near 180°), the exact
        // 180°-flipped pose around #1 must be synthesized and injected into the 8 yaws.
        let halfRing = Array(ranked.prefix(17))
        let halfBatch = FoundationPoseEngine.uprightShortlist(halfRing)
        XCTAssertEqual(halfBatch.count, 16)
        let hasSynthesizedFlip = halfBatch.prefix(8).contains { candidate in
            simd_angle(simd_quatf(candidate).inverse * simd_quatf(flippedLead)) < 0.1 * Float.pi / 180.0
        }
        XCTAssertTrue(hasSynthesizedFlip, "upright shortlist must synthesize 180° flip when absent from ranked")

        // Remaining 8 slots are ±6° pitch/roll tilt probes around the top-2 yaws.
        let tilts = Array(batch.dropFirst(8))
        XCTAssertEqual(tilts.count, 8)
        for (idx, tilt) in tilts.enumerated() {
            let parent = yaws[idx / 4]
            XCTAssertEqual(tilt.columns.3, parent.columns.3)
            let angleDeg = simd_angle(simd_quatf(tilt).inverse * simd_quatf(parent)) * 180.0 / Float.pi
            XCTAssertEqual(angleDeg, 6.0, accuracy: 0.05)
        }

        // Opposing-cluster margin helper returns nil when all poses agree, and exact margin otherwise.
        let near = base * simd_float4x4(simd_quatf(angle: 0.02, axis: SIMD3<Float>(0, 0, 1)))
        XCTAssertNil(FoundationPoseEngine.opposingClusterFusedMargin(
            winner: 0, poses: [base, near], fused: [2.0, 1.8]
        ))
        let margin = FoundationPoseEngine.opposingClusterFusedMargin(
            winner: 0, poses: [base, near, flippedLead], fused: [2.0, 1.8, 1.2]
        )
        XCTAssertNotNil(margin)
        if let margin {
            XCTAssertEqual(margin, 0.8, accuracy: 1e-5)
        }
    }

    func testDynamicZFarPreventsLargeCADTemplateBlackout() throws {
        // Formula verification for normal vs multi-meter CADs.
        XCTAssertEqual(MetalCropRenderer.dynamicZFar(poseZ: 0.6, meshRadius: 0.15), 10.0, accuracy: 1e-5)
        XCTAssertEqual(MetalCropRenderer.templateZFar(poseZ: 1.45, meshDiameter: 1.0), 10.0, accuracy: 1e-5)
        XCTAssertEqual(MetalCropRenderer.dynamicZFar(poseZ: 2.0, meshRadius: 5.0), 15.5, accuracy: 1e-5)
        XCTAssertEqual(MetalCropRenderer.templateZFar(poseZ: 14.5, meshDiameter: 10.0), 26.5, accuracy: 1e-5)

        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Metal unavailable") }
        let renderer = try MetalCropRenderer(device: device, size: 160, maxBatch: 1)

        // Build a 10 m wide CAD triangle (diameter >= 10 m) whose standard template render
        // sits at dist = 1.45 * diameter (> 14.5 m, which previously clipped behind zFar = 10.0).
        let mesh = try CADTrackingMesh(
            vertices: [
                SIMD3<Float>(-5.0, -2.0, 0.0),
                SIMD3<Float>( 5.0, -2.0, 0.0),
                SIMD3<Float>( 0.0,  3.0, 0.0),
            ],
            normals: Array(repeating: SIMD3<Float>(0, 0, -1), count: 3),
            colors: Array(repeating: SIMD3<Float>(0.7, 0.7, 0.7), count: 3),
            indices: [0, 1, 2],
            device: device
        )
        XCTAssertGreaterThan(mesh.diameter, 9.5)

        let dist = mesh.diameter * 1.45
        XCTAssertGreaterThan(dist, 10.0)
        var pose = matrix_identity_float4x4
        pose.columns.3 = SIMD4<Float>(0, 0, dist, 1)
        let k = simd_float3x3(columns: (
            SIMD3<Float>(280, 0, 0),
            SIMD3<Float>(0, 280, 0),
            SIMD3<Float>(112, 112, 1)
        ))
        var rgb = [Float](repeating: 0, count: 3 * 224 * 224)
        let fgMask = rgb.withUnsafeMutableBytes { raw in
            renderer.renderCADTemplate224Checked(
                mesh: mesh, poseCentered: pose, K: k, rgbDst: raw.baseAddress!
            )
        }
        let mask = try XCTUnwrap(fgMask)
        let fgPixels = mask.reduce(0) { $0 + ($1 > 0.5 ? 1 : 0) }
        XCTAssertGreaterThan(fgPixels, 500, "Large (>6.89 m) CAD template must not clip to black")
    }

    func testRerankExcludesCropBorderFromSilhouetteBoundary() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Metal unavailable") }
        let renderer = try MetalCropRenderer(device: device, size: 160, maxBatch: 1)
        let mesh = try CADTrackingMesh(
            vertices: [SIMD3(-0.1, 0, 0), SIMD3(0.1, 0, 0), SIMD3(0, 0.05, 0)],
            normals: Array(repeating: SIMD3(0, 0, -1), count: 3),
            colors: Array(repeating: SIMD3(0.5, 0.5, 0.5), count: 3),
            indices: [0, 1, 2],
            device: device
        )
        let plane = 160 * 160
        let rPtr = renderer.renderBatchBuffer.contents().assumingMemoryBound(to: Float.self)
        let oPtr = renderer.obsBatchBuffer.contents().assumingMemoryBound(to: Float.self)
        memset(rPtr, 0, renderer.renderBatchBuffer.length)
        memset(oPtr, 0, renderer.obsBatchBuffer.length)

        // Fill the entire 160x160 crop with rendered CAD (simulating a close-up/large CAD
        // extending past all 4 crop boundaries) with uniform observed luma (no edges).
        // Because every boundary pixel lies on the crop border (x==0/159 or y==0/159),
        // zero false silhouette pixels should be counted.
        for y in 0..<160 {
            for x in 0..<160 {
                let idx = y * 160 + x
                rPtr[3 * plane + idx] = 0.01
                oPtr[3 * plane + idx] = 0.01
                oPtr[0 * plane + idx] = 0.5
                oPtr[1 * plane + idx] = 0.5
                oPtr[2 * plane + idx] = 0.5
            }
        }
        // Now leave a single interior CAD edge at x = 80 with a sharp vertical luma step
        // matching it, while the top/bottom/left borders remain clipped at y=0, y=159, x=0.
        for y in 0..<160 {
            for x in 80..<160 {
                let idx = y * 160 + x
                rPtr[3 * plane + idx] = 0.0
                oPtr[0 * plane + idx] = 0.1
                oPtr[1 * plane + idx] = 0.1
                oPtr[2 * plane + idx] = 0.1
            }
        }

        let desc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .r32Float, width: 160, height: 160, mipmapped: false
        )
        let depthTex = try XCTUnwrap(device.makeTexture(descriptor: desc))
        var depthData = [Float](repeating: 0.5, count: 160 * 160)
        depthTex.replace(
            region: MTLRegionMake2D(0, 0, 160, 160), mipmapLevel: 0,
            withBytes: &depthData, bytesPerRow: 160 * MemoryLayout<Float>.stride
        )
        let k = simd_float3x3(rows: [SIMD3(400, 0, 80), SIMD3(0, 400, 80), SIMD3(0, 0, 1)])
        let frame = GPUFrameSnapshot(
            yTex: depthTex, cbcrTex: depthTex, depthTex: depthTex,
            obsWidth: 160, obsHeight: 160, depthWidth: 160, depthHeight: 160,
            K: k, arkitWorldFromCam: matrix_identity_float4x4, timestamp: 0
        )
        var pose = matrix_identity_float4x4
        pose.columns.3 = SIMD4<Float>(0, 0, 0.5, 1)
        let comp = try renderer.rerankPackedBatch(
            mesh: mesh, frame: frame, posesCentered: [pose][...], cropRatio: 1.1
        )[0]
        // Without crop-border exclusion, ~316 false border pixels (0 edge) would dilute
        // the ~158 real silhouette pixels at x=79 by ~3x, dragging edgeScore below ~0.25.
        XCTAssertGreaterThan(comp.edgeScore, 0.45, "Crop-border pixels must not dilute true silhouette edge score")
    }

    func testLiDARForegroundSegmenterHandlesLargeObjectBeyond2_5Meters() throws {
        XCTAssertEqual(LiDARForegroundSegmenter.maxDepthMeters(objectDiameter: 0.20, referenceZ: 0.5), 2.5, accuracy: 1e-5)
        XCTAssertEqual(LiDARForegroundSegmenter.maxDepthMeters(objectDiameter: 1.80, referenceZ: 3.2), 4.5, accuracy: 1e-5)

        let w = 256, h = 192
        let k = simd_float3x3(columns: (
            SIMD3<Float>(210, 0, 0),
            SIMD3<Float>(0, 210, 0),
            SIMD3<Float>(Float(w) * 0.5, Float(h) * 0.5, 1)
        ))
        let objZ: Float = 3.2
        var depth = [Float](repeating: .nan, count: w * h)
        for vy in 72..<120 {
            for ux in 96..<160 {
                depth[vy * w + ux] = objZ
            }
        }
        var hot = [Bool](repeating: false, count: 256)
        var core = [Bool](repeating: false, count: 256)
        for py in 6...9 {
            for px in 6...9 {
                hot[py * 16 + px] = true
                core[py * 16 + px] = true
            }
        }
        let refSeed = SIMD3<Float>(0, 0, objZ)
        let res = depth.withUnsafeBufferPointer { buf in
            LiDARForegroundSegmenter.segment(
                depthPtr: buf.baseAddress!, depthWidth: w, depthHeight: h, depthStride: w,
                rgbBuffer: nil, KDepth: k, gravityUp: SIMD3<Float>(repeating: 0),
                referenceSeed: refSeed, objectDiameter: 1.8,
                hotPatchMask: hot, corePatchMask: core,
                cropRectDisplay: SIMD4<Float>(0, 0, 1, 1), rotation90CW: 0
            )
        }
        XCTAssertGreaterThan(res.foregroundPixelCount, 1000)
        let center = try XCTUnwrap(res.foregroundCenterCam)
        XCTAssertEqual(center.z, objZ, accuracy: 0.30)
    }

    func testStage0DepthSigmaCapAndExtended4_5mRange() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Metal unavailable") }
        let renderer = try MetalCropRenderer(device: device, size: 160, maxBatch: 1)
        guard renderer.supportsTranslationSearch() else { throw XCTSkip("Requires 32-lane SIMD groups") }

        let plane = 160 * 160
        let buffer = renderer.renderBatchBuffer
        memset(buffer.contents(), 0, buffer.length)
        let pixels = buffer.contents().assumingMemoryBound(to: Float.self)
        // Put a flat rendered surface at seed z (normalized z = 0.001 so it is non-zero).
        for i in 0..<plane {
            pixels[5 * plane + i] = 0.001
        }
        func constantTexture(_ value: Float) throws -> MTLTexture {
            let desc = MTLTextureDescriptor.texture2DDescriptor(
                pixelFormat: .r32Float, width: 1, height: 1, mipmapped: false
            )
            let texture = try XCTUnwrap(device.makeTexture(descriptor: desc))
            var pixel = value
            texture.replace(
                region: MTLRegionMake2D(0, 0, 1, 1), mipmapLevel: 0,
                withBytes: &pixel, bytesPerRow: MemoryLayout<Float>.stride
            )
            return texture
        }
        let black = try constantTexture(0)
        var k = matrix_identity_float3x3
        k.columns.2 = SIMD3(0.5, 0.5, 1)

        // 1. Extended 4.5 m depth range: a surface at 4.2 m must now produce a valid match (> 0.8),
        //    whereas previously z >= 4.0 m was discarded.
        let farFrame = GPUFrameSnapshot(
            yTex: black, cbcrTex: black, depthTex: try constantTexture(4.2),
            obsWidth: 1, obsHeight: 1, depthWidth: 1, depthHeight: 1, K: k,
            arkitWorldFromCam: matrix_identity_float4x4, timestamp: 0
        )
        let farMatch = try renderer.searchTranslations(
            frame: farFrame, seed: SIMD3(0, 0, 4.2), radius: 0.5, count: 1, culling: .depth
        )[0]
        XCTAssertGreaterThan(farMatch.w, 0.85, "Stage-0 search should accept valid LiDAR depth up to 4.5 m")

        // 2. Depth sigma cap on a huge mesh (radius = 5.0 m): lattice step is 0.10 * 5.0 = 0.50 m
        //    (z offsets ..., 1.5, 2.0, 2.5, ...). Place a wall at 2.25 m (25 cm from nearest lattice point).
        //    With uncapped sigma = 0.60 m: dz = 0.25/0.60 = 0.417 -> weight = 0.85 (false inlier!).
        //    With capped sigma = 0.08 m: dz = 0.25/0.08 = 3.125 -> weight = 0.093 - 0.25 penalty < 0!
        let midWallFrame = GPUFrameSnapshot(
            yTex: black, cbcrTex: black, depthTex: try constantTexture(2.25),
            obsWidth: 1, obsHeight: 1, depthWidth: 1, depthHeight: 1, K: k,
            arkitWorldFromCam: matrix_identity_float4x4, timestamp: 0
        )
        let wallMatch = try renderer.searchTranslations(
            frame: midWallFrame, seed: SIMD3(0, 0, 2.0), radius: 5.0, count: 1, culling: .depth
        )[0]
        XCTAssertLessThan(wallMatch.w, 0.20, "Capped depth sigma must reject walls 25 cm away on huge meshes")
    }

    func testTranslationSearchRecoversOppositeDepthOffsetsInOneBatch() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Metal unavailable") }
        let renderer = try MetalCropRenderer(device: device, size: 160, maxBatch: 2)
        guard renderer.supportsTranslationSearch() else { throw XCTSkip("Requires 32-lane SIMD groups") }

        // Two constant-depth renders, one 2 cm too near and the other 2 cm too far.
        let plane = 160 * 160
        let buffer = renderer.renderBatchBuffer
        memset(buffer.contents(), 0, buffer.length)
        let pixels = buffer.contents().assumingMemoryBound(to: Float.self)
        for i in 0..<plane {
            pixels[5 * plane + i] = -0.2
            pixels[11 * plane + i] = 0.2
        }
        func constantTexture(_ value: Float) throws -> MTLTexture {
            let desc = MTLTextureDescriptor.texture2DDescriptor(
                pixelFormat: .r32Float, width: 1, height: 1, mipmapped: false
            )
            let texture = try XCTUnwrap(device.makeTexture(descriptor: desc))
            var pixel = value
            texture.replace(region: MTLRegionMake2D(0, 0, 1, 1), mipmapLevel: 0,
                            withBytes: &pixel, bytesPerRow: MemoryLayout<Float>.stride)
            return texture
        }
        let black = try constantTexture(0)
        var k = matrix_identity_float3x3
        k.columns.2 = SIMD3(0.5, 0.5, 1)
        let frame = GPUFrameSnapshot(
            yTex: black, cbcrTex: black, depthTex: try constantTexture(0.5),
            obsWidth: 1, obsHeight: 1, depthWidth: 1, depthHeight: 1, K: k,
            arkitWorldFromCam: matrix_identity_float4x4, timestamp: 0
        )
        let matches = try renderer.searchTranslations(
            frame: frame, seed: SIMD3(0, 0, 0.5), radius: 0.1, count: 2
        )
        XCTAssertEqual(matches.count, 2)
        for (match, expected) in zip(matches, [Float(0.52), 0.48]) {
            XCTAssertEqual(match.x, 0, accuracy: 1e-6)
            XCTAssertEqual(match.y, 0, accuracy: 1e-6)
            XCTAssertEqual(match.z, expected, accuracy: 1e-6)
            XCTAssertGreaterThan(match.w, 0.9)
        }

        // The spherical lattice advances in 14 mm steps at this radius.
        let rolled = try renderer.searchTranslations(
            frame: frame, seed: SIMD3(0, 0, 0.5), radius: 0.1, count: 2, sphere: true
        )
        let rolls = MetalCropRenderer.sphereRolls
        XCTAssertEqual(rolled.count, 2 * rolls)
        for (i, match) in rolled.enumerated() {
            XCTAssertEqual(match.z, i < rolls ? 0.514 : 0.486, accuracy: 1e-6)
        }

        // Red and gray with identical luminance. Only the optional chroma check
        // can distinguish them. Keep the two opposing depth offsets above.
        let desc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .rg8Unorm, width: 1, height: 1, mipmapped: false
        )
        let chroma = try XCTUnwrap(device.makeTexture(descriptor: desc))
        let redCbCr: [UInt8] = [85, 255]
        chroma.replace(region: MTLRegionMake2D(0, 0, 1, 1), mipmapLevel: 0, withBytes: redCbCr, bytesPerRow: 2)
        let red = GPUFrameSnapshot(
            yTex: try constantTexture(0.299), cbcrTex: chroma, depthTex: frame.depthTex,
            obsWidth: 1, obsHeight: 1, depthWidth: 1, depthHeight: 1, K: k,
            arkitWorldFromCam: matrix_identity_float4x4, timestamp: 0
        )
        for i in 0..<plane {
            pixels[i] = 1
            for channel in 6...8 { pixels[channel * plane + i] = 0.299 }
        }
        func ranks(_ culling: FastPoseCulling) throws -> [SIMD4<Float>] {
            try renderer.searchTranslations(
                frame: red, seed: SIMD3(0, 0, 0.5), radius: 0.1, count: 2, culling: culling
            )
        }
        for mode: FastPoseCulling in [.disabled, .depth] {
            let pair = try ranks(mode)
            XCTAssertEqual(pair[0].w, pair[1].w, accuracy: 1e-5)
        }
        let color = try ranks(.depthAndRGB)
        XCTAssertGreaterThan(color[0].w, color[1].w + 0.20)
        XCTAssertGreaterThan(color[1].w, 0.5)
        XCTAssertEqual(color[1].z, 0.48, accuracy: 1e-6)
    }

    func testSearchOnlyPackMatchesFullCropsAndLeavesObservationUntouched() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Metal unavailable") }
        guard (try? device.makeDefaultLibrary(bundle: .module)) != nil else {
            throw XCTSkip("Requires compiled MeshLockKit Metal shaders")
        }
        let renderer = try MetalCropRenderer(device: device, size: 160, maxBatch: 2)
        guard renderer.supportsTranslationSearch() else { throw XCTSkip("Translation search unavailable") }
        let mesh = try CADTrackingMesh(
            vertices: [SIMD3(-0.06, -0.05, 0), SIMD3(0.06, -0.04, 0), SIMD3(0.02, 0.05, 0)],
            normals: Array(repeating: SIMD3(0, 0, -1), count: 3),
            colors: [SIMD3(1, 0, 0), SIMD3(0, 1, 0), SIMD3(0, 0, 1)],
            indices: [0, 1, 2], device: device
        )
        let tex = try XCTUnwrap(device.makeTexture(descriptor: .texture2DDescriptor(
            pixelFormat: .r32Float, width: 1, height: 1, mipmapped: false
        )))
        var value: Float = 0.5
        tex.replace(region: MTLRegionMake2D(0, 0, 1, 1), mipmapLevel: 0,
                    withBytes: &value, bytesPerRow: MemoryLayout<Float>.stride)
        let k = simd_float3x3(rows: [SIMD3(220, 0, 160), SIMD3(0, 220, 160), SIMD3(0, 0, 1)])
        let frame = GPUFrameSnapshot(
            yTex: tex, cbcrTex: tex, depthTex: tex,
            obsWidth: 320, obsHeight: 320, depthWidth: 1, depthHeight: 1,
            K: k, arkitWorldFromCam: matrix_identity_float4x4, timestamp: 0
        )
        let seed = SIMD3<Float>(0, 0, 0.51)
        var first = matrix_identity_float4x4
        var second = simd_float4x4(simd_quatf(angle: 0.45, axis: SIMD3(0, 1, 0)))
        first.columns.3 = SIMD4(seed, 1)
        second.columns.3 = first.columns.3
        for sphere in [false, true] {
            for mode in [FastPoseCulling.disabled, .depth, .depthAndRGB, .guided] {
                try renderer.renderAndPackBatch(
                    mesh: mesh, frame: frame, posesCentered: [first, second],
                    cropRatio: 1.1, zInvalidThreshold: 0.1
                )
                let expected = try renderer.searchTranslations(
                    frame: frame, seed: seed, radius: mesh.radius, count: 2, sphere: sphere, culling: mode
                )
                XCTAssertGreaterThan(expected[0].w, 0.1)
                // Poison both buffers. Search must refresh all sampled coordinates
                // and leave both the observation and the unsampled pixels alone.
                let rgb = renderer.renderBatchBuffer
                let obs = renderer.obsBatchBuffer
                memset(rgb.contents(), 0xff, rgb.length)
                memset(obs.contents(), 0xff, obs.length)
                let actual = try renderer.renderAndSearchTranslations(
                    mesh: mesh, frame: frame, poses: [first, second], cropRatio: 1.1,
                    seed: seed, sphere: sphere, culling: mode
                )
                XCTAssertEqual(actual, expected)
                XCTAssertTrue(rgb.contents().load(as: Float.self).isNaN)
                XCTAssertTrue(obs.contents().load(as: Float.self).isNaN)
                let sample = 4 * 160 + 4
                XCTAssertTrue(obs.contents().assumingMemoryBound(to: Float.self)[sample].isNaN)
            }
        }
    }

    func testLastSampleAndOffsetBlocksAndEmptyView() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Metal unavailable") }
        guard let library = try? device.makeDefaultLibrary(bundle: .module) else {
            throw XCTSkip("Requires compiled MeshLockKit Metal shaders")
        }
        XCTAssertNotNil(library.makeFunction(name: "fp_search_translation_blocks"))
        let renderer = try MetalCropRenderer(device: device, size: 160, maxBatch: 2)
        guard renderer.supportsTranslationSearch() else { throw XCTSkip("Requires 32-lane SIMD groups") }
        let buffer = renderer.renderBatchBuffer
        memset(buffer.contents(), 0, buffer.length)
        let pixels = buffer.contents().assumingMemoryBound(to: Float.self)
        // Only the last partial group of the 20x20 sample grid has valid points.
        // Their identical positions also make the expected result roll-invariant.
        for j in 384..<400 {
            let i = (j / 20 * 8 + 4) * 160 + (j % 20 * 8 + 4)
            pixels[5 * 160 * 160 + i] = 0.1
        }
        let size = 256
        let texture = try XCTUnwrap(device.makeTexture(descriptor: .texture2DDescriptor(
            pixelFormat: .r32Float, width: size, height: size, mipmapped: false
        )))
        let k = simd_float3x3(rows: [SIMD3(256, 0, 128), SIMD3(0, 256, 128), SIMD3(0, 0, 1)])
        let frame = GPUFrameSnapshot(
            yTex: texture, cbcrTex: texture, depthTex: texture,
            obsWidth: size, obsHeight: size, depthWidth: size, depthHeight: size, K: k,
            arkitWorldFromCam: matrix_identity_float4x4, timestamp: 0
        )
        let seed = SIMD3<Float>(0, 0, 0.5)
        for sphere in [true, false] {
            // Put a single valid depth texel exactly at the last lattice offset.
            let delta = sphere ? SIMD3<Float>(repeating: 0.042) : SIMD3<Float>(0.06, 0.05, 0.05)
            let expected = seed + delta
            let z = expected.z + 0.01
            let u = Int(128 + 256 * expected.x / z)
            let v = Int(128 + 256 * expected.y / z)
            var depth = [Float](repeating: 0, count: size * size)
            depth[v * size + u] = z
            texture.replace(region: MTLRegionMake2D(0, 0, size, size), mipmapLevel: 0,
                            withBytes: depth, bytesPerRow: size * MemoryLayout<Float>.stride)
            let matches = try renderer.searchTranslations(
                frame: frame, seed: seed, radius: 0.1, count: 2, sphere: sphere, culling: .depth
            )
            let rolls = sphere ? MetalCropRenderer.sphereRolls : 1
            XCTAssertEqual(matches.count, 2 * rolls)
            for match in matches.prefix(rolls) {
                XCTAssertLessThan(simd_distance(SIMD3(match.x, match.y, match.z), expected), 1e-6)
                XCTAssertEqual(match.w, 1 - 0.32 * simd_length(delta) / 0.1, accuracy: 1e-5)
            }
            for match in matches.suffix(rolls) {
                XCTAssertEqual(match, SIMD4<Float>(seed, 0))
            }
        }
    }

    func testCameraRollRotatesSurfaceAroundSeed() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Metal unavailable") }
        let renderer = try MetalCropRenderer(device: device, size: 160, maxBatch: 1)
        guard renderer.supportsTranslationSearch() else { throw XCTSkip("Requires 32-lane SIMD groups") }
        // Project +Y onto a frame where only the right half has valid depth.
        // A positive quarter turn puts the surface 2 cm left of the seed,
        // requiring a positive X correction. A negative turn needs none.
        let plane = 160 * 160
        let buffer = renderer.renderBatchBuffer
        memset(buffer.contents(), 0, buffer.length)
        let pixels = buffer.contents().assumingMemoryBound(to: Float.self)
        for i in 0..<plane { pixels[4 * plane + i] = 0.2 }
        let desc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .r32Float, width: 2, height: 1, mipmapped: false
        )
        let texture = try XCTUnwrap(device.makeTexture(descriptor: desc))
        let data: [Float] = [0, 0.5]
        texture.replace(region: MTLRegionMake2D(0, 0, 2, 1), mipmapLevel: 0,
                        withBytes: data, bytesPerRow: 2 * MemoryLayout<Float>.stride)
        let k = simd_float3x3(rows: [SIMD3(2, 0, 1), SIMD3(0, 1, 0.5), SIMD3(0, 0, 1)])
        let frame = GPUFrameSnapshot(
            yTex: texture, cbcrTex: texture, depthTex: texture,
            obsWidth: 2, obsHeight: 1, depthWidth: 2, depthHeight: 1, K: k,
            arkitWorldFromCam: matrix_identity_float4x4, timestamp: 0
        )
        let matches = try renderer.searchTranslations(
            frame: frame, seed: SIMD3(0, 0, 0.5), radius: 0.1, count: 1, sphere: true
        )
        let quarter = MetalCropRenderer.sphereRolls / 4
        XCTAssertEqual(matches[quarter].x, 0.028, accuracy: 1e-6)
        XCTAssertEqual(matches[3 * quarter].x, 0, accuracy: 1e-6)
    }

    func testPrecisionFuseExcludesZeroSupportAndCapsEdgeSpikes() {
        let buried = RerankComponents(
            depthScore: 0, edgeScore: 0.15, inlierFraction: 0.0,
            violationFraction: 0.0, validFraction: 0.95, tz: 0.5
        )
        let truePose = RerankComponents(
            depthScore: 0.88, edgeScore: 0.20, inlierFraction: 0.90,
            violationFraction: 0.01, validFraction: 0.98, tz: 0.45
        )
        let flippedSeam = RerankComponents(
            depthScore: 0.74, edgeScore: 0.30, inlierFraction: 0.78,
            violationFraction: 0.02, validFraction: 0.98, tz: 0.45
        )
        // Even with a +52 OOD logit, the zero-inlier buried pose must not poison z-scores or win,
        // and saturating edgeScore keeps the stronger neural + depth fit ahead of a seam-edge spike.
        let fused = FoundationPoseEngine.precisionFuse(
            logits: [52.0, -9.4, -9.6],
            comps: [buried, truePose, flippedSeam],
            logitFloorStd: 0.25,
            depthWeight: 1.05,
            edgeWeight: 0.35,
            edgeCap: 0.20
        )
        XCTAssertEqual(fused[0], -Float.greatestFiniteMagnitude)
        XCTAssertGreaterThan(fused[1], fused[2])
    }

    func testPrecisionFusePenalizesFlatNearZeroEdgeDistractors() {
        // Flat black phone/desk slab yields higher LiDAR inliers but near-zero RGB silhouette edge (0.04).
        let flatDistractor = RerankComponents(
            depthScore: 0.65, edgeScore: 0.04, inlierFraction: 0.70,
            violationFraction: 0.05, validFraction: 1.0, tz: 0.45
        )
        let occludedTarget = RerankComponents(
            depthScore: 0.35, edgeScore: 0.14, inlierFraction: 0.45,
            violationFraction: 0.15, validFraction: 1.0, tz: 0.45
        )
        let fused = FoundationPoseEngine.precisionFuse(
            logits: [-2.3, -2.5],
            comps: [flatDistractor, occludedTarget],
            logitFloorStd: 0.25,
            depthWeight: 1.05,
            edgeWeight: 0.35,
            edgeCap: 0.20
        )
        XCTAssertGreaterThan(fused[1], fused[0])
    }

    func testRerankBoundaryBleedFilterPreservesInteriorAndEmptySpaceViolations() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Metal unavailable") }
        let renderer = try MetalCropRenderer(device: device, size: 160, maxBatch: 1)

        // Build a minimal dummy CADTrackingMesh with known radius = 0.1 m (diameter = 0.2 m).
        let ply = """
        ply
        format ascii 1.0
        element vertex 3
        property float x
        property float y
        property float z
        property float nx
        property float ny
        property float nz
        element face 1
        property list uchar int vertex_indices
        end_header
        -0.1 0 0 0 0 1
         0.1 0 0 0 0 1
         0 0.05 0 0 0 1
        3 0 1 2
        """
        let tmp = FileManager.default.temporaryDirectory.appendingPathComponent("rerank-bleed-test-\(UUID().uuidString).ply")
        try ply.write(to: tmp, atomically: true, encoding: .utf8)
        defer { try? FileManager.default.removeItem(at: tmp) }
        let mesh = try CADTrackingMesh(plyURL: tmp, device: device)

        // Pack a centered 40x40 CAD square inside the 160x160 crop at rz = tz = 0.5 m.
        // Interior pixels (61..<99) have oz = 0.50 m (inlier); 1-px silhouette border has oz = 0.56 m (edge bleed).
        let plane = 160 * 160
        let rPtr = renderer.renderBatchBuffer.contents().assumingMemoryBound(to: Float.self)
        let oPtr = renderer.obsBatchBuffer.contents().assumingMemoryBound(to: Float.self)
        memset(rPtr, 0, renderer.renderBatchBuffer.length)
        memset(oPtr, 0, renderer.obsBatchBuffer.length)
        let invRad = 1.0 / mesh.radius
        for y in 60..<100 {
            for x in 60..<100 {
                let idx = y * 160 + x
                rPtr[3 * plane + idx] = 0.01
                rPtr[5 * plane + idx] = 0.0 // rz = tz = 0.50
                let isBorder = (x == 60 || x == 99 || y == 60 || y == 99)
                let oz: Float = isBorder ? 0.56 : 0.50
                oPtr[3 * plane + idx] = 0.01
                oPtr[5 * plane + idx] = (oz - 0.50) * invRad
            }
        }

        // Helper to run rerankPackedBatch against a 160x160 depth texture (1:1 with crop).
        let k = simd_float3x3(rows: [SIMD3(400, 0, 80), SIMD3(0, 400, 80), SIMD3(0, 0, 1)])
        var pose = matrix_identity_float4x4
        pose.columns.3 = SIMD4(0, 0, 0.50, 1)
        let crop = PoseMath.computeCropWindow(poseCentered: pose, K: k, meshDiameter: mesh.diameter, cropRatio: 1.1, outSize: 160)

        func makeDepthFrame(_ fill: (Int, Int) -> Float) throws -> GPUFrameSnapshot {
            let desc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .r32Float, width: 160, height: 160, mipmapped: false)
            let dTex = try XCTUnwrap(device.makeTexture(descriptor: desc))
            var data = [Float](repeating: 0, count: 160 * 160)
            for y in 0..<160 {
                for x in 0..<160 { data[y * 160 + x] = fill(x, y) }
            }
            dTex.replace(region: MTLRegionMake2D(0, 0, 160, 160), mipmapLevel: 0,
                         withBytes: data, bytesPerRow: 160 * MemoryLayout<Float>.stride)
            return GPUFrameSnapshot(
                yTex: dTex, cbcrTex: dTex, depthTex: dTex,
                obsWidth: 160, obsHeight: 160, depthWidth: 160, depthHeight: 160,
                K: k, arkitWorldFromCam: matrix_identity_float4x4, timestamp: 0
            )
        }

        // Case 1: Real foreground-to-background discontinuity at the border (0.50 inside, 0.80 outside)
        // -> 1-LiDAR-pixel boundary bleed is excused; violationFraction drops to 0.
        let scaleX = (crop.right - crop.left) / 160.0
        let scaleY = (crop.bottom - crop.top) / 160.0
        let bleedFrame = try makeDepthFrame { x, y in
            let gx = (Float(x) + 0.5 - crop.left) / scaleX
            let gy = (Float(y) + 0.5 - crop.top) / scaleY
            return (gx >= 60.5 && gx < 99.5 && gy >= 60.5 && gy < 99.5) ? 0.50 : 0.80
        }
        let bleedComp = try renderer.rerankPackedBatch(mesh: mesh, frame: bleedFrame, posesCentered: [pose][...], cropRatio: 1.1)[0]
        XCTAssertLessThan(bleedComp.violationFraction, 0.01)

        // Case 2: True empty background behind the CAD (0.80 both in the packed observed
        // depth and in the LiDAR depth texture -> no foreground neighbor near rz).
        // Boundary pixels are NOT excused by the bleed filter and the empty interior
        // still reports high violation instead of collapsing toward zero.
        for y in 60..<100 {
            for x in 60..<100 {
                oPtr[5 * plane + y * 160 + x] = (0.80 - 0.50) * invRad
            }
        }
        let emptyFrame = try makeDepthFrame { _, _ in 0.80 }
        let emptyComp = try renderer.rerankPackedBatch(mesh: mesh, frame: emptyFrame, posesCentered: [pose][...], cropRatio: 1.1)[0]
        XCTAssertGreaterThan(emptyComp.violationFraction, 0.08)

        // Restore the Case 1 packed observed depth before testing an interior patch.
        for y in 60..<100 {
            for x in 60..<100 {
                let isBorder = (x == 60 || x == 99 || y == 60 || y == 99)
                oPtr[5 * plane + y * 160 + x] = ((isBorder ? 0.56 : 0.50) - 0.50) * invRad
            }
        }

        // Case 3: Deep interior violation (20x20 patch right in the middle at oz = 0.80)
        // -> NEVER excused even with foreground pixels nearby.
        for y in 70..<90 {
            for x in 70..<90 {
                oPtr[5 * plane + y * 160 + x] = (0.80 - 0.50) * invRad
            }
        }
        let interiorComp = try renderer.rerankPackedBatch(mesh: mesh, frame: bleedFrame, posesCentered: [pose][...], cropRatio: 1.1)[0]
        XCTAssertGreaterThan(interiorComp.violationFraction, 0.20)
    }

    func testRerankErodesSilhouetteRimAndFallsBackForThinGeometry() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Metal unavailable") }
        let renderer = try MetalCropRenderer(device: device, size: 160, maxBatch: 1)

        let ply = """
        ply
        format ascii 1.0
        element vertex 3
        property float x
        property float y
        property float z
        property float nx
        property float ny
        property float nz
        element face 1
        property list uchar int vertex_indices
        end_header
        -0.1 0 0 0 0 1
         0.1 0 0 0 0 1
         0 0.05 0 0 0 1
        3 0 1 2
        """
        let tmp = FileManager.default.temporaryDirectory.appendingPathComponent("rerank-erosion-test-\(UUID().uuidString).ply")
        try ply.write(to: tmp, atomically: true, encoding: .utf8)
        defer { try? FileManager.default.removeItem(at: tmp) }
        let mesh = try CADTrackingMesh(plyURL: tmp, device: device)
        let plane = 160 * 160
        let rPtr = renderer.renderBatchBuffer.contents().assumingMemoryBound(to: Float.self)
        let oPtr = renderer.obsBatchBuffer.contents().assumingMemoryBound(to: Float.self)
        let invRad = 1.0 / mesh.radius

        // At realistic 1920x1440 observation / 256x192 LiDAR resolution the crop
        // footprint is >= 2 crop pixels, so 2-px erosion is selected.
        let k = simd_float3x3(rows: [SIMD3(160, 0, 960), SIMD3(0, 160, 720), SIMD3(0, 0, 1)])
        var pose = matrix_identity_float4x4
        pose.columns.3 = SIMD4(0, 0, 0.50, 1)
        let crop = PoseMath.computeCropWindow(
            poseCentered: pose, K: k, meshDiameter: mesh.diameter, cropRatio: 1.1, outSize: 160
        )
        let radius = MetalCropRenderer.erosionRadiusPx(
            outSize: 160, cropWidth: crop.right - crop.left, cropHeight: crop.bottom - crop.top,
            obsWidth: 1920, obsHeight: 1440, depthWidth: 256, depthHeight: 192
        )
        XCTAssertEqual(radius, 2)

        // Uniform far background in the LiDAR texture never excuses violations,
        // isolating the CAD interior erosion behavior from the bleed filter.
        let desc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .r32Float, width: 256, height: 192, mipmapped: false
        )
        let depthTex = try XCTUnwrap(device.makeTexture(descriptor: desc))
        var depthData = [Float](repeating: 0.80, count: 256 * 192)
        depthTex.replace(region: MTLRegionMake2D(0, 0, 256, 192), mipmapLevel: 0,
                         withBytes: &depthData, bytesPerRow: 256 * MemoryLayout<Float>.stride)
        let frame = GPUFrameSnapshot(
            yTex: depthTex, cbcrTex: depthTex, depthTex: depthTex,
            obsWidth: 1920, obsHeight: 1440, depthWidth: 256, depthHeight: 192,
            K: k, arkitWorldFromCam: matrix_identity_float4x4, timestamp: 0
        )

        func resetBuffers() {
            memset(rPtr, 0, renderer.renderBatchBuffer.length)
            memset(oPtr, 0, renderer.obsBatchBuffer.length)
        }
        func setRenderedSquare(x0: Int, x1: Int, y0: Int, y1: Int, oz: Float) {
            for y in y0..<y1 {
                for x in x0..<x1 {
                    let idx = y * 160 + x
                    rPtr[3 * plane + idx] = 0.01
                    rPtr[5 * plane + idx] = 0.0
                    oPtr[3 * plane + idx] = 0.01
                    oPtr[5 * plane + idx] = (oz - 0.50) * invRad
                }
            }
        }

        // Case 1: 40x40 CAD square with a 2-px silhouette rim bleeding to 0.80
        // (violation) and a clean 36x36 interior at 0.50. 2-px erosion removes the
        // rim violations; raw violation would otherwise be ~19%.
        resetBuffers()
        for y in 60..<100 {
            for x in 60..<100 {
                let rim = (x < 62 || x >= 98 || y < 62 || y >= 98)
                let idx = y * 160 + x
                rPtr[3 * plane + idx] = 0.01
                oPtr[3 * plane + idx] = 0.01
                oPtr[5 * plane + idx] = ((rim ? 0.80 : 0.50) - 0.50) * invRad
            }
        }
        let eroded = try renderer.rerankPackedBatch(
            mesh: mesh, frame: frame, posesCentered: [pose][...], cropRatio: 1.1
        )[0]
        XCTAssertLessThan(eroded.violationFraction, 0.01)
        // Inlier fraction stays honest over all valid CAD pixels, including the rim.
        XCTAssertGreaterThan(eroded.inlierFraction, 0.78)
        XCTAssertLessThan(eroded.inlierFraction, 0.83)

        // Case 2: Thin 2-px-wide wire (zero interior at 1 px and 2 px) with every
        // observed pixel behind the CAD. Erosion must fall back to raw violation and
        // never report a fake 0% violation fraction.
        resetBuffers()
        for y in 60..<100 {
            for x in 80..<82 {
                let idx = y * 160 + x
                rPtr[3 * plane + idx] = 0.01
                oPtr[3 * plane + idx] = 0.01
                oPtr[5 * plane + idx] = (0.80 - 0.50) * invRad
            }
        }
        let thin = try renderer.rerankPackedBatch(
            mesh: mesh, frame: frame, posesCentered: [pose][...], cropRatio: 1.1
        )[0]
        XCTAssertGreaterThan(thin.violationFraction, 0.95)

        // Case 3: A wider solid square with the same background behind its whole
        // interior is still rejected as a high-violation pose.
        resetBuffers()
        setRenderedSquare(x0: 60, x1: 100, y0: 60, y1: 100, oz: 0.80)
        let empty = try renderer.rerankPackedBatch(
            mesh: mesh, frame: frame, posesCentered: [pose][...], cropRatio: 1.1
        )[0]
        XCTAssertGreaterThan(empty.violationFraction, 0.95)
    }

    func testTiledStage0AtlasMatchesSerialRenderAndPackAcross16PosesWithoutBleed() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Metal unavailable") }
        let renderer = try MetalCropRenderer(device: device, size: 160, maxBatch: 16)
        XCTAssertFalse(renderer.hasStage0AtlasAllocated)

        // Include both an interior colored triangle and a wider tilted triangle that
        // extends past the crop edges on close poses to stress scissor-rect isolation.
        let mesh = try CADTrackingMesh(
            vertices: [
                SIMD3<Float>(-0.07, -0.05, -0.01), SIMD3<Float>(0.07, -0.04, 0.01), SIMD3<Float>(0.01, 0.06, 0.00),
                SIMD3<Float>(-0.14, -0.10,  0.02), SIMD3<Float>(0.14, -0.09, -0.02), SIMD3<Float>(0.00, 0.13, 0.01),
            ],
            normals: [
                SIMD3<Float>(0, 0, -1), SIMD3<Float>(0, 0, -1), SIMD3<Float>(0, 0, -1),
                SIMD3<Float>(0.2, 0.1, -0.97), SIMD3<Float>(-0.2, 0.1, -0.97), SIMD3<Float>(0, -0.2, -0.98),
            ],
            colors: [
                SIMD3<Float>(1, 0.2, 0.1), SIMD3<Float>(0.1, 1, 0.2), SIMD3<Float>(0.2, 0.3, 1),
                SIMD3<Float>(0.9, 0.8, 0.1), SIMD3<Float>(0.1, 0.8, 0.9), SIMD3<Float>(0.8, 0.1, 0.9),
            ],
            indices: [0, 1, 2, 3, 4, 5],
            device: device
        )
        let tex = try XCTUnwrap(device.makeTexture(descriptor: .texture2DDescriptor(
            pixelFormat: .r32Float, width: 1, height: 1, mipmapped: false
        )))
        var depthVal: Float = 0.5
        tex.replace(region: MTLRegionMake2D(0, 0, 1, 1), mipmapLevel: 0,
                    withBytes: &depthVal, bytesPerRow: MemoryLayout<Float>.stride)
        let k = simd_float3x3(rows: [SIMD3(220, 0, 160), SIMD3(0, 220, 160), SIMD3(0, 0, 1)])
        let frame = GPUFrameSnapshot(
            yTex: tex, cbcrTex: tex, depthTex: tex,
            obsWidth: 320, obsHeight: 320, depthWidth: 1, depthHeight: 1,
            K: k, arkitWorldFromCam: matrix_identity_float4x4, timestamp: 0
        )

        let poses: [simd_float4x4] = (0..<16).map { i in
            let yaw = Float(i) * (2.0 * Float.pi / 16.0)
            let pitch = Float((i % 4) - 1) * 0.28
            let rot = simd_float4x4(simd_quatf(angle: yaw, axis: SIMD3<Float>(0, 1, 0)))
                * simd_float4x4(simd_quatf(angle: pitch, axis: SIMD3<Float>(1, 0, 0)))
            var pose = rot
            let dx = Float((i % 4) - 2) * 0.015
            let dy = Float((i / 4) - 2) * 0.012
            let dz: Float = (i % 3 == 0) ? 0.36 : 0.52
            pose.columns.3 = SIMD4<Float>(dx, dy, dz, 1)
            return pose
        }

        // Baseline serial render+pack must not allocate the Stage 0 atlas.
        try renderer.renderAndPackBatch(
            mesh: mesh, frame: frame, posesCentered: poses,
            cropRatio: 1.1, zInvalidThreshold: 0.1
        )
        XCTAssertFalse(renderer.hasStage0AtlasAllocated)

        let totalFloats = 16 * 6 * 160 * 160
        let renderPtr = renderer.renderBatchBuffer.contents().assumingMemoryBound(to: Float.self)
        let expected = Array(UnsafeBufferPointer(start: renderPtr, count: totalFloats))

        // Poison renderBatchBuffer and fill obsBatchBuffer with a known sentinel byte.
        let sentinel: UInt8 = 0xA5
        memset(renderer.renderBatchBuffer.contents(), 0xFF, renderer.renderBatchBuffer.length)
        memset(renderer.obsBatchBuffer.contents(), Int32(sentinel), renderer.obsBatchBuffer.length)

        try renderer.renderAndPackRenderBatchTiled(
            mesh: mesh, frame: frame, posesCentered: poses,
            cropRatio: 1.1, zInvalidThreshold: 0.1
        )
        XCTAssertTrue(renderer.hasStage0AtlasAllocated)
        XCTAssertEqual(
            renderer.lastStage0BatchPassCounts,
            Stage0PassCounts(renderEncoders: 1, computeEncoders: 1)
        )

        // Every byte of obsBatchBuffer must remain completely untouched.
        let obsBytes = UnsafeBufferPointer(
            start: renderer.obsBatchBuffer.contents().assumingMemoryBound(to: UInt8.self),
            count: renderer.obsBatchBuffer.length
        )
        XCTAssertTrue(obsBytes.allSatisfy { $0 == sentinel })

        // Every channel of every pose in renderBatchBuffer must match serial renderAndPackBatch.
        let actual = UnsafeBufferPointer(start: renderPtr, count: totalFloats)
        var maxDiff: Float = 0
        var nonZeroCount = 0
        for i in 0..<totalFloats {
            XCTAssertTrue(actual[i].isFinite, "Non-finite value at index \(i)")
            let diff = abs(actual[i] - expected[i])
            if diff > maxDiff { maxDiff = diff }
            if actual[i] != 0 { nonZeroCount += 1 }
        }
        XCTAssertGreaterThan(nonZeroCount, 1000)
        XCTAssertLessThanOrEqual(maxDiff, 1e-5)
    }

    func testTiledStage0MatchesSerialSearchTranslationsForUprightAndSphereBatches() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Metal unavailable") }
        let renderer = try MetalCropRenderer(device: device, size: 160, maxBatch: 16)
        guard renderer.supportsTranslationSearch() else { throw XCTSkip("Translation search unavailable") }

        let mesh = try CADTrackingMesh(
            vertices: [
                SIMD3<Float>(-0.06, -0.05, 0.00), SIMD3<Float>(0.06, -0.04, 0.01), SIMD3<Float>(0.02, 0.05, -0.01),
                SIMD3<Float>(-0.04,  0.04, 0.02), SIMD3<Float>(0.05,  0.03, -0.02), SIMD3<Float>(0.00, -0.06, 0.01),
            ],
            normals: Array(repeating: SIMD3<Float>(0, 0, -1), count: 6),
            colors: [
                SIMD3<Float>(1, 0, 0), SIMD3<Float>(0, 1, 0), SIMD3<Float>(0, 0, 1),
                SIMD3<Float>(1, 1, 0), SIMD3<Float>(0, 1, 1), SIMD3<Float>(1, 0, 1),
            ],
            indices: [0, 1, 2, 3, 4, 5],
            device: device
        )
        let tex = try XCTUnwrap(device.makeTexture(descriptor: .texture2DDescriptor(
            pixelFormat: .r32Float, width: 1, height: 1, mipmapped: false
        )))
        var depthVal: Float = 0.5
        tex.replace(region: MTLRegionMake2D(0, 0, 1, 1), mipmapLevel: 0,
                    withBytes: &depthVal, bytesPerRow: MemoryLayout<Float>.stride)
        let k = simd_float3x3(rows: [SIMD3(220, 0, 160), SIMD3(0, 220, 160), SIMD3(0, 0, 1)])
        let frame = GPUFrameSnapshot(
            yTex: tex, cbcrTex: tex, depthTex: tex,
            obsWidth: 320, obsHeight: 320, depthWidth: 1, depthHeight: 1,
            K: k, arkitWorldFromCam: matrix_identity_float4x4, timestamp: 0
        )
        let seed = SIMD3<Float>(0, 0, 0.51)
        let sentinel: UInt8 = 0x5A

        for sphere in [false, true] {
            let rotations = PoseMath.makeHybridRotationGrid(
                gravityUpInCvCam: SIMD3<Float>(0, 0, 1),
                uprightYaws: sphere ? 0 : 16,
                sphereViews: sphere ? 16 : 0,
                inplaneSteps: 1
            )
            let poses = rotations.prefix(16).map { r in
                simd_float4x4(columns: (
                    SIMD4<Float>(r.columns.0, 0),
                    SIMD4<Float>(r.columns.1, 0),
                    SIMD4<Float>(r.columns.2, 0),
                    SIMD4<Float>(seed, 1)
                ))
            }
            XCTAssertEqual(poses.count, 16)

            try renderer.renderAndPackBatch(
                mesh: mesh, frame: frame, posesCentered: poses,
                cropRatio: 1.1, zInvalidThreshold: 0.1
            )
            let expected = try renderer.searchTranslations(
                frame: frame, seed: seed, radius: mesh.radius, count: poses.count,
                sphere: sphere, culling: .disabled
            )

            // Full tiled render-only pack + searchTranslations
            memset(renderer.renderBatchBuffer.contents(), 0xFF, renderer.renderBatchBuffer.length)
            memset(renderer.obsBatchBuffer.contents(), Int32(sentinel), renderer.obsBatchBuffer.length)
            try renderer.renderAndPackRenderBatchTiled(
                mesh: mesh, frame: frame, posesCentered: poses,
                cropRatio: 1.1, zInvalidThreshold: 0.1
            )
            XCTAssertEqual(
                renderer.lastStage0BatchPassCounts,
                Stage0PassCounts(renderEncoders: 1, computeEncoders: 1)
            )
            let actualFull = try renderer.searchTranslations(
                frame: frame, seed: seed, radius: mesh.radius, count: poses.count,
                sphere: sphere, culling: .disabled
            )
            XCTAssertEqual(actualFull, expected)
            let obsBytesFull = UnsafeBufferPointer(
                start: renderer.obsBatchBuffer.contents().assumingMemoryBound(to: UInt8.self),
                count: renderer.obsBatchBuffer.length
            )
            XCTAssertTrue(obsBytesFull.allSatisfy { $0 == sentinel })

            // Stage 0 sparse tiled path via renderAndSearchTranslations
            memset(renderer.renderBatchBuffer.contents(), 0xFF, renderer.renderBatchBuffer.length)
            memset(renderer.obsBatchBuffer.contents(), Int32(sentinel), renderer.obsBatchBuffer.length)
            let actualSparse = try renderer.renderAndSearchTranslations(
                mesh: mesh, frame: frame, poses: poses, cropRatio: 1.1,
                seed: seed, sphere: sphere, culling: .disabled
            )
            XCTAssertEqual(
                renderer.lastStage0BatchPassCounts,
                Stage0PassCounts(renderEncoders: 1, computeEncoders: 1)
            )
            XCTAssertEqual(actualSparse, expected)
            let obsBytesSparse = UnsafeBufferPointer(
                start: renderer.obsBatchBuffer.contents().assumingMemoryBound(to: UInt8.self),
                count: renderer.obsBatchBuffer.length
            )
            XCTAssertTrue(obsBytesSparse.allSatisfy { $0 == sentinel })
        }
    }

    func testStage0TiledAtlasTimingBenchmarkAcrossWorkloads() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Metal unavailable") }
        let renderer = try MetalCropRenderer(device: device, size: 160, maxBatch: 16)

        let mesh = try CADTrackingMesh(
            vertices: [
                SIMD3<Float>(-0.06, -0.05, 0.00), SIMD3<Float>(0.06, -0.04, 0.01), SIMD3<Float>(0.02, 0.05, -0.01),
                SIMD3<Float>(-0.05,  0.05, 0.02), SIMD3<Float>(0.05,  0.04, -0.02), SIMD3<Float>(0.00, -0.06, 0.01),
            ],
            normals: Array(repeating: SIMD3<Float>(0, 0, -1), count: 6),
            colors: [
                SIMD3<Float>(1, 0, 0), SIMD3<Float>(0, 1, 0), SIMD3<Float>(0, 0, 1),
                SIMD3<Float>(1, 1, 0), SIMD3<Float>(0, 1, 1), SIMD3<Float>(1, 0, 1),
            ],
            indices: [0, 1, 2, 3, 4, 5],
            device: device
        )
        let tex = try XCTUnwrap(device.makeTexture(descriptor: .texture2DDescriptor(
            pixelFormat: .r32Float, width: 1, height: 1, mipmapped: false
        )))
        var depthVal: Float = 0.5
        tex.replace(region: MTLRegionMake2D(0, 0, 1, 1), mipmapLevel: 0,
                    withBytes: &depthVal, bytesPerRow: MemoryLayout<Float>.stride)
        let k = simd_float3x3(rows: [SIMD3(220, 0, 160), SIMD3(0, 220, 160), SIMD3(0, 0, 1)])
        let frame = GPUFrameSnapshot(
            yTex: tex, cbcrTex: tex, depthTex: tex,
            obsWidth: 320, obsHeight: 320, depthWidth: 1, depthHeight: 1,
            K: k, arkitWorldFromCam: matrix_identity_float4x4, timestamp: 0
        )

        func makePoses(count: Int) -> [simd_float4x4] {
            (0..<count).map { i in
                let angle = Float(i) * (2.0 * Float.pi / Float(max(count, 1)))
                var pose = simd_float4x4(simd_quatf(angle: angle, axis: SIMD3<Float>(0, 1, 0)))
                pose.columns.3 = SIMD4<Float>(0, 0, 0.51, 1)
                return pose
            }
        }

        // Warm up both pipelines once before timing.
        let warmup = makePoses(count: 16)
        try renderer.renderAndPackBatch(
            mesh: mesh, frame: frame, posesCentered: warmup, cropRatio: 1.1, zInvalidThreshold: 0.1
        )
        try renderer.renderAndPackRenderBatchTiled(
            mesh: mesh, frame: frame, posesCentered: warmup, cropRatio: 1.1, zInvalidThreshold: 0.1
        )

        let workloads: [(label: String, poseCount: Int, expectedTiledPasses: Int)] = [
            ("upright_40", 40, 6),
            ("anyOrientation_64", 64, 8),
            ("precision_256", 256, 32),
        ]

        for workload in workloads {
            let poses = makePoses(count: workload.poseCount)

            let tSerial0 = CFAbsoluteTimeGetCurrent()
            var serialPasses = 0
            for i in stride(from: 0, to: poses.count, by: renderer.maxBatch) {
                let batch = Array(poses[i..<min(i + renderer.maxBatch, poses.count)])
                try renderer.renderAndPackBatch(
                    mesh: mesh, frame: frame, posesCentered: batch,
                    cropRatio: 1.1, zInvalidThreshold: 0.1
                )
                serialPasses += 2 * batch.count
            }
            let serialMs = (CFAbsoluteTimeGetCurrent() - tSerial0) * 1000.0

            let tTiledFull0 = CFAbsoluteTimeGetCurrent()
            var tiledFullPasses = 0
            for i in stride(from: 0, to: poses.count, by: renderer.maxBatch) {
                let batch = Array(poses[i..<min(i + renderer.maxBatch, poses.count)])
                try renderer.renderAndPackRenderBatchTiled(
                    mesh: mesh, frame: frame, posesCentered: batch,
                    cropRatio: 1.1, zInvalidThreshold: 0.1, searchOnly: false
                )
                tiledFullPasses += renderer.lastStage0BatchPassCounts.totalEncoders
            }
            let tiledFullMs = (CFAbsoluteTimeGetCurrent() - tTiledFull0) * 1000.0

            let tTiledSparse0 = CFAbsoluteTimeGetCurrent()
            var tiledSparsePasses = 0
            for i in stride(from: 0, to: poses.count, by: renderer.maxBatch) {
                let batch = Array(poses[i..<min(i + renderer.maxBatch, poses.count)])
                try renderer.renderAndPackRenderBatchTiled(
                    mesh: mesh, frame: frame, posesCentered: batch,
                    cropRatio: 1.1, zInvalidThreshold: 0.1, searchOnly: true
                )
                tiledSparsePasses += renderer.lastStage0BatchPassCounts.totalEncoders
            }
            let tiledSparseMs = (CFAbsoluteTimeGetCurrent() - tTiledSparse0) * 1000.0

            XCTAssertEqual(serialPasses, 2 * workload.poseCount)
            XCTAssertEqual(tiledFullPasses, workload.expectedTiledPasses)
            XCTAssertEqual(tiledSparsePasses, workload.expectedTiledPasses)
            XCTAssertTrue(serialMs.isFinite && serialMs >= 0)
            XCTAssertTrue(tiledFullMs.isFinite && tiledFullMs >= 0)
            XCTAssertTrue(tiledSparseMs.isFinite && tiledSparseMs >= 0)

            print(
                String(
                    format: "Stage0Benchmark %@ (%d poses): serial=%.2fms (%d passes) | tiled_full=%.2fms (%d passes) | tiled_search=%.2fms (%d passes)",
                    workload.label, workload.poseCount,
                    serialMs, serialPasses,
                    tiledFullMs, tiledFullPasses,
                    tiledSparseMs, tiledSparsePasses
                )
            )
        }
    }
}
