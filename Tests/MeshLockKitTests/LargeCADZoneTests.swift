import Metal
import XCTest
import simd
@testable import MeshLockKit

final class LargeCADZoneTests: XCTestCase {

    // MARK: - Synthetic Mesh Helpers

    private struct RawMesh {
        var vertices: [SIMD3<Float>] = []
        var normals: [SIMD3<Float>] = []
        var colors: [SIMD3<Float>] = []
        var indices: [UInt32] = []

        mutating func appendBox(
            min lo: SIMD3<Float>,
            max hi: SIMD3<Float>,
            color: SIMD3<Float> = SIMD3<Float>(0.6, 0.65, 0.7)
        ) {
            let faces: [(SIMD3<Float>, [SIMD3<Float>])] = [
                // +Z
                (SIMD3(0, 0, 1), [
                    SIMD3(lo.x, lo.y, hi.z), SIMD3(hi.x, lo.y, hi.z),
                    SIMD3(hi.x, hi.y, hi.z), SIMD3(lo.x, hi.y, hi.z),
                ]),
                // -Z
                (SIMD3(0, 0, -1), [
                    SIMD3(lo.x, hi.y, lo.z), SIMD3(hi.x, hi.y, lo.z),
                    SIMD3(hi.x, lo.y, lo.z), SIMD3(lo.x, lo.y, lo.z),
                ]),
                // +Y
                (SIMD3(0, 1, 0), [
                    SIMD3(lo.x, hi.y, hi.z), SIMD3(hi.x, hi.y, hi.z),
                    SIMD3(hi.x, hi.y, lo.z), SIMD3(lo.x, hi.y, lo.z),
                ]),
                // -Y
                (SIMD3(0, -1, 0), [
                    SIMD3(lo.x, lo.y, lo.z), SIMD3(hi.x, lo.y, lo.z),
                    SIMD3(hi.x, lo.y, hi.z), SIMD3(lo.x, lo.y, hi.z),
                ]),
                // +X
                (SIMD3(1, 0, 0), [
                    SIMD3(hi.x, lo.y, hi.z), SIMD3(hi.x, lo.y, lo.z),
                    SIMD3(hi.x, hi.y, lo.z), SIMD3(hi.x, hi.y, hi.z),
                ]),
                // -X
                (SIMD3(-1, 0, 0), [
                    SIMD3(lo.x, lo.y, lo.z), SIMD3(lo.x, lo.y, hi.z),
                    SIMD3(lo.x, hi.y, hi.z), SIMD3(lo.x, hi.y, lo.z),
                ]),
            ]
            for (normal, quad) in faces {
                let base = UInt32(vertices.count)
                for p in quad {
                    vertices.append(p)
                    normals.append(normal)
                    colors.append(color)
                }
                indices.append(contentsOf: [base, base + 1, base + 2, base, base + 2, base + 3])
            }
        }
    }

    private func surfaceArea(vertices: [SIMD3<Float>], indices: [UInt32]) -> Float {
        var total: Float = 0
        for i in stride(from: 0, to: indices.count, by: 3) {
            let p0 = vertices[Int(indices[i])]
            let p1 = vertices[Int(indices[i + 1])]
            let p2 = vertices[Int(indices[i + 2])]
            total += 0.5 * simd_length(simd_cross(p1 - p0, p2 - p0))
        }
        return total
    }

    private func makeSixMeterLadderChassis(device: MTLDevice) throws -> CADTrackingMesh {
        var raw = RawMesh()
        // Two 6-meter-long longitudinal chassis rails (each face is 2 long 6m triangles!)
        raw.appendBox(min: SIMD3(-3.0, -1.1, 0.25), max: SIMD3(3.0, -0.85, 0.55), color: SIMD3(0.3, 0.35, 0.4))
        raw.appendBox(min: SIMD3(-3.0,  0.85, 0.25), max: SIMD3(3.0,  1.1, 0.55), color: SIMD3(0.3, 0.35, 0.4))
        // Cross-members along X
        for cx in stride(from: Float(-2.8), through: Float(2.8), by: 0.9333) {
            raw.appendBox(min: SIMD3(cx - 0.08, -0.85, 0.30), max: SIMD3(cx + 0.08, 0.85, 0.50), color: SIMD3(0.5, 0.5, 0.55))
        }
        // Front axle assembly (+X end)
        raw.appendBox(min: SIMD3(1.8, -1.05, 0.0), max: SIMD3(2.6, 1.05, 0.85), color: SIMD3(0.7, 0.4, 0.2))
        // Mid battery pack (center)
        raw.appendBox(min: SIMD3(-0.7, -0.75, 0.10), max: SIMD3(0.7, 0.75, 0.70), color: SIMD3(0.2, 0.5, 0.7))
        // Rear engine cradle (-X end)
        raw.appendBox(min: SIMD3(-2.9, -0.95, 0.05), max: SIMD3(-1.7, 0.95, 0.80), color: SIMD3(0.6, 0.25, 0.25))
        return try CADTrackingMesh(
            vertices: raw.vertices,
            normals: raw.normals,
            colors: raw.colors,
            indices: raw.indices,
            device: device
        )
    }

    // MARK: - Sutherland-Hodgman Clipping Tests

    func testSutherlandHodgmanClipsLongSixMeterBeamExactly() {
        // 6-meter beam made of only 2 long triangles per face (12 triangles total).
        // Add a linear color gradient along X so we verify color interpolation too.
        var raw = RawMesh()
        raw.appendBox(min: SIMD3(-3.0, -0.1, 0.0), max: SIMD3(3.0, 0.1, 0.2))
        for i in 0..<raw.vertices.count {
            let t = (raw.vertices[i].x + 3.0) / 6.0
            raw.colors[i] = SIMD3(t, 1.0 - t, 0.5)
        }
        let fullArea = surfaceArea(vertices: raw.vertices, indices: raw.indices)
        // Expected box surface area: 2*(6*0.2 + 6*0.2 + 0.2*0.2) = 4.88 m^2
        XCTAssertEqual(fullArea, 4.88, accuracy: 1e-4)

        // Clip a single 2-meter end slab x in [+1.0, +3.0]
        let lo = SIMD3<Float>(1.0, -0.5, -0.5)
        let hi = SIMD3<Float>(3.0, 0.5, 0.5)
        let clipped = CADZonePartitioner.clipMeshToAABB(
            vertices: raw.vertices,
            normals: raw.normals,
            colors: raw.colors,
            indices: raw.indices,
            minBounds: lo,
            maxBounds: hi
        )
        XCTAssertGreaterThanOrEqual(clipped.indices.count, 30)
        for v in clipped.vertices {
            XCTAssertGreaterThanOrEqual(v.x, lo.x - 1e-6)
            XCTAssertLessThanOrEqual(v.x, hi.x + 1e-6)
            XCTAssertGreaterThanOrEqual(v.y, lo.y - 1e-6)
            XCTAssertLessThanOrEqual(v.y, hi.y + 1e-6)
            XCTAssertGreaterThanOrEqual(v.z, lo.z - 1e-6)
            XCTAssertLessThanOrEqual(v.z, hi.z + 1e-6)
        }
        for n in clipped.normals {
            XCTAssertEqual(simd_length(n), 1.0, accuracy: 1e-5)
        }
        // Check color interpolation at the x == +1.0 cut plane (t = 4/6 = 2/3)
        let cutPlaneVertices = zip(clipped.vertices, clipped.colors).filter { abs($0.0.x - 1.0) < 1e-5 }
        XCTAssertFalse(cutPlaneVertices.isEmpty)
        for (_, color) in cutPlaneVertices {
            XCTAssertEqual(color.x, 4.0 / 6.0, accuracy: 1e-4)
            XCTAssertEqual(color.y, 2.0 / 6.0, accuracy: 1e-4)
            XCTAssertEqual(color.z, 0.5, accuracy: 1e-4)
        }
        // Expected area of x in [+1, +3]: 4 long sides (4 * 2.0 * 0.2 = 1.6) + 1 end cap (+3: 0.04) = 1.64 m^2
        let slabArea = surfaceArea(vertices: clipped.vertices, indices: clipped.indices)
        XCTAssertEqual(slabArea, 1.64, accuracy: 1e-4)

        // Exact area conservation across 3 disjoint slabs covering [-3, +3]
        let slabs: [(Float, Float)] = [(-3.0, -1.0), (-1.0, 1.0), (1.0, 3.0)]
        var sumSlabArea: Float = 0
        for (x0, x1) in slabs {
            let s = CADZonePartitioner.clipMeshToAABB(
                vertices: raw.vertices,
                normals: raw.normals,
                colors: raw.colors,
                indices: raw.indices,
                minBounds: SIMD3(x0, -0.5, -0.5),
                maxBounds: SIMD3(x1, 0.5, 0.5)
            )
            sumSlabArea += surfaceArea(vertices: s.vertices, indices: s.indices)
        }
        XCTAssertEqual(sumSlabArea, fullArea, accuracy: 1e-4)
    }

    // MARK: - Partitioning & Full-Chassis Coordinate Lift Tests

    func testPartitionSixMeterBusChassisAndExactFullCoordinateLift() throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal device unavailable")
        }
        let fullMesh = try makeSixMeterLadderChassis(device: device)
        XCTAssertGreaterThan(fullMesh.diameter, 6.4)

        let zones = CADZonePartitioner.partition(mesh: fullMesh, device: device)
        XCTAssertGreaterThanOrEqual(zones.count, 3)
        XCTAssertLessThanOrEqual(zones.count, 6)

        // Verify local zone geometry bounds, diameter reduction, and overlap
        for zone in zones {
            XCTAssertLessThan(zone.mesh.diameter, 3.0, "Zone \(zone.name) diameter should be < 3.0 m")
            XCTAssertGreaterThanOrEqual(zone.mesh.indices.count, 30)
            for v in zone.mesh.vertices {
                XCTAssertGreaterThanOrEqual(v.x, zone.minBounds.x - 1e-5)
                XCTAssertLessThanOrEqual(v.x, zone.maxBounds.x + 1e-5)
                XCTAssertGreaterThanOrEqual(v.y, zone.minBounds.y - 1e-5)
                XCTAssertLessThanOrEqual(v.y, zone.maxBounds.y + 1e-5)
                XCTAssertGreaterThanOrEqual(v.z, zone.minBounds.z - 1e-5)
                XCTAssertLessThanOrEqual(v.z, zone.maxBounds.z + 1e-5)
            }
        }
        for i in 0..<(zones.count - 1) {
            XCTAssertGreaterThan(
                zones[i].maxBounds.x,
                zones[i + 1].minBounds.x + 0.1,
                "Adjacent zones \(i) and \(i + 1) should overlap along X"
            )
        }

        // Verify exact full-chassis pose lift for an arbitrary 6-DoF rigid pose
        let q = simd_normalize(simd_quatf(angle: 0.73, axis: simd_normalize(SIMD3<Float>(0.3, -0.8, 0.5))))
        var gtFullPose = simd_float4x4(q)
        gtFullPose.columns.3 = SIMD4<Float>(-2.15, 0.35, 2.40, 1.0)

        for zone in zones {
            let zonePoseCentered = PoseMath.centeredPose(
                fromOriginal: gtFullPose,
                modelCenter: zone.mesh.modelCenter
            )
            // Verify centered zone vertex transforms to the exact same camera-space point as full CAD
            let sampleVert = zone.mesh.vertices[0]
            let centeredVert = sampleVert - zone.mesh.modelCenter
            let camFromZone = zonePoseCentered * SIMD4<Float>(centeredVert, 1.0)
            let camFromFull = gtFullPose * SIMD4<Float>(sampleVert, 1.0)
            XCTAssertLessThan(simd_distance(camFromZone, camFromFull), 1e-5)

            // Verify originalCADPose recovers exact full-chassis T_cv_cam_from_fullCAD
            let liftedPose = PoseMath.originalCADPose(
                fromCentered: zonePoseCentered,
                modelCenter: zone.mesh.modelCenter
            )
            for col in 0..<4 {
                for row in 0..<4 {
                    XCTAssertEqual(
                        liftedPose[col][row],
                        gtFullPose[col][row],
                        accuracy: 1e-5,
                        "Lifted pose mismatch at [\(col)][\(row)] for \(zone.name)"
                    )
                }
            }
        }
    }

    func testPartitionIndustrialFrame1_5mSplitsIntoTwoOverlappingHalves() throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal device unavailable")
        }
        var raw = RawMesh()
        // 1.5 x 0.8 x 0.6 m frame (diagonal 1.80 m >= 1.6 m, max single axis 1.5 m)
        raw.appendBox(min: SIMD3(-0.75, -0.40, 0.0), max: SIMD3(0.75, -0.32, 0.60))
        raw.appendBox(min: SIMD3(-0.75,  0.32, 0.0), max: SIMD3(0.75,  0.40, 0.60))
        raw.appendBox(min: SIMD3(-0.75, -0.32, 0.0), max: SIMD3(-0.67, 0.32, 0.60))
        raw.appendBox(min: SIMD3( 0.67, -0.32, 0.0), max: SIMD3( 0.75, 0.32, 0.60))
        let frameMesh = try CADTrackingMesh(
            vertices: raw.vertices,
            normals: raw.normals,
            colors: raw.colors,
            indices: raw.indices,
            device: device
        )
        XCTAssertGreaterThan(frameMesh.diameter, 1.75)

        let zones = CADZonePartitioner.partition(mesh: frameMesh, device: device)
        XCTAssertEqual(zones.count, 2)
        for zone in zones {
            XCTAssertLessThan(zone.mesh.diameter, 1.5)
        }
        XCTAssertGreaterThan(zones[0].maxBounds.x, zones[1].minBounds.x + 0.3)
    }

    func testTwelveMeterBusZoneCapAndCoverage() {
        let aabbs = CADZonePartitioner.computeZoneAABBs(
            minBounds: SIMD3(-6.0, -1.25, 0.0),
            maxBounds: SIMD3(6.0, 1.25, 1.2)
        )
        XCTAssertGreaterThanOrEqual(aabbs.count, 4)
        XCTAssertLessThanOrEqual(aabbs.count, CADZonePartitionConfig.default.maxZones)
        let minX = aabbs.map(\.min.x).min() ?? 0
        let maxX = aabbs.map(\.max.x).max() ?? 0
        let minY = aabbs.map(\.min.y).min() ?? 0
        let maxY = aabbs.map(\.max.y).max() ?? 0
        XCTAssertEqual(minX, -6.0, accuracy: 1e-5)
        XCTAssertEqual(maxX, 6.0, accuracy: 1e-5)
        XCTAssertEqual(minY, -1.25, accuracy: 1e-5)
        XCTAssertEqual(maxY, 1.25, accuracy: 1e-5)
    }

    func testSmallMeshesProduceZeroZones() throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal device unavailable")
        }
        var raw = RawMesh()
        // Typical 35 cm handheld/tabletop CAD part
        raw.appendBox(min: SIMD3(-0.15, -0.10, 0.0), max: SIMD3(0.15, 0.10, 0.15))
        let smallMesh = try CADTrackingMesh(
            vertices: raw.vertices,
            normals: raw.normals,
            colors: raw.colors,
            indices: raw.indices,
            device: device
        )
        XCTAssertLessThan(smallMesh.diameter, 1.6)
        XCTAssertTrue(CADZonePartitioner.partition(mesh: smallMesh, device: device).isEmpty)

        // Even a 1.0 x 0.6 x 0.4 m part (diagonal 1.23 m < 1.6 m) should produce 0 zones
        XCTAssertTrue(
            CADZonePartitioner.computeZoneAABBs(
                minBounds: SIMD3(-0.5, -0.3, 0.0),
                maxBounds: SIMD3(0.5, 0.3, 0.4)
            ).isEmpty
        )
    }

    // MARK: - Multi-view large-CAD zone routing and restoration

    func testMultiViewZoneRankingPrefersJointlyVisibleZoneAndFiltersInvalid() {
        let reference = [
            DINOv2CadDetector.ZoneRoutingScore(zoneIndex: 0, routingScore: 0.35, rawPeakScore: 0.30, presenceScore: 0.30),
            DINOv2CadDetector.ZoneRoutingScore(zoneIndex: 1, routingScore: 0.20, rawPeakScore: 0.18, presenceScore: 0.18),
            DINOv2CadDetector.ZoneRoutingScore(zoneIndex: 2, routingScore: 0.30, rawPeakScore: 0.25, presenceScore: 0.25),
            // Invalid raw peak must be filtered out even with the highest routing score.
            DINOv2CadDetector.ZoneRoutingScore(zoneIndex: 3, routingScore: 0.90, rawPeakScore: -0.60, presenceScore: 0.0),
        ]
        let supportA = [
            DINOv2CadDetector.ZoneRoutingScore(zoneIndex: 0, routingScore: 0.05, rawPeakScore: 0.05, presenceScore: 0.05),
            DINOv2CadDetector.ZoneRoutingScore(zoneIndex: 1, routingScore: 0.34, rawPeakScore: 0.30, presenceScore: 0.30),
            DINOv2CadDetector.ZoneRoutingScore(zoneIndex: 2, routingScore: 0.10, rawPeakScore: 0.10, presenceScore: 0.10),
        ]
        let supportB = [
            DINOv2CadDetector.ZoneRoutingScore(zoneIndex: 0, routingScore: 0.05, rawPeakScore: 0.05, presenceScore: 0.05),
            DINOv2CadDetector.ZoneRoutingScore(zoneIndex: 1, routingScore: 0.32, rawPeakScore: 0.28, presenceScore: 0.28),
            DINOv2CadDetector.ZoneRoutingScore(zoneIndex: 2, routingScore: 0.10, rawPeakScore: 0.10, presenceScore: 0.10),
        ]
        // Combined: zone1 = 0.60*0.20 + 0.40*0.33 = 0.252; zone0 = 0.23; zone2 = 0.22.
        let shortlist = MeshLockAligner.rankMultiViewZoneCandidates(
            referenceScores: reference, supportingScores: [supportA, supportB], maxCandidates: 2
        )
        XCTAssertEqual(shortlist.map(\.zoneIndex), [1, 0])
        XCTAssertEqual(shortlist[0].supportMeanScore, 0.33, accuracy: 1e-5)
        XCTAssertFalse(shortlist.contains { $0.zoneIndex == 3 })
        XCTAssertEqual(
            MeshLockAligner.rankMultiViewZoneCandidates(
                referenceScores: reference, supportingScores: [supportA, supportB], maxCandidates: 1
            ).map(\.zoneIndex),
            [1]
        )
        // Without supporting evidence the reference routing score alone ranks the zones.
        XCTAssertEqual(
            MeshLockAligner.rankMultiViewZoneCandidates(
                referenceScores: reference, supportingScores: [], maxCandidates: 1
            ).map(\.zoneIndex),
            [0]
        )
        XCTAssertTrue(MeshLockAligner.rankMultiViewZoneCandidates(
            referenceScores: [DINOv2CadDetector.ZoneRoutingScore(
                zoneIndex: 0, routingScore: 0.9, rawPeakScore: -0.7, presenceScore: 0
            )],
            supportingScores: []
        ).isEmpty)
    }

    func testWithRestoredStateAlwaysRestoresAfterSuccessFailureAndThrow() throws {
        struct ExpectedError: Error {}
        var events: [String] = []
        let value = try MeshLockAligner.withRestoredState(
            apply: { events.append("apply") },
            restore: { events.append("restore") },
            body: { events.append("body"); return 42 }
        )
        XCTAssertEqual(value, 42)
        XCTAssertEqual(events, ["apply", "body", "restore"])

        events = []
        XCTAssertThrowsError(try MeshLockAligner.withRestoredState(
            apply: { events.append("apply") },
            restore: { events.append("restore") },
            body: { events.append("body"); throw ExpectedError() }
        ))
        XCTAssertEqual(events, ["apply", "body", "restore"])

        // Even an apply failure must restore the full-CAD template bank / mesh.
        events = []
        XCTAssertThrowsError(try MeshLockAligner.withRestoredState(
            apply: { events.append("apply"); throw ExpectedError() },
            restore: { events.append("restore") },
            body: { events.append("body") }
        ))
        XCTAssertEqual(events, ["apply", "restore"])
    }
}
