import simd
import XCTest
@testable import MeshLockKit

final class HalfTurnDepthTests: XCTestCase {
    private let size = 48
    private let radius: Float = 0.1

    private func surface(raised: Bool, bias: Float = 0, tilt: Float = 0) -> [Float] {
        var plane = [Float](repeating: 0, count: size * size)
        for y in 4..<(size - 4) {
            for x in 4..<(size - 4) {
                let relief: Float = raised && (10..<22).contains(x) && (14..<28).contains(y) ? 0.009 : 0
                let u = (Float(x) + 0.5) / Float(size) - 0.5
                plane[y * size + x] = (-0.035 - relief + bias + tilt * u) / radius
            }
        }
        return plane
    }

    private func withCrop(
        _ reference: [Float], _ other: [Float], observed: [Float], size: Int? = nil,
        _ body: (HalfTurnDepth.Crop, UnsafeBufferPointer<Float>) throws -> Void
    ) rethrows {
        try observed.withUnsafeBufferPointer { observation in
            try reference.withUnsafeBufferPointer { ref in
                try other.withUnsafeBufferPointer { alt in
                    try body(HalfTurnDepth.Crop(
                        size: size ?? self.size, radius: radius, observed: observation, reference: ref
                    ), alt)
                }
            }
        }
    }

    func testVisibleReliefSurvivesDepthBiasTiltAndDropouts() throws {
        let detailed = surface(raised: true)
        let flat = surface(raised: false)
        var measured = surface(raised: true, bias: 0.004, tilt: 0.012)
        for i in stride(from: 0, to: measured.count, by: 13) { measured[i] = 0 }
        measured[15 * size + 12] = .nan
        measured[16 * size + 13] = .infinity
        measured[17 * size + 14] = -1.5

        try withCrop(detailed, flat, observed: measured) { crop, other in
            let preferred = try XCTUnwrap(crop.fit(crop.reference))
            let inverse = try XCTUnwrap(crop.fit(other))
            XCTAssertEqual(preferred.plane.z, 0.004, accuracy: 0.0002)
            XCTAssertEqual(preferred.plane.x, 0.012, accuracy: 0.002)
            XCTAssertTrue(crop.confirms(preferred, over: inverse, other: other))
        }
        try withCrop(flat, detailed, observed: measured) { crop, other in
            let wrong = try XCTUnwrap(crop.fit(crop.reference))
            let correct = try XCTUnwrap(crop.fit(other))
            XCTAssertFalse(crop.confirms(wrong, over: correct, other: other))
        }
    }

    func testFlatOrSymmetricSurfacesCannotSupplyOrientationEvidence() throws {
        let flat = surface(raised: false)
        for other in [flat, surface(raised: false, bias: 0.010)] {
            try withCrop(flat, other, observed: flat) { crop, alt in
                let a = try XCTUnwrap(crop.fit(crop.reference))
                let b = try XCTUnwrap(crop.fit(alt))
                XCTAssertFalse(crop.confirms(a, over: b, other: alt))
            }
        }
    }

    func testPrecheckSkipsIdenticalSurfacesAndIgnoresInvalidRenderSamples() {
        let flat = surface(raised: false)
        var damaged = flat
        for i in stride(from: 0, to: flat.count, by: 13) { damaged[i] = .infinity }
        withCrop(flat, damaged, observed: flat) { crop, alt in
            XCTAssertNotNil(crop.fit(alt))
            XCTAssertNil(crop.fit(alt, requireRelief: true))
        }
        withCrop(flat, surface(raised: true), observed: flat) { crop, alt in
            XCTAssertNotNil(crop.fit(alt, requireRelief: true))
        }
    }

    func testUnrelatedSilhouettesSparseDepthAndShortInputsFailClosed() throws {
        let flat = surface(raised: false)
        var cropped = flat
        for i in 0..<(size * size / 2) { cropped[i] = 0 }
        withCrop(flat, cropped, observed: flat) { crop, other in
            XCTAssertNil(crop.fit(other))
        }
        let missing = [Float](repeating: .nan, count: flat.count)
        withCrop(flat, flat, observed: missing) { crop, other in
            XCTAssertNil(crop.fit(other))
        }
        withCrop(flat, [0], observed: flat) { crop, other in
            XCTAssertNil(crop.fit(other))
        }
        withCrop(flat, flat, observed: flat, size: .max) { crop, other in
            XCTAssertNil(crop.fit(other))
        }
    }

    func testPrincipalHalfTurnsAreTheirOwnInversesAboutTheCADCenter() {
        var pose = simd_float4x4(simd_quatf(angle: 0.6, axis: simd_normalize(SIMD3(1, 2, 3))))
        pose.columns.3 = SIMD4(0.13, -0.02, 0.72, 1)
        let turns = FoundationPoseEngine.localHalfTurns
        XCTAssertEqual(turns.count, 3)
        for turn in turns {
            let flipped = pose * turn
            XCTAssertEqual(flipped.columns.3, pose.columns.3)
            XCTAssertEqual(turn.determinant, 1)
            XCTAssertEqual(flipped * turn, pose)
            XCTAssertFalse(FoundationPoseEngine.agreesLocally(flipped, with: pose))
        }
    }
}
