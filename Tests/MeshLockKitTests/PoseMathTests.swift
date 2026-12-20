import XCTest
import simd
@testable import MeshLockKit

final class PoseMathTests: XCTestCase {
    private func assertOrthonormal(_ r: simd_float3x3, accuracy: Float = 1e-4, file: StaticString = #filePath, line: UInt = #line) {
        let shouldBeI = r.transpose * r
        for c in 0..<3 {
            for row in 0..<3 {
                let expected: Float = (c == row) ? 1 : 0
                XCTAssertEqual(shouldBeI[c][row], expected, accuracy: accuracy, file: file, line: line)
            }
        }
        XCTAssertEqual(simd_determinant(r), 1, accuracy: accuracy, file: file, line: line)
    }

    func testSo3ExpMapZeroIsIdentity() {
        let r = PoseMath.so3ExpMap(.zero)
        assertOrthonormal(r, accuracy: 1e-6)
        XCTAssertEqual(r.columns.0.x, 1, accuracy: 1e-6)
        XCTAssertEqual(r.columns.1.y, 1, accuracy: 1e-6)
        XCTAssertEqual(r.columns.2.z, 1, accuracy: 1e-6)
    }

    func testSo3ExpMapQuarterTurnAboutZ() {
        let r = PoseMath.so3ExpMap(SIMD3<Float>(0, 0, Float.pi / 2))
        assertOrthonormal(r)
        // +X axis rotates onto +Y for a +90° rotation about +Z (right-handed).
        let x = r * SIMD3<Float>(1, 0, 0)
        XCTAssertEqual(x.x, 0, accuracy: 1e-5)
        XCTAssertEqual(x.y, 1, accuracy: 1e-5)
        XCTAssertEqual(x.z, 0, accuracy: 1e-5)
    }

    func testSo3ExpMapArbitraryAxisIsRotation() {
        assertOrthonormal(PoseMath.so3ExpMap(SIMD3<Float>(0.3, -0.8, 1.9)))
        assertOrthonormal(PoseMath.so3ExpMap(SIMD3<Float>(-2.5, 0.1, 0.4)))
    }

    func testApplyRefineDeltaZeroIsIdentity() {
        let pose = simd_float4x4(columns: (
            SIMD4<Float>(1, 0, 0, 0), SIMD4<Float>(0, 1, 0, 0),
            SIMD4<Float>(0, 0, 1, 0), SIMD4<Float>(0.1, -0.2, 0.6, 1)
        ))
        let out = PoseMath.applyRefineDelta(poseCentered: pose, transOut: .zero, rotOut: .zero, meshDiameter: 0.2)
        XCTAssertEqual(out.columns.3.x, 0.1, accuracy: 1e-5)
        XCTAssertEqual(out.columns.3.y, -0.2, accuracy: 1e-5)
        XCTAssertEqual(out.columns.3.z, 0.6, accuracy: 1e-5)
        XCTAssertEqual(out.columns.0.x, 1, accuracy: 1e-5)
    }

    func testApplyRefineDeltaTranslationScalesWithDiameter() {
        let pose = matrix_identity_float4x4
        let out = PoseMath.applyRefineDelta(
            poseCentered: pose, transOut: SIMD3<Float>(1, 0, 0), rotOut: .zero, meshDiameter: 0.2
        )
        // dt = transOut * diameter * 0.5 = 0.1 m along +X.
        XCTAssertEqual(out.columns.3.x, 0.1, accuracy: 1e-5)
        XCTAssertEqual(out.columns.3.y, 0, accuracy: 1e-5)
    }

    func testArkitWorldFromCADRoundTrip() {
        // Non-trivial camera world transform and CAD pose.
        let camRot = PoseMath.so3ExpMap(SIMD3<Float>(0.2, -0.5, 0.9))
        let worldFromCam = simd_float4x4(columns: (
            SIMD4<Float>(camRot.columns.0, 0), SIMD4<Float>(camRot.columns.1, 0),
            SIMD4<Float>(camRot.columns.2, 0), SIMD4<Float>(1.0, 2.0, 3.0, 1)
        ))
        let cadRot = PoseMath.so3ExpMap(SIMD3<Float>(-0.4, 0.7, 0.1))
        let cvCamFromCAD = simd_float4x4(columns: (
            SIMD4<Float>(cadRot.columns.0, 0), SIMD4<Float>(cadRot.columns.1, 0),
            SIMD4<Float>(cadRot.columns.2, 0), SIMD4<Float>(0.05, -0.03, 0.45, 1)
        ))
        let world = PoseMath.arkitWorldFromCAD(arkitWorldFromCam: worldFromCam, cvCamFromCAD: cvCamFromCAD)
        let back = PoseMath.cvCamFromCAD(arkitWorldFromCam: worldFromCam, arkitWorldFromCAD: world)
        for c in 0..<4 {
            for r in 0..<4 {
                XCTAssertEqual(back[c][r], cvCamFromCAD[c][r], accuracy: 1e-5, "mismatch at [\(c)][\(r)]")
            }
        }
    }

    func testCenteredOriginalPoseRoundTrip() {
        let center = SIMD3<Float>(0.01, 0.02, 0.03)
        let rot = PoseMath.so3ExpMap(SIMD3<Float>(0.1, 0.2, 0.3))
        let original = simd_float4x4(columns: (
            SIMD4<Float>(rot.columns.0, 0), SIMD4<Float>(rot.columns.1, 0),
            SIMD4<Float>(rot.columns.2, 0), SIMD4<Float>(0, 0, 0.5, 1)
        ))
        let centered = PoseMath.centeredPose(fromOriginal: original, modelCenter: center)
        let back = PoseMath.originalCADPose(fromCentered: centered, modelCenter: center)
        for c in 0..<4 {
            for r in 0..<4 {
                XCTAssertEqual(back[c][r], original[c][r], accuracy: 1e-6)
            }
        }
    }

    func testExpandViewpointPriors() {
        let prior = matrix_identity_float3x3
        let expanded = PoseMath.expandViewpointPriors([prior], inplaneSteps: 4)
        XCTAssertEqual(expanded.count, 4)
        // First expansion is the untouched prior (0° twist).
        XCTAssertEqual(expanded[0].columns.0.x, 1, accuracy: 1e-6)
        XCTAssertEqual(expanded[0].columns.1.y, 1, accuracy: 1e-6)
        for r in expanded { assertOrthonormal(r) }
        // Twists preserve the view direction (third row direction of R_cam_from_cad
        // premultiplied by RotZ keeps the +Z camera axis mapping's z-components).
        XCTAssertEqual(PoseMath.expandViewpointPriors([], inplaneSteps: 3).count, 0)
        XCTAssertEqual(PoseMath.expandViewpointPriors([prior, prior], inplaneSteps: 3).count, 6)
    }

    func testMakeHybridRotationGridCountsWithoutPriors() {
        let grid = PoseMath.makeHybridRotationGrid(
            gravityUpInCvCam: SIMD3<Float>(0, -1, 0),
            uprightYaws: 16, sphereViews: 16, inplaneSteps: 3
        )
        XCTAssertEqual(grid.count, 16 + 16 * 3)
        for r in grid { assertOrthonormal(r) }
    }

    func testMakeHybridRotationGridPriorsComeFirstAndDedupe() {
        let prior = matrix_identity_float3x3
        let grid = PoseMath.makeHybridRotationGrid(
            gravityUpInCvCam: SIMD3<Float>(0, -1, 0),
            uprightYaws: 16, sphereViews: 16, inplaneSteps: 3,
            priorRotations: [prior], priorInplaneSteps: 3
        )
        XCTAssertGreaterThanOrEqual(grid.count, 3)
        XCTAssertLessThanOrEqual(grid.count, 3 + 16 + 16 * 3)
        // First entry is the exact prior.
        XCTAssertEqual(grid[0].columns.0.x, 1, accuracy: 1e-6)
        XCTAssertEqual(grid[0].columns.1.y, 1, accuracy: 1e-6)
        XCTAssertEqual(grid[0].columns.2.z, 1, accuracy: 1e-6)
        for r in grid { assertOrthonormal(r) }
    }

    func testMissingGravityKeepsLevelCameraRingAndSphereFinite() {
        func grid(_ up: SIMD3<Float>) -> [simd_float3x3] {
            PoseMath.makeHybridRotationGrid(
                gravityUpInCvCam: up, uprightYaws: 8, sphereViews: 6, inplaneSteps: 3
            )
        }
        let level = grid(SIMD3(0, -1, 0))
        for up: SIMD3<Float> in [.zero, SIMD3(1e-9, 0, 0), SIMD3(.nan, 0, 0), SIMD3(0, .infinity, 0)] {
            let actual = grid(up)
            XCTAssertEqual(actual.count, 26)
            for (r, reference) in zip(actual, level) {
                assertOrthonormal(r)
                for c in 0..<3 { XCTAssertEqual(r[c], reference[c]) }
            }
        }
    }

    func testGravityUprightRingAlignsCADZWithGravityUp() {
        let up = SIMD3<Float>(0, -1, 0) // camera looking horizontally, up = -Y in OpenCV cam
        let grid = PoseMath.makeHybridRotationGrid(
            gravityUpInCvCam: up, uprightYaws: 8, sphereViews: 0, inplaneSteps: 1
        )
        XCTAssertEqual(grid.count, 8)
        for r in grid {
            // CAD +Z (third column) must stay aligned with gravity-up for the upright ring.
            XCTAssertEqual(simd_dot(r.columns.2, up), 1, accuracy: 1e-4)
        }
    }

    func testSensorPriorRotationPortrait() {
        // Landscape (k=0): identity mapping.
        let tpl = PoseMath.so3ExpMap(SIMD3<Float>(0.2, 0.3, 0.4))
        let land = PoseMath.sensorPriorRotation(templateRotation: tpl, rotation90CW: 0)
        for c in 0..<3 {
            for r in 0..<3 {
                XCTAssertEqual(land[c][r], tpl[c][r], accuracy: 1e-6)
            }
        }
        // Portrait (k=1) of identity template = RotZ(-90°).
        let port = PoseMath.sensorPriorRotation(templateRotation: matrix_identity_float3x3, rotation90CW: 1)
        let x = port * SIMD3<Float>(1, 0, 0)
        XCTAssertEqual(x.x, 0, accuracy: 1e-5)
        XCTAssertEqual(x.y, -1, accuracy: 1e-5)
    }

    func testComputeCropWindowContainsCenter() {
        let pose = simd_float4x4(columns: (
            SIMD4<Float>(1, 0, 0, 0), SIMD4<Float>(0, 1, 0, 0),
            SIMD4<Float>(0, 0, 1, 0), SIMD4<Float>(0, 0, 0.5, 1)
        ))
        let K = simd_float3x3(columns: (
            SIMD3<Float>(1000, 0, 0), SIMD3<Float>(0, 1000, 0), SIMD3<Float>(640, 480, 1)
        ))
        let crop = PoseMath.computeCropWindow(poseCentered: pose, K: K, meshDiameter: 0.2, cropRatio: 1.2)
        XCTAssertLessThan(crop.left, 640)
        XCTAssertGreaterThan(crop.right, 640)
        XCTAssertLessThan(crop.top, 480)
        XCTAssertGreaterThan(crop.bottom, 480)
        XCTAssertEqual(crop.outSize, 160)
    }

    func testBlendRigidEndpoints() {
        let a = matrix_identity_float4x4
        var b = matrix_identity_float4x4
        b.columns.3 = SIMD4<Float>(1, 2, 3, 1)
        let mid = PoseMath.blendRigid(from: a, to: b, alpha: 0.5)
        XCTAssertEqual(mid.columns.3.x, 0.5, accuracy: 1e-5)
        XCTAssertEqual(mid.columns.3.y, 1.0, accuracy: 1e-5)
        let atA = PoseMath.blendRigid(from: a, to: b, alpha: 0)
        XCTAssertEqual(atA.columns.3.x, 0, accuracy: 1e-5)
        let atB = PoseMath.blendRigid(from: a, to: b, alpha: 1)
        XCTAssertEqual(atB.columns.3.z, 3, accuracy: 1e-5)
    }
}
