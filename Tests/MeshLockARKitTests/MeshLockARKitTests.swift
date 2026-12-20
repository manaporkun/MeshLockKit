import MeshLockARKit
import MeshLockKit
import simd
import XCTest

final class MeshLockARKitTests: XCTestCase {
    func testDisplayOrientationRotation90CW() {
        XCTAssertEqual(MeshLockDisplayOrientation.landscapeRight.rotation90CW, 0)
        XCTAssertEqual(MeshLockDisplayOrientation.portrait.rotation90CW, 1)
        XCTAssertEqual(MeshLockDisplayOrientation.landscapeLeft.rotation90CW, 2)
        XCTAssertEqual(MeshLockDisplayOrientation.portraitUpsideDown.rotation90CW, 3)
        XCTAssertEqual(MeshLockDisplayOrientation.allCases.count, 4)
    }

    func testMissingSceneDepthHasDescription() throws {
        let description = try XCTUnwrap(MeshLockARKitError.missingSceneDepth.errorDescription)
        XCTAssertFalse(description.isEmpty)
    }

    func testBridgeMatchesPoseMath() {
        var arkitWorldFromCam = matrix_identity_float4x4
        arkitWorldFromCam.columns.0 = SIMD4<Float>(0.8, 0.1, -0.6, 0)
        arkitWorldFromCam.columns.1 = SIMD4<Float>(-0.1, 0.99, 0.05, 0)
        arkitWorldFromCam.columns.2 = SIMD4<Float>(0.6, 0.02, 0.8, 0)
        arkitWorldFromCam.columns.3 = SIMD4<Float>(0.3, 1.2, -0.7, 1)

        var cvCamFromCAD = matrix_identity_float4x4
        cvCamFromCAD.columns.0 = SIMD4<Float>(0, 1, 0, 0)
        cvCamFromCAD.columns.1 = SIMD4<Float>(0, 0, 1, 0)
        cvCamFromCAD.columns.2 = SIMD4<Float>(1, 0, 0, 0)
        cvCamFromCAD.columns.3 = SIMD4<Float>(0.1, -0.2, 0.5, 1)

        XCTAssertEqual(
            MeshLockARKitBridge.arkitWorldFromCAD(
                arkitWorldFromCam: arkitWorldFromCam,
                cvCamFromCAD: cvCamFromCAD
            ),
            PoseMath.arkitWorldFromCAD(
                arkitWorldFromCam: arkitWorldFromCam,
                cvCamFromCAD: cvCamFromCAD
            )
        )
        XCTAssertEqual(
            MeshLockARKitBridge.gravityUpInOpenCVCam(arkitWorldFromCam: arkitWorldFromCam),
            PoseMath.gravityUpInOpenCVCam(arkitWorldFromCam: arkitWorldFromCam)
        )
    }
}
