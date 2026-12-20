import XCTest
@testable import MeshLockKit

final class DINOv2CadDetectorTests: XCTestCase {
    func testQuarterTurnRecoveryUsesTheCalibratedThresholdAndForegroundEvidence() {
        func retry(
            _ peak: Float, minimum: Float = 0.34, partial: Bool = true,
            fraction: Float = 0.4, similarity: Float = 0.4,
            plane: Float? = 0.3, extent: Float? = 0.19
        ) -> Bool {
            let mask = ForegroundSegmentationResult(
                width: 1, height: 1, mask: [255], supportPlaneHeight: plane,
                foregroundCenterCam: nil, foregroundPixelCount: 1, foregroundExtentMeters: extent, elapsedMs: 0
            )
            let first = DINOv2CadDetector.DetectionResult(
                seedCentersCam: [], primarySeeds: [], secondarySeeds: [], shiftSeeds: [],
                peakScore: peak, isPartialOrClipped: partial, projectedDiameterFraction: fraction,
                isCloseUpView: DINOv2CadDetector.isCloseUpLargeObject(projectedDiameterFraction: fraction),
                globalClsSimilarity: similarity, foregroundExtentMeters: extent,
                priorRotations: [], priorViewIds: [], foregroundMask: mask, elapsedMs: 0
            )
            return first.shouldProbeOtherRotations(minimum: minimum, objectDiameter: 0.2)
        }
        XCTAssertFalse(retry(0.34))
        XCTAssertFalse(retry(.nan))
        XCTAssertTrue(retry(0.31, partial: false, plane: nil, extent: nil))
        XCTAssertTrue(retry(0.28))
        XCTAssertFalse(retry(0.28, minimum: 0.40))
        XCTAssertFalse(retry(0.26))
        XCTAssertFalse(retry(0.28, partial: false))
        XCTAssertFalse(retry(0.28, fraction: 0.2))
        XCTAssertFalse(retry(0.28, fraction: 1))
        XCTAssertFalse(retry(0.28, similarity: -1))
        XCTAssertFalse(retry(0.28, plane: nil))
        XCTAssertFalse(retry(0.28, extent: nil))
        XCTAssertFalse(retry(0.28, extent: 0.14))
        XCTAssertFalse(retry(0.28, extent: 0.26))
    }

    func testDescriptorDimensionAccepts384And768() throws {
        XCTAssertEqual(
            try DINOv2CadDetector.parseDescriptorDimension(
                patchTokensShape: [1, 256, 384],
                clsTokenShape: [1, 384]
            ),
            384
        )
        XCTAssertEqual(
            try DINOv2CadDetector.parseDescriptorDimension(
                patchTokensShape: [1, 256, 768],
                clsTokenShape: [1, 768]
            ),
            768
        )
    }

    func testDescriptorDimensionRejectsMismatchedClsAndPatchDims() {
        XCTAssertThrowsError(
            try DINOv2CadDetector.parseDescriptorDimension(
                patchTokensShape: [1, 256, 768],
                clsTokenShape: [1, 384]
            )
        ) { error in
            let nsError = error as NSError
            XCTAssertEqual(nsError.domain, "DINOv2CadDetector")
            XCTAssertTrue(nsError.localizedDescription.contains("cls_token"))
        }
    }

    func testDescriptorDimensionRejectsWrongPatchCountAndMalformedShapes() {
        for (patchShape, clsShape) in [
            ([1, 196, 384], [1, 384]),
            ([1, 256, 0], [1, 0]),
            ([256, 384], [1, 384]),
            ([1, 256, 384], [384]),
        ] {
            XCTAssertThrowsError(
                try DINOv2CadDetector.parseDescriptorDimension(
                    patchTokensShape: patchShape,
                    clsTokenShape: clsShape
                ),
                "Expected rejection for patch \(patchShape), cls \(clsShape)"
            )
        }
    }
}
