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

    func testUnclippedSmallBlobDoesNotFlagViewClippedOrOccluded() {
        // An unclipped, unoccluded mid-range object must NOT set partial/clipped
        // (preventing smaller wrong CADs from bypassing passesPhysicalAndGlobalPreGate).
        XCTAssertFalse(DINOv2CadDetector.isViewClippedOrOccluded(
            touchesFrameBorder: false,
            projectedDiameterFraction: 0.55,
            hasForegroundOcclusion: false
        ))
        XCTAssertFalse(DINOv2CadDetector.isViewClippedOrOccluded(
            touchesFrameBorder: false,
            projectedDiameterFraction: 0.89,
            hasForegroundOcclusion: false
        ))

        // Frame border touch, oversized framing (>= 0.90), or real foreground occlusion DO flag it.
        XCTAssertTrue(DINOv2CadDetector.isViewClippedOrOccluded(
            touchesFrameBorder: true,
            projectedDiameterFraction: 0.40,
            hasForegroundOcclusion: false
        ))
        XCTAssertTrue(DINOv2CadDetector.isViewClippedOrOccluded(
            touchesFrameBorder: false,
            projectedDiameterFraction: 0.90,
            hasForegroundOcclusion: false
        ))
        XCTAssertTrue(DINOv2CadDetector.isViewClippedOrOccluded(
            touchesFrameBorder: false,
            projectedDiameterFraction: 0.50,
            hasForegroundOcclusion: true
        ))
    }

    func testQuickPresenceDiscriminationHelpersProtectTruePositivesAndDampWrongCADs() {
        // 1. Scene-relative contrast: true peak stands out from background; flat bench damps;
        // frame-filling close-up views (>= 0.90) are never damped.
        XCTAssertEqual(
            DINOv2CadDetector.presenceContrastWeight(
                rawPeak: 0.55, medianValidScore: 0.12, projectedDiameterFraction: 0.55
            ),
            1.0, accuracy: 1e-6
        )
        XCTAssertLessThan(
            DINOv2CadDetector.presenceContrastWeight(
                rawPeak: 0.28, medianValidScore: 0.24, projectedDiameterFraction: 0.50
            ),
            0.65
        )
        XCTAssertEqual(
            DINOv2CadDetector.presenceContrastWeight(
                rawPeak: 0.50, medianValidScore: 0.46, projectedDiameterFraction: 0.95
            ),
            1.0, accuracy: 1e-6
        )

        // 2. Cluster size & viewpoint-voting coherence: coherent multi-patch CAD stays 1.0;
        // single-patch outlier or scattered votes across 24 views damp sharply.
        XCTAssertEqual(
            DINOv2CadDetector.presenceViewCoherenceWeight(
                top3VoteShare: 0.45, activeViewCount: 24, componentPatchCount: 8,
                projectedDiameterFraction: 0.50
            ),
            1.0, accuracy: 1e-6
        )
        XCTAssertLessThan(
            DINOv2CadDetector.presenceViewCoherenceWeight(
                top3VoteShare: 0.15, activeViewCount: 24, componentPatchCount: 8,
                projectedDiameterFraction: 0.50
            ),
            0.70
        )
        XCTAssertLessThan(
            DINOv2CadDetector.presenceViewCoherenceWeight(
                top3VoteShare: 0.60, activeViewCount: 24, componentPatchCount: 1,
                projectedDiameterFraction: 0.50
            ),
            0.60
        )
        // Tiny distant targets (< 0.14) are exempt from the cluster size penalty.
        XCTAssertEqual(
            DINOv2CadDetector.presenceViewCoherenceWeight(
                top3VoteShare: 0.45, activeViewCount: 24, componentPatchCount: 1,
                projectedDiameterFraction: 0.10
            ),
            1.0, accuracy: 1e-6
        )

        // 3. Global CLS similarity: strong CLS or tiny/close-up views stay 1.0;
        // low CLS on an unclipped mid-range wrong CAD damps cleanly.
        XCTAssertEqual(
            DINOv2CadDetector.presenceGlobalClsWeight(
                globalClsSimilarity: 0.42, projectedDiameterFraction: 0.55
            ),
            1.0, accuracy: 1e-6
        )
        XCTAssertEqual(
            DINOv2CadDetector.presenceGlobalClsWeight(
                globalClsSimilarity: 0.05, projectedDiameterFraction: 0.90
            ),
            1.0, accuracy: 1e-6
        )
        XCTAssertEqual(
            DINOv2CadDetector.presenceGlobalClsWeight(
                globalClsSimilarity: 0.05, projectedDiameterFraction: 0.20
            ),
            1.0, accuracy: 1e-6
        )
        XCTAssertLessThan(
            DINOv2CadDetector.presenceGlobalClsWeight(
                globalClsSimilarity: 0.08, projectedDiameterFraction: 0.55
            ),
            0.60
        )

        // 4. Unclipped LiDAR extent sanity: plausible CAD size stays 1.0; gross mismatch damps;
        // frame-clipped or close-up views stay 1.0.
        XCTAssertEqual(
            DINOv2CadDetector.presenceExtentWeight(
                observedExtentMeters: 0.22, objectDiameter: 0.25,
                touchesFrameBorder: false, projectedDiameterFraction: 0.55
            ),
            1.0, accuracy: 1e-6
        )
        XCTAssertLessThan(
            DINOv2CadDetector.presenceExtentWeight(
                observedExtentMeters: 0.04, objectDiameter: 0.25,
                touchesFrameBorder: false, projectedDiameterFraction: 0.55
            ),
            0.80
        )
        XCTAssertLessThan(
            DINOv2CadDetector.presenceExtentWeight(
                observedExtentMeters: 0.80, objectDiameter: 0.25,
                touchesFrameBorder: false, projectedDiameterFraction: 0.55
            ),
            0.75
        )
        XCTAssertEqual(
            DINOv2CadDetector.presenceExtentWeight(
                observedExtentMeters: 0.04, objectDiameter: 0.25,
                touchesFrameBorder: true, projectedDiameterFraction: 0.55
            ),
            1.0, accuracy: 1e-6
        )
        XCTAssertEqual(
            DINOv2CadDetector.presenceExtentWeight(
                observedExtentMeters: 0.04, objectDiameter: 0.25,
                touchesFrameBorder: false, projectedDiameterFraction: 0.90
            ),
            1.0, accuracy: 1e-6
        )
    }
}
