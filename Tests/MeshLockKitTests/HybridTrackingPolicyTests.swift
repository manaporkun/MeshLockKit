import Metal
import simd
import XCTest
@testable import MeshLockKit

final class HybridTrackingPolicyTests: XCTestCase {
    private func pose(
        translation: SIMD3<Float> = SIMD3(0, 0, 0.5),
        rotation: simd_float3x3 = matrix_identity_float3x3
    ) -> simd_float4x4 {
        SilhouetteEdgePolish.makePose(rotation: rotation, translation: translation)
    }

    private func comp(
        edge: Float = 0.30,
        inlier: Float = 0.80,
        violation: Float = 0.05
    ) -> RerankComponents {
        RerankComponents(
            depthScore: inlier - 1.6 * violation,
            edgeScore: edge,
            inlierFraction: inlier,
            violationFraction: violation,
            validFraction: 0.90,
            tz: 0.5,
            foregroundCoverage: 0.70
        )
    }

    func testHybridPolishAcceptsMeaningfulBoundedGain() {
        let base = pose()
        let moved = SilhouetteEdgePolish.applyingDelta(
            to: base,
            translationDelta: SIMD3(0.002, -0.001, 0.0005),
            rotationDelta: SIMD3(0.006, -0.005, 0.004)
        )
        XCTAssertTrue(FoundationPoseEngine.shouldAcceptHybridPolish(
            basePoseCentered: base,
            polishedPoseCentered: moved,
            moved: true,
            highResBaseEdge: 0.20,
            highResPolishedEdge: 0.25,
            baseComp: comp(edge: 0.30, inlier: 0.80, violation: 0.05),
            polishedComp: comp(edge: 0.30, inlier: 0.79, violation: 0.055)
        ))
    }

    func testHybridPolishRejectsDisplacementBeyondTightTrackingBounds() {
        let base = pose()
        let farTranslation = SilhouetteEdgePolish.applyingDelta(
            to: base, translationDelta: SIMD3(0.004, 0, 0), rotationDelta: .zero
        )
        XCTAssertFalse(FoundationPoseEngine.shouldAcceptHybridPolish(
            basePoseCentered: base,
            polishedPoseCentered: farTranslation,
            moved: true,
            highResBaseEdge: 0.20,
            highResPolishedEdge: 0.30,
            baseComp: comp(),
            polishedComp: comp(edge: 0.31)
        ))
        let farRotation = SilhouetteEdgePolish.applyingDelta(
            to: base,
            translationDelta: .zero,
            rotationDelta: SIMD3(0, 0, 3.0 * Float.pi / 180)
        )
        XCTAssertFalse(FoundationPoseEngine.shouldAcceptHybridPolish(
            basePoseCentered: base,
            polishedPoseCentered: farRotation,
            moved: true,
            highResBaseEdge: 0.20,
            highResPolishedEdge: 0.30,
            baseComp: comp(),
            polishedComp: comp(edge: 0.31)
        ))
    }

    func testHybridPolishRejectsInsufficientEdgeGainOrNoMovement() {
        let base = pose()
        let moved = SilhouetteEdgePolish.applyingDelta(
            to: base, translationDelta: SIMD3(0.001, 0, 0), rotationDelta: .zero
        )
        XCTAssertFalse(FoundationPoseEngine.shouldAcceptHybridPolish(
            basePoseCentered: base,
            polishedPoseCentered: moved,
            moved: false,
            highResBaseEdge: 0.20,
            highResPolishedEdge: 0.30,
            baseComp: comp(),
            polishedComp: comp(edge: 0.31)
        ))
        // Absolute floor: 0.0010 gain is below 0.0015 minimum margin.
        XCTAssertFalse(FoundationPoseEngine.shouldAcceptHybridPolish(
            basePoseCentered: base,
            polishedPoseCentered: moved,
            moved: true,
            highResBaseEdge: 0.10,
            highResPolishedEdge: 0.101,
            baseComp: comp(),
            polishedComp: comp(edge: 0.31)
        ))
        // Relative floor: 0.10 gain at base 1.0 is below 12% relative improvement.
        XCTAssertFalse(FoundationPoseEngine.shouldAcceptHybridPolish(
            basePoseCentered: base,
            polishedPoseCentered: moved,
            moved: true,
            highResBaseEdge: 1.00,
            highResPolishedEdge: 1.10,
            baseComp: comp(),
            polishedComp: comp(edge: 0.31)
        ))
    }

    func testHybridPolishRejectsLiDARRegressionAndEdgeFloorDrop() {
        let base = pose()
        let moved = SilhouetteEdgePolish.applyingDelta(
            to: base, translationDelta: SIMD3(0.001, 0, 0), rotationDelta: .zero
        )
        // Inlier fraction drop > 0.02.
        XCTAssertFalse(FoundationPoseEngine.shouldAcceptHybridPolish(
            basePoseCentered: base,
            polishedPoseCentered: moved,
            moved: true,
            highResBaseEdge: 0.20,
            highResPolishedEdge: 0.30,
            baseComp: comp(inlier: 0.80),
            polishedComp: comp(edge: 0.31, inlier: 0.77)
        ))
        // Free-space violation increase > 0.015.
        XCTAssertFalse(FoundationPoseEngine.shouldAcceptHybridPolish(
            basePoseCentered: base,
            polishedPoseCentered: moved,
            moved: true,
            highResBaseEdge: 0.20,
            highResPolishedEdge: 0.30,
            baseComp: comp(violation: 0.05),
            polishedComp: comp(edge: 0.31, violation: 0.07)
        ))
        // Standard rerank edge score falls below the 0.10 handoff floor.
        XCTAssertFalse(FoundationPoseEngine.shouldAcceptHybridPolish(
            basePoseCentered: base,
            polishedPoseCentered: moved,
            moved: true,
            highResBaseEdge: 0.20,
            highResPolishedEdge: 0.30,
            baseComp: comp(edge: 0.09),
            polishedComp: comp(edge: 0.09)
        ))
    }
}
