import XCTest
@testable import MeshLockKit

final class RerankFuseTests: XCTestCase {
    private func comp(depth: Float, edge: Float, valid: Float = 0.9, tz: Float = 0.5) -> RerankComponents {
        RerankComponents(
            depthScore: depth, edgeScore: edge,
            inlierFraction: 0, violationFraction: 0,
            validFraction: valid, tz: tz
        )
    }

    func testEmptyReturnsLogits() {
        XCTAssertEqual(FoundationPoseEngine.rerankFuse(logits: [], comps: []), [])
        XCTAssertEqual(FoundationPoseEngine.rerankFuse(logits: [1, 2], comps: []), [1, 2])
    }

    func testIdenticalComponentsPreserveLogitOrder() {
        let logits: [Float] = [0.5, 2.0, -1.0]
        let comps = [comp(depth: 0.5, edge: 0.3), comp(depth: 0.5, edge: 0.3), comp(depth: 0.5, edge: 0.3)]
        let fused = FoundationPoseEngine.rerankFuse(logits: logits, comps: comps)
        XCTAssertEqual(fused.count, 3)
        XCTAssertGreaterThan(fused[1], fused[0])
        XCTAssertGreaterThan(fused[0], fused[2])
    }

    func testStrongPhysicsCanBreakLogitTieNearRange() {
        // Equal logits at close range with dense LiDAR: candidate 1 has far better
        // free-space/edge physics and must win the fusion.
        let logits: [Float] = [1.0, 1.0, 1.0, 1.0]
        let comps = [
            comp(depth: -0.8, edge: 0.02),
            comp(depth: 0.9, edge: 0.60),
            comp(depth: 0.0, edge: 0.10),
            comp(depth: -0.2, edge: 0.05),
        ]
        let fused = FoundationPoseEngine.rerankFuse(logits: logits, comps: comps)
        let best = fused.indices.max(by: { fused[$0] < fused[$1] })!
        XCTAssertEqual(best, 1)
    }

    func testDistantSparseLiDARGatesPhysicsDown() {
        // Same physics spread, but far + sparse: gate shrinks, so the fused spread
        // must be much smaller than in the near/dense case.
        let logits: [Float] = [1.0, 1.0, 1.0, 1.0]
        let near = [
            comp(depth: -0.8, edge: 0.02), comp(depth: 0.9, edge: 0.60),
            comp(depth: 0.0, edge: 0.10), comp(depth: -0.2, edge: 0.05),
        ]
        let far = near.map { comp(depth: $0.depthScore, edge: $0.edgeScore, valid: 0.1, tz: 2.0) }
        let fusedNear = FoundationPoseEngine.rerankFuse(logits: logits, comps: near)
        let fusedFar = FoundationPoseEngine.rerankFuse(logits: logits, comps: far)
        let spreadNear = fusedNear.max()! - fusedNear.min()!
        let spreadFar = fusedFar.max()! - fusedFar.min()!
        XCTAssertLessThan(spreadFar, spreadNear * 0.5)
    }

    func testScoreNetStaysDominant() {
        // With neutral (identical) physics, the ScoreNet logit order always wins:
        // fusion only re-orders when depth/edge evidence actually differs.
        let logits: [Float] = [8.0, -8.0, 0.5]
        let comps = [comp(depth: 0.2, edge: 0.2), comp(depth: 0.2, edge: 0.2), comp(depth: 0.2, edge: 0.2)]
        let fused = FoundationPoseEngine.rerankFuse(logits: logits, comps: comps)
        XCTAssertGreaterThan(fused[0], fused[2])
        XCTAssertGreaterThan(fused[2], fused[1])
    }

    func testExtraLogitsBeyondCompsPassThrough() {
        let logits: [Float] = [1.0, 2.0, 3.0]
        let comps = [comp(depth: 0.5, edge: 0.3), comp(depth: 0.5, edge: 0.3)]
        let fused = FoundationPoseEngine.rerankFuse(logits: logits, comps: comps)
        XCTAssertEqual(fused.count, 3)
        XCTAssertEqual(fused[2], 3.0)
    }
}
