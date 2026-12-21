import Foundation
import simd

/// One RGB-D frame paired with the ARKit world-from-camera transform recorded with it.
public struct PositionedRGBDFrame {
    public let frame: RGBDInputFrame
    /// `T_arkit_world_from_cam` (ARKit Y-up camera-to-world, metres).
    public let arkitWorldFromCam: simd_float4x4
    public let timestamp: TimeInterval?

    public init(
        frame: RGBDInputFrame,
        arkitWorldFromCam: simd_float4x4,
        timestamp: TimeInterval? = nil
    ) {
        self.frame = frame
        self.arkitWorldFromCam = arkitWorldFromCam
        self.timestamp = timestamp
    }
}

extension PositionedRGBDFrame: @unchecked Sendable {}

/// Experimental multi-view initialization configuration. All defaults preserve the
/// conservative single-frame-compatible behavior.
public struct MultiViewAlignmentConfig: Sendable {
    /// Minimum camera translation baseline (metres) between views.
    public var minBaselineMeters: Float = 0.04
    /// Minimum camera orbit angle (degrees) between views.
    public var minOrbitDegrees: Float = 5.0
    /// Maximum number of views including the reference view (clamped to `2...4`).
    public var maxViews: Int = 3
    /// Static-object guard tolerance in metres. The effective threshold is
    /// `max(staticObjectToleranceMeters, mesh.diameter * 0.65)`.
    public var staticObjectToleranceMeters: Float = 0.08
    /// If multi-view verification still is not `.trackerReady`, allow one escalated
    /// `.full` pass on the reference view, re-verified on supporting views.
    public var allowFallbackEscalation: Bool = true
    /// Run the joint multi-view 6-DoF RGB silhouette edge polish after verification.
    public var enableMultiViewEdgePolish: Bool = true
    /// Weight of each supporting view's fused score relative to the reference view.
    public var verifyWeight: Float = 1.0

    public init(
        minBaselineMeters: Float = 0.04,
        minOrbitDegrees: Float = 5.0,
        maxViews: Int = 3,
        staticObjectToleranceMeters: Float = 0.08,
        allowFallbackEscalation: Bool = true,
        enableMultiViewEdgePolish: Bool = true,
        verifyWeight: Float = 1.0
    ) {
        self.minBaselineMeters = minBaselineMeters
        self.minOrbitDegrees = minOrbitDegrees
        self.maxViews = min(max(maxViews, 2), 4)
        self.staticObjectToleranceMeters = staticObjectToleranceMeters
        self.allowFallbackEscalation = allowFallbackEscalation
        self.enableMultiViewEdgePolish = enableMultiViewEdgePolish
        self.verifyWeight = verifyWeight
    }
}

/// Live parallax readiness for a rolling capture window. Used by host UIs to show
/// baseline/orbit progress toward `MultiViewAlignmentConfig` thresholds and to enable
/// multi-view verification once at least one supporting view qualifies.
///
/// Note: `isReady` requires actual camera translation baseline (`>= minBaselineMeters`)
/// matching `alignMultiView(frames:config:)`, whereas `orbitProgress` is diagnostic
/// (pure in-place rotation can show `orbitProgress == 1` while `isReady == false`).
public struct MultiViewReadiness: Equatable, Sendable {
    public let frameCount: Int
    public let supportingViewsAvailable: Int
    public let bestBaselineMeters: Float
    public let bestOrbitDegrees: Float
    public let baselineProgress: Float
    public let orbitProgress: Float
    public let isReady: Bool

    public init(
        frameCount: Int,
        supportingViewsAvailable: Int,
        bestBaselineMeters: Float,
        bestOrbitDegrees: Float,
        baselineProgress: Float,
        orbitProgress: Float,
        isReady: Bool
    ) {
        self.frameCount = frameCount
        self.supportingViewsAvailable = supportingViewsAvailable
        self.bestBaselineMeters = bestBaselineMeters
        self.bestOrbitDegrees = bestOrbitDegrees
        self.baselineProgress = baselineProgress
        self.orbitProgress = orbitProgress
        self.isReady = isReady
    }
}

public extension MultiViewAlignmentConfig {
    /// Compute live baseline/orbit progress for a rolling window of positioned frames
    /// (`frames.last` is the live reference view). Matches the geometry used by
    /// `alignMultiView(frames:config:)`.
    func readiness(for frames: [PositionedRGBDFrame]) -> MultiViewReadiness {
        guard let reference = frames.last else {
            return MultiViewReadiness(
                frameCount: 0,
                supportingViewsAvailable: 0,
                bestBaselineMeters: 0,
                bestOrbitDegrees: 0,
                baselineProgress: 0,
                orbitProgress: 0,
                isReady: false
            )
        }
        let effectiveMinBaseline = max(minBaselineMeters, 0)
        let effectiveMinOrbit = max(minOrbitDegrees, 0)
        var bestBaseline: Float = 0
        var bestOrbit: Float = 0
        if frames.count >= 2 {
            for index in 0..<(frames.count - 1) {
                let other = frames[index]
                let baseline = MultiViewGeometry.baselineMeters(
                    reference.arkitWorldFromCam, other.arkitWorldFromCam
                )
                let orbit = MultiViewGeometry.orbitDegrees(
                    reference.arkitWorldFromCam, other.arkitWorldFromCam
                )
                if baseline.isFinite { bestBaseline = max(bestBaseline, baseline) }
                if orbit.isFinite { bestOrbit = max(bestOrbit, orbit) }
            }
        }
        let supporting = MultiViewLogic.selectSupportingViewIndices(
            frames: frames,
            minBaselineMeters: effectiveMinBaseline,
            minOrbitDegrees: effectiveMinOrbit,
            maxViews: min(max(maxViews, 2), 4)
        )
        let baselineProgress: Float
        if effectiveMinBaseline > 1e-4 {
            baselineProgress = min(1, max(0, bestBaseline / effectiveMinBaseline))
        } else {
            baselineProgress = bestBaseline > 1e-4 ? 1 : 0
        }
        let orbitProgress: Float
        if effectiveMinOrbit > 1e-4 {
            orbitProgress = min(1, max(0, bestOrbit / effectiveMinOrbit))
        } else {
            orbitProgress = bestOrbit > 1e-4 ? 1 : 0
        }
        return MultiViewReadiness(
            frameCount: frames.count,
            supportingViewsAvailable: supporting.count,
            bestBaselineMeters: bestBaseline,
            bestOrbitDegrees: bestOrbit,
            baselineProgress: baselineProgress,
            orbitProgress: orbitProgress,
            isReady: !supporting.isEmpty
        )
    }
}

/// Per-view evidence for the final selected pose. `viewIndex` is the index in the
/// caller-supplied `frames` array (`frames.last` is the anchor/reference view).
public struct MultiViewPerViewMetrics: Sendable {
    public let viewIndex: Int
    public let baselineMetersFromRef: Float
    public let orbitDegreesFromRef: Float
    public let scoreNetLogit: Float
    public let visibleInlierFraction: Float
    public let freeSpaceViolationFraction: Float
    public let visibleEdgeScore: Float
    public let validDepthFraction: Float
    public let distanceMeters: Float

    public init(
        viewIndex: Int,
        baselineMetersFromRef: Float,
        orbitDegreesFromRef: Float,
        scoreNetLogit: Float,
        visibleInlierFraction: Float,
        freeSpaceViolationFraction: Float,
        visibleEdgeScore: Float,
        validDepthFraction: Float,
        distanceMeters: Float
    ) {
        self.viewIndex = viewIndex
        self.baselineMetersFromRef = baselineMetersFromRef
        self.orbitDegreesFromRef = orbitDegreesFromRef
        self.scoreNetLogit = scoreNetLogit
        self.visibleInlierFraction = visibleInlierFraction
        self.freeSpaceViolationFraction = freeSpaceViolationFraction
        self.visibleEdgeScore = visibleEdgeScore
        self.validDepthFraction = validDepthFraction
        self.distanceMeters = distanceMeters
    }
}

/// Result of multi-view alignment. `alignment.cvCamFromCAD` is expressed in the
/// reference (`frames.last`) OpenCV camera frame; `arkitWorldFromCAD` is in ARKit world.
public struct MultiViewAlignmentResult: Sendable {
    public let alignment: AlignmentResult
    public let arkitWorldFromCAD: simd_float4x4
    public let viewsSelected: Int
    public let maxBaselineMeters: Float
    public let maxOrbitDegrees: Float
    public let usedMultiViewVerification: Bool
    public let usedMultiViewEdgePolish: Bool
    public let fellBackToSingleFrame: Bool
    public let fallbackReason: String?
    public let perViewMetrics: [MultiViewPerViewMetrics]
    public let proposalMs: Double
    public let verifyMs: Double
    public let polishMs: Double
    public let elapsedMs: Double

    public init(
        alignment: AlignmentResult,
        arkitWorldFromCAD: simd_float4x4,
        viewsSelected: Int,
        maxBaselineMeters: Float,
        maxOrbitDegrees: Float,
        usedMultiViewVerification: Bool,
        usedMultiViewEdgePolish: Bool,
        fellBackToSingleFrame: Bool,
        fallbackReason: String?,
        perViewMetrics: [MultiViewPerViewMetrics],
        proposalMs: Double,
        verifyMs: Double,
        polishMs: Double,
        elapsedMs: Double
    ) {
        self.alignment = alignment
        self.arkitWorldFromCAD = arkitWorldFromCAD
        self.viewsSelected = viewsSelected
        self.maxBaselineMeters = maxBaselineMeters
        self.maxOrbitDegrees = maxOrbitDegrees
        self.usedMultiViewVerification = usedMultiViewVerification
        self.usedMultiViewEdgePolish = usedMultiViewEdgePolish
        self.fellBackToSingleFrame = fellBackToSingleFrame
        self.fallbackReason = fallbackReason
        self.perViewMetrics = perViewMetrics
        self.proposalMs = proposalMs
        self.verifyMs = verifyMs
        self.polishMs = polishMs
        self.elapsedMs = elapsedMs
    }
}

// MARK: - Pure multi-view geometry helpers

/// Pure geometry and view selection used by both the SDK pipeline and unit tests.
enum MultiViewGeometry {
    /// Relative OpenCV camera transform from the reference camera `0` to another view `v`:
    /// `T_cvCamV_from_cvCam0 = arkitToOpenCV * inv(T_world_from_camV) * T_world_from_cam0 * arkitToOpenCV`.
    /// The rotation block maps reference-camera vectors into view `v`'s camera axes.
    static func relativeOpenCVCamTransform(
        referenceWorldFromCam: simd_float4x4,
        otherWorldFromCam: simd_float4x4
    ) -> simd_float4x4 {
        let a = PoseMath.arkitToOpenCV
        return a * otherWorldFromCam.inverse * referenceWorldFromCam * a
    }

    static func translation(_ pose: simd_float4x4) -> SIMD3<Float> {
        SIMD3<Float>(pose.columns.3.x, pose.columns.3.y, pose.columns.3.z)
    }

    static func rotation(_ pose: simd_float4x4) -> simd_float3x3 {
        simd_float3x3(
            SIMD3<Float>(pose.columns.0.x, pose.columns.0.y, pose.columns.0.z),
            SIMD3<Float>(pose.columns.1.x, pose.columns.1.y, pose.columns.1.z),
            SIMD3<Float>(pose.columns.2.x, pose.columns.2.y, pose.columns.2.z)
        )
    }

    static func relativeRotation(_ relativeTransform: simd_float4x4) -> simd_float3x3 {
        let r = rotation(relativeTransform)
        return simd_float3x3(simd_normalize(simd_quatf(r)))
    }

    /// Camera translation baseline in metres between two ARKit world-from-camera poses.
    static func baselineMeters(_ a: simd_float4x4, _ b: simd_float4x4) -> Float {
        simd_distance(translation(a), translation(b))
    }

    /// Camera rotation angle in degrees between two ARKit world-from-camera poses.
    /// Diagnostic only: pure in-place roll/camera rotation with zero translation does
    /// not create parallax and must not qualify a supporting view by itself.
    static func orbitDegrees(_ a: simd_float4x4, _ b: simd_float4x4) -> Float {
        rotationAngleDegrees(rotation(a), rotation(b))
    }

    /// True viewing-ray parallax angle in degrees between two ARKit world-from-camera
    /// poses around a known 3D world target point. Because both rays share the camera
    /// center when the baseline is zero, pure in-place camera rotation returns 0°.
    static func viewingRayParallaxDegrees(
        camAWorldFromCam: simd_float4x4,
        camBWorldFromCam: simd_float4x4,
        targetWorldPoint: SIMD3<Float>
    ) -> Float {
        guard targetWorldPoint.x.isFinite,
              targetWorldPoint.y.isFinite,
              targetWorldPoint.z.isFinite else { return 0 }
        let rayA = targetWorldPoint - translation(camAWorldFromCam)
        let rayB = targetWorldPoint - translation(camBWorldFromCam)
        let lenA = simd_length(rayA)
        let lenB = simd_length(rayB)
        guard lenA.isFinite, lenB.isFinite, lenA > 1e-6, lenB > 1e-6 else { return 0 }
        let cosine = min(1, max(-1, simd_dot(rayA, rayB) / (lenA * lenB)))
        let angle = acos(cosine) * 180.0 / Float.pi
        return angle.isFinite ? angle : 0
    }

    static func rotationAngleRadians(_ a: simd_float3x3, _ b: simd_float3x3) -> Float {
        let relative = a.transpose * b
        let trace = relative[0][0] + relative[1][1] + relative[2][2]
        let cosine = min(1, max(-1, (trace - 1) * 0.5))
        return acos(cosine)
    }

    static func rotationAngleDegrees(_ a: simd_float3x3, _ b: simd_float3x3) -> Float {
        rotationAngleRadians(a, b) * 180.0 / Float.pi
    }

    /// Convert a 3D point in an OpenCV camera frame to ARKit world coordinates.
    static func arkitWorldPoint(
        fromCvCamPoint point: SIMD3<Float>,
        arkitWorldFromCam: simd_float4x4
    ) -> SIMD3<Float> {
        let worldFromCvCam = arkitWorldFromCam * PoseMath.arkitToOpenCV
        let p = simd_mul(worldFromCvCam, SIMD4<Float>(point, 1))
        return SIMD3<Float>(p.x, p.y, p.z)
    }
}

/// Pure multi-view selection, guard, prior-fusion, verification, and grading logic.
enum MultiViewLogic {
    // MARK: View selection

    private static func parallaxScore(
        _ a: simd_float4x4, _ b: simd_float4x4,
        minBaselineMeters: Float, minOrbitDegrees: Float
    ) -> Float {
        let baseline = MultiViewGeometry.baselineMeters(a, b) / max(minBaselineMeters, 1e-4)
        let orbit = MultiViewGeometry.orbitDegrees(a, b) / max(minOrbitDegrees, 1e-4)
        return baseline + orbit
    }

    /// Greedily select up to `maxViews - 1` supporting view indices from `frames.dropLast()`
    /// (reference is `frames.last`). Before any object point is known, each selected view
    /// must have true camera-center baseline `>= minBaselineMeters` from the reference
    /// (pure in-place rotation/roll with zero baseline is rejected) and is chosen to
    /// maximize the minimum normalized separation from the reference and selected views.
    static func selectSupportingViewIndices(
        frames: [PositionedRGBDFrame],
        minBaselineMeters: Float,
        minOrbitDegrees: Float,
        maxViews: Int
    ) -> [Int] {
        guard frames.count >= 2 else { return [] }
        let refIndex = frames.count - 1
        let targetViews = min(max(maxViews, 1), frames.count)
        let needed = targetViews - 1
        guard needed > 0 else { return [] }
        let refTransform = frames[refIndex].arkitWorldFromCam

        var candidates: [Int] = []
        for i in 0..<refIndex {
            let other = frames[i].arkitWorldFromCam
            let baseline = MultiViewGeometry.baselineMeters(refTransform, other)
            // No world object point is known before detection, so selection must
            // require real camera-center displacement. Pure in-place rotation/roll
            // (zero baseline) never qualifies as multi-view parallax.
            if baseline.isFinite, baseline > 1e-4, baseline >= minBaselineMeters {
                candidates.append(i)
            }
        }

        var selected: [Int] = []
        while selected.count < needed && !candidates.isEmpty {
            var bestIndex = -1
            var bestScore = -Float.greatestFiniteMagnitude
            for candidate in candidates {
                let candidateTransform = frames[candidate].arkitWorldFromCam
                var minSeparation = parallaxScore(
                    refTransform, candidateTransform,
                    minBaselineMeters: minBaselineMeters, minOrbitDegrees: minOrbitDegrees
                )
                for existing in selected {
                    let separation = parallaxScore(
                        frames[existing].arkitWorldFromCam, candidateTransform,
                        minBaselineMeters: minBaselineMeters, minOrbitDegrees: minOrbitDegrees
                    )
                    minSeparation = min(minSeparation, separation)
                }
                if minSeparation > bestScore {
                    bestScore = minSeparation
                    bestIndex = candidate
                }
            }
            guard bestIndex >= 0 else { break }
            selected.append(bestIndex)
            candidates.removeAll { $0 == bestIndex }
        }
        return selected
    }

    /// True geometric parallax qualification for a pair of camera poses. Requires either
    /// sufficient camera-center baseline, or non-trivial translation (`>= 0.02 m`) plus
    /// sufficient viewing-ray parallax around a known 3D target point. A zero-baseline
    /// in-place camera roll is always rejected.
    static func hasQualifiedParallax(
        camAWorldFromCam: simd_float4x4,
        camBWorldFromCam: simd_float4x4,
        targetWorldPoint: SIMD3<Float>?,
        minBaselineMeters: Float,
        minOrbitDegrees: Float
    ) -> Bool {
        let baseline = MultiViewGeometry.baselineMeters(camAWorldFromCam, camBWorldFromCam)
        guard baseline.isFinite, baseline > 1e-4 else { return false }
        if baseline >= minBaselineMeters { return true }
        guard baseline >= 0.02, let target = targetWorldPoint,
              target.x.isFinite, target.y.isFinite, target.z.isFinite else { return false }
        let rayParallax = MultiViewGeometry.viewingRayParallaxDegrees(
            camAWorldFromCam: camAWorldFromCam,
            camBWorldFromCam: camBWorldFromCam,
            targetWorldPoint: target
        )
        return rayParallax.isFinite && rayParallax >= minOrbitDegrees
    }

    // MARK: Static-object guard

    /// Compare each supporting view's primary seed (in ARKit world) with the reference
    /// view's primary seed. Disagreeing views are dropped; if every valid supporting
    /// detection disagrees the object moved and multi-view falls back to single-frame.
    static func evaluateStaticObjectGuard(
        referenceSeedWorld: SIMD3<Float>,
        supportingViewIndices: [Int],
        supportingSeedsWorld: [SIMD3<Float>?],
        toleranceMeters: Float
    ) -> (keptViewIndices: [Int], fallbackReason: String?) {
        var validCount = 0
        var kept: [Int] = []
        for (i, viewIndex) in supportingViewIndices.enumerated() {
            guard i < supportingSeedsWorld.count, let seed = supportingSeedsWorld[i],
                  seed.x.isFinite, seed.y.isFinite, seed.z.isFinite else { continue }
            validCount += 1
            let distance = simd_distance(seed, referenceSeedWorld)
            if distance.isFinite && distance <= toleranceMeters {
                kept.append(viewIndex)
            }
        }
        if validCount == 0 {
            return ([], "no_supporting_detection")
        }
        if kept.isEmpty {
            return ([], "object_moved")
        }
        return (kept, nil)
    }

    // MARK: World-space prior fusion

    /// Convert each view's prior rotations into the reference camera frame using
    /// `R_ref_from_view * R_prior_view`, then promote priors that have a matching partner
    /// within `matchDegrees` across at least two distinct views to the front of the fused
    /// list (up to `maxPriors`). Remaining slots are filled with the original order,
    /// deduplicated within `dedupeDegrees`.
    static func fuseWorldPriors(
        perViewPriors: [[simd_float3x3]],
        refFromViewRotations: [simd_float3x3],
        maxPriors: Int = 6,
        matchDegrees: Float = 25.0,
        dedupeDegrees: Float = 8.0
    ) -> [simd_float3x3] {
        guard maxPriors > 0 else { return [] }
        struct Candidate {
            let viewIndex: Int
            let rotation: simd_float3x3
            let order: Int
        }
        var converted: [Candidate] = []
        var order = 0
        for (viewIndex, priors) in perViewPriors.enumerated() {
            let refFromView: simd_float3x3
            if viewIndex < refFromViewRotations.count {
                refFromView = refFromViewRotations[viewIndex]
            } else {
                refFromView = matrix_identity_float3x3
            }
            for prior in priors {
                converted.append(Candidate(
                    viewIndex: viewIndex,
                    rotation: refFromView * prior,
                    order: order
                ))
                order += 1
            }
        }
        guard !converted.isEmpty else { return [] }

        func matchViewCount(_ candidate: Candidate) -> Int {
            var views = Set<Int>()
            views.insert(candidate.viewIndex)
            for other in converted where other.viewIndex != candidate.viewIndex {
                if MultiViewGeometry.rotationAngleDegrees(candidate.rotation, other.rotation) < matchDegrees {
                    views.insert(other.viewIndex)
                }
            }
            return views.count
        }

        let scored = converted.map { (candidate: $0, views: matchViewCount($0)) }
        let promoted = scored
            .filter { $0.views >= 2 }
            .sorted { lhs, rhs in
                if lhs.views != rhs.views { return lhs.views > rhs.views }
                return lhs.candidate.order < rhs.candidate.order
            }
            .map(\.candidate.rotation)

        var fused: [simd_float3x3] = []
        func appendIfDistinct(_ rotation: simd_float3x3) {
            guard fused.count < maxPriors else { return }
            for kept in fused {
                if MultiViewGeometry.rotationAngleDegrees(kept, rotation) < dedupeDegrees { return }
            }
            fused.append(rotation)
        }
        for rotation in promoted { appendIfDistinct(rotation) }
        for entry in scored { appendIfDistinct(entry.candidate.rotation) }
        return fused
    }

    // MARK: Verification batch construction

    static func rotationCosine(_ a: simd_float4x4, _ b: simd_float4x4) -> Float {
        let relative = b.transpose * a
        let trace = relative[0][0] + relative[1][1] + relative[2][2]
        return (trace - 1) * 0.5
    }

    /// Same tolerance as `FoundationPoseEngine.agrees`: translation < 15 mm and
    /// rotation < 12° in the mesh-centered frame.
    static func posesAgree(_ a: simd_float4x4, _ b: simd_float4x4) -> Bool {
        simd_distance(a.columns.3, b.columns.3) < 0.015
            && rotationCosine(a, b) > cos(12.0 * Float.pi / 180.0)
    }

    /// Plan the verification batch from fast reference finalists:
    /// - up to 8 distinct top clusters (winner first), ranked by precision fusion
    /// - the 3 principal-axis 180° flips of the top 2 distinct clusters
    /// Returns flips independently so the caller can refine them on the reference view
    /// before assembling the final deduplicated batch.
    static func proposalClusterAndFlipPlan(
        finalistPoses: [simd_float4x4],
        scores: [Float],
        components: [RerankComponents],
        winnerIndex: Int,
        maxClusters: Int = 8,
        maxPoses: Int = 16
    ) -> (clusters: [simd_float4x4], flips: [simd_float4x4], rankedFinalists: [simd_float4x4]) {
        let n = min(finalistPoses.count, scores.count, components.count)
        guard n > 0 else { return ([], [], []) }
        let fused = FoundationPoseEngine.precisionFuse(
            logits: Array(scores.prefix(n)),
            comps: Array(components.prefix(n))
        )
        let order = (0..<n).sorted { lhs, rhs in
            let l = fused[lhs].isFinite ? fused[lhs] : -Float.greatestFiniteMagnitude
            let r = fused[rhs].isFinite ? fused[rhs] : -Float.greatestFiniteMagnitude
            if l != r { return l > r }
            return lhs < rhs
        }
        let clampedWinner = min(max(winnerIndex, 0), n - 1)
        let winnerPose = finalistPoses[clampedWinner]

        var clusters: [simd_float4x4] = [winnerPose]
        for index in order where index != clampedWinner {
            if clusters.count >= maxClusters { break }
            let candidate = finalistPoses[index]
            if !clusters.contains(where: { posesAgree($0, candidate) }) {
                clusters.append(candidate)
            }
        }

        let principalAxes: [SIMD3<Float>] = [
            SIMD3<Float>(1, 0, 0),
            SIMD3<Float>(0, 1, 0),
            SIMD3<Float>(0, 0, 1),
        ]
        var flips: [simd_float4x4] = []
        for clusterIndex in 0..<min(2, clusters.count) {
            let base = clusters[clusterIndex]
            let rBase = MultiViewGeometry.rotation(base)
            for axis in principalAxes {
                if clusters.count + flips.count >= maxPoses { break }
                let rFlip = rBase * simd_float3x3(simd_quatf(angle: .pi, axis: axis))
                let flipped = simd_float4x4(columns: (
                    SIMD4<Float>(rFlip.columns.0, 0),
                    SIMD4<Float>(rFlip.columns.1, 0),
                    SIMD4<Float>(rFlip.columns.2, 0),
                    SIMD4<Float>(base.columns.3.x, base.columns.3.y, base.columns.3.z, 1)
                ))
                if clusters.contains(where: { posesAgree($0, flipped) }) { continue }
                if flips.contains(where: { posesAgree($0, flipped) }) { continue }
                flips.append(flipped)
            }
        }
        let rankedFinalists = order.map { finalistPoses[$0] }
        return (clusters, flips, rankedFinalists)
    }

    /// Assemble the final deduplicated verification batch in priority order:
    /// distinct top clusters, refined flips, then remaining ranked finalists up to `maxPoses`.
    /// No two poses in the batch are within 15 mm / 12°.
    static func assembleVerificationBatch(
        clusters: [simd_float4x4],
        refinedFlips: [simd_float4x4],
        remainingFinalists: [simd_float4x4],
        maxPoses: Int = 16
    ) -> [simd_float4x4] {
        var batch: [simd_float4x4] = []
        func appendDistinct(_ pose: simd_float4x4) {
            guard batch.count < maxPoses else { return }
            if batch.contains(where: { posesAgree($0, pose) }) { return }
            batch.append(pose)
        }
        for pose in clusters { appendDistinct(pose) }
        for pose in refinedFlips { appendDistinct(pose) }
        for pose in remainingFinalists { appendDistinct(pose) }
        return batch
    }

    // MARK: Multi-view verification scoring

    struct ViewScoreBatch {
        let logits: [Float]
        let components: [RerankComponents]
        let fused: [Float]
    }

    static func makeViewScoreBatch(
        logits: [Float],
        components: [RerankComponents]
    ) -> ViewScoreBatch {
        ViewScoreBatch(
            logits: logits,
            components: components,
            fused: FoundationPoseEngine.precisionFuse(logits: logits, comps: components)
        )
    }

    /// Combine the reference fused score with each supporting view's fused score for every
    /// candidate. Supporting views with valid depth (`validFraction >= 0.15`) contribute
    /// `verifyWeight * fused_v` plus hard parallax contradiction penalties:
    /// - `violationFraction > 0.25`: subtract `3.0 * (violation - 0.25) / 0.10`
    /// - OOD ScoreNet logit (`!passesPrecisionNeuralGate`): subtract `3.0`
    static func combineVerificationScores(
        referenceFused: [Float],
        supporting: [ViewScoreBatch],
        verifyWeight: Float
    ) -> [Float] {
        var combined = referenceFused
        for c in combined.indices {
            guard combined[c].isFinite else {
                combined[c] = -Float.greatestFiniteMagnitude
                continue
            }
            for view in supporting {
                guard c < view.components.count, c < view.logits.count, c < view.fused.count else { continue }
                let comp = view.components[c]
                guard comp.validFraction >= 0.15 else { continue }
                let logit = view.logits[c]
                if view.fused[c].isFinite {
                    combined[c] += verifyWeight * view.fused[c]
                }
                if comp.violationFraction.isFinite && comp.violationFraction > 0.25 {
                    combined[c] -= 3.0 * (comp.violationFraction - 0.25) / 0.10
                }
                if !FoundationPoseEngine.passesPrecisionNeuralGate(logit) {
                    combined[c] -= 3.0
                }
            }
        }
        return combined
    }

    static func argmaxIndex(_ scores: [Float]) -> Int {
        var best = 0
        var bestScore = -Float.greatestFiniteMagnitude
        for (i, value) in scores.enumerated() where value.isFinite && value > bestScore {
            bestScore = value
            best = i
        }
        return best
    }

    // MARK: Conservative multi-view confidence grading

    struct SupportingEvidence: Equatable, Sendable {
        let viewIndex: Int
        let baselineMetersFromRef: Float
        let orbitDegreesFromRef: Float
        let scoreNetLogit: Float
        let visibleInlierFraction: Float
        let freeSpaceViolationFraction: Float
        let visibleEdgeScore: Float
        let validDepthFraction: Float
        let distanceMeters: Float
    }

    struct QualityAdjustment {
        let quality: LockQualityMetrics
        let gradeOverride: LockConfidenceGrade?
        let vetoed: Bool
        let consensusCredited: Bool
    }

    /// Conservative multi-view grade adjustment:
    /// 1. Safety veto: if the reference ScoreNet logit fails the precision neural gate
    ///    (non-finite or OOD > 6.0), OR any supporting view with `validDepthFraction >= 0.25`
    ///    strongly contradicts the final pose (`violationFraction > 0.25` or OOD logit),
    ///    never allow `.trackerReady`. Violation contradiction is surfaced via the max
    ///    free-space violation; an otherwise-ready reference is explicitly demoted.
    /// 2. Parallax-verified consensus credit: if the reference passes the neural gate,
    ///    is strictly borderline ONLY on `agreeingHypotheses` (1 or 2), and EVERY active
    ///    supporting view has true camera-center baseline `>= minSupportingBaselineMeters`
    ///    and independently confirms with strong physical + neural evidence, add `+2`
    ///    agreeing hypotheses.
    static func adjustQualityForMultiView(
        reference: LockQualityMetrics,
        supporting: [SupportingEvidence],
        minSupportingBaselineMeters: Float = 0.04,
        minSupportingOrbitDegrees: Float = 5.0
    ) -> QualityAdjustment {
        var quality = reference
        let referenceNeuralGatePassed = FoundationPoseEngine.passesPrecisionNeuralGate(
            reference.scoreNetLogit
        )
        let depthActive = supporting.filter { $0.validDepthFraction >= 0.25 }
        let contradicting = depthActive.filter {
            $0.freeSpaceViolationFraction > 0.25
                || !FoundationPoseEngine.passesPrecisionNeuralGate($0.scoreNetLogit)
        }
        let violationContradiction = contradicting.contains { $0.freeSpaceViolationFraction > 0.25 }
        // OOD/non-finite reference ScoreNet logits can never earn consensus credit or
        // authorize tracker ready; veto Ready whenever the reference itself fails the gate.
        let vetoed = !contradicting.isEmpty || !referenceNeuralGatePassed
        var gradeOverride: LockConfidenceGrade?
        if vetoed {
            if violationContradiction {
                let maxSupportingViolation = depthActive
                    .map(\.freeSpaceViolationFraction)
                    .filter(\.isFinite)
                    .max() ?? reference.freeSpaceViolationFraction
                quality = LockQualityMetrics(
                    scoreNetLogit: reference.scoreNetLogit,
                    dinoPeakScore: reference.dinoPeakScore,
                    visibleInlierFraction: reference.visibleInlierFraction,
                    freeSpaceViolationFraction: max(reference.freeSpaceViolationFraction, maxSupportingViolation),
                    visibleEdgeScore: reference.visibleEdgeScore,
                    validDepthFraction: reference.validDepthFraction,
                    distanceMeters: reference.distanceMeters,
                    agreeingHypotheses: reference.agreeingHypotheses,
                    burstAcceptedFrames: reference.burstAcceptedFrames,
                    burstTotalFrames: reference.burstTotalFrames,
                    burstMaxJitterMm: reference.burstMaxJitterMm
                )
            }
            if quality.evaluateGrade() == .trackerReady {
                gradeOverride = .marginal
            }
            return QualityAdjustment(
                quality: quality, gradeOverride: gradeOverride,
                vetoed: true, consensusCredited: false
            )
        }

        // Consensus credit is only allowed when the reference fails solely on agreement 1 or 2.
        let agreement = reference.agreeingHypotheses ?? 0
        let strictlyBorderlineOnAgreement: Bool = {
            guard agreement == 1 || agreement == 2 else { return false }
            let withConsensus = LockQualityMetrics(
                scoreNetLogit: reference.scoreNetLogit,
                dinoPeakScore: reference.dinoPeakScore,
                visibleInlierFraction: reference.visibleInlierFraction,
                freeSpaceViolationFraction: reference.freeSpaceViolationFraction,
                visibleEdgeScore: reference.visibleEdgeScore,
                validDepthFraction: reference.validDepthFraction,
                distanceMeters: reference.distanceMeters,
                agreeingHypotheses: 3,
                burstAcceptedFrames: reference.burstAcceptedFrames,
                burstTotalFrames: reference.burstTotalFrames,
                burstMaxJitterMm: reference.burstMaxJitterMm
            )
            return reference.evaluateGrade() != .trackerReady
                && withConsensus.evaluateGrade() == .trackerReady
        }()

        let activeSupporting = supporting.filter { $0.validDepthFraction >= 0.15 }
        // Require real camera-center displacement from the reference for every active
        // supporting view; orbit/roll alone (zero baseline) cannot earn consensus credit.
        let hasSufficientBaseline = !activeSupporting.isEmpty && activeSupporting.allSatisfy {
            $0.baselineMetersFromRef.isFinite
                && $0.baselineMetersFromRef >= minSupportingBaselineMeters
                && $0.baselineMetersFromRef > 1e-4
        }
        let allConfirm = !activeSupporting.isEmpty && activeSupporting.allSatisfy { s in
            s.scoreNetLogit.isFinite && s.scoreNetLogit <= 0
                && s.validDepthFraction >= 0.35
                && s.visibleInlierFraction >= 0.65
                && s.freeSpaceViolationFraction <= 0.14
                && s.visibleEdgeScore >= 0.18
        }
        if referenceNeuralGatePassed && strictlyBorderlineOnAgreement && hasSufficientBaseline && allConfirm {
            quality = LockQualityMetrics(
                scoreNetLogit: reference.scoreNetLogit,
                dinoPeakScore: reference.dinoPeakScore,
                visibleInlierFraction: reference.visibleInlierFraction,
                freeSpaceViolationFraction: reference.freeSpaceViolationFraction,
                visibleEdgeScore: reference.visibleEdgeScore,
                validDepthFraction: reference.validDepthFraction,
                distanceMeters: reference.distanceMeters,
                agreeingHypotheses: agreement + 2,
                burstAcceptedFrames: reference.burstAcceptedFrames,
                burstTotalFrames: reference.burstTotalFrames,
                burstMaxJitterMm: reference.burstMaxJitterMm
            )
            return QualityAdjustment(
                quality: quality, gradeOverride: nil,
                vetoed: false, consensusCredited: true
            )
        }
        return QualityAdjustment(
            quality: quality, gradeOverride: nil,
            vetoed: vetoed, consensusCredited: false
        )
    }

    static func gradeRank(_ grade: LockConfidenceGrade) -> Int {
        switch grade {
        case .rejected: return 0
        case .marginal: return 1
        case .trackerReady: return 2
        }
    }

    static func qualityComposite(_ q: LockQualityMetrics) -> Float {
        q.visibleInlierFraction
            - 1.5 * q.freeSpaceViolationFraction
            + 0.5 * q.visibleEdgeScore
            + 0.04 * Float(min(q.agreeingHypotheses ?? 0, 8))
    }

    /// Escalated candidates are adopted only when they strictly improve multi-view quality:
    /// a higher effective grade, or the same grade with a strictly higher physical composite.
    static func isBetterMultiViewCandidate(
        effectiveGradeA: LockConfidenceGrade,
        qualityA: LockQualityMetrics,
        effectiveGradeB: LockConfidenceGrade,
        qualityB: LockQualityMetrics
    ) -> Bool {
        let rankA = gradeRank(effectiveGradeA)
        let rankB = gradeRank(effectiveGradeB)
        if rankA != rankB { return rankA > rankB }
        return qualityComposite(qualityA) > qualityComposite(qualityB) + 1e-6
    }
}
