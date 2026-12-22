import Foundation
import simd

/// Handoff readiness verdict for downstream model-based edge trackers.
public enum LockConfidenceGrade: String, Codable, Equatable, Sendable {
    /// Passes 3D free-space, surface-inlier, silhouette-edge, and VIO consistency gates.
    case trackerReady = "Tracker Ready"
    /// Visual lock achieved, but sparse depth / high occlusion / weak edges — user should verify or re-align.
    case marginal = "Check Fit"
    /// Severe free-space violation or near-zero surface support — unsafe to hand off.
    case rejected = "Low Conf"
}

/// Pure physics + visual quality metrics computed from the Metal GPU re-ranker and VIO burst polish.
public struct LockQualityMetrics: Codable, Equatable, Sendable {
    public let scoreNetLogit: Float
    public let dinoPeakScore: Float
    public let visibleInlierFraction: Float
    public let freeSpaceViolationFraction: Float
    public let visibleEdgeScore: Float
    public let validDepthFraction: Float
    public let distanceMeters: Float
    /// Final poses within 15 mm and 12° of the winner. Nil for older recordings.
    public let agreeingHypotheses: Int?
    public var burstAcceptedFrames: Int
    public var burstTotalFrames: Int
    public var burstMaxJitterMm: Float

    public init(
        scoreNetLogit: Float, dinoPeakScore: Float,
        visibleInlierFraction: Float, freeSpaceViolationFraction: Float,
        visibleEdgeScore: Float, validDepthFraction: Float,
        distanceMeters: Float, agreeingHypotheses: Int? = nil,
        burstAcceptedFrames: Int = 0, burstTotalFrames: Int = 0, burstMaxJitterMm: Float = 0
    ) {
        self.scoreNetLogit = scoreNetLogit
        self.dinoPeakScore = dinoPeakScore
        self.visibleInlierFraction = visibleInlierFraction
        self.freeSpaceViolationFraction = freeSpaceViolationFraction
        self.visibleEdgeScore = visibleEdgeScore
        self.validDepthFraction = validDepthFraction
        self.distanceMeters = distanceMeters
        self.agreeingHypotheses = agreeingHypotheses
        self.burstAcceptedFrames = burstAcceptedFrames
        self.burstTotalFrames = burstTotalFrames
        self.burstMaxJitterMm = burstMaxJitterMm
    }

    /// Require LiDAR support and visible edges independently. A flat surface
    /// can match the depth of a wrong object without matching its silhouette.
    public func evaluateGrade() -> LockConfidenceGrade {
        // Relax LiDAR-based thresholds gracefully at >0.75 m where 256x192 LiDAR noise grows.
        let farRelax: Float = distanceMeters > 0.75 ? 0.08 : 0.0
        let maxRejectViol: Float = 0.32 + farRelax
        let maxReadyViol: Float = 0.16 + farRelax
        let minReadyInlier: Float = 0.60 - farRelax * 1.5
        let minReadyEdge: Float = 0.12

        // Hard reject: CAD claims solid geometry where LiDAR clearly sees empty space behind it,
        // almost zero LiDAR points support the visible CAD surface, or OOD/weak multi-cue
        // mismatches indicate a wrong CAD or broken pose.
        //
        // Catastrophic geometric mismatch (near-zero surface support or severe free-space
        // violation) is still rejected when only sparse depth exists (0.05 <= validDepth < 0.20).
        // Previously these checks were skipped below 0.20, letting a wrong-CAD Check Fit through
        // with validDepth 0.10 and inlier 0.05. Truly missing depth (< 0.05) remains marginal.
        let hasAnyDepthForReject = validDepthFraction >= 0.05
        if hasAnyDepthForReject {
            if freeSpaceViolationFraction > maxRejectViol {
                return .rejected
            }
            if visibleInlierFraction < 0.16 {
                return .rejected
            }
        }
        if validDepthFraction >= 0.20 {
            // OOD positive ScoreNet mismatch (> 6.0) combined with any failed Ready physics gate
            // (beyond the narrow 1% borderline violation slack) must be rejected, never Check Fit.
            if scoreNetLogit > Self.borderlineMaxNeuralLogit
                && (visibleInlierFraction < 0.55
                    || freeSpaceViolationFraction > maxReadyViol + Self.borderlineViolationSlack
                    || visibleEdgeScore < minReadyEdge) {
                return .rejected
            }
            // Multi-cue weak geometry: low LiDAR inliers paired with weak silhouette edges,
            // elevated free-space violation, or non-negative neural mismatch.
            if visibleInlierFraction < 0.38
                && (visibleEdgeScore < 0.10
                    || freeSpaceViolationFraction > 0.20 + farRelax
                    || scoreNetLogit > 0.0) {
                return .rejected
            }
            // Positive neural mismatch combined with clearly weak surface support (< 0.45 near,
            // < 0.37 far) indicates a wrong-CAD partial surface overlap.
            if visibleInlierFraction < (0.45 - farRelax) && scoreNetLogit > 0.0 {
                return .rejected
            }
            // Zero-consensus weak fit when finalist agreement is available.
            if let agree = agreeingHypotheses, agree <= 1,
               visibleInlierFraction < 0.45,
               (visibleEdgeScore < minReadyEdge || scoreNetLogit > 0.0) {
                return .rejected
            }
        }

        // If 3-frame VIO burst completed and rejected every single polish frame, flag marginal.
        let burstStable = (burstTotalFrames == 0)
            || (burstAcceptedFrames >= 2 && burstMaxJitterMm <= 16.0)
            || (burstTotalFrames < 3 && burstAcceptedFrames >= 1)

        // Strong RGB edges alone cannot validate a LiDAR handoff.
        let baseDepthOK = validDepthFraction >= 0.15
            && freeSpaceViolationFraction <= maxReadyViol && visibleInlierFraction >= minReadyInlier
        let depthOK = baseDepthOK || borderlineViolationReady(maxReadyViol: maxReadyViol, minReadyInlier: minReadyInlier)
        let consensusOK = agreeingHypotheses.map { $0 >= 3 } ?? true

        if depthOK && visibleEdgeScore >= minReadyEdge && consensusOK && burstStable {
            return .trackerReady
        }
        return .marginal
    }

    /// Narrowly bounded exception for near-identical poses whose free-space violation
    /// fraction sits just above the ready bound while independent evidence is strong:
    /// high RGB silhouette edge, solid LiDAR inlier support, explicit consensus, and an
    /// in-distribution neural score. High-violation, low-inlier, low-edge and OOD frames
    /// stay on the original gate.
    private static let borderlineViolationSlack: Float = 0.010
    private static let borderlineMinEdge: Float = 0.22
    private static let borderlineMaxNeuralLogit: Float = 6.0

    private func borderlineViolationReady(maxReadyViol: Float, minReadyInlier: Float) -> Bool {
        validDepthFraction >= 0.15
            && freeSpaceViolationFraction > maxReadyViol
            && freeSpaceViolationFraction <= maxReadyViol + Self.borderlineViolationSlack
            && visibleInlierFraction >= minReadyInlier
            && visibleEdgeScore >= Self.borderlineMinEdge
            && scoreNetLogit.isFinite
            && scoreNetLogit <= Self.borderlineMaxNeuralLogit
            && (agreeingHypotheses ?? 0) >= 3
    }

    /// Compact human-readable quality readout (e.g. `inl 82% · viol 3% · edge 0.41 · fit 6`).
    public var compactSummary: String {
        let base = String(
            format: "inl %.0f%% · viol %.0f%% · edge %.2f",
            visibleInlierFraction * 100.0,
            freeSpaceViolationFraction * 100.0,
            visibleEdgeScore
        )
        guard let agree = agreeingHypotheses else { return base }
        return "\(base) · fit \(agree)"
    }

    /// Human-readable gate failure reasons when `evaluateGrade() != .trackerReady` (empty when ready).
    public var diagnosticReasons: [String] {
        let farRelax: Float = distanceMeters > 0.75 ? 0.08 : 0.0
        let maxRejectViol: Float = 0.32 + farRelax
        let maxReadyViol: Float = 0.16 + farRelax
        let minReadyInlier: Float = 0.60 - farRelax * 1.5
        let minReadyEdge: Float = 0.12

        var reasons: [String] = []
        let hasDepthForReject = validDepthFraction >= 0.20
        let hasAnyDepthForReject = validDepthFraction >= 0.05
        if !(validDepthFraction >= 0.15) {
            reasons.append(String(format: "valid_depth %.2f<0.15", validDepthFraction))
        }
        if hasAnyDepthForReject && freeSpaceViolationFraction > maxRejectViol {
            reasons.append(String(format: "viol %.2f>%.2f(reject)", freeSpaceViolationFraction, maxRejectViol))
        } else if freeSpaceViolationFraction > maxReadyViol
                    && !borderlineViolationReady(maxReadyViol: maxReadyViol, minReadyInlier: minReadyInlier) {
            reasons.append(String(format: "viol %.2f>%.2f", freeSpaceViolationFraction, maxReadyViol))
        }
        if hasAnyDepthForReject && visibleInlierFraction < 0.16 {
            reasons.append(String(format: "inlier %.2f<0.16(reject)", visibleInlierFraction))
        } else if visibleInlierFraction < minReadyInlier {
            reasons.append(String(format: "inlier %.2f<%.2f", visibleInlierFraction, minReadyInlier))
        }
        if visibleEdgeScore < minReadyEdge {
            reasons.append(String(format: "edge %.2f<%.2f", visibleEdgeScore, minReadyEdge))
        }
        if hasDepthForReject && scoreNetLogit > Self.borderlineMaxNeuralLogit
            && (visibleInlierFraction < 0.55
                || freeSpaceViolationFraction > maxReadyViol + Self.borderlineViolationSlack
                || visibleEdgeScore < minReadyEdge) {
            reasons.append(String(format: "ood_logit %.1f>%.1f(reject)", scoreNetLogit, Self.borderlineMaxNeuralLogit))
        } else if hasDepthForReject
                    && ((visibleInlierFraction < 0.38
                         && (visibleEdgeScore < 0.10
                             || freeSpaceViolationFraction > 0.20 + farRelax
                             || scoreNetLogit > 0.0))
                        || (visibleInlierFraction < (0.45 - farRelax) && scoreNetLogit > 0.0)) {
            reasons.append(String(format: "weak_geom inl=%.2f logit=%.1f(reject)", visibleInlierFraction, scoreNetLogit))
        }
        if let agree = agreeingHypotheses, agree < 3 {
            if hasDepthForReject && agree <= 1 && visibleInlierFraction < 0.45
                && (visibleEdgeScore < minReadyEdge || scoreNetLogit > 0.0) {
                reasons.append("fit \(agree)<=1(reject)")
            } else {
                reasons.append("fit \(agree)<3")
            }
        }
        let burstStable = (burstTotalFrames == 0)
            || (burstAcceptedFrames >= 2 && burstMaxJitterMm <= 16.0)
            || (burstTotalFrames < 3 && burstAcceptedFrames >= 1)
        if !burstStable {
            reasons.append(String(format: "burst %d/%d jitter %.1fmm", burstAcceptedFrames, burstTotalFrames, burstMaxJitterMm))
        }
        return reasons
    }
}

/// Complete handoff package emitted whenever a CAD lock reaches `.trackerReady` (or updates after burst polish).
/// Downstream model-based edge trackers can build this from `AlignmentResult` and broadcast it via
/// `Notification.Name.meshLockTrackerHandoffReady`.
public struct TrackerHandoffPayload: Sendable {
    public let modelID: String
    public let modelDisplayName: String
    public let timestamp: TimeInterval
    /// OpenCV camera pose `T_cv_cam_from_cad` (+X right, +Y down, +Z forward, CAD Z-up metres).
    public let cvCamFromCAD: simd_float4x4
    /// ARKit world pose `T_arkit_world_from_cad` (+X right, +Y up, -Z forward, CAD Z-up metres).
    public let arkitWorldFromCAD: simd_float4x4
    /// Native sensor-space camera intrinsics matrix `K`.
    public let intrinsics: simd_float3x3
    public let quality: LockQualityMetrics
    public let grade: LockConfidenceGrade

    public init(
        modelID: String, modelDisplayName: String, timestamp: TimeInterval,
        cvCamFromCAD: simd_float4x4, arkitWorldFromCAD: simd_float4x4,
        intrinsics: simd_float3x3, quality: LockQualityMetrics, grade: LockConfidenceGrade
    ) {
        self.modelID = modelID
        self.modelDisplayName = modelDisplayName
        self.timestamp = timestamp
        self.cvCamFromCAD = cvCamFromCAD
        self.arkitWorldFromCAD = arkitWorldFromCAD
        self.intrinsics = intrinsics
        self.quality = quality
        self.grade = grade
    }

    /// Create a handoff payload only when the alignment's effective grade (honoring any
    /// `gradeOverride` veto from multi-view or other safety gates) is `.trackerReady`.
    public static func makeIfReady(
        from alignment: AlignmentResult,
        modelID: String,
        arkitWorldFromCam: simd_float4x4,
        intrinsics: simd_float3x3,
        timestamp: TimeInterval
    ) -> TrackerHandoffPayload? {
        guard alignment.grade == .trackerReady else { return nil }
        let arkitWorldFromCAD = PoseMath.arkitWorldFromCAD(
            arkitWorldFromCam: arkitWorldFromCam,
            cvCamFromCAD: alignment.cvCamFromCAD
        )
        return TrackerHandoffPayload(
            modelID: modelID,
            modelDisplayName: modelID,
            timestamp: timestamp,
            cvCamFromCAD: alignment.cvCamFromCAD,
            arkitWorldFromCAD: arkitWorldFromCAD,
            intrinsics: intrinsics,
            quality: alignment.quality,
            grade: .trackerReady
        )
    }

    /// Serialize to portable JSON dictionary for logging, IPC, or external tracker bridges.
    public func toJSONDictionary() -> [String: Any] {
        func mat4Rows(_ m: simd_float4x4) -> [[Float]] {
            (0..<4).map { r in (0..<4).map { c in m[c][r] } }
        }
        func mat3Rows(_ m: simd_float3x3) -> [[Float]] {
            (0..<3).map { r in (0..<3).map { c in m[c][r] } }
        }
        return [
            "format": "ar-inspection-tracker-handoff-v1",
            "model_id": modelID,
            "model_name": modelDisplayName,
            "timestamp": timestamp,
            "grade": grade.rawValue,
            "T_cv_cam_from_cad": mat4Rows(cvCamFromCAD),
            "T_arkit_world_from_cad": mat4Rows(arkitWorldFromCAD),
            "K": mat3Rows(intrinsics),
            "quality": [
                "scorenet_logit": quality.scoreNetLogit,
                "dino_peak": quality.dinoPeakScore,
                "visible_inlier_fraction": quality.visibleInlierFraction,
                "free_space_violation_fraction": quality.freeSpaceViolationFraction,
                "visible_edge_score": quality.visibleEdgeScore,
                "valid_depth_fraction": quality.validDepthFraction,
                "distance_m": quality.distanceMeters,
                "agreeing_hypotheses": quality.agreeingHypotheses ?? 0,
                "burst_accepted_frames": quality.burstAcceptedFrames,
                "burst_total_frames": quality.burstTotalFrames,
                "burst_max_jitter_mm": quality.burstMaxJitterMm,
            ],
        ]
    }
}

extension Notification.Name {
    /// Posted on the main queue whenever an integrator emits a validated `TrackerHandoffPayload`
    /// (`userInfo["payload"] as? TrackerHandoffPayload`).
    public static let meshLockTrackerHandoffReady = Notification.Name("com.meshlock.trackerHandoffReady")
}
