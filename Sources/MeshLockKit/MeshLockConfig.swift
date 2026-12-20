import CoreVideo
import Foundation
import simd

/// Registration compute budget.
public enum RegistrationSpeed: String, CaseIterable, Identifiable, Sendable {
    case fast = "Fast"
    case full = "Full"
    /// Try a gravity-aligned search first, then fall back to Fast (including
    /// its configured escalation policy) if the fit is uncertain.
    case upright = "Upright"
    /// Try a full sphere of views and camera rolls before the standard Fast search.
    case anyOrientation = "Any Pose"
    /// Accuracy-first registration: 4-rotation multi-seed detection, multi-seed GPU +
    /// dense SO(3) search, Top-32 precision refinement, and 180° symmetry disambiguation
    /// (~1.6–2.1 s on Apple Silicon / M5 iPad Pro).
    case precision = "Precision"
    public var id: String { rawValue }
}

/// Optional GPU search for Fast registration. This affects initial alignment only.
public enum FastPoseCulling: Sendable {
    /// Run the standard Fast search.
    case disabled
    /// Rank projected CAD surfaces using measured depth and foreground support.
    case depth
    /// Also compare rendered and observed color. Use with representative CAD colors.
    case depthAndRGB
    /// Refine 16 depth-guided poses and 16 spread across the original search.
    /// Unlike the single-batch shortcuts, this always uses Fast's final ranking.
    case guided
}

/// Where a weak Fast shortlist stopped before continuing with standard registration.
public enum FastShortlistStop: String, Sendable {
    case afterFirstRefinement
    case beforeScoring
}

/// Device-tier performance preset for iPhones, iPads, and Apple Silicon Macs.
/// - `auto`: selects `.lite` (< 5 GB RAM), `.balanced` (5–7.5 GB), or `.pro` (>= 7.5 GB).
/// Presets control optional imported-mesh decimation budgets and post-lock refinement.
public enum DevicePerformancePreset: String, CaseIterable, Codable, Identifiable, Sendable {
    case auto = "Auto"
    case lite = "Lite"
    case balanced = "Balanced"
    case pro = "Pro"

    public var id: String { rawValue }

    /// Resolve `.auto` into a concrete preset spec based on device physical RAM.
    public func resolvedSpec(
        physicalMemoryBytes: UInt64 = ProcessInfo.processInfo.physicalMemory
    ) -> DevicePresetSpec {
        let concrete: DevicePerformancePreset
        if self == .auto {
            if physicalMemoryBytes < 5_000_000_000 {
                concrete = .lite
            } else if physicalMemoryBytes < 7_500_000_000 {
                concrete = .balanced
            } else {
                concrete = .pro
            }
        } else {
            concrete = self
        }
        switch concrete {
        case .lite:
            return DevicePresetSpec(
                resolvedPreset: .lite,
                defaultRegistrationSpeed: .fast,
                meshDecimationThreshold: 20_000,
                meshDecimationMaxTriangles: 15_000,
                burstPolishFrames: 2
            )
        case .balanced, .auto:
            return DevicePresetSpec(
                resolvedPreset: .balanced,
                defaultRegistrationSpeed: .fast,
                meshDecimationThreshold: 30_000,
                meshDecimationMaxTriangles: 25_000,
                burstPolishFrames: 3
            )
        case .pro:
            return DevicePresetSpec(
                resolvedPreset: .pro,
                defaultRegistrationSpeed: .fast,
                meshDecimationThreshold: 50_000,
                meshDecimationMaxTriangles: 40_000,
                burstPolishFrames: 3
            )
        }
    }
}

/// Concrete budgets resolved from a `DevicePerformancePreset`.
public struct DevicePresetSpec: Sendable, Equatable {
    public let resolvedPreset: DevicePerformancePreset
    public let defaultRegistrationSpeed: RegistrationSpeed
    public let meshDecimationThreshold: Int
    public let meshDecimationMaxTriangles: Int
    public let burstPolishFrames: Int
}

/// SDK configuration.
///
/// `coreMLDirectory` lets integrators load the CoreML models
/// (`FoundationPoseRefine`, `FoundationPoseRefine_B16`, `FoundationPoseScoreFeature`,
/// `FoundationPoseScoreCross`, `DINOv2Small`) from a custom location — app bundle,
/// downloaded cache, or On-Demand Resources. When `nil` (or when a model is missing
/// from the directory), `Bundle.main` is searched (root and `CoreML/` subdirectory).
public struct MeshLockConfig: Sendable {
    /// Stock `dinov2_vits14_reg` default detection peak threshold.
    public static let defaultMinimumDetectionScore: Float = 0.245

    public var coreMLDirectory: URL?
    public var preset: DevicePerformancePreset
    /// Minimum contrastive DINOv2 peak after optional zoom. When left at
    /// `defaultMinimumDetectionScore` (`0.245`), MeshLock automatically adopts a model's
    /// embedded `meshlock_min_detection_score` CoreML metadata if present (e.g. `0.34` for
    /// fine-tuned LoRA bundles), while any explicit override takes precedence.
    public var minimumDetectionScore: Float
    /// Automatically escalate a `.fast` registration to a dense `.full` 3D sphere pass on the
    /// same captured frame whenever the fast pass does not reach `.trackerReady`.
    /// Easy upright views stay at Fast latency (~0.5 s); tilted/oblique views recover automatically.
    public var escalateOnMarginalFit: Bool
    /// Choose an optional GPU search in `.fast`. The two shortlist options retry
    /// standard Fast on weak fits. Guided uses a smaller mixed set of starts.
    /// All modes honor the configured escalation policy.
    public var fastPoseCulling: FastPoseCulling
    /// Stop refining weak Fast shortlists early and avoid scoring physically
    /// impossible batches. Set false to run the original complete shortlist.
    public var optimizeFastFallback: Bool
    /// Opt in to topology-preserving quadric decimation of imported CAD meshes
    /// above the resolved preset's triangle threshold. Off by default; the
    /// preset caps are only used when this is `true`.
    public var meshDecimationEnabled: Bool
    /// Optional diagnostic logger. Leave `nil` (or `.off`) for zero logging overhead.
    public var logger: MeshLockLogSink?
    /// CoreML detector bundle name loaded by the aligner (defaults to the stock
    /// `DINOv2Small` bundle). Switch at runtime with
    /// `MeshLockAligner.switchDetector(named:in:)`.
    public var detectorModelName: String

    public init(
        coreMLDirectory: URL? = nil,
        preset: DevicePerformancePreset = .auto,
        minimumDetectionScore: Float = MeshLockConfig.defaultMinimumDetectionScore,
        escalateOnMarginalFit: Bool = true,
        fastPoseCulling: FastPoseCulling = .disabled,
        optimizeFastFallback: Bool = true,
        meshDecimationEnabled: Bool = false,
        logger: MeshLockLogSink? = nil,
        detectorModelName: String = "DINOv2Small"
    ) {
        self.coreMLDirectory = coreMLDirectory
        self.preset = preset
        self.minimumDetectionScore = minimumDetectionScore
        self.escalateOnMarginalFit = escalateOnMarginalFit
        self.fastPoseCulling = fastPoseCulling
        self.optimizeFastFallback = optimizeFastFallback
        self.meshDecimationEnabled = meshDecimationEnabled
        self.logger = logger
        self.detectorModelName = detectorModelName
    }

    func resolvedMinimumDetectionScore(modelRecommended: Float?) -> Float {
        if let rec = modelRecommended,
           abs(minimumDetectionScore - Self.defaultMinimumDetectionScore) < 1e-5 {
            return rec
        }
        return minimumDetectionScore
    }

    func acceptsDetection(peak: Float, modelRecommended: Float? = nil) -> Bool {
        peak.isFinite && peak >= resolvedMinimumDetectionScore(modelRecommended: modelRecommended)
    }
}

/// Synchronized full-range bi-planar YCbCr (420f) and metric Float32 LiDAR
/// scene depth, in native sensor orientation. Depth may have lower resolution.
/// Use the depth map from the same camera frame. Skip frames without LiDAR.
///
/// Coordinate frames:
/// - `intrinsics`: native sensor-space `K` for `rgbBuffer`/`depthBuffer` resolution space
///   (OpenCV layout: `K[0][0]=fx`, `K[1][1]=fy`, `K[2][0]=cx`, `K[2][1]=cy`).
/// - `gravityUpInCvCam`: world gravity-up unit vector in OpenCV camera axes
///   (+X right, +Y down, +Z forward). ARKit integrators can use
///   `PoseMath.gravityUpInOpenCVCam(arkitWorldFromCam:)`.
/// - `rotation90CW`: quarter-turns from sensor-native to upright display image
///   (portrait = 1, landscape = 0).
public struct RGBDInputFrame {
    public let rgbBuffer: CVPixelBuffer
    public let depthBuffer: CVPixelBuffer
    public let intrinsics: simd_float3x3
    public let gravityUpInCvCam: SIMD3<Float>
    public let rotation90CW: UInt32
    public let timestamp: TimeInterval

    public init(
        rgbBuffer: CVPixelBuffer,
        depthBuffer: CVPixelBuffer,
        intrinsics: simd_float3x3,
        gravityUpInCvCam: SIMD3<Float>,
        rotation90CW: UInt32,
        timestamp: TimeInterval
    ) {
        self.rgbBuffer = rgbBuffer
        self.depthBuffer = depthBuffer
        self.intrinsics = intrinsics
        self.gravityUpInCvCam = gravityUpInCvCam
        self.rotation90CW = rotation90CW
        self.timestamp = timestamp
    }
}

extension RGBDInputFrame: @unchecked Sendable {}

/// Successful one-shot 6DoF CAD alignment (DINOv2 detect + FoundationPose register).
public struct AlignmentResult: Sendable {
    /// Original CAD frame pose in OpenCV camera coordinates (`T_cv_cam_from_cad`, CAD Z-up metres).
    public let cvCamFromCAD: simd_float4x4
    /// FoundationPose ScoreNet logit of the winning hypothesis.
    public let bestScore: Float
    /// Peak contrastive DINOv2-Reg4 heatmap score.
    public let dinoPeakScore: Float
    /// GPU free-space/edge physics quality metrics for tracker handoff grading.
    public let quality: LockQualityMetrics
    /// Includes cheaply ranked GPU orientations as well as neural search starts.
    public let hypothesesEvaluated: Int
    public let seedCount: Int
    public let priorCount: Int
    /// True when the detector flagged a clipped/occluded (partial) observation.
    public let isPartialOrClipped: Bool
    /// Expected full-CAD diameter in pixels divided by the frame's short side at the
    /// observed LiDAR depth. Values >= 1 mean the complete CAD cannot fit in view.
    public let projectedDiameterFraction: Float
    /// True for close-up views where the full CAD is larger than the camera frame.
    public let isCloseUpView: Bool
    /// True if the optional GPU shortlist supplied the final pose without Fast fallback.
    public let acceptedFastShortlist: Bool
    /// Early stop during the first Fast pass, even if a Full pass later won.
    public let fastShortlistStop: FastShortlistStop?
    /// True when a Fast pass escalated to a denser Full 3D sphere.
    public let escalatedToFull: Bool
    /// Grade of the Fast pass before escalation (nil if no escalation happened).
    public let preEscalationGrade: LockConfidenceGrade?
    /// End-to-end wall time (detect + register) in milliseconds.
    public let elapsedMs: Double
    /// Optional explicit grade demotion (used by multi-view contradiction vetoes so a
    /// `.trackerReady` handoff can never be inferred from reference-view metrics alone).
    public let gradeOverride: LockConfidenceGrade?

    public var grade: LockConfidenceGrade { gradeOverride ?? quality.evaluateGrade() }

    public init(
        cvCamFromCAD: simd_float4x4,
        bestScore: Float,
        dinoPeakScore: Float,
        quality: LockQualityMetrics,
        hypothesesEvaluated: Int,
        seedCount: Int,
        priorCount: Int,
        isPartialOrClipped: Bool,
        projectedDiameterFraction: Float = 0,
        isCloseUpView: Bool = false,
        acceptedFastShortlist: Bool = false,
        fastShortlistStop: FastShortlistStop? = nil,
        escalatedToFull: Bool = false,
        preEscalationGrade: LockConfidenceGrade? = nil,
        elapsedMs: Double,
        gradeOverride: LockConfidenceGrade? = nil
    ) {
        self.cvCamFromCAD = cvCamFromCAD
        self.bestScore = bestScore
        self.dinoPeakScore = dinoPeakScore
        self.quality = quality
        self.hypothesesEvaluated = hypothesesEvaluated
        self.seedCount = seedCount
        self.priorCount = priorCount
        self.isPartialOrClipped = isPartialOrClipped
        self.projectedDiameterFraction = projectedDiameterFraction
        self.isCloseUpView = isCloseUpView
        self.acceptedFastShortlist = acceptedFastShortlist
        self.fastShortlistStop = fastShortlistStop
        self.escalatedToFull = escalatedToFull
        self.preEscalationGrade = preEscalationGrade
        self.elapsedMs = elapsedMs
        self.gradeOverride = gradeOverride
    }
}
