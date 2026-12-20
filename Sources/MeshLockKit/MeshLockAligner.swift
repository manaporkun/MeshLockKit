import CoreML
import CoreVideo
import Foundation
import Metal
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

/// Single-pose refinement result (`trackOne`).
public struct TrackingResult: Sendable {
    /// Original CAD frame pose in OpenCV camera coordinates (`T_cv_cam_from_cad`).
    public let cvCamFromCAD: simd_float4x4
    public let elapsedMs: Double

    public init(cvCamFromCAD: simd_float4x4, elapsedMs: Double) {
        self.cvCamFromCAD = cvCamFromCAD
        self.elapsedMs = elapsedMs
    }
}

/// Locates compiled CoreML models in a custom directory or `Bundle.main`.
enum CoreMLModelLocator {
    private static let cacheLock = NSLock()
    private static let cacheFolderName = "MeshLockCompiledModels"

    static func locate(named name: String, directory: URL?) -> URL? {
        let fm = FileManager.default
        if let directory {
            let compiled = directory.appendingPathComponent(name).appendingPathExtension("mlmodelc")
            if fm.fileExists(atPath: compiled.path) { return compiled }
            let package = directory.appendingPathComponent(name).appendingPathExtension("mlpackage")
            if fm.fileExists(atPath: package.path) {
                return compileCached(named: name, package: package)
            }
        }
        if let url = Bundle.main.url(forResource: name, withExtension: "mlmodelc") { return url }
        if let url = Bundle.main.url(forResource: name, withExtension: "mlmodelc", subdirectory: "CoreML") { return url }
        if let url = Bundle.main.url(forResource: name, withExtension: "mlpackage") {
            return compileCached(named: name, package: url)
        }
        if let url = Bundle.main.url(forResource: name, withExtension: "mlpackage", subdirectory: "CoreML") {
            return compileCached(named: name, package: url)
        }
        return nil
    }

    /// Compile an `.mlpackage` into a deterministic, reusable cache location instead of
    /// leaking a fresh `.mlmodelc` temp directory on every launch. Stale compiled versions
    /// for the same model stem are pruned after a successful compile/cache hit.
    private static func compileCached(named name: String, package: URL) -> URL? {
        let fm = FileManager.default
        cacheLock.lock()
        defer { cacheLock.unlock() }

        guard let cacheDirectory = ensureCacheDirectory() else { return nil }
        let fingerprint = packageFingerprint(package)
        let destination = cacheDirectory.appendingPathComponent(
            "\(name)-\(fingerprint.size)-\(fingerprint.mtime).mlmodelc",
            isDirectory: true
        )

        if fm.fileExists(atPath: destination.path) {
            pruneStaleCompiledModels(in: cacheDirectory, stem: name, keeping: destination)
            return destination
        }

        guard let compiledTemp = try? MLModel.compileModel(at: package) else { return nil }
        do {
            try fm.moveItem(at: compiledTemp, to: destination)
            pruneStaleCompiledModels(in: cacheDirectory, stem: name, keeping: destination)
            return destination
        } catch {
            // A parallel process may have populated the deterministic destination first.
            if fm.fileExists(atPath: destination.path) {
                try? fm.removeItem(at: compiledTemp)
                pruneStaleCompiledModels(in: cacheDirectory, stem: name, keeping: destination)
                return destination
            }
            // Cross-volume cache locations: stage next to the destination, then atomically move.
            let staging = cacheDirectory.appendingPathComponent(".staging-\(UUID().uuidString).mlmodelc")
            do {
                try fm.moveItem(at: compiledTemp, to: staging)
                try fm.moveItem(at: staging, to: destination)
                pruneStaleCompiledModels(in: cacheDirectory, stem: name, keeping: destination)
                return destination
            } catch {
                try? fm.removeItem(at: staging)
                try? fm.removeItem(at: compiledTemp)
                return nil
            }
        }
    }

    private static func ensureCacheDirectory() -> URL? {
        let fm = FileManager.default
        let base = fm.urls(for: .cachesDirectory, in: .userDomainMask).first ?? fm.temporaryDirectory
        let directory = base.appendingPathComponent(cacheFolderName, isDirectory: true)
        do {
            try fm.createDirectory(at: directory, withIntermediateDirectories: true)
            return directory
        } catch {
            let fallback = fm.temporaryDirectory.appendingPathComponent(cacheFolderName, isDirectory: true)
            do {
                try fm.createDirectory(at: fallback, withIntermediateDirectories: true)
                return fallback
            } catch {
                return nil
            }
        }
    }

    private static func packageFingerprint(_ package: URL) -> (size: Int64, mtime: Int64) {
        let fm = FileManager.default
        var totalSize: Int64 = 0
        var latestModification: TimeInterval = 0
        var isDirectory: ObjCBool = false
        if fm.fileExists(atPath: package.path, isDirectory: &isDirectory), isDirectory.boolValue {
            if let enumerator = fm.enumerator(
                at: package,
                includingPropertiesForKeys: [.isRegularFileKey, .fileSizeKey, .contentModificationDateKey],
                options: []
            ) {
                for case let fileURL as URL in enumerator {
                    guard let values = try? fileURL.resourceValues(
                        forKeys: [.isRegularFileKey, .fileSizeKey, .contentModificationDateKey]
                    ), values.isRegularFile == true else { continue }
                    totalSize += Int64(values.fileSize ?? 0)
                    if let date = values.contentModificationDate {
                        latestModification = max(latestModification, date.timeIntervalSince1970)
                    }
                }
            }
            if let attributes = try? fm.attributesOfItem(atPath: package.path),
               let date = attributes[.modificationDate] as? Date {
                latestModification = max(latestModification, date.timeIntervalSince1970)
            }
        } else if let values = try? package.resourceValues(forKeys: [.fileSizeKey, .contentModificationDateKey]) {
            totalSize = Int64(values.fileSize ?? 0)
            latestModification = values.contentModificationDate?.timeIntervalSince1970 ?? 0
        }
        let mtimeMicros = Int64((latestModification * 1_000_000).rounded())
        return (totalSize, mtimeMicros)
    }

    private static func pruneStaleCompiledModels(in cacheDirectory: URL, stem: String, keeping keep: URL) {
        let fm = FileManager.default
        let prefix = "\(stem)-"
        let suffix = ".mlmodelc"
        guard let contents = try? fm.contentsOfDirectory(at: cacheDirectory, includingPropertiesForKeys: nil) else {
            return
        }
        let keepPath = keep.standardizedFileURL.path
        for url in contents where url.pathExtension == "mlmodelc" {
            let fileName = url.lastPathComponent
            guard fileName.hasPrefix(prefix), fileName.hasSuffix(suffix),
                  url.standardizedFileURL.path != keepPath else { continue }
            let remainder = String(fileName.dropFirst(prefix.count).dropLast(suffix.count))
            let components = remainder.split(separator: "-", omittingEmptySubsequences: false)
            guard components.count == 2,
                  components.allSatisfy({ !$0.isEmpty && $0.allSatisfy(\.isNumber) }) else { continue }
            try? fm.removeItem(at: url)
        }
    }
}

/// Clean, portable one-shot 6DoF CAD pre-alignment SDK (zero ARKit / RealityKit / SwiftUI).
///
/// Pipeline: DINOv2-Reg4 contrastive detection (+ 2-pass zoom, gravity-filtered LiDAR
/// occlusion physics, viewpoint prior voting) → FoundationPose batched registration
/// (B=16 Metal rasterizer + ANE Refine/Score) → GPU free-space/edge re-ranking →
/// `LockQualityMetrics` grading for downstream edge trackers.
///
/// All heavy calls (`loadCAD`, `align`, `trackOne`, `quickPresenceCheck`) are
/// synchronous. Use one serial background queue per aligner to protect shared GPU buffers.
public final class MeshLockAligner: @unchecked Sendable {
    public var configuration: MeshLockConfig
    public let presetSpec: DevicePresetSpec
    /// Optional structured diagnostic sink (may be toggled at runtime via `logger?.level`).
    public var logger: MeshLockLogSink?

    private let pipelineLock = NSRecursiveLock()
    private let device: MTLDevice
    private var renderer: MetalCropRenderer?
    private var engine: FoundationPoseEngine?
    private var detector: DINOv2CadDetector?
    private var activeTemplateSource: TemplateBankSource?
    /// CoreML model directory actually used for the most recent detector load (defaults
    /// to `configuration.coreMLDirectory`). Kept separately so rollback restores the
    /// previous custom directory rather than the initial configuration directory.
    private var activeDetectorDirectory: URL?
    /// Template source configured before a CAD/mesh load so the next activation uses it.
    private var pendingTemplateSource: TemplateBankSource?

    /// Currently active normalized tracking mesh (metric Z-up), if a CAD model is loaded.
    public private(set) var activeMesh: CADTrackingMesh?
    /// Metal device owned by this aligner (used by optional live-tracking companion extensions).
    @_spi(MeshLockTracking) public var metalDevice: MTLDevice { device }

    public init(configuration: MeshLockConfig = MeshLockConfig()) throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw NSError(
                domain: "MeshLockAligner", code: 1,
                userInfo: [NSLocalizedDescriptionKey: "Metal device unavailable on this system"]
            )
        }
        self.configuration = configuration
        self.presetSpec = configuration.preset.resolvedSpec()
        self.logger = configuration.logger
        self.device = device
        self.activeDetectorDirectory = configuration.coreMLDirectory
    }

    /// Internal read access for tests verifying pre-load detector directory preservation.
    var activeDetectorDirectoryForTesting: URL? {
        pipelineLock.lock()
        defer { pipelineLock.unlock() }
        return activeDetectorDirectory
    }

    /// Internal read access for tests verifying pre-load template source preservation.
    var pendingTemplateSourceForTesting: TemplateBankSource? {
        pipelineLock.lock()
        defer { pipelineLock.unlock() }
        return pendingTemplateSource
    }

    // MARK: - CAD Loading

    /// Load any supported 3D file (USDZ/USD/GLB/OBJ/STL/PLY/SLDPRT/CATPart/CGR), normalize it into the
    /// canonical metric Z-up frame, and (re)build the DINOv2 template bank.
    /// Meshes pass through untouched by default; set `MeshLockConfig.meshDecimationEnabled`
    /// to opt in to quadric decimation using the active `presetSpec` cap.
    @discardableResult
    public func loadCAD(
        from url: URL,
        unitMode: CADUnitMode = .auto,
        upAxisMode: CADUpAxisMode = .auto,
        templates: TemplateBankSource = .autoGenerated()
    ) throws -> CADTrackingMesh {
        pipelineLock.lock()
        defer { pipelineLock.unlock() }
        let t0 = CFAbsoluteTimeGetCurrent()
        let decimationThreshold: Int? = configuration.meshDecimationEnabled
            ? presetSpec.meshDecimationThreshold
            : nil
        let mesh = try UniversalMeshLoader.loadTrackingMesh(
            from: url,
            unitMode: unitMode,
            upAxisMode: upAxisMode,
            device: device,
            decimationThreshold: decimationThreshold,
            decimationMaxTriangles: presetSpec.meshDecimationMaxTriangles
        )
        let parseMs = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
        let resolvedTemplates = consumePendingTemplateSource(or: templates)
        try activate(mesh: mesh, templates: resolvedTemplates)
        let totalMs = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
        let dims = mesh.dimensionsMeters * 1000.0
        logger?.log(.info, category: .mesh, "Loaded \(url.lastPathComponent) (template_source=\(resolvedTemplates.logName))", metrics: [
            "verts": Double(mesh.vertices.count),
            "tris": Double(mesh.triangleCount),
            "dim_x_mm": Double(dims.x),
            "dim_y_mm": Double(dims.y),
            "dim_z_mm": Double(dims.z),
            "parse_ms": parseMs,
            "total_ms": totalMs,
        ])
        return mesh
    }

    /// Fast path for curated bundled PLY tracking meshes (already metric Z-up).
    @discardableResult
    public func loadBundledPLY(
        url: URL,
        templates: TemplateBankSource = .autoGenerated()
    ) throws -> CADTrackingMesh {
        pipelineLock.lock()
        defer { pipelineLock.unlock() }
        let t0 = CFAbsoluteTimeGetCurrent()
        let mesh = try CADTrackingMesh(plyURL: url, device: device)
        let parseMs = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
        let resolvedTemplates = consumePendingTemplateSource(or: templates)
        try activate(mesh: mesh, templates: resolvedTemplates)
        let totalMs = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
        let dims = mesh.dimensionsMeters * 1000.0
        logger?.log(.info, category: .mesh, "Loaded bundled \(url.lastPathComponent) (template_source=\(resolvedTemplates.logName))", metrics: [
            "verts": Double(mesh.vertices.count),
            "tris": Double(mesh.triangleCount),
            "dim_x_mm": Double(dims.x),
            "dim_y_mm": Double(dims.y),
            "dim_z_mm": Double(dims.z),
            "parse_ms": parseMs,
            "total_ms": totalMs,
        ])
        return mesh
    }

    /// Create a `CADTrackingMesh` directly on this aligner's Metal device from caller-prepared
    /// vertices/normals/colors/indices. Zero file parsing and zero decimation.
    public func makePreparedMesh(
        vertices: [SIMD3<Float>],
        normals: [SIMD3<Float>],
        colors: [SIMD3<Float>],
        indices: [UInt32]
    ) throws -> CADTrackingMesh {
        guard !vertices.isEmpty else {
            throw NSError(
                domain: "MeshLockAligner", code: 1,
                userInfo: [NSLocalizedDescriptionKey: "Prepared mesh vertices must not be empty"]
            )
        }
        guard normals.count == vertices.count else {
            throw NSError(
                domain: "MeshLockAligner", code: 1,
                userInfo: [NSLocalizedDescriptionKey: "Prepared mesh normals count \(normals.count) does not match vertices count \(vertices.count)"]
            )
        }
        guard colors.count == vertices.count else {
            throw NSError(
                domain: "MeshLockAligner", code: 1,
                userInfo: [NSLocalizedDescriptionKey: "Prepared mesh colors count \(colors.count) does not match vertices count \(vertices.count)"]
            )
        }
        guard indices.count >= 3, indices.count % 3 == 0 else {
            throw NSError(
                domain: "MeshLockAligner", code: 1,
                userInfo: [NSLocalizedDescriptionKey: "Prepared mesh indices must contain a positive whole number of triangles; got \(indices.count) indices"]
            )
        }
        for index in indices where Int(index) >= vertices.count {
            throw NSError(
                domain: "MeshLockAligner", code: 1,
                userInfo: [NSLocalizedDescriptionKey: "Prepared mesh index \(index) is out of range 0..<\(vertices.count)"]
            )
        }
        return try CADTrackingMesh(
            vertices: vertices,
            normals: normals,
            colors: colors,
            indices: indices,
            device: device
        )
    }

    /// Activate a caller-prepared `CADTrackingMesh` directly with zero parsing and zero
    /// decimation inside the SDK. `templates` selects automatic Metal views, authored snapshots,
    /// a precomputed bank, or a portable on-disk `.meshlockbank` bundle.
    public func loadPreparedMesh(
        _ mesh: CADTrackingMesh,
        templates: TemplateBankSource = .autoGenerated()
    ) throws {
        pipelineLock.lock()
        defer { pipelineLock.unlock() }
        let t0 = CFAbsoluteTimeGetCurrent()
        let resolvedTemplates = consumePendingTemplateSource(or: templates)
        try activate(mesh: mesh, templates: resolvedTemplates)
        let loadMs = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
        let dims = mesh.dimensionsMeters * 1000.0
        logger?.log(.info, category: .mesh, "Loaded prepared mesh (template_source=\(resolvedTemplates.logName))", metrics: [
            "verts": Double(mesh.vertices.count),
            "tris": Double(mesh.triangleCount),
            "dim_x_mm": Double(dims.x),
            "dim_y_mm": Double(dims.y),
            "dim_z_mm": Double(dims.z),
            "load_ms": loadMs,
            "template_source": Self.templateSourceCode(resolvedTemplates),
            "view_count": Double(detector?.activeTemplateViewCount ?? 0),
            "fg_tokens": Double(detector?.activeFgTokenCount ?? 0),
            "closeup_fg_tokens": Double(detector?.activeCloseUpFgTokenCount ?? 0),
            "bg_tokens": Double(detector?.activeBgTokenCount ?? 0),
        ])
    }

    private static func templateSourceCode(_ source: TemplateBankSource) -> Double {
        switch source {
        case .autoGenerated: return 0
        case .snapshots: return 1
        case .precomputed: return 2
        case .precomputedBundle: return 3
        }
    }

    private func consumePendingTemplateSource(or templates: TemplateBankSource) -> TemplateBankSource {
        if let pending = pendingTemplateSource {
            pendingTemplateSource = nil
            return pending
        }
        return templates
    }

    private func activate(mesh: CADTrackingMesh, templates: TemplateBankSource) throws {
        let coreMLDirectory = activeDetectorDirectory ?? configuration.coreMLDirectory
        if let engine, let detector, let renderer {
            try detector.applyTemplateBank(templates, mesh: mesh, renderer: renderer)
            engine.setActiveMesh(mesh)
        } else {
            let engine = try FoundationPoseEngine(
                mesh: mesh, device: device, coreMLDirectory: coreMLDirectory
            )
            let detector = try DINOv2CadDetector(
                mesh: mesh,
                renderer: engine.renderer,
                coreMLDirectory: coreMLDirectory,
                modelName: configuration.detectorModelName,
                templates: templates
            )
            self.renderer = engine.renderer
            self.engine = engine
            self.detector = detector
        }
        self.activeDetectorDirectory = coreMLDirectory
        self.activeMesh = mesh
        self.activeTemplateSource = templates
    }

    // MARK: - Runtime Detector Switching

    /// Name of the active CoreML detector bundle (configured name before a CAD/model is loaded).
    public var activeDetectorName: String {
        pipelineLock.lock()
        defer { pipelineLock.unlock() }
        return detector?.modelName ?? configuration.detectorModelName
    }

    /// Descriptor dimension `D` of the loaded detector (`384` for DINOv2-S/DINOv3-S,
    /// `768` for DINOv3-B/ConvNeXt-T). `nil` until a CAD pipeline is loaded.
    public var activeDetectorDescriptorDim: Int? {
        pipelineLock.lock()
        defer { pipelineLock.unlock() }
        return detector?.descriptorDimension
    }

    /// Optional calibrated minimum detection score embedded in the active detector bundle.
    public var activeDetectorMinimumScore: Float? {
        pipelineLock.lock()
        defer { pipelineLock.unlock() }
        return detector?.recommendedMinimumDetectionScore
    }

    /// Optional adapter identifier embedded in the active detector bundle
    /// (`nil` for stock/unadapted encoders).
    public var activeDetectorAdapter: String? {
        pipelineLock.lock()
        defer { pipelineLock.unlock() }
        return detector?.adapterIdentifier
    }

    /// Hot-swap the active template bank on the active mesh without reloading CoreML models.
    /// Supports `.autoGenerated`, `.snapshots`, `.precomputed`, and `.precomputedBundle`.
    public func setTemplateBank(_ source: TemplateBankSource) throws {
        pipelineLock.lock()
        defer { pipelineLock.unlock() }
        let (detector, renderer) = try requirePipeline()
        guard let mesh = activeMesh else {
            throw NSError(
                domain: "MeshLockAligner", code: 3,
                userInfo: [NSLocalizedDescriptionKey: "No CAD model loaded. Call loadCAD(from:), loadBundledPLY(url:), or loadPreparedMesh(_:) first."]
            )
        }
        let t0 = CFAbsoluteTimeGetCurrent()
        try detector.applyTemplateBank(source, mesh: mesh, renderer: renderer)
        let loadMs = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
        self.activeTemplateSource = source
        logger?.log(.info, category: .mesh, "Updated template bank (template_source=\(source.logName))", metrics: [
            "load_ms": loadMs,
            "template_source": Self.templateSourceCode(source),
            "view_count": Double(detector.activeTemplateViewCount),
            "fg_tokens": Double(detector.activeFgTokenCount),
            "bg_tokens": Double(detector.activeBgTokenCount),
        ])
    }

    /// Export the active detector template bank for offline saving/caching.
    public func exportActiveTemplateBank() throws -> CADTemplateBank {
        pipelineLock.lock()
        defer { pipelineLock.unlock() }
        let (detector, _) = try requirePipeline()
        return try detector.exportActiveTemplateBank()
    }

    /// Encode caller-supplied viewpoint snapshots with the active detector and return a
    /// portable `CADTemplateBank` without changing the currently active bank.
    public func buildTemplateBank(from snapshots: [CADViewpointSnapshot]) throws -> CADTemplateBank {
        pipelineLock.lock()
        defer { pipelineLock.unlock() }
        let (detector, _) = try requirePipeline()
        guard let mesh = activeMesh else {
            throw NSError(
                domain: "MeshLockAligner", code: 3,
                userInfo: [NSLocalizedDescriptionKey: "No CAD model loaded. Call loadCAD(from:), loadBundledPLY(url:), or loadPreparedMesh(_:) first."]
            )
        }
        return try detector.buildTemplateBank(from: snapshots, objectDiameter: mesh.diameter)
    }

    /// Switch the runtime CoreML detector bundle while keeping FoundationPose and the
    /// Metal renderer loaded. If a CAD mesh is already loaded, the old detector is
    /// released **before** the new CoreML bundle is loaded (so two multi-hundred-MB
    /// models never coexist in RAM) and the active template bank is rebuilt for the active
    /// mesh. When `templates` is nil, custom `.snapshots` and `.autoGenerated` parameters are
    /// preserved; precomputed banks fall back to `.autoGenerated` because they were baked for
    /// the old detector's embedding space. If no mesh is loaded yet, the requested name is
    /// recorded in `configuration.detectorModelName` for the next load.
    public func switchDetector(
        named modelName: String,
        in directory: URL? = nil,
        templates: TemplateBankSource? = nil
    ) throws {
        pipelineLock.lock()
        defer { pipelineLock.unlock() }

        let requestedName = modelName.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !requestedName.isEmpty else {
            throw NSError(
                domain: "MeshLockAligner",
                code: 4,
                userInfo: [NSLocalizedDescriptionKey: "Detector model name cannot be empty"]
            )
        }

        let previousName = configuration.detectorModelName
        let previousDirectory = activeDetectorDirectory ?? configuration.coreMLDirectory
        let resolvedDirectory = directory ?? activeDetectorDirectory ?? configuration.coreMLDirectory
        let previousSource = activeTemplateSource
        let previousDescriptorDim = detector?.descriptorDimension

        let effectiveTemplates: TemplateBankSource
        if let templates {
            effectiveTemplates = templates
        } else if let previousSource {
            switch previousSource {
            case let .snapshots(snapshots):
                effectiveTemplates = .snapshots(snapshots)
            case let .autoGenerated(viewCount, distanceScale, closeUpViewCount, closeUpDistanceScale):
                effectiveTemplates = .autoGenerated(
                    viewCount: viewCount,
                    distanceScale: distanceScale,
                    closeUpViewCount: closeUpViewCount,
                    closeUpDistanceScale: closeUpDistanceScale
                )
            case .precomputed, .precomputedBundle:
                effectiveTemplates = .autoGenerated()
                logger?.log(
                    .info,
                    category: .detect,
                    "Active template bank was precomputed for detector \(previousName); falling back to autoGenerated templates for \(requestedName)",
                    metrics: ["descriptor_dim": Double(previousDescriptorDim ?? 0)]
                )
            }
        } else {
            effectiveTemplates = .autoGenerated()
        }

        // Memory safety: release the old detector BEFORE loading the new bundle so a
        // large 768-d model never coexists in RAM with the active detector.
        self.detector = nil
        configuration.detectorModelName = requestedName

        // No CAD pipeline yet: record the requested detector, directory, and templates
        // for the next loadCAD / loadPreparedMesh activation.
        guard let mesh = activeMesh, let renderer = renderer else {
            activeTemplateSource = nil
            self.activeDetectorDirectory = resolvedDirectory
            if let templates {
                self.pendingTemplateSource = templates
            }
            return
        }

        do {
            let newDetector = try DINOv2CadDetector(
                mesh: mesh,
                renderer: renderer,
                coreMLDirectory: resolvedDirectory,
                modelName: requestedName,
                templates: effectiveTemplates
            )
            self.detector = newDetector
            self.activeTemplateSource = effectiveTemplates
            self.activeDetectorDirectory = resolvedDirectory
            self.pendingTemplateSource = nil
            logger?.log(.info, category: .detect, "Switched detector to \(requestedName)", metrics: [
                "descriptor_dim": Double(newDetector.descriptorDimension),
                "view_count": Double(newDetector.activeTemplateViewCount),
                "fg_tokens": Double(newDetector.activeFgTokenCount),
                "closeup_fg_tokens": Double(newDetector.activeCloseUpFgTokenCount),
                "bg_tokens": Double(newDetector.activeBgTokenCount),
                "template_source": Self.templateSourceCode(effectiveTemplates),
            ])
        } catch let switchError {
            // Leave a consistent state: restore the previous configuration and, when
            // possible, the previous detector + active template bank from the ACTUAL
            // previous detector directory without retaining both CoreML models at once.
            self.detector = nil
            configuration.detectorModelName = previousName
            let restoreTemplates = previousSource ?? .autoGenerated()
            do {
                let restored = try DINOv2CadDetector(
                    mesh: mesh,
                    renderer: renderer,
                    coreMLDirectory: previousDirectory,
                    modelName: previousName,
                    templates: restoreTemplates
                )
                self.detector = restored
                self.activeTemplateSource = previousSource
                self.activeDetectorDirectory = previousDirectory
            } catch {
                let restoreError = error
                self.activeTemplateSource = nil
                self.activeDetectorDirectory = previousDirectory
                throw NSError(
                    domain: "MeshLockAligner",
                    code: 4,
                    userInfo: [
                        NSLocalizedDescriptionKey: "Failed to switch detector to \(requestedName): \(switchError.localizedDescription) (rollback to \(previousName) also failed: \(restoreError.localizedDescription))",
                        NSUnderlyingErrorKey: switchError,
                    ]
                )
            }
            throw NSError(
                domain: "MeshLockAligner",
                code: 4,
                userInfo: [
                    NSLocalizedDescriptionKey: "Failed to switch detector to \(requestedName): \(switchError.localizedDescription)",
                    NSUnderlyingErrorKey: switchError,
                ]
            )
        }
    }

    // MARK: - Inference

    /// Effective detection threshold active for the loaded DINOv2 CoreML bundle (adopts the
    /// bundle's calibrated `meshlock_min_detection_score` metadata when config is left at default).
    public var effectiveMinimumDetectionScore: Float {
        pipelineLock.lock()
        defer { pipelineLock.unlock() }
        return configuration.resolvedMinimumDetectionScore(
            modelRecommended: detector?.recommendedMinimumDetectionScore
        )
    }

    /// Ultra-fast (~3.5 ms) single-pass contrastive DINOv2 presence check for
    /// hands-free auto-lock watch loops. Returns the peak CAD similarity over
    /// patches with valid LiDAR depth (0 when nothing plausible is visible).
    public func quickPresenceCheck(frame: RGBDInputFrame) throws -> Float {
        pipelineLock.lock()
        defer { pipelineLock.unlock() }
        let (detector, renderer) = try requirePipeline()
        guard let snapshot = try makeSnapshot(frame: frame, renderer: renderer) else { return 0 }
        let peak = try detector.quickPresenceCheck(
            gpuFrame: snapshot,
            depthBuffer: frame.depthBuffer,
            renderer: renderer,
            rotation90CW: frame.rotation90CW
        )
        logger?.log(.debug, category: .detect, "Quick presence check", metrics: ["peak": Double(peak)])
        return peak
    }

    /// Full one-shot alignment: DINOv2 detection + FoundationPose registration.
    /// When `hintSensorUV` (normalized sensor `(0...1, 0...1)`) is supplied from a user tap on the
    /// physical object, detection focuses directly on the tapped object and bypasses global peak
    /// rejection while keeping all physical/depth/edge/consensus handoff gates intact.
    /// Returns `nil` when no seed survives detection or the peak is too weak.
    /// `progress` reports registration progress in `0...1` (called off the main queue).
    public func align(
        frame: RGBDInputFrame,
        hintSensorUV: SIMD2<Float>? = nil,
        speed: RegistrationSpeed? = nil,
        progress: ((Float) -> Void)? = nil
    ) throws -> AlignmentResult? {
        pipelineLock.lock()
        defer { pipelineLock.unlock() }
        let effectiveSpeed = speed ?? presetSpec.defaultRegistrationSpeed
        let (detector, renderer, engine) = try requireFullPipeline()
        guard let snapshot = try makeSnapshot(frame: frame, renderer: renderer) else {
            throw NSError(
                domain: "MeshLockAligner", code: 2,
                userInfo: [NSLocalizedDescriptionKey: "Failed to upload RGB-D frame to GPU"]
            )
        }
        let detectStart = CFAbsoluteTimeGetCurrent()
        var detections: [DINOv2CadDetector.DetectionResult] = []
        let rotSteps = (effectiveSpeed == .precision) ? 4 : 1
        for step in 0..<rotSteps {
            if let d = try detector.detect(
                gpuFrame: snapshot,
                depthBuffer: frame.depthBuffer,
                rgbBuffer: frame.rgbBuffer,
                K: frame.intrinsics,
                gravityUpInCvCam: frame.gravityUpInCvCam,
                renderer: renderer,
                rotation90CW: (frame.rotation90CW + UInt32(step)) % 4,
                hintSensorUV: hintSensorUV
            ) {
                detections.append(d)
            }
        }
        let minPeak = configuration.resolvedMinimumDetectionScore(
            modelRecommended: detector.recommendedMinimumDetectionScore
        )
        // Precision has already sampled all four rotations.
        if rotSteps == 1, let first = detections.first,
           first.shouldProbeOtherRotations(minimum: minPeak, objectDiameter: engine.mesh.diameter) {
            for step in 1..<4 {
                if let d = try detector.detect(
                    gpuFrame: snapshot,
                    depthBuffer: frame.depthBuffer,
                    rgbBuffer: frame.rgbBuffer,
                    K: frame.intrinsics,
                    gravityUpInCvCam: frame.gravityUpInCvCam,
                    renderer: renderer,
                    rotation90CW: (frame.rotation90CW + UInt32(step)) % 4,
                    hintSensorUV: hintSensorUV
                ) {
                    detections.append(d)
                }
            }
        }
        let detectMs = (CFAbsoluteTimeGetCurrent() - detectStart) * 1000.0
        detections.sort { $0.peakScore > $1.peakScore }
        guard let det = detections.first else {
            logger?.log(.info, category: .detect, "No detection seeds survived LiDAR depth gate")
            return nil
        }
        if hintSensorUV == nil {
            guard det.peakScore.isFinite && det.peakScore >= minPeak else {
                logger?.log(.info, category: .detect, "Detection rejected below peak threshold", metrics: [
                    "peak": Double(det.peakScore),
                    "min_peak": Double(minPeak),
                    "detect_ms": detectMs,
                ])
                return nil
            }
        }
        var searchSeeds = det.seedCentersCam
        var searchPriors = det.priorRotations
        if effectiveSpeed == .precision {
            // Keep only rotations competitive with the strongest detection peak so weak
            // rotated false peaks cannot inject distractors into high-confidence frames.
            let validDetections = detections.filter { $0.peakScore >= det.peakScore - 0.055 }
            let peakSep = max(engine.mesh.radius * 0.55, 0.05)
            let shiftSep = max(engine.mesh.radius * 0.35, 0.03)
            var merged: [SIMD3<Float>] = []
            func addSeed(_ s: SIMD3<Float>, radius: Float = peakSep) {
                if merged.count < 4 && !merged.contains(where: { simd_distance($0, s) < radius }) {
                    merged.append(s)
                }
            }

            // 1. Primary peak centroid from each competitive rotation
            for d in validDetections {
                if let first = d.primarySeeds.first { addSeed(first) }
            }
            let primaryClusters = merged.count

            // 2. Bimodal foreground seeds (hollow/thin parts over deeper backgrounds)
            for d in validDetections {
                for fg in d.primarySeeds.dropFirst() { addSeed(fg) }
            }

            if det.isPartialOrClipped && primaryClusters == 1 && merged.count == 1 {
                // All competitive rotations agreed on one clipped/occluded object: expand
                // with its occlusion/clip shift seeds rather than distant weak secondary peaks.
                for s in det.shiftSeeds.prefix(2) { addSeed(s, radius: shiftSep) }
            } else {
                // 3. Secondary (peak #2) centroids from competitive rotations
                for d in validDetections {
                    for s in d.secondarySeeds { addSeed(s) }
                }
                // 4. Backfill with shift seeds if slots remain
                for d in validDetections {
                    for s in d.shiftSeeds { addSeed(s, radius: shiftSep) }
                }
            }
            searchSeeds = merged.isEmpty ? det.seedCentersCam : merged
            var mergedPriors: [simd_float3x3] = []
            for d in validDetections {
                for r in d.priorRotations where mergedPriors.count < 6 {
                    let dup = mergedPriors.contains { p in
                        let rel = p.transpose * r
                        let tr = rel[0][0] + rel[1][1] + rel[2][2]
                        return (tr - 1) * 0.5 > cos(20 * Float.pi / 180)
                    }
                    if !dup { mergedPriors.append(r) }
                }
            }
            searchPriors = mergedPriors
        }
        renderer.setForegroundMask(det.foregroundMask)
        defer { renderer.setForegroundMask(nil) }
        if let fg = det.foregroundMask {
            logger?.log(.debug, category: .detect, "Depth-aware foreground mask", metrics: [
                "fg_px": Double(fg.foregroundPixelCount),
                "has_table": fg.supportPlaneHeight != nil ? 1 : 0,
                "seg_ms": fg.elapsedMs,
            ])
        }

        func makeQuality(_ reg: RegistrationResult) -> LockQualityMetrics {
            LockQualityMetrics(
                scoreNetLogit: reg.bestScore,
                dinoPeakScore: det.peakScore,
                visibleInlierFraction: reg.winnerComponents.inlierFraction,
                freeSpaceViolationFraction: reg.winnerComponents.violationFraction,
                visibleEdgeScore: reg.winnerComponents.edgeScore,
                validDepthFraction: reg.winnerComponents.validFraction,
                distanceMeters: reg.winnerComponents.tz,
                agreeingHypotheses: reg.agreeingHypotheses
            )
        }

        let canEscalate = (effectiveSpeed != .full && effectiveSpeed != .precision && configuration.escalateOnMarginalFit)
        var bestReg = try engine.register(
            frame: snapshot,
            seedCentersCam: searchSeeds,
            gravityUpInCvCam: frame.gravityUpInCvCam,
            speed: effectiveSpeed,
            priorRotations: searchPriors,
            fastPoseCulling: configuration.fastPoseCulling,
            optimizeFastFallback: configuration.optimizeFastFallback,
            progress: canEscalate ? { frac in progress?(0.55 * frac) } : progress
        )
        let shortlistStop = bestReg.fastShortlistStop
        var bestQuality = makeQuality(bestReg)
        var totalRegMs = bestReg.elapsedMs
        var totalHypotheses = bestReg.hypothesesEvaluated
        var didEscalate = false
        var preEscalationGrade: LockConfidenceGrade?

        // Bounded local basin-consensus rescue before paying for a dense Full escalation.
        // Runs only when consensus is the sole failing Ready gate and all depth/edge/neural
        // bars already pass; probes use a stricter 8 mm / 6° local convergence tolerance.
        if canEscalate && FoundationPoseEngine.shouldRunFastConsensusRescue(
            quality: bestQuality,
            bestScore: bestReg.bestScore,
            foregroundCoverage: bestReg.winnerComponents.foregroundCoverage
        ) {
            let probeStart = CFAbsoluteTimeGetCurrent()
            let winnerCentered = PoseMath.centeredPose(
                fromOriginal: bestReg.cvCamFromCAD, modelCenter: engine.mesh.modelCenter
            )
            let initialAgreement = bestQuality.agreeingHypotheses ?? 0
            let rescuedAgreement = try engine.probeLocalBasinConsensus(
                frame: snapshot, winnerCentered: winnerCentered, initialAgreement: initialAgreement
            )
            let probeMs = (CFAbsoluteTimeGetCurrent() - probeStart) * 1000.0
            totalRegMs += probeMs
            let didRescue = rescuedAgreement >= 3
            if didRescue {
                bestQuality = LockQualityMetrics(
                    scoreNetLogit: bestQuality.scoreNetLogit,
                    dinoPeakScore: bestQuality.dinoPeakScore,
                    visibleInlierFraction: bestQuality.visibleInlierFraction,
                    freeSpaceViolationFraction: bestQuality.freeSpaceViolationFraction,
                    visibleEdgeScore: bestQuality.visibleEdgeScore,
                    validDepthFraction: bestQuality.validDepthFraction,
                    distanceMeters: bestQuality.distanceMeters,
                    agreeingHypotheses: rescuedAgreement,
                    burstAcceptedFrames: bestQuality.burstAcceptedFrames,
                    burstTotalFrames: bestQuality.burstTotalFrames,
                    burstMaxJitterMm: bestQuality.burstMaxJitterMm
                )
            }
            logger?.log(.info, category: .register, "Fast local basin consensus probe", metrics: [
                "fast_consensus_rescued": didRescue ? 1 : 0,
                "probe_ms": probeMs,
                "fast_fit_before": Double(initialAgreement),
                "fast_fit_after": Double(rescuedAgreement),
            ])
        }

        if canEscalate && bestQuality.evaluateGrade() != .trackerReady {
            didEscalate = true
            preEscalationGrade = bestQuality.evaluateGrade()
            logger?.log(.info, category: .register, "Fast pass -> \(bestQuality.evaluateGrade().rawValue), escalating to Full 3D sphere", metrics: [
                "fast_ms": bestReg.elapsedMs,
                "fast_fit": Double(bestReg.agreeingHypotheses),
                "fast_inlier": Double(bestQuality.visibleInlierFraction),
            ])
            // Escalate with a dense 3D sphere + 6-roll prior sweep on the primary seed
            // (keeps escalation latency bounded to ~0.8 s and avoids flooding finalists
            // with multi-seed flat-surface duplicates on cropped/mismatched views).
            let fullReg = try engine.register(
                frame: snapshot,
                seedCentersCam: Array(det.seedCentersCam.prefix(1)),
                gravityUpInCvCam: frame.gravityUpInCvCam,
                speed: .full,
                priorRotations: det.priorRotations,
                escalatedFull: true,
                progress: { frac in progress?(0.55 + 0.45 * frac) }
            )
            var fullQuality = makeQuality(fullReg)
            totalRegMs += fullReg.elapsedMs
            totalHypotheses += fullReg.hypothesesEvaluated
            // A trimmed escalation pool can leave the winning Full pose with only 1–2
            // agreeing finalists even though its pose and all physical/neural metrics are
            // Ready-quality. Apply the same bounded local-consensus verification used for
            // Fast before rejecting a sole-consensus Full result.
            if FoundationPoseEngine.shouldRunFastConsensusRescue(
                quality: fullQuality,
                bestScore: fullReg.bestScore,
                foregroundCoverage: fullReg.winnerComponents.foregroundCoverage
            ) {
                let probeStart = CFAbsoluteTimeGetCurrent()
                let fullWinnerCentered = PoseMath.centeredPose(
                    fromOriginal: fullReg.cvCamFromCAD, modelCenter: engine.mesh.modelCenter
                )
                let initialAgreement = fullQuality.agreeingHypotheses ?? 0
                let rescuedAgreement = try engine.probeLocalBasinConsensus(
                    frame: snapshot,
                    winnerCentered: fullWinnerCentered,
                    initialAgreement: initialAgreement
                )
                let probeMs = (CFAbsoluteTimeGetCurrent() - probeStart) * 1000.0
                totalRegMs += probeMs
                let didRescue = rescuedAgreement >= 3
                if didRescue {
                    fullQuality = LockQualityMetrics(
                        scoreNetLogit: fullQuality.scoreNetLogit,
                        dinoPeakScore: fullQuality.dinoPeakScore,
                        visibleInlierFraction: fullQuality.visibleInlierFraction,
                        freeSpaceViolationFraction: fullQuality.freeSpaceViolationFraction,
                        visibleEdgeScore: fullQuality.visibleEdgeScore,
                        validDepthFraction: fullQuality.validDepthFraction,
                        distanceMeters: fullQuality.distanceMeters,
                        agreeingHypotheses: rescuedAgreement,
                        burstAcceptedFrames: fullQuality.burstAcceptedFrames,
                        burstTotalFrames: fullQuality.burstTotalFrames,
                        burstMaxJitterMm: fullQuality.burstMaxJitterMm
                    )
                }
                logger?.log(.info, category: .register, "Full local basin consensus probe", metrics: [
                    "full_consensus_rescued": didRescue ? 1 : 0,
                    "probe_ms": probeMs,
                    "full_fit_before": Double(initialAgreement),
                    "full_fit_after": Double(rescuedAgreement),
                ])
            }
            let allowFull = fullQuality.evaluateGrade() != .trackerReady
                || Self.passesEscalatedHandoffConfidence(fullQuality)
            if allowFull && Self.isBetterCandidate(fullQuality, than: bestQuality) {
                bestReg = fullReg
                bestQuality = fullQuality
            }
        } else if canEscalate {
            progress?(1.0)
        }

        let quality = bestQuality
        let result = AlignmentResult(
            cvCamFromCAD: bestReg.cvCamFromCAD,
            bestScore: bestReg.bestScore,
            dinoPeakScore: det.peakScore,
            quality: quality,
            hypothesesEvaluated: totalHypotheses,
            seedCount: bestReg.seedCount,
            priorCount: bestReg.priorCount,
            isPartialOrClipped: det.isPartialOrClipped,
            projectedDiameterFraction: det.projectedDiameterFraction,
            isCloseUpView: det.isCloseUpView,
            acceptedFastShortlist: bestReg.acceptedFastShortlist,
            fastShortlistStop: shortlistStop,
            escalatedToFull: didEscalate,
            preEscalationGrade: preEscalationGrade,
            elapsedMs: detectMs + totalRegMs
        )
        let grade = result.grade
        let reasons = quality.diagnosticReasons
        let reasonSuffix = reasons.isEmpty ? "" : " (\(reasons.joined(separator: ", ")))"
        logger?.log(.info, category: .handoff, "Align -> \(grade.rawValue)\(reasonSuffix)", metrics: [
            "align_ms": result.elapsedMs,
            "detect_ms": detectMs,
            "register_ms": totalRegMs,
            "shortlist_accepted": result.acceptedFastShortlist ? 1 : 0,
            "escalated": didEscalate ? 1 : 0,
            "peak": Double(det.peakScore),
            "diam_frac": Double(det.projectedDiameterFraction),
            "closeup": det.isCloseUpView ? 1 : 0,
            "seeds": Double(bestReg.seedCount),
            "priors": Double(bestReg.priorCount),
            "hypotheses": Double(totalHypotheses),
            "score": Double(bestReg.bestScore),
            "inlier": Double(quality.visibleInlierFraction),
            "viol": Double(quality.freeSpaceViolationFraction),
            "edge": Double(quality.visibleEdgeScore),
            "valid_depth": Double(quality.validDepthFraction),
            "dist_m": Double(quality.distanceMeters),
            "fit": Double(quality.agreeingHypotheses ?? bestReg.agreeingHypotheses),
        ])
        return result
    }

    // MARK: - Experimental Multi-View Alignment

    private struct MultiViewActiveView {
        let inputIndex: Int
        let positioned: PositionedRGBDFrame
        let snapshot: GPUFrameSnapshot
        let detection: DINOv2CadDetector.DetectionResult
        let relativeTransform: simd_float4x4
        let relativeRotation: simd_float3x3
        let baselineMeters: Float
        let orbitDegrees: Float
    }

    private struct MultiViewEvaluatedState {
        let quality: LockQualityMetrics
        let gradeOverride: LockConfidenceGrade?
        let effectiveGrade: LockConfidenceGrade
        let agreement: Int
        let vetoed: Bool
        let consensusCredited: Bool
    }

    /// Experimental additive multi-view alignment using natural camera motion across 2–4
    /// positioned frames (`frames.last` is the live reference anchor). Falls back cleanly to
    /// the existing single-frame `align(frame:)` when the baseline is too small, the object
    /// moved in world space, or no supporting detection survives. Single-frame alignment is
    /// untouched.
    public func alignMultiView(
        frames: [PositionedRGBDFrame],
        config: MultiViewAlignmentConfig = MultiViewAlignmentConfig(),
        progress: ((Float) -> Void)? = nil
    ) throws -> MultiViewAlignmentResult? {
        pipelineLock.lock()
        defer { pipelineLock.unlock() }
        let start = CFAbsoluteTimeGetCurrent()
        guard !frames.isEmpty else {
            throw NSError(
                domain: "MeshLockAligner", code: 5,
                userInfo: [NSLocalizedDescriptionKey: "alignMultiView requires at least one positioned frame"]
            )
        }
        let (detector, renderer, engine) = try requireFullPipeline()
        defer { renderer.setForegroundMask(nil) }

        let referenceIndex = frames.count - 1
        let reference = frames[referenceIndex]
        let maxViews = min(max(config.maxViews, 2), 4)
        let minBaseline = max(config.minBaselineMeters, 0)
        let minOrbit = max(config.minOrbitDegrees, 0)

        func singleFrameFallback(reason: String) throws -> MultiViewAlignmentResult? {
            guard let single = try align(frame: reference.frame) else { return nil }
            let totalMs = (CFAbsoluteTimeGetCurrent() - start) * 1000.0
            let arkitWorld = PoseMath.arkitWorldFromCAD(
                arkitWorldFromCam: reference.arkitWorldFromCam,
                cvCamFromCAD: single.cvCamFromCAD
            )
            let q = single.quality
            let metric = MultiViewPerViewMetrics(
                viewIndex: referenceIndex,
                baselineMetersFromRef: 0,
                orbitDegreesFromRef: 0,
                scoreNetLogit: q.scoreNetLogit,
                visibleInlierFraction: q.visibleInlierFraction,
                freeSpaceViolationFraction: q.freeSpaceViolationFraction,
                visibleEdgeScore: q.visibleEdgeScore,
                validDepthFraction: q.validDepthFraction,
                distanceMeters: q.distanceMeters
            )
            return MultiViewAlignmentResult(
                alignment: single,
                arkitWorldFromCAD: arkitWorld,
                viewsSelected: 1,
                maxBaselineMeters: 0,
                maxOrbitDegrees: 0,
                usedMultiViewVerification: false,
                usedMultiViewEdgePolish: false,
                fellBackToSingleFrame: true,
                fallbackReason: reason,
                perViewMetrics: [metric],
                proposalMs: totalMs,
                verifyMs: 0,
                polishMs: 0,
                elapsedMs: totalMs
            )
        }

        // 1. Baseline / orbit selection against the newest frame (reference).
        let supportingInputIndices = MultiViewLogic.selectSupportingViewIndices(
            frames: frames,
            minBaselineMeters: minBaseline,
            minOrbitDegrees: minOrbit,
            maxViews: maxViews
        )
        guard !supportingInputIndices.isEmpty else {
            return try singleFrameFallback(reason: "insufficient_baseline")
        }

        let localInputIndices = [referenceIndex] + supportingInputIndices
        let localFrames = [reference] + supportingInputIndices.map { frames[$0] }
        let localCount = localFrames.count
        var relativeTransforms: [simd_float4x4] = [matrix_identity_float4x4]
        var relativeRotations: [simd_float3x3] = [matrix_identity_float3x3]
        var baselineByLocal: [Float] = [0]
        var orbitByLocal: [Float] = [0]
        for k in 1..<localCount {
            let rel = MultiViewGeometry.relativeOpenCVCamTransform(
                referenceWorldFromCam: reference.arkitWorldFromCam,
                otherWorldFromCam: localFrames[k].arkitWorldFromCam
            )
            relativeTransforms.append(rel)
            relativeRotations.append(MultiViewGeometry.relativeRotation(rel))
            baselineByLocal.append(MultiViewGeometry.baselineMeters(
                reference.arkitWorldFromCam, localFrames[k].arkitWorldFromCam
            ))
            orbitByLocal.append(MultiViewGeometry.orbitDegrees(
                reference.arkitWorldFromCam, localFrames[k].arkitWorldFromCam
            ))
        }

        // Upload GPU snapshots for the selected views.
        var snapshots: [GPUFrameSnapshot] = []
        snapshots.reserveCapacity(localCount)
        for positioned in localFrames {
            guard let snapshot = try makeSnapshot(frame: positioned.frame, renderer: renderer) else {
                throw NSError(
                    domain: "MeshLockAligner", code: 2,
                    userInfo: [NSLocalizedDescriptionKey: "Failed to upload RGB-D frame to GPU"]
                )
            }
            snapshots.append(snapshot)
        }

        // 2. Fast single-pass detector on every selected view + static-object guard.
        let proposalStart = CFAbsoluteTimeGetCurrent()
        let minPeak = configuration.resolvedMinimumDetectionScore(
            modelRecommended: detector.recommendedMinimumDetectionScore
        )
        var detections: [DINOv2CadDetector.DetectionResult?] = []
        detections.reserveCapacity(localCount)
        for k in 0..<localCount {
            let f = localFrames[k].frame
            var bestDet = try detector.detect(
                gpuFrame: snapshots[k],
                depthBuffer: f.depthBuffer,
                rgbBuffer: f.rgbBuffer,
                K: f.intrinsics,
                gravityUpInCvCam: f.gravityUpInCvCam,
                renderer: renderer,
                rotation90CW: f.rotation90CW
            )
            // Use the single-frame recovery policy on the reference view.
            if k == 0, let first = bestDet,
               first.shouldProbeOtherRotations(minimum: minPeak, objectDiameter: engine.mesh.diameter) {
                for step in 1..<4 {
                    if let d = try detector.detect(
                        gpuFrame: snapshots[k],
                        depthBuffer: f.depthBuffer,
                        rgbBuffer: f.rgbBuffer,
                        K: f.intrinsics,
                        gravityUpInCvCam: f.gravityUpInCvCam,
                        renderer: renderer,
                        rotation90CW: (f.rotation90CW + UInt32(step)) % 4
                    ), d.peakScore > (bestDet?.peakScore ?? -Float.greatestFiniteMagnitude) {
                        bestDet = d
                    }
                }
            }
            detections.append(bestDet)
        }
        guard let refDetection = detections[0],
              refDetection.peakScore.isFinite,
              refDetection.peakScore >= minPeak else {
            return nil
        }

        func detectionPrimarySeed(_ det: DINOv2CadDetector.DetectionResult) -> SIMD3<Float>? {
            if let primary = det.primarySeeds.first { return primary }
            return det.seedCentersCam.first
        }
        let refSeed = detectionPrimarySeed(refDetection) ?? SIMD3<Float>(0, 0, 0)
        let refSeedWorld = MultiViewGeometry.arkitWorldPoint(
            fromCvCamPoint: refSeed,
            arkitWorldFromCam: reference.arkitWorldFromCam
        )
        let guardTolerance = max(config.staticObjectToleranceMeters, engine.mesh.diameter * 0.65)
        var supportingLabels: [Int] = []
        var supportingSeedsWorld: [SIMD3<Float>?] = []
        for k in 1..<localCount {
            supportingLabels.append(k)
            if let det = detections[k], det.peakScore.isFinite, det.peakScore >= minPeak,
               let seed = detectionPrimarySeed(det) {
                let world = MultiViewGeometry.arkitWorldPoint(
                    fromCvCamPoint: seed,
                    arkitWorldFromCam: localFrames[k].arkitWorldFromCam
                )
                if world.x.isFinite, world.y.isFinite, world.z.isFinite {
                    supportingSeedsWorld.append(world)
                } else {
                    supportingSeedsWorld.append(nil)
                }
            } else {
                supportingSeedsWorld.append(nil)
            }
        }
        let staticGuard = MultiViewLogic.evaluateStaticObjectGuard(
            referenceSeedWorld: refSeedWorld,
            supportingViewIndices: supportingLabels,
            supportingSeedsWorld: supportingSeedsWorld,
            toleranceMeters: guardTolerance
        )
        if let reason = staticGuard.fallbackReason {
            return try singleFrameFallback(reason: reason)
        }

        // True viewing-ray parallax around the detected reference seed: also rejects
        // zero-baseline in-place camera roll even when config minBaseline is relaxed.
        let keptSupportingLocal = staticGuard.keptViewIndices.filter { local in
            MultiViewLogic.hasQualifiedParallax(
                camAWorldFromCam: reference.arkitWorldFromCam,
                camBWorldFromCam: localFrames[local].arkitWorldFromCam,
                targetWorldPoint: refSeedWorld,
                minBaselineMeters: minBaseline,
                minOrbitDegrees: minOrbit
            )
        }
        guard !keptSupportingLocal.isEmpty else {
            return try singleFrameFallback(reason: "no_supporting_detection")
        }

        var activeViews: [MultiViewActiveView] = []
        let activeLocals = [0] + keptSupportingLocal
        for local in activeLocals {
            guard let det = detections[local] else { continue }
            activeViews.append(MultiViewActiveView(
                inputIndex: localInputIndices[local],
                positioned: localFrames[local],
                snapshot: snapshots[local],
                detection: det,
                relativeTransform: relativeTransforms[local],
                relativeRotation: relativeRotations[local],
                baselineMeters: baselineByLocal[local],
                orbitDegrees: orbitByLocal[local]
            ))
        }
        guard activeViews.count >= 2, activeViews[0].inputIndex == referenceIndex else {
            return try singleFrameFallback(reason: "no_supporting_detection")
        }

        // World-space DINO viewpoint prior fusion (matching priors across >=2 views promoted).
        var perViewPriors: [[simd_float3x3]] = [refDetection.priorRotations]
        var refFromViewRotations: [simd_float3x3] = [matrix_identity_float3x3]
        for k in 1..<activeViews.count {
            perViewPriors.append(activeViews[k].detection.priorRotations)
            refFromViewRotations.append(activeViews[k].relativeRotation.transpose)
        }
        let fusedPriors = MultiViewLogic.fuseWorldPriors(
            perViewPriors: perViewPriors,
            refFromViewRotations: refFromViewRotations
        )

        // 3. Fast single-pass proposal on the reference view (no single-frame Full
        // escalation and no single-view edge polish).
        renderer.setForegroundMask(activeViews[0].detection.foregroundMask)
        let fastReg = try engine.register(
            frame: activeViews[0].snapshot,
            seedCentersCam: activeViews[0].detection.seedCentersCam,
            gravityUpInCvCam: activeViews[0].positioned.frame.gravityUpInCvCam,
            speed: .fast,
            priorRotations: fusedPriors,
            fastPoseCulling: configuration.fastPoseCulling,
            optimizeFastFallback: configuration.optimizeFastFallback,
            applyEdgePolish: false,
            progress: { fraction in progress?(0.35 * fraction) }
        )
        let plan = MultiViewLogic.proposalClusterAndFlipPlan(
            finalistPoses: fastReg.finalistPoses,
            scores: fastReg.finalistScores,
            components: fastReg.finalistComponents,
            winnerIndex: fastReg.selectedIndex
        )
        var refinedFlips: [simd_float4x4] = []
        if !plan.flips.isEmpty {
            let refined = try engine.refineMultiViewPoses(
                frame: activeViews[0].snapshot,
                posesCentered: plan.flips,
                iterations: 2
            )
            refinedFlips = refined.count == plan.flips.count ? refined : plan.flips
        }
        let verificationBatch = MultiViewLogic.assembleVerificationBatch(
            clusters: plan.clusters,
            refinedFlips: refinedFlips,
            remainingFinalists: plan.rankedFinalists,
            maxPoses: 16
        )
        guard !verificationBatch.isEmpty else {
            return try singleFrameFallback(reason: "no_supporting_detection")
        }
        let proposalMs = (CFAbsoluteTimeGetCurrent() - proposalStart) * 1000.0

        // 4. Multi-view parallax verification: one B=16 rerank + ScoreNet batch per view.
        let verifyStart = CFAbsoluteTimeGetCurrent()
        renderer.setForegroundMask(activeViews[0].detection.foregroundMask)
        let (refLogits, refComps) = try engine.scoreMultiViewPoses(
            frame: activeViews[0].snapshot,
            posesCentered: verificationBatch
        )
        let refFused = FoundationPoseEngine.precisionFuse(logits: refLogits, comps: refComps)
        var supportBatches: [MultiViewLogic.ViewScoreBatch] = []
        supportBatches.reserveCapacity(activeViews.count - 1)
        for k in 1..<activeViews.count {
            let view = activeViews[k]
            renderer.setForegroundMask(view.detection.foregroundMask)
            let posesInView = verificationBatch.map { view.relativeTransform * $0 }
            let (logitsV, compsV) = try engine.scoreMultiViewPoses(
                frame: view.snapshot,
                posesCentered: posesInView
            )
            supportBatches.append(MultiViewLogic.makeViewScoreBatch(
                logits: logitsV, components: compsV
            ))
        }
        let combinedScores = MultiViewLogic.combineVerificationScores(
            referenceFused: refFused,
            supporting: supportBatches,
            verifyWeight: config.verifyWeight
        )
        let bestIdx = MultiViewLogic.argmaxIndex(combinedScores)

        var finalPoseCentered = verificationBatch[bestIdx]
        var finalRefLogit = refLogits[bestIdx]
        var finalRefComp = refComps[bestIdx]
        var finalSupportLogits: [Float] = []
        var finalSupportComps: [RerankComponents] = []
        for k in 1..<activeViews.count {
            let batch = supportBatches[k - 1]
            let idx = min(bestIdx, batch.logits.count - 1)
            finalSupportLogits.append(batch.logits[idx])
            finalSupportComps.append(batch.components[idx])
        }

        func emptyComponent(tz: Float) -> RerankComponents {
            RerankComponents(
                depthScore: 0, edgeScore: 0, inlierFraction: 0,
                violationFraction: 0, validFraction: 0, tz: tz
            )
        }

        func evaluateState(
            refLogit: Float,
            refComp: RerankComponents,
            supportLogits: [Float],
            supportComps: [RerankComponents],
            poseCentered: simd_float4x4,
            finalists: [simd_float4x4],
            dinoPeak: Float
        ) -> MultiViewEvaluatedState {
            let agreement = FoundationPoseEngine.passesPrecisionNeuralGate(refLogit)
                ? FoundationPoseEngine.supportCount(for: poseCentered, among: finalists)
                : 1
            let referenceQuality = LockQualityMetrics(
                scoreNetLogit: refLogit,
                dinoPeakScore: dinoPeak,
                visibleInlierFraction: refComp.inlierFraction,
                freeSpaceViolationFraction: refComp.violationFraction,
                visibleEdgeScore: refComp.edgeScore,
                validDepthFraction: refComp.validFraction,
                distanceMeters: refComp.tz,
                agreeingHypotheses: agreement
            )
            var evidence: [MultiViewLogic.SupportingEvidence] = []
            for k in 1..<activeViews.count {
                let comp = supportComps[k - 1]
                let logit = supportLogits[k - 1]
                evidence.append(MultiViewLogic.SupportingEvidence(
                    viewIndex: activeViews[k].inputIndex,
                    baselineMetersFromRef: activeViews[k].baselineMeters,
                    orbitDegreesFromRef: activeViews[k].orbitDegrees,
                    scoreNetLogit: logit,
                    visibleInlierFraction: comp.inlierFraction,
                    freeSpaceViolationFraction: comp.violationFraction,
                    visibleEdgeScore: comp.edgeScore,
                    validDepthFraction: comp.validFraction,
                    distanceMeters: comp.tz
                ))
            }
            let adjusted = MultiViewLogic.adjustQualityForMultiView(
                reference: referenceQuality,
                supporting: evidence
            )
            let effectiveGrade = adjusted.gradeOverride ?? adjusted.quality.evaluateGrade()
            return MultiViewEvaluatedState(
                quality: adjusted.quality,
                gradeOverride: adjusted.gradeOverride,
                effectiveGrade: effectiveGrade,
                agreement: agreement,
                vetoed: adjusted.vetoed,
                consensusCredited: adjusted.consensusCredited
            )
        }

        var adoptedReg = fastReg
        var extraHypotheses = 0
        var currentState = evaluateState(
            refLogit: finalRefLogit,
            refComp: finalRefComp,
            supportLogits: finalSupportLogits,
            supportComps: finalSupportComps,
            poseCentered: finalPoseCentered,
            finalists: adoptedReg.finalistPoses,
            dinoPeak: refDetection.peakScore
        )
        var didAttemptEscalation = false
        var preEscalationGrade: LockConfidenceGrade?

        // Optional escalation only when the multi-view-graded winner still is not Ready.
        if config.allowFallbackEscalation && currentState.effectiveGrade != .trackerReady {
            didAttemptEscalation = true
            preEscalationGrade = currentState.effectiveGrade
            renderer.setForegroundMask(activeViews[0].detection.foregroundMask)
            let fullReg = try engine.register(
                frame: activeViews[0].snapshot,
                seedCentersCam: Array(activeViews[0].detection.seedCentersCam.prefix(1)),
                gravityUpInCvCam: activeViews[0].positioned.frame.gravityUpInCvCam,
                speed: .full,
                priorRotations: activeViews[0].detection.priorRotations,
                applyEdgePolish: false,
                progress: { fraction in progress?(0.45 + 0.30 * fraction) }
            )
            extraHypotheses += fullReg.hypothesesEvaluated
            let fullWinnerCentered = PoseMath.centeredPose(
                fromOriginal: fullReg.cvCamFromCAD, modelCenter: engine.mesh.modelCenter
            )
            var fullSupportLogits: [Float] = []
            var fullSupportComps: [RerankComponents] = []
            for k in 1..<activeViews.count {
                let view = activeViews[k]
                renderer.setForegroundMask(view.detection.foregroundMask)
                let poseInView = view.relativeTransform * fullWinnerCentered
                let (logitsV, compsV) = try engine.scoreMultiViewPoses(
                    frame: view.snapshot, posesCentered: [poseInView]
                )
                fullSupportLogits.append(logitsV.first ?? -Float.greatestFiniteMagnitude)
                fullSupportComps.append(
                    compsV.first ?? emptyComponent(tz: poseInView.columns.3.z)
                )
            }
            let fullState = evaluateState(
                refLogit: fullReg.bestScore,
                refComp: fullReg.winnerComponents,
                supportLogits: fullSupportLogits,
                supportComps: fullSupportComps,
                poseCentered: fullWinnerCentered,
                finalists: fullReg.finalistPoses,
                dinoPeak: refDetection.peakScore
            )
            if MultiViewLogic.isBetterMultiViewCandidate(
                effectiveGradeA: fullState.effectiveGrade,
                qualityA: fullState.quality,
                effectiveGradeB: currentState.effectiveGrade,
                qualityB: currentState.quality
            ) {
                finalPoseCentered = fullWinnerCentered
                finalRefLogit = fullReg.bestScore
                finalRefComp = fullReg.winnerComponents
                finalSupportLogits = fullSupportLogits
                finalSupportComps = fullSupportComps
                adoptedReg = fullReg
                currentState = fullState
            }
        }
        let verifyMs = (CFAbsoluteTimeGetCurrent() - verifyStart) * 1000.0
        progress?(0.80)

        // 5. Joint multi-view 6-DoF Tukey-IRLS RGB silhouette edge polish.
        var polishMs = 0.0
        var usedMultiViewEdgePolish = false
        if config.enableMultiViewEdgePolish {
            let polishStart = CFAbsoluteTimeGetCurrent()
            let polishViews: [MultiViewPolishView] = activeViews.enumerated().map { slot, view in
                MultiViewPolishView(
                    frame: view.snapshot,
                    relativeTransform: view.relativeTransform,
                    relativeRotation: view.relativeRotation,
                    baseComponents: slot == 0 ? finalRefComp : finalSupportComps[slot - 1],
                    baseScore: slot == 0 ? finalRefLogit : finalSupportLogits[slot - 1],
                    foregroundMask: view.detection.foregroundMask
                )
            }
            if let outcome = try? engine.polishMultiViewEdges(
                views: polishViews, basePoseCentered: finalPoseCentered
            ), outcome.moved,
               outcome.viewScores.count == activeViews.count,
               outcome.viewComponents.count == activeViews.count {
                finalPoseCentered = outcome.poseCentered
                finalRefLogit = outcome.viewScores[0]
                finalRefComp = outcome.viewComponents[0]
                for k in 1..<activeViews.count {
                    finalSupportLogits[k - 1] = outcome.viewScores[k]
                    finalSupportComps[k - 1] = outcome.viewComponents[k]
                }
                usedMultiViewEdgePolish = true
                currentState = evaluateState(
                    refLogit: finalRefLogit,
                    refComp: finalRefComp,
                    supportLogits: finalSupportLogits,
                    supportComps: finalSupportComps,
                    poseCentered: finalPoseCentered,
                    finalists: adoptedReg.finalistPoses,
                    dinoPeak: refDetection.peakScore
                )
            }
            polishMs = (CFAbsoluteTimeGetCurrent() - polishStart) * 1000.0
        }
        progress?(1.0)

        let elapsedMs = (CFAbsoluteTimeGetCurrent() - start) * 1000.0
        let alignment = AlignmentResult(
            cvCamFromCAD: PoseMath.originalCADPose(
                fromCentered: finalPoseCentered, modelCenter: engine.mesh.modelCenter
            ),
            bestScore: finalRefLogit,
            dinoPeakScore: refDetection.peakScore,
            quality: currentState.quality,
            hypothesesEvaluated: fastReg.hypothesesEvaluated + extraHypotheses,
            seedCount: adoptedReg.seedCount,
            priorCount: adoptedReg.priorCount,
            isPartialOrClipped: refDetection.isPartialOrClipped,
            projectedDiameterFraction: refDetection.projectedDiameterFraction,
            isCloseUpView: refDetection.isCloseUpView,
            acceptedFastShortlist: adoptedReg.acceptedFastShortlist,
            fastShortlistStop: fastReg.fastShortlistStop,
            escalatedToFull: didAttemptEscalation,
            preEscalationGrade: preEscalationGrade,
            elapsedMs: elapsedMs,
            gradeOverride: currentState.gradeOverride
        )

        var perViewMetrics: [MultiViewPerViewMetrics] = []
        perViewMetrics.reserveCapacity(activeViews.count)
        perViewMetrics.append(MultiViewPerViewMetrics(
            viewIndex: activeViews[0].inputIndex,
            baselineMetersFromRef: 0,
            orbitDegreesFromRef: 0,
            scoreNetLogit: finalRefLogit,
            visibleInlierFraction: finalRefComp.inlierFraction,
            freeSpaceViolationFraction: finalRefComp.violationFraction,
            visibleEdgeScore: finalRefComp.edgeScore,
            validDepthFraction: finalRefComp.validFraction,
            distanceMeters: finalRefComp.tz
        ))
        for k in 1..<activeViews.count {
            let comp = finalSupportComps[k - 1]
            perViewMetrics.append(MultiViewPerViewMetrics(
                viewIndex: activeViews[k].inputIndex,
                baselineMetersFromRef: activeViews[k].baselineMeters,
                orbitDegreesFromRef: activeViews[k].orbitDegrees,
                scoreNetLogit: finalSupportLogits[k - 1],
                visibleInlierFraction: comp.inlierFraction,
                freeSpaceViolationFraction: comp.violationFraction,
                visibleEdgeScore: comp.edgeScore,
                validDepthFraction: comp.validFraction,
                distanceMeters: comp.tz
            ))
        }
        let maxBaseline = activeViews.dropFirst().map(\.baselineMeters).max() ?? 0
        let maxOrbit = activeViews.dropFirst().map(\.orbitDegrees).max() ?? 0
        let arkitWorld = PoseMath.arkitWorldFromCAD(
            arkitWorldFromCam: reference.arkitWorldFromCam,
            cvCamFromCAD: alignment.cvCamFromCAD
        )

        logger?.log(.info, category: .handoff, "Multi-view align -> \(alignment.grade.rawValue)", metrics: [
            "mv_views": Double(activeViews.count),
            "mv_baseline_m": Double(maxBaseline),
            "mv_orbit_deg": Double(maxOrbit),
            "mv_verified": 1,
            "mv_polished": usedMultiViewEdgePolish ? 1 : 0,
            "mv_escalated": didAttemptEscalation ? 1 : 0,
            "mv_proposal_ms": proposalMs,
            "mv_verify_ms": verifyMs,
            "mv_polish_ms": polishMs,
            "mv_elapsed_ms": elapsedMs,
            "mv_fit": Double(currentState.agreement),
            "mv_vetoed": currentState.vetoed ? 1 : 0,
            "mv_consensus_credit": currentState.consensusCredited ? 1 : 0,
        ])

        return MultiViewAlignmentResult(
            alignment: alignment,
            arkitWorldFromCAD: arkitWorld,
            viewsSelected: activeViews.count,
            maxBaselineMeters: maxBaseline,
            maxOrbitDegrees: maxOrbit,
            usedMultiViewVerification: true,
            usedMultiViewEdgePolish: usedMultiViewEdgePolish,
            fellBackToSingleFrame: false,
            fallbackReason: nil,
            perViewMetrics: perViewMetrics,
            proposalMs: proposalMs,
            verifyMs: verifyMs,
            polishMs: polishMs,
            elapsedMs: elapsedMs
        )
    }

    static func isBetterCandidate(_ lhs: LockQualityMetrics, than rhs: LockQualityMetrics) -> Bool {
        func gradeRank(_ g: LockConfidenceGrade) -> Int {
            switch g {
            case .rejected: return 0
            case .marginal: return 1
            case .trackerReady: return 2
            }
        }
        let lRank = gradeRank(lhs.evaluateGrade())
        let rRank = gradeRank(rhs.evaluateGrade())
        if lRank != rRank { return lRank > rRank }

        // Compare pure physical + consensus quality (never raw ScoreCross logits,
        // whose batch mean shifts between independent Fast vs Full runs).
        let lComposite = lhs.visibleInlierFraction
            - 1.5 * lhs.freeSpaceViolationFraction
            + 0.5 * lhs.visibleEdgeScore
            + 0.04 * Float(min(lhs.agreeingHypotheses ?? 0, 8))
        let rComposite = rhs.visibleInlierFraction
            - 1.5 * rhs.freeSpaceViolationFraction
            + 0.5 * rhs.visibleEdgeScore
            + 0.04 * Float(min(rhs.agreeingHypotheses ?? 0, 8))
        return lComposite > rComposite
    }

    /// When a Fast pass did not reach `.trackerReady` and auto-escalated to a denser Full
    /// 3D sphere, require stronger surface or silhouette evidence before authorizing an
    /// automatic `.trackerReady` handoff so wrong-CAD flat surfaces cannot scrape past the
    /// 60% inlier floor via higher hypothesis density.
    static func passesEscalatedHandoffConfidence(_ q: LockQualityMetrics) -> Bool {
        let farRelax: Float = q.distanceMeters > 0.75 ? 0.10 : 0.0
        return q.visibleInlierFraction >= (0.68 - farRelax) || q.visibleEdgeScore >= 0.22
    }

    /// Ultra-fast single-pose refinement from a seed pose (~5–6 ms for 2 iterations).
    public func trackOne(
        frame: RGBDInputFrame,
        seedCvCamFromCAD: simd_float4x4,
        iterations: Int = 2
    ) throws -> TrackingResult {
        pipelineLock.lock()
        defer { pipelineLock.unlock() }
        let (_, renderer, engine) = try requireFullPipeline()
        guard let snapshot = try makeSnapshot(frame: frame, renderer: renderer) else {
            throw NSError(
                domain: "MeshLockAligner", code: 2,
                userInfo: [NSLocalizedDescriptionKey: "Failed to upload RGB-D frame to GPU"]
            )
        }
        let res = try engine.trackOne(frame: snapshot, seedCvCamFromCAD: seedCvCamFromCAD, iterations: iterations)
        logger?.log(.debug, category: .track, "trackOne refined", metrics: [
            "track_ms": res.elapsedMs,
            "iters": Double(iterations),
        ])
        return res
    }

    /// Hybrid live tracking: RefineNet on ANE (`refineIterations`) followed by an optional
    /// fast bounded 6-DoF GPU Tukey-IRLS silhouette edge polish pass. No ScoreNet call is
    /// made; acceptance is gated by a high-resolution RGB edge gain plus LiDAR
    /// non-regression from the exact standard rerank (~10–12 ms total on M5).
    public func trackHybrid(
        frame: RGBDInputFrame,
        seedCvCamFromCAD: simd_float4x4,
        refineIterations: Int = 1,
        polishEdges: Bool = true
    ) throws -> TrackingResult {
        pipelineLock.lock()
        defer { pipelineLock.unlock() }
        let (_, renderer, engine) = try requireFullPipeline()
        guard let snapshot = try makeSnapshot(frame: frame, renderer: renderer) else {
            throw NSError(
                domain: "MeshLockAligner", code: 2,
                userInfo: [NSLocalizedDescriptionKey: "Failed to upload RGB-D frame to GPU"]
            )
        }
        let res = try engine.trackHybrid(
            frame: snapshot,
            seedCvCamFromCAD: seedCvCamFromCAD,
            refineIterations: refineIterations,
            polishEdges: polishEdges
        )
        logger?.log(.debug, category: .track, "trackHybrid refined", metrics: [
            "track_ms": res.elapsedMs,
            "iters": Double(refineIterations),
            "polish": polishEdges ? 1 : 0,
        ])
        return res
    }

    /// Fast local re-lock from a recent camera-space pose. Returns a result only
    /// when the local batch meets normal tracker handoff quality and continuity
    /// gates; uncertain candidates should use `align(frame:)` instead.
    public func recoverLocal(
        frame: RGBDInputFrame,
        lastCvCamFromCAD: simd_float4x4
    ) throws -> AlignmentResult? {
        pipelineLock.lock()
        defer { pipelineLock.unlock() }
        let start = CFAbsoluteTimeGetCurrent()
        let (_, renderer, engine) = try requireFullPipeline()
        guard let snapshot = try makeSnapshot(frame: frame, renderer: renderer) else {
            throw NSError(
                domain: "MeshLockAligner", code: 2,
                userInfo: [NSLocalizedDescriptionKey: "Failed to upload RGB-D frame to GPU"]
            )
        }
        let centroid = quickDepthCentroid(
            near: lastCvCamFromCAD, modelCenter: engine.mesh.modelCenter, frame: frame
        )
        do {
            let registration = try engine.recoverLocal(
                frame: snapshot, lastCvCamFromCAD: lastCvCamFromCAD, lidarCentroid: centroid
            )
            let components = registration.winnerComponents
            let quality = LockQualityMetrics(
                scoreNetLogit: registration.bestScore,
                dinoPeakScore: 0,
                visibleInlierFraction: components.inlierFraction,
                freeSpaceViolationFraction: components.violationFraction,
                visibleEdgeScore: components.edgeScore,
                validDepthFraction: components.validFraction,
                distanceMeters: components.tz,
                agreeingHypotheses: registration.agreeingHypotheses
            )
            let grade = quality.evaluateGrade()
            let consistent = Self.isLocallyConsistent(
                registration.cvCamFromCAD,
                with: lastCvCamFromCAD,
                modelCenter: engine.mesh.modelCenter,
                maxTranslation: max(engine.mesh.radius * 1.5, 0.06),
                maxRotationDegrees: 48
            )
            let accepted = registration.bestScore.isFinite
                && registration.bestScore <= 6.0
                && registration.agreeingHypotheses >= 3
                && grade == .trackerReady
                && consistent
            let elapsedMs = (CFAbsoluteTimeGetCurrent() - start) * 1000.0
            logger?.log(
                accepted ? .info : .debug,
                category: .register,
                accepted ? "recover_local accepted" : "recover_local rejected",
                metrics: [
                    "recover_local_ms": elapsedMs,
                    "hypotheses": Double(registration.hypothesesEvaluated),
                    "fit": Double(registration.agreeingHypotheses),
                    "inlier": Double(components.inlierFraction),
                    "viol": Double(components.violationFraction),
                    "edge": Double(components.edgeScore),
                    "valid_depth": Double(components.validFraction),
                    "consistent": consistent ? 1 : 0,
                    "grade_ready": grade == .trackerReady ? 1 : 0,
                ]
            )
            guard accepted else { return nil }
            return AlignmentResult(
                cvCamFromCAD: registration.cvCamFromCAD,
                bestScore: registration.bestScore,
                dinoPeakScore: 0,
                quality: quality,
                hypothesesEvaluated: registration.hypothesesEvaluated,
                seedCount: registration.seedCount,
                priorCount: registration.priorCount,
                isPartialOrClipped: false,
                projectedDiameterFraction: 0,
                isCloseUpView: false,
                elapsedMs: elapsedMs
            )
        } catch {
            logger?.log(.error, category: .register, "recover_local failed", metrics: [
                "recover_local_ms": (CFAbsoluteTimeGetCurrent() - start) * 1000.0,
            ])
            throw error
        }
    }

    // MARK: - Internals

    private static func isLocallyConsistent(
        _ candidate: simd_float4x4,
        with seed: simd_float4x4,
        modelCenter: SIMD3<Float>,
        maxTranslation: Float,
        maxRotationDegrees: Float
    ) -> Bool {
        let center = SIMD4<Float>(modelCenter, 1)
        let candidateCenter = candidate * center
        let seedCenter = seed * center
        guard candidateCenter.x.isFinite, candidateCenter.y.isFinite, candidateCenter.z.isFinite,
              seedCenter.x.isFinite, seedCenter.y.isFinite, seedCenter.z.isFinite,
              simd_distance(SIMD3(candidateCenter.x, candidateCenter.y, candidateCenter.z),
                            SIMD3(seedCenter.x, seedCenter.y, seedCenter.z)) <= maxTranslation else {
            return false
        }
        let relative = seed.transpose * candidate
        let cosine = simd_clamp(
            (relative[0][0] + relative[1][1] + relative[2][2] - 1) * 0.5,
            -1,
            1
        )
        return acos(cosine) <= maxRotationDegrees * Float.pi / 180
    }

    /// Read a bounded 7×7 LiDAR patch centered on the last pose's projection.
    /// Its fixed work avoids a foreground segmentation pass during recovery.
    private func quickDepthCentroid(
        near cvCamFromCAD: simd_float4x4,
        modelCenter: SIMD3<Float>,
        frame: RGBDInputFrame
    ) -> SIMD3<Float>? {
        let cameraCenter = cvCamFromCAD * SIMD4<Float>(modelCenter, 1)
        guard cameraCenter.z.isFinite, cameraCenter.z > 0.06 else { return nil }
        let fx = frame.intrinsics[0][0], fy = frame.intrinsics[1][1]
        let cx = frame.intrinsics[2][0], cy = frame.intrinsics[2][1]
        guard fx.isFinite, fy.isFinite, fx > 0, fy > 0 else { return nil }
        let rgbWidth = CVPixelBufferGetWidth(frame.rgbBuffer)
        let rgbHeight = CVPixelBufferGetHeight(frame.rgbBuffer)
        let depthWidth = CVPixelBufferGetWidth(frame.depthBuffer)
        let depthHeight = CVPixelBufferGetHeight(frame.depthBuffer)
        let u = (fx * cameraCenter.x / cameraCenter.z + cx) * Float(depthWidth) / Float(rgbWidth)
        let v = (fy * cameraCenter.y / cameraCenter.z + cy) * Float(depthHeight) / Float(rgbHeight)
        guard u.isFinite, v.isFinite, u >= 0, v >= 0,
              u < Float(depthWidth), v < Float(depthHeight),
              CVPixelBufferLockBaseAddress(frame.depthBuffer, .readOnly) == kCVReturnSuccess else {
            return nil
        }
        defer { CVPixelBufferUnlockBaseAddress(frame.depthBuffer, .readOnly) }
        guard let base = CVPixelBufferGetBaseAddress(frame.depthBuffer) else { return nil }
        let centerX = Int(u.rounded()), centerY = Int(v.rounded())
        var samples: [Float] = []
        samples.reserveCapacity(49)
        for y in (centerY - 3)...(centerY + 3) where y >= 0 && y < depthHeight {
            let row = base.advanced(by: y * CVPixelBufferGetBytesPerRow(frame.depthBuffer))
                .assumingMemoryBound(to: Float.self)
            for x in (centerX - 3)...(centerX + 3) where x >= 0 && x < depthWidth {
                let z = row[x]
                if z.isFinite && z >= 0.06 && z < 4.5 { samples.append(z) }
            }
        }
        guard !samples.isEmpty else { return nil }
        samples.sort()
        let median = samples[samples.count / 2]
        var sum = SIMD3<Float>(repeating: 0)
        var count: Float = 0
        for y in (centerY - 3)...(centerY + 3) where y >= 0 && y < depthHeight {
            let row = base.advanced(by: y * CVPixelBufferGetBytesPerRow(frame.depthBuffer))
                .assumingMemoryBound(to: Float.self)
            for x in (centerX - 3)...(centerX + 3) where x >= 0 && x < depthWidth {
                let z = row[x]
                guard z.isFinite, z >= 0.06, z < 4.5, abs(z - median) <= 0.04 else { continue }
                let sensorU = Float(x) * Float(rgbWidth) / Float(depthWidth)
                let sensorV = Float(y) * Float(rgbHeight) / Float(depthHeight)
                sum += SIMD3((sensorU - cx) * z / fx, (sensorV - cy) * z / fy, z)
                count += 1
            }
        }
        return count > 0 ? sum / count : nil
    }

    private func makeSnapshot(frame: RGBDInputFrame, renderer: MetalCropRenderer) throws -> GPUFrameSnapshot? {
        do {
            try frame.validateSensorBuffers()
        } catch {
            logger?.log(.error, category: .sensor, "Sensor validation failed: \(error.localizedDescription)")
            throw error
        }
        // The SDK works purely in OpenCV camera space; world anchoring is the
        // integrator's job (e.g. PoseMath.arkitWorldFromCAD with an ARKit transform).
        return renderer.makeFrameSnapshot(
            rgbBuffer: frame.rgbBuffer,
            depthBuffer: frame.depthBuffer,
            K: frame.intrinsics,
            arkitWorldFromCam: matrix_identity_float4x4,
            timestamp: frame.timestamp
        )
    }

    private func requirePipeline() throws -> (DINOv2CadDetector, MetalCropRenderer) {
        guard let detector, let renderer else {
            throw NSError(
                domain: "MeshLockAligner", code: 3,
                userInfo: [NSLocalizedDescriptionKey: "No CAD model loaded. Call loadCAD(from:) or loadBundledPLY(url:) first."]
            )
        }
        return (detector, renderer)
    }

    private func requireFullPipeline() throws -> (DINOv2CadDetector, MetalCropRenderer, FoundationPoseEngine) {
        let (detector, renderer) = try requirePipeline()
        guard let engine else {
            throw NSError(
                domain: "MeshLockAligner", code: 3,
                userInfo: [NSLocalizedDescriptionKey: "No CAD model loaded. Call loadCAD(from:) or loadBundledPLY(url:) first."]
            )
        }
        return (detector, renderer, engine)
    }
}
