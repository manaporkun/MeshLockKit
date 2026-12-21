import Foundation

/// Typed errors thrown by `MeshLockAligner` and related public SDK entry points.
///
/// `MeshLockError` conforms to `CustomNSError` with the historical
/// `MeshLockAligner` error domain so existing Objective-C / `NSError`-based
/// callers continue to see the same domain while Swift callers can switch
/// exhaustively over the typed cases.
///
/// Cooperative Task cancellation throws `Swift.CancellationError`, and invalid
/// RGB-D sensor buffers throw `LiDARInputError`.
public enum MeshLockError: Error, LocalizedError, Equatable, Sendable {
    /// No Metal device is available on this host.
    case metalUnavailable
    /// A CAD/prepared mesh must be loaded before running alignment or tracking.
    case noActiveMesh
    /// Caller-provided vertices, normals, colors, or indices are invalid.
    case invalidPreparedMesh(String)
    /// A required CoreML model bundle could not be located.
    case coreMLModelMissing(String)
    /// A CoreML model was located but failed to load or validate.
    case coreMLLoadFailed(model: String, underlying: String)
    /// The RGB-D frame could not be uploaded/bound to Metal.
    case gpuUploadFailed(String)
    /// Invalid argument or API usage (for example empty multi-view input or empty detector name).
    case invalidInput(String)

    public var errorDescription: String? {
        switch self {
        case .metalUnavailable:
            return "Metal device unavailable on this system"
        case .noActiveMesh:
            return "No CAD model loaded. Call loadCAD(from:), loadBundledPLY(url:), or loadPreparedMesh(_:) first."
        case let .invalidPreparedMesh(reason):
            return "Invalid prepared mesh: \(reason)"
        case let .coreMLModelMissing(name):
            return "CoreML model not found: \(name). Pass MeshLockConfig.coreMLDirectory or stage the CoreML bundles in the app bundle."
        case let .coreMLLoadFailed(model, underlying):
            return "CoreML model '\(model)' failed to load: \(underlying)"
        case let .gpuUploadFailed(detail):
            return "Failed to upload RGB-D frame to GPU: \(detail)"
        case let .invalidInput(detail):
            return detail.isEmpty ? "Invalid input" : detail
        }
    }

    /// Short diagnostic category, useful for structured logs and telemetry.
    public var codeName: String {
        switch self {
        case .metalUnavailable: return "metal_unavailable"
        case .noActiveMesh: return "no_active_mesh"
        case .invalidPreparedMesh: return "invalid_prepared_mesh"
        case .coreMLModelMissing: return "coreml_model_missing"
        case .coreMLLoadFailed: return "coreml_load_failed"
        case .gpuUploadFailed: return "gpu_upload_failed"
        case .invalidInput: return "invalid_input"
        }
    }
}

extension MeshLockError: CustomNSError {
    /// Preserve the legacy `MeshLockAligner` NSError domain used by existing callers.
    public static var errorDomain: String { "MeshLockAligner" }

    public var errorCode: Int {
        switch self {
        case .metalUnavailable: return 1
        case .gpuUploadFailed: return 2
        case .noActiveMesh: return 3
        case .coreMLLoadFailed: return 4
        case .invalidInput: return 5
        case .invalidPreparedMesh: return 6
        case .coreMLModelMissing: return 7
        }
    }

    public var errorUserInfo: [String: Any] {
        var info: [String: Any] = [
            NSLocalizedDescriptionKey: errorDescription ?? "",
            "MeshLockErrorCode": codeName,
        ]
        switch self {
        case let .invalidPreparedMesh(reason),
             let .coreMLModelMissing(reason),
             let .gpuUploadFailed(reason),
             let .invalidInput(reason):
            info["MeshLockErrorDetail"] = reason
        case let .coreMLLoadFailed(model, underlying):
            info["MeshLockErrorModel"] = model
            info["MeshLockErrorUnderlying"] = underlying
        case .metalUnavailable, .noActiveMesh:
            break
        }
        return info
    }
}
