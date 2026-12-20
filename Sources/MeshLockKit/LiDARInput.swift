import CoreVideo
import Foundation

public enum LiDARInputError: LocalizedError {
    case unsupportedCameraFormat
    case unsupportedDepthFormat
    case insufficientDepth

    public var errorDescription: String? {
        switch self {
        case .unsupportedCameraFormat: return "Expected a full-range 420f camera frame."
        case .unsupportedDepthFormat: return "Expected a Float32 LiDAR depth map in metres."
        case .insufficientDepth: return "Insufficient LiDAR coverage. Reframe the object and retry."
        }
    }
}

extension RGBDInputFrame {
    /// Require measured depth for detection, registration and single-pose refinement.
    /// The detector and renderer scale intrinsics to the native depth resolution.
    func validateSensorBuffers() throws {
        guard CVPixelBufferGetPixelFormatType(rgbBuffer) == kCVPixelFormatType_420YpCbCr8BiPlanarFullRange,
              CVPixelBufferGetPlaneCount(rgbBuffer) == 2 else {
            throw LiDARInputError.unsupportedCameraFormat
        }
        guard CVPixelBufferGetPixelFormatType(depthBuffer) == kCVPixelFormatType_DepthFloat32 else {
            throw LiDARInputError.unsupportedDepthFormat
        }
        guard CVPixelBufferLockBaseAddress(depthBuffer, .readOnly) == kCVReturnSuccess else {
            throw LiDARInputError.insufficientDepth
        }
        defer { CVPixelBufferUnlockBaseAddress(depthBuffer, .readOnly) }
        guard let base = CVPixelBufferGetBaseAddress(depthBuffer) else {
            throw LiDARInputError.insufficientDepth
        }
        let width = CVPixelBufferGetWidth(depthBuffer)
        let height = CVPixelBufferGetHeight(depthBuffer)
        let rowBytes = CVPixelBufferGetBytesPerRow(depthBuffer)
        // Stop once the frame clears the existing >25% valid coverage gate.
        let threshold = width * height / 4
        var valid = 0
        for y in 0..<height {
            let row = base.advanced(by: y * rowBytes).assumingMemoryBound(to: Float.self)
            for x in 0..<width where row[x] >= 0.06 && row[x] < 4 {
                valid += 1
            }
            if valid > threshold { return }
        }
        throw LiDARInputError.insufficientDepth
    }
}
