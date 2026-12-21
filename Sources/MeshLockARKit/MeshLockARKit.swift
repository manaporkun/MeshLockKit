import CoreVideo
import Foundation
import MeshLockKit
import simd

/// Cross-platform representation of non-normal ARKit camera tracking states.
public enum MeshLockARKitTrackingIssue: String, Equatable, Sendable, CaseIterable {
    case notAvailable
    case initializing
    case excessiveMotion
    case insufficientFeatures
    case relocalizing
    case limited

    /// Plain-language status message explaining why tracking is not ready.
    public var recoveryMessage: String {
        switch self {
        case .notAvailable:
            return "ARKit tracking is starting up. Hold the device steady and wait a moment."
        case .initializing:
            return "ARKit tracking is warming up. Move the device slowly to scan the area."
        case .excessiveMotion:
            return "ARKit tracking is limited by fast motion. Slow down and hold steady."
        case .insufficientFeatures:
            return "ARKit tracking needs more visual detail. Improve lighting or point at textured surfaces."
        case .relocalizing:
            return "ARKit is relocalizing after an interruption. Return to your previous view and hold steady."
        case .limited:
            return "ARKit tracking is currently limited. Move slowly and wait for tracking to stabilize."
        }
    }
}

/// Errors thrown by the optional ARKit bridge.
public enum MeshLockARKitError: Error, LocalizedError, Equatable, Sendable {
    /// The captured `ARFrame` has no LiDAR `sceneDepth` buffer.
    /// Kept for source compatibility; `makeMeshLockInputFrame` now throws the more specific
    /// `.unsupportedLiDARHardware`, `.trackingNotReady`, or `.sceneDepthUnavailable` cases.
    case missingSceneDepth
    /// This device does not support ARKit LiDAR `.sceneDepth` frame semantics.
    case unsupportedLiDARHardware
    /// ARKit camera tracking is not in the `.normal` state yet.
    case trackingNotReady(MeshLockARKitTrackingIssue)
    /// LiDAR hardware is supported and tracking is normal, but `sceneDepth` is not available yet.
    case sceneDepthUnavailable
    /// Deep-copying `capturedImage` or `sceneDepth.depthMap` into an owned `CVPixelBuffer` failed.
    case bufferCopyFailed

    public var errorDescription: String? {
        switch self {
        case .missingSceneDepth:
            return "ARKit sceneDepth is required (LiDAR-capable device). Enable it with configuration.frameSemantics.insert(.sceneDepth) on an ARWorldTrackingConfiguration whose supportsFrameSemantics(.sceneDepth) is true, or use ARWorldTrackingConfiguration.makeMeshLockConfiguration()."
        case .unsupportedLiDARHardware:
            return "LiDAR scene depth is not supported on this device. A LiDAR-capable iPhone or iPad is required."
        case .trackingNotReady(let issue):
            return issue.recoveryMessage
        case .sceneDepthUnavailable:
            return "LiDAR scene depth is still warming up or not enabled on the ARSession configuration. Wait a moment and ensure .sceneDepth is enabled."
        case .bufferCopyFailed:
            return "Failed to copy ARKit camera or depth pixel buffers into owned memory."
        }
    }
}

/// Upright display orientation mapped to MeshLockKit's `rotation90CW` quarter-turns.
public enum MeshLockDisplayOrientation: Int, CaseIterable, Sendable {
    case landscapeRight = 0
    case portrait = 1
    case landscapeLeft = 2
    case portraitUpsideDown = 3

    public var rotation90CW: UInt32 {
        UInt32(rawValue)
    }
}

/// Cross-platform forwarding helpers for hosts that do not link ARKit.
public enum MeshLockARKitBridge {
    public static func arkitWorldFromCAD(
        arkitWorldFromCam: simd_float4x4,
        cvCamFromCAD: simd_float4x4
    ) -> simd_float4x4 {
        PoseMath.arkitWorldFromCAD(arkitWorldFromCam: arkitWorldFromCam, cvCamFromCAD: cvCamFromCAD)
    }

    public static func gravityUpInOpenCVCam(arkitWorldFromCam: simd_float4x4) -> SIMD3<Float> {
        PoseMath.gravityUpInOpenCVCam(arkitWorldFromCam: arkitWorldFromCam)
    }

    /// Deep-copy a planar (e.g. `420f`) or single-plane (e.g. `DepthFloat32`) `CVPixelBuffer`
    /// into an owned IOSurface-backed, Metal-compatible `CVPixelBuffer`.
    public static func copyPixelBuffer(_ source: CVPixelBuffer) throws -> CVPixelBuffer {
        let width = CVPixelBufferGetWidth(source)
        let height = CVPixelBufferGetHeight(source)
        let pixelFormat = CVPixelBufferGetPixelFormatType(source)
        guard width > 0, height > 0 else {
            throw MeshLockARKitError.bufferCopyFailed
        }

        let attributes: [CFString: Any] = [
            kCVPixelBufferIOSurfacePropertiesKey: [:] as [CFString: Any],
            kCVPixelBufferMetalCompatibilityKey: true,
        ]
        var copied: CVPixelBuffer?
        let createStatus = CVPixelBufferCreate(
            kCFAllocatorDefault,
            width,
            height,
            pixelFormat,
            attributes as CFDictionary,
            &copied
        )
        guard createStatus == kCVReturnSuccess, let destination = copied else {
            throw MeshLockARKitError.bufferCopyFailed
        }

        guard CVPixelBufferLockBaseAddress(source, .readOnly) == kCVReturnSuccess else {
            throw MeshLockARKitError.bufferCopyFailed
        }
        defer { CVPixelBufferUnlockBaseAddress(source, .readOnly) }

        guard CVPixelBufferLockBaseAddress(destination, []) == kCVReturnSuccess else {
            throw MeshLockARKitError.bufferCopyFailed
        }
        defer { CVPixelBufferUnlockBaseAddress(destination, []) }

        if CVPixelBufferIsPlanar(source) {
            let planeCount = CVPixelBufferGetPlaneCount(source)
            guard planeCount > 0, planeCount == CVPixelBufferGetPlaneCount(destination) else {
                throw MeshLockARKitError.bufferCopyFailed
            }
            for plane in 0..<planeCount {
                guard let srcPlane = CVPixelBufferGetBaseAddressOfPlane(source, plane),
                      let dstPlane = CVPixelBufferGetBaseAddressOfPlane(destination, plane) else {
                    throw MeshLockARKitError.bufferCopyFailed
                }
                let planeHeight = CVPixelBufferGetHeightOfPlane(source, plane)
                let srcBytesPerRow = CVPixelBufferGetBytesPerRowOfPlane(source, plane)
                let dstBytesPerRow = CVPixelBufferGetBytesPerRowOfPlane(destination, plane)
                let rowBytesToCopy = min(srcBytesPerRow, dstBytesPerRow)
                guard planeHeight > 0, rowBytesToCopy > 0 else {
                    throw MeshLockARKitError.bufferCopyFailed
                }
                if srcBytesPerRow == dstBytesPerRow {
                    memcpy(dstPlane, srcPlane, srcBytesPerRow * planeHeight)
                } else {
                    for row in 0..<planeHeight {
                        memcpy(
                            dstPlane.advanced(by: row * dstBytesPerRow),
                            srcPlane.advanced(by: row * srcBytesPerRow),
                            rowBytesToCopy
                        )
                    }
                }
            }
        } else {
            guard let srcBase = CVPixelBufferGetBaseAddress(source),
                  let dstBase = CVPixelBufferGetBaseAddress(destination) else {
                throw MeshLockARKitError.bufferCopyFailed
            }
            let srcBytesPerRow = CVPixelBufferGetBytesPerRow(source)
            let dstBytesPerRow = CVPixelBufferGetBytesPerRow(destination)
            let rowBytesToCopy = min(srcBytesPerRow, dstBytesPerRow)
            guard rowBytesToCopy > 0 else {
                throw MeshLockARKitError.bufferCopyFailed
            }
            if srcBytesPerRow == dstBytesPerRow {
                memcpy(dstBase, srcBase, srcBytesPerRow * height)
            } else {
                for row in 0..<height {
                    memcpy(
                        dstBase.advanced(by: row * dstBytesPerRow),
                        srcBase.advanced(by: row * srcBytesPerRow),
                        rowBytesToCopy
                    )
                }
            }
        }

        CVBufferPropagateAttachments(source, destination)
        return destination
    }

    /// Build an `RGBDInputFrame` from raw sensor buffers, deep-copying into owned
    /// IOSurface-backed `CVPixelBuffer` instances by default (`copyBuffers: true`).
    public static func makeInputFrame(
        rgbBuffer: CVPixelBuffer,
        depthBuffer: CVPixelBuffer,
        intrinsics: simd_float3x3,
        arkitWorldFromCam: simd_float4x4,
        rotation90CW: UInt32,
        timestamp: TimeInterval,
        copyBuffers: Bool = true
    ) throws -> RGBDInputFrame {
        let resolvedRGB = copyBuffers ? try copyPixelBuffer(rgbBuffer) : rgbBuffer
        let resolvedDepth = copyBuffers ? try copyPixelBuffer(depthBuffer) : depthBuffer
        return RGBDInputFrame(
            rgbBuffer: resolvedRGB,
            depthBuffer: resolvedDepth,
            intrinsics: intrinsics,
            gravityUpInCvCam: PoseMath.gravityUpInOpenCVCam(arkitWorldFromCam: arkitWorldFromCam),
            rotation90CW: rotation90CW,
            timestamp: timestamp
        )
    }
}

#if os(iOS) && canImport(ARKit) && canImport(UIKit)
import ARKit
import UIKit

public extension ARCamera.TrackingState {
    /// Maps non-normal ARKit tracking states to a cross-platform `MeshLockARKitTrackingIssue`.
    /// Returns `nil` when tracking is `.normal`.
    var meshLockTrackingIssue: MeshLockARKitTrackingIssue? {
        switch self {
        case .normal:
            return nil
        case .notAvailable:
            return .notAvailable
        case .limited(let reason):
            switch reason {
            case .initializing:
                return .initializing
            case .excessiveMotion:
                return .excessiveMotion
            case .insufficientFeatures:
                return .insufficientFeatures
            case .relocalizing:
                return .relocalizing
            @unknown default:
                return .limited
            }
        }
    }
}

public extension UIInterfaceOrientation {
    var meshLockDisplayOrientation: MeshLockDisplayOrientation {
        switch self {
        case .portrait: return .portrait
        case .landscapeLeft: return .landscapeLeft
        case .portraitUpsideDown: return .portraitUpsideDown
        default: return .landscapeRight
        }
    }

    var meshLockRotation90CW: UInt32 {
        meshLockDisplayOrientation.rotation90CW
    }
}

public extension ARFrame {
    /// Convert this ARKit frame into the native-sensor RGB-D input MeshLockKit expects.
    ///
    /// By default (`copyBuffers: true`), `capturedImage` and `sceneDepth.depthMap` are
    /// deep-copied into owned IOSurface-backed `CVPixelBuffer` instances so callers can
    /// safely dispatch alignment off-thread without retaining ARKit's live buffer pool.
    /// Pass `copyBuffers: false` only for synchronous consumers that finish before the next frame.
    func makeMeshLockInputFrame(
        orientation: UIInterfaceOrientation = .portrait,
        copyBuffers: Bool = true
    ) throws -> RGBDInputFrame {
        guard ARWorldTrackingConfiguration.supportsFrameSemantics(.sceneDepth) else {
            throw MeshLockARKitError.unsupportedLiDARHardware
        }
        if let trackingIssue = camera.trackingState.meshLockTrackingIssue {
            throw MeshLockARKitError.trackingNotReady(trackingIssue)
        }
        guard let depthMap = sceneDepth?.depthMap else {
            throw MeshLockARKitError.sceneDepthUnavailable
        }
        return try MeshLockARKitBridge.makeInputFrame(
            rgbBuffer: capturedImage,
            depthBuffer: depthMap,
            intrinsics: camera.intrinsics,
            arkitWorldFromCam: camera.transform,
            rotation90CW: orientation.meshLockRotation90CW,
            timestamp: timestamp,
            copyBuffers: copyBuffers
        )
    }

    /// Wrap the RGB-D input together with the ARKit world pose for multi-view alignment.
    func makeMeshLockPositionedFrame(
        orientation: UIInterfaceOrientation = .portrait,
        copyBuffers: Bool = true
    ) throws -> PositionedRGBDFrame {
        PositionedRGBDFrame(
            frame: try makeMeshLockInputFrame(orientation: orientation, copyBuffers: copyBuffers),
            arkitWorldFromCam: camera.transform,
            timestamp: timestamp
        )
    }
}

public extension ARWorldTrackingConfiguration {
    /// World tracking configuration with LiDAR scene depth when supported, autofocus, and automatic texturing.
    static func makeMeshLockConfiguration() -> ARWorldTrackingConfiguration {
        let configuration = ARWorldTrackingConfiguration()
        if ARWorldTrackingConfiguration.supportsFrameSemantics(.sceneDepth) {
            configuration.frameSemantics.insert(.sceneDepth)
        }
        configuration.isAutoFocusEnabled = true
        configuration.environmentTexturing = .automatic
        return configuration
    }
}

#if canImport(RealityKit)
import RealityKit

public extension AlignmentResult {
    /// ARKit world-from-CAD pose in this frame, ready for a RealityKit `Entity`.
    func arkitWorldTransform(for frame: ARFrame) -> Transform {
        Transform(matrix: PoseMath.arkitWorldFromCAD(
            arkitWorldFromCam: frame.camera.transform,
            cvCamFromCAD: cvCamFromCAD
        ))
    }
}

public extension TrackerHandoffPayload {
    /// Handoff pose as a RealityKit transform.
    var realityKitTransform: Transform {
        Transform(matrix: arkitWorldFromCAD)
    }
}
#endif
#endif
