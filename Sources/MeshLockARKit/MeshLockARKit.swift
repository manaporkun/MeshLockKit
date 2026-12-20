import Foundation
import MeshLockKit
import simd

/// Errors thrown by the optional ARKit bridge.
public enum MeshLockARKitError: Error, LocalizedError, Equatable, Sendable {
    /// The captured `ARFrame` has no LiDAR `sceneDepth` buffer.
    case missingSceneDepth

    public var errorDescription: String? {
        switch self {
        case .missingSceneDepth:
            return "ARKit sceneDepth is required (LiDAR-capable device). Enable it with configuration.frameSemantics.insert(.sceneDepth) on an ARWorldTrackingConfiguration whose supportsFrameSemantics(.sceneDepth) is true, or use ARWorldTrackingConfiguration.makeMeshLockConfiguration()."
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
}

#if os(iOS) && canImport(ARKit) && canImport(UIKit)
import ARKit
import UIKit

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
    func makeMeshLockInputFrame(
        orientation: UIInterfaceOrientation = .portrait
    ) throws -> RGBDInputFrame {
        guard let depthMap = sceneDepth?.depthMap else {
            throw MeshLockARKitError.missingSceneDepth
        }
        return RGBDInputFrame(
            rgbBuffer: capturedImage,
            depthBuffer: depthMap,
            intrinsics: camera.intrinsics,
            gravityUpInCvCam: PoseMath.gravityUpInOpenCVCam(arkitWorldFromCam: camera.transform),
            rotation90CW: orientation.meshLockRotation90CW,
            timestamp: timestamp
        )
    }

    /// Wrap the RGB-D input together with the ARKit world pose for multi-view alignment.
    func makeMeshLockPositionedFrame(
        orientation: UIInterfaceOrientation = .portrait
    ) throws -> PositionedRGBDFrame {
        PositionedRGBDFrame(
            frame: try makeMeshLockInputFrame(orientation: orientation),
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
