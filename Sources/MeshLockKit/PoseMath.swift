import Foundation
import simd

public struct CropWindow: Sendable {
    public let left: Float
    public let top: Float
    public let right: Float
    public let bottom: Float
    public let outSize: Int

    public init(left: Float, top: Float, right: Float, bottom: Float, outSize: Int) {
        self.left = left; self.top = top; self.right = right; self.bottom = bottom; self.outSize = outSize
    }

    /// Exact FoundationPose `bbox2d_ori` ROI passed to the Metal rasterizer (`CONTRACT.md §4.7`).
    public var renderBBox: SIMD4<Float> {
        let f = Float(outSize - 1) / Float(outSize)
        return SIMD4<Float>(
            left,
            top,
            left + f * (right - left),
            top + f * (bottom - top)
        )
    }
}

public enum PoseMath {
    /// Converts between ARKit camera (+X right, +Y up, -Z forward) and OpenCV camera (+X right, +Y down, +Z forward).
    public static let arkitToOpenCV = simd_float4x4(diagonal: SIMD4<Float>(1, -1, -1, 1))

    /// Maps RealityKit's Y-up USDZ child entity into the parent CAD Z-up anchor (`RotX(+90 deg)`).
    public static let cadFromUSDZ: simd_float4x4 = {
        var m = matrix_identity_float4x4
        m.columns.1 = SIMD4<Float>(0, 0, 1, 0)
        m.columns.2 = SIMD4<Float>(0, -1, 0, 0)
        return m
    }()

    public static func arkitWorldFromCAD(arkitWorldFromCam: simd_float4x4, cvCamFromCAD: simd_float4x4) -> simd_float4x4 {
        return arkitWorldFromCam * arkitToOpenCV * cvCamFromCAD
    }

    public static func cvCamFromCAD(arkitWorldFromCam: simd_float4x4, arkitWorldFromCAD: simd_float4x4) -> simd_float4x4 {
        return arkitToOpenCV * arkitWorldFromCam.inverse * arkitWorldFromCAD
    }

    /// World gravity-up (+Y in ARKit world) expressed in OpenCV camera coordinates.
    public static func gravityUpInOpenCVCam(arkitWorldFromCam: simd_float4x4) -> SIMD3<Float> {
        let camFromWorld = arkitWorldFromCam.inverse
        let upArkitCam = SIMD4<Float>(camFromWorld.columns.1.x, camFromWorld.columns.1.y, camFromWorld.columns.1.z, 0)
        let upCv = arkitToOpenCV * upArkitCam
        let v = SIMD3<Float>(upCv.x, upCv.y, upCv.z)
        let len = simd_length(v)
        return len > 1e-5 ? v / len : SIMD3<Float>(0, -1, 0)
    }

    public static func originalCADPose(fromCentered centered: simd_float4x4, modelCenter: SIMD3<Float>) -> simd_float4x4 {
        var shift = matrix_identity_float4x4
        shift.columns.3 = SIMD4<Float>(-modelCenter.x, -modelCenter.y, -modelCenter.z, 1)
        return centered * shift
    }

    public static func centeredPose(fromOriginal original: simd_float4x4, modelCenter: SIMD3<Float>) -> simd_float4x4 {
        var shift = matrix_identity_float4x4
        shift.columns.3 = SIMD4<Float>(modelCenter.x, modelCenter.y, modelCenter.z, 1)
        return original * shift
    }

    /// Standard Rodrigues exponential map `R_exp(omega)`.
    public static func so3ExpMap(_ omega: SIMD3<Float>) -> simd_float3x3 {
        let theta = simd_length(omega)
        if theta < 1e-4 {
            return simd_float3x3(columns: (
                SIMD3<Float>(1, omega.z, -omega.y),
                SIMD3<Float>(-omega.z, 1, omega.x),
                SIMD3<Float>(omega.y, -omega.x, 1)
            ))
        }
        let k = omega / theta
        let c = cos(theta)
        let s = sin(theta)
        let t = 1.0 - c
        let col0 = SIMD3<Float>(t * k.x * k.x + c,       t * k.x * k.y + s * k.z, t * k.x * k.z - s * k.y)
        let col1 = SIMD3<Float>(t * k.x * k.y - s * k.z, t * k.y * k.y + c,       t * k.y * k.z + s * k.x)
        let col2 = SIMD3<Float>(t * k.x * k.z + s * k.y, t * k.y * k.z - s * k.x, t * k.z * k.z + c)
        return simd_float3x3(columns: (col0, col1, col2))
    }

    /// Exact FoundationPose RefineNet pose update (`CONTRACT.md §7`).
    public static func applyRefineDelta(
        poseCentered: simd_float4x4,
        transOut: SIMD3<Float>,
        rotOut: SIMD3<Float>,
        meshDiameter: Float
    ) -> simd_float4x4 {
        // Reject non-finite RefineNet deltas or a corrupted input pose before any
        // tanh/quaternion math so a NaN never poisons downstream rendering/scoring.
        guard transOut.x.isFinite, transOut.y.isFinite, transOut.z.isFinite,
              rotOut.x.isFinite, rotOut.y.isFinite, rotOut.z.isFinite,
              meshDiameter.isFinite else {
            return poseCentered
        }
        for c in 0..<4 {
            for r in 0..<4 where !poseCentered[c][r].isFinite {
                return poseCentered
            }
        }
        let rotNormalizer: Float = 0.3490658503988659
        let dt = transOut * (meshDiameter * 0.5)
        let w = SIMD3<Float>(
            tanh(rotOut.x) * rotNormalizer,
            tanh(rotOut.y) * rotNormalizer,
            tanh(rotOut.z) * rotNormalizer
        )
        let dR = so3ExpMap(w).transpose
        let rA = simd_float3x3(
            SIMD3<Float>(poseCentered.columns.0.x, poseCentered.columns.0.y, poseCentered.columns.0.z),
            SIMD3<Float>(poseCentered.columns.1.x, poseCentered.columns.1.y, poseCentered.columns.1.z),
            SIMD3<Float>(poseCentered.columns.2.x, poseCentered.columns.2.y, poseCentered.columns.2.z)
        )
        let rB = dR * rA
        let q = simd_quatf(rB)
        guard q.real.isFinite, q.imag.x.isFinite, q.imag.y.isFinite, q.imag.z.isFinite else {
            return poseCentered
        }
        let rBOrtho = simd_float3x3(simd_normalize(q))
        let tA = SIMD3<Float>(poseCentered.columns.3.x, poseCentered.columns.3.y, poseCentered.columns.3.z)
        let tB = tA + dt
        guard tB.x.isFinite, tB.y.isFinite, tB.z.isFinite else { return poseCentered }
        let result = simd_float4x4(columns: (
            SIMD4<Float>(rBOrtho.columns.0, 0),
            SIMD4<Float>(rBOrtho.columns.1, 0),
            SIMD4<Float>(rBOrtho.columns.2, 0),
            SIMD4<Float>(tB, 1)
        ))
        for c in 0..<4 {
            for r in 0..<4 where !result[c][r].isFinite {
                return poseCentered
            }
        }
        return result
    }

    /// Exact FoundationPose `box_3d` crop window (`CONTRACT.md §4`).
    public static func computeCropWindow(
        poseCentered: simd_float4x4,
        K: simd_float3x3,
        meshDiameter: Float,
        cropRatio: Float,
        outSize: Int = 160
    ) -> CropWindow {
        let t = SIMD3<Float>(poseCentered.columns.3.x, poseCentered.columns.3.y, poseCentered.columns.3.z)
        let z = max(t.z, 0.05)
        let fx = K[0][0], fy = K[1][1], cx = K[2][0], cy = K[2][1]
        let r3d = meshDiameter * cropRatio * 0.5

        let u0 = fx * t.x / z + cx
        let v0 = fy * t.y / z + cy
        let probes: [SIMD3<Float>] = [
            SIMD3<Float>(t.x + r3d, t.y, z),
            SIMD3<Float>(t.x - r3d, t.y, z),
            SIMD3<Float>(t.x, t.y + r3d, z),
            SIMD3<Float>(t.x, t.y - r3d, z),
        ]
        var rPx: Float = 16.0
        for p in probes {
            let u = fx * p.x / p.z + cx
            let v = fy * p.y / p.z + cy
            rPx = max(rPx, max(abs(u - u0), abs(v - v0)))
        }
        let left = round(u0 - rPx)
        var right = round(u0 + rPx)
        let top = round(v0 - rPx)
        var bottom = round(v0 + rPx)
        if right <= left { right = left + 2 }
        if bottom <= top { bottom = top + 2 }
        return CropWindow(left: left, top: top, right: right, bottom: bottom, outSize: outSize)
    }

    /// Smooth exponential glide between two rigid 4x4 transforms.
    public static func blendRigid(from a: simd_float4x4, to b: simd_float4x4, alpha: Float) -> simd_float4x4 {
        let t = simd_clamp(alpha, 0, 1)
        let q = simd_slerp(simd_quatf(a), simd_quatf(b), t)
        let pa = SIMD3<Float>(a.columns.3.x, a.columns.3.y, a.columns.3.z)
        let pb = SIMD3<Float>(b.columns.3.x, b.columns.3.y, b.columns.3.z)
        let p = simd_mix(pa, pb, SIMD3<Float>(repeating: t))
        var out = simd_float4x4(q)
        out.columns.3 = SIMD4<Float>(p, 1)
        return out
    }

    /// Rotation about the OpenCV camera optical (+Z) axis.
    public static func rotationZ(_ angle: Float) -> simd_float3x3 {
        so3ExpMap(SIMD3<Float>(0, 0, angle))
    }

    /// Map a DINOv2 template-bank rotation (rendered in unrotated OpenCV image
    /// axes) into native sensor OpenCV axes for an upright-display query.
    ///
    /// The display image is the sensor image rotated by `rotation90CW * 90°`
    /// about the optical axis, i.e. `p_display = RotZ(+k*90°) * p_sensor`
    /// (matching `fp_sample_rgb_224` / `displayToSensorUV`). A DINO match
    /// therefore means `RotZ(+k*90°) * R_sensor ~= R_template`, so the sensor
    /// prior is `RotZ(-k*90°) * R_template` (portrait k=1, landscape k=0).
    public static func sensorPriorRotation(templateRotation: simd_float3x3, rotation90CW: UInt32) -> simd_float3x3 {
        rotationZ(-Float(rotation90CW) * Float.pi / 2.0) * templateRotation
    }

    /// Expand each viewpoint prior with in-plane twists about the camera +Z axis
    /// (premultiply = twist in camera frame, preserving the voted view direction).
    public static func expandViewpointPriors(_ priors: [simd_float3x3], inplaneSteps: Int) -> [simd_float3x3] {
        let steps = max(inplaneSteps, 1)
        var out: [simd_float3x3] = []
        out.reserveCapacity(priors.count * steps)
        for prior in priors {
            for s in 0..<steps {
                let angle = (2.0 * Float.pi * Float(s)) / Float(steps)
                out.append(rotationZ(angle) * prior)
            }
        }
        return out
    }

    /// Build a hybrid rotation bank:
    /// 0. Optional DINOv2 viewpoint priors first (each expanded with in-plane
    ///    twists about the camera +Z axis, which preserve the voted view
    ///    direction while sweeping the spin that patch voting cannot resolve).
    /// 1. Dense gravity-aligned upright yaw hypotheses (CAD +Z = ARKit gravity-up, 16 yaw steps = every 22.5°)
    ///    so desk/table resting poses ALWAYS have a seed within ~11° even under heavy cropping!
    /// 2. Full-3D Fibonacci sphere + in-plane spin hypotheses covering upside-down / handheld orientations.
    /// When priors are present, later rotations within 8° of a kept rotation
    /// are dropped so the bank stays lean; with no priors the bank is unchanged.
    public static func makeHybridRotationGrid(
        gravityUpInCvCam: SIMD3<Float>,
        uprightYaws: Int,
        sphereViews: Int,
        inplaneSteps: Int,
        priorRotations: [simd_float3x3] = [],
        priorInplaneSteps: Int = 3
    ) -> [simd_float3x3] {
        var rotations: [simd_float3x3] = []
        rotations.reserveCapacity(priorRotations.count * priorInplaneSteps + uprightYaws + sphereViews * inplaneSteps)
        let dedupe = !priorRotations.isEmpty
        // trace(Ra^T Rb) = 1 + 2cos(angle); 8° threshold -> 2.9806
        func appendRotation(_ r: simd_float3x3) {
            if dedupe {
                for kept in rotations {
                    let tr = simd_dot(kept.columns.0, r.columns.0)
                        + simd_dot(kept.columns.1, r.columns.1)
                        + simd_dot(kept.columns.2, r.columns.2)
                    if tr > 2.9806 { return }
                }
            }
            rotations.append(r)
        }

        // 0. Viewpoint priors x in-plane twists (premultiply = twist in camera frame)
        for expanded in expandViewpointPriors(priorRotations, inplaneSteps: priorInplaneSteps) {
            appendRotation(expanded)
        }

        // Match the portable core's level-camera fallback. Normalizing missing
        // gravity would inject NaNs into an otherwise usable hypothesis bank.
        let lengthSquared = simd_length_squared(gravityUpInCvCam)
        let up = lengthSquared.isFinite && lengthSquared >= 1e-12
            ? simd_normalize(gravityUpInCvCam) : SIMD3<Float>(0, -1, 0)
        let ref = abs(up.z) < 0.9 ? SIMD3<Float>(0, 0, 1) : SIMD3<Float>(1, 0, 0)
        let baseX = simd_normalize(simd_cross(ref, up))
        let baseY = simd_normalize(simd_cross(up, baseX))
        let baseUpright = simd_float3x3(columns: (baseX, baseY, up))
        for i in 0..<uprightYaws {
            let yaw = (2.0 * Float.pi * Float(i)) / Float(max(uprightYaws, 1))
            let rz = so3ExpMap(SIMD3<Float>(0, 0, yaw))
            appendRotation(baseUpright * rz)
        }

        // 2. Full-3D Fibonacci sphere viewpoints x in-plane spins
        guard sphereViews > 0, inplaneSteps > 0 else { return rotations }
        let spins = (0..<inplaneSteps).map { rotationZ(2 * Float.pi * Float($0) / Float(inplaneSteps)) }
        let goldenAngle: Float = Float.pi * (3.0 - sqrt(5.0))
        for i in 0..<sphereViews {
            let y: Float = 1.0 - (Float(i) + 0.5) / Float(max(sphereViews, 1)) * 2.0
            let r: Float = sqrt(max(0.0, 1.0 - y * y))
            let theta = goldenAngle * Float(i)
            let p = SIMD3<Float>(cos(theta) * r, y, sin(theta) * r)
            let zAxis = simd_normalize(-p)
            var xAxis = simd_cross(SIMD3<Float>(0, 0, 1), zAxis)
            if simd_length_squared(xAxis) < 1e-8 {
                xAxis = SIMD3<Float>(1, 0, 0)
            } else {
                xAxis = simd_normalize(xAxis)
            }
            let yAxis = simd_normalize(simd_cross(zAxis, xAxis))
            let rCamInOb = simd_float3x3(columns: (xAxis, yAxis, zAxis))
            for rz in spins {
                appendRotation((rCamInOb * rz).transpose)
            }
        }
        return rotations
    }

    /// True when `candidate` stays within the translation and rotation envelope of
    /// `reference`, measured at the object center encoded in the pose origin
    /// (`MeshLockAligner` passes poses centered on `mesh.modelCenter`).
    public static func isLocallyConsistent(
        candidate: simd_float4x4,
        reference: simd_float4x4,
        objectDiameter: Float,
        maxTranslationMeters: Float,
        maxRotationDegrees: Float
    ) -> Bool {
        guard objectDiameter.isFinite, objectDiameter >= 0 else { return false }
        let candidateCenter = candidate.columns.3
        let referenceCenter = reference.columns.3
        guard candidateCenter.x.isFinite, candidateCenter.y.isFinite, candidateCenter.z.isFinite,
              referenceCenter.x.isFinite, referenceCenter.y.isFinite, referenceCenter.z.isFinite,
              simd_distance(
                  SIMD3(candidateCenter.x, candidateCenter.y, candidateCenter.z),
                  SIMD3(referenceCenter.x, referenceCenter.y, referenceCenter.z)
              ) <= maxTranslationMeters else {
            return false
        }
        let relative = reference.transpose * candidate
        let cosine = simd_clamp(
            (relative[0][0] + relative[1][1] + relative[2][2] - 1) * 0.5,
            -1,
            1
        )
        return acos(cosine) <= maxRotationDegrees * Float.pi / 180
    }
}
