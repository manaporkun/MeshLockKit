import CoreGraphics
import Foundation
import simd

/// Optional authoring metadata for a single CAD template viewpoint snapshot.
public struct TemplateViewMetadata: Sendable, Codable, Equatable {
    /// Camera-to-CAD-center distance used when authoring this snapshot, in metres, if known.
    /// Ready for future LiDAR distance-adaptive template rings.
    public let distanceMeters: Float?
    /// Optional human/composer tag (for example `"ring_full_00"` or `"closeup_flange"`).
    public let label: String?

    public init(distanceMeters: Float? = nil, label: String? = nil) {
        self.distanceMeters = distanceMeters
        self.label = label
    }
}

/// A single authored 224x224 viewpoint snapshot that can be encoded by whichever CoreML
/// detector backbone is active (384-d or 768-d).
public struct CADViewpointSnapshot: Sendable {
    public static let imageSize: Int = 224

    /// Planar CHW RGB in `[0, 1]`, length `3 * 224 * 224` (R plane, G plane, B plane).
    public let rgbPlanarCHW: [Float]
    /// Foreground coverage mask in `[0, 1]`, length `224 * 224`.
    /// Patches with coverage `> 0.70` are foreground; `< 0.01` are background candidates.
    public let foregroundMask: [Float]
    /// `R_cam_from_cad` in OpenCV camera axes, matching `DINOv2CadDetector.templateRotations`.
    public let rotationCamFromCAD: simd_float3x3
    public let metadata: TemplateViewMetadata

    private static func error(_ code: Int, _ message: String) -> NSError {
        NSError(domain: "CADTemplateBank", code: code, userInfo: [NSLocalizedDescriptionKey: message])
    }

    /// Validate that `rotation` is a finite orthonormal rotation matrix with determinant `+1`.
    static func validateRotation(_ rotation: simd_float3x3, code: Int = 4) throws {
        let columns = [rotation.columns.0, rotation.columns.1, rotation.columns.2]
        for column in columns {
            guard column.x.isFinite, column.y.isFinite, column.z.isFinite else {
                throw error(code, "rotationCamFromCAD contains non-finite values")
            }
        }
        let gram = rotation.transpose * rotation
        let tolerance: Float = 1e-2
        for col in 0..<3 {
            for row in 0..<3 {
                let expected: Float = col == row ? 1 : 0
                guard abs(gram[col][row] - expected) <= tolerance else {
                    throw error(code, "rotationCamFromCAD is not an orthonormal rotation matrix")
                }
            }
        }
        let determinant = simd_determinant(rotation)
        guard determinant.isFinite, abs(determinant - 1) <= tolerance else {
            throw error(code, "rotationCamFromCAD must have determinant +1")
        }
    }

    /// Direct validated initializer from planar CHW RGB and foreground mask.
    public init(
        rgbPlanarCHW: [Float],
        foregroundMask: [Float],
        rotationCamFromCAD: simd_float3x3,
        metadata: TemplateViewMetadata = .init()
    ) throws {
        let pixels = Self.imageSize * Self.imageSize
        guard rgbPlanarCHW.count == 3 * pixels else {
            throw Self.error(
                1,
                "rgbPlanarCHW must contain exactly \(3 * pixels) values (3 x \(Self.imageSize) x \(Self.imageSize)); got \(rgbPlanarCHW.count)"
            )
        }
        guard foregroundMask.count == pixels else {
            throw Self.error(
                2,
                "foregroundMask must contain exactly \(pixels) values (\(Self.imageSize) x \(Self.imageSize)); got \(foregroundMask.count)"
            )
        }
        guard rgbPlanarCHW.allSatisfy(\.isFinite) else {
            throw Self.error(3, "rgbPlanarCHW contains non-finite values")
        }
        guard foregroundMask.allSatisfy(\.isFinite) else {
            throw Self.error(3, "foregroundMask contains non-finite values")
        }
        try Self.validateRotation(rotationCamFromCAD)

        self.rgbPlanarCHW = rgbPlanarCHW
        self.foregroundMask = foregroundMask
        self.rotationCamFromCAD = rotationCamFromCAD
        self.metadata = metadata
    }

    /// Convenience initializer from interleaved `RGBA8` bytes (straight alpha, top-left row 0).
    ///
    /// - Non-224x224 inputs are deterministically bilinear-resampled to `224x224` in pure Swift
    ///   (no UIKit dependency).
    /// - When `foregroundMask` is `nil`, the mask is derived from the alpha channel:
    ///   `alpha >= alphaThreshold ? 1 : 0` in 224-space.
    /// - When `foregroundMask` is supplied it may have either `width * height` entries
    ///   (resampled with the image) or `224 * 224` entries (used directly as the 224-space mask).
    public init(
        rgbaBytes: [UInt8],
        width: Int,
        height: Int,
        rotationCamFromCAD: simd_float3x3,
        foregroundMask: [Float]? = nil,
        alphaThreshold: UInt8 = 128,
        metadata: TemplateViewMetadata = .init()
    ) throws {
        guard width > 0, height > 0 else {
            throw Self.error(5, "rgbaBytes dimensions must be positive; got \(width)x\(height)")
        }
        let (pixelCount, pixelOverflow) = width.multipliedReportingOverflow(by: height)
        guard !pixelOverflow else {
            throw Self.error(5, "rgbaBytes dimensions \(width)x\(height) overflow pixel count")
        }
        let (byteCount, byteOverflow) = pixelCount.multipliedReportingOverflow(by: 4)
        guard !byteOverflow, rgbaBytes.count == byteCount else {
            throw Self.error(
                6,
                "rgbaBytes must contain exactly width * height * 4 = \(byteCount) bytes for \(width)x\(height); got \(rgbaBytes.count)"
            )
        }

        let outSize = Self.imageSize
        let outPixels = outSize * outSize
        var planar = [Float](repeating: 0, count: 3 * outPixels)
        var resolvedMask = [Float](repeating: 0, count: outPixels)
        var maskReady = false
        var sourceMaskToResample: [Float]? = nil

        if let suppliedMask = foregroundMask {
            guard suppliedMask.allSatisfy(\.isFinite) else {
                throw Self.error(3, "foregroundMask contains non-finite values")
            }
            if suppliedMask.count == outPixels {
                resolvedMask = suppliedMask
                maskReady = true
            } else if suppliedMask.count == pixelCount {
                if width == outSize && height == outSize {
                    resolvedMask = suppliedMask
                    maskReady = true
                } else {
                    sourceMaskToResample = suppliedMask
                }
            } else {
                throw Self.error(
                    2,
                    "foregroundMask must contain \(pixelCount) (width * height) or \(outPixels) (224 x 224) values; got \(suppliedMask.count)"
                )
            }
        }

        if width == outSize && height == outSize {
            for p in 0..<outPixels {
                let base = p * 4
                planar[p] = Float(rgbaBytes[base]) / 255.0
                planar[outPixels + p] = Float(rgbaBytes[base + 1]) / 255.0
                planar[2 * outPixels + p] = Float(rgbaBytes[base + 2]) / 255.0
                if !maskReady {
                    resolvedMask[p] = rgbaBytes[base + 3] >= alphaThreshold ? 1.0 : 0.0
                }
            }
        } else {
            let scaleX = Float(width) / Float(outSize)
            let scaleY = Float(height) / Float(outSize)
            let threshold = Float(alphaThreshold)
            var rgbBytes = [Float](repeating: 0, count: 4)
            var alphaValue: Float = 0

            for dy in 0..<outSize {
                let sy = (Float(dy) + 0.5) * scaleY - 0.5
                let y0 = Int(floor(sy))
                let fy = sy - Float(y0)
                let y1 = y0 + 1
                let cy0 = min(max(y0, 0), height - 1)
                let cy1 = min(max(y1, 0), height - 1)
                let wy0 = 1 - fy, wy1 = fy
                for dx in 0..<outSize {
                    let sx = (Float(dx) + 0.5) * scaleX - 0.5
                    let x0 = Int(floor(sx))
                    let fx = sx - Float(x0)
                    let x1 = x0 + 1
                    let cx0 = min(max(x0, 0), width - 1)
                    let cx1 = min(max(x1, 0), width - 1)
                    let wx0 = 1 - fx, wx1 = fx

                    let i00 = (cy0 * width + cx0) * 4
                    let i10 = (cy0 * width + cx1) * 4
                    let i01 = (cy1 * width + cx0) * 4
                    let i11 = (cy1 * width + cx1) * 4
                    let w00 = wx0 * wy0, w10 = wx1 * wy0, w01 = wx0 * wy1, w11 = wx1 * wy1
                    for channel in 0..<4 {
                        let value = Float(rgbaBytes[i00 + channel]) * w00
                            + Float(rgbaBytes[i10 + channel]) * w10
                            + Float(rgbaBytes[i01 + channel]) * w01
                            + Float(rgbaBytes[i11 + channel]) * w11
                        if channel < 3 {
                            rgbBytes[channel] = value
                        } else {
                            alphaValue = value
                        }
                    }
                    let p = dy * outSize + dx
                    planar[p] = rgbBytes[0] / 255.0
                    planar[outPixels + p] = rgbBytes[1] / 255.0
                    planar[2 * outPixels + p] = rgbBytes[2] / 255.0
                    if !maskReady && sourceMaskToResample == nil {
                        resolvedMask[p] = alphaValue >= threshold ? 1.0 : 0.0
                    }
                    if let srcMask = sourceMaskToResample {
                        let m00 = srcMask[cy0 * width + cx0]
                        let m10 = srcMask[cy0 * width + cx1]
                        let m01 = srcMask[cy1 * width + cx0]
                        let m11 = srcMask[cy1 * width + cx1]
                        resolvedMask[p] = m00 * w00 + m10 * w10 + m01 * w01 + m11 * w11
                    }
                }
            }
        }

        try self.init(
            rgbPlanarCHW: planar,
            foregroundMask: resolvedMask,
            rotationCamFromCAD: rotationCamFromCAD,
            metadata: metadata
        )
    }

    /// Render a `CGImage` into a 224x224 sRGB RGBA8 buffer (top-left row 0), unpremultiply
    /// straight RGB from the premultiplied context (zeroing RGB where alpha is zero to match
    /// black-background Metal renders), derive the foreground mask from alpha unless
    /// overridden, and delegate to the validated RGBA initializer.
    public init(
        cgImage: CGImage,
        rotationCamFromCAD: simd_float3x3,
        foregroundMask: [Float]? = nil,
        alphaThreshold: UInt8 = 128,
        metadata: TemplateViewMetadata = .init()
    ) throws {
        let size = Self.imageSize
        let bytesPerRow = size * 4
        var pixels = [UInt8](repeating: 0, count: size * size * 4)
        guard let colorSpace = CGColorSpace(name: CGColorSpace.sRGB) else {
            throw Self.error(7, "Unable to create sRGB color space for CGImage snapshot")
        }
        let bitmapInfo = CGImageAlphaInfo.premultipliedLast.rawValue | CGBitmapInfo.byteOrder32Big.rawValue
        let drewImage = pixels.withUnsafeMutableBytes { raw -> Bool in
            guard let context = CGContext(
                data: raw.baseAddress,
                width: size,
                height: size,
                bitsPerComponent: 8,
                bytesPerRow: bytesPerRow,
                space: colorSpace,
                bitmapInfo: bitmapInfo
            ) else { return false }
            context.interpolationQuality = .high
            // Direct CGContext bitmap rendering keeps the CGImage's top row at buffer row 0.
            context.draw(cgImage, in: CGRect(x: 0, y: 0, width: size, height: size))
            return true
        }
        guard drewImage else {
            throw Self.error(7, "Unable to create 224x224 RGBA CGContext for CGImage snapshot")
        }

        // The context stores premultiplied RGB. Unpremultiply so semi-transparent edges keep
        // their true color; transparent pixels become black like the Metal template renderer.
        var straight = pixels
        for p in 0..<(size * size) {
            let base = p * 4
            let alpha = pixels[base + 3]
            if alpha == 0 {
                straight[base] = 0
                straight[base + 1] = 0
                straight[base + 2] = 0
            } else if alpha < 255 {
                let inverseAlpha = 255.0 / Float(alpha)
                for channel in 0..<3 {
                    let value = (Float(pixels[base + channel]) * inverseAlpha).rounded()
                    straight[base + channel] = UInt8(min(255, max(0, value)))
                }
            }
        }

        try self.init(
            rgbaBytes: straight,
            width: size,
            height: size,
            rotationCamFromCAD: rotationCamFromCAD,
            foregroundMask: foregroundMask,
            alphaThreshold: alphaThreshold,
            metadata: metadata
        )
    }
}

/// Portable, precomputed detector template bank: zero runtime Metal rendering and zero runtime
/// DINO encoding at load time.
public struct CADTemplateBank: Sendable {
    public static let currentFormatVersion: Int = 1

    public let formatVersion: Int
    public let detectorModelName: String
    public let detectorAdapter: String?
    public let descriptorDimension: Int
    public let objectDiameter: Float
    public let templateRotations: [simd_float3x3]
    public let templateMetadata: [TemplateViewMetadata]
    public let templateClsTokens: [[Float]]
    /// Row-major `[fgCount, descriptorDimension]`.
    public let fgDescriptors: [Float]
    public let fgCount: Int
    public let fgViewIds: [Int]
    /// Row-major `[bgCount, descriptorDimension]`.
    public let bgDescriptors: [Float]
    public let bgCount: Int

    /// Top-level switch for LiDAR-distance-adaptive detection depth scaling.
    public static let closeUpDistanceFactor: Float = 1.05

    /// Classify a template view as close-up using its authored camera distance:
    /// finite, positive, and closer than `objectDiameter * closeUpDistanceFactor`.
    /// Views without valid distance metadata stay in the standard ring.
    public static func isCloseUpViewMetadata(
        _ metadata: TemplateViewMetadata,
        objectDiameter: Float
    ) -> Bool {
        isCloseUpDistance(metadata.distanceMeters, objectDiameter: objectDiameter)
    }

    /// Pure distance classification helper shared by authoring, loading and tests.
    public static func isCloseUpDistance(_ distanceMeters: Float?, objectDiameter: Float) -> Bool {
        guard objectDiameter.isFinite, objectDiameter > 0,
              let distance = distanceMeters,
              distance.isFinite, distance > 0 else { return false }
        return distance < objectDiameter * closeUpDistanceFactor
    }

    /// Per-view close-up classification derived from metadata and `objectDiameter`.
    public var closeUpViewMask: [Bool] {
        templateMetadata.map { Self.isCloseUpViewMetadata($0, objectDiameter: objectDiameter) }
    }

    /// Whether the template view at `viewIndex` belongs to the close-up ring.
    public func isCloseUpView(at viewIndex: Int) -> Bool {
        guard templateMetadata.indices.contains(viewIndex) else { return false }
        return Self.isCloseUpViewMetadata(templateMetadata[viewIndex], objectDiameter: objectDiameter)
    }

    public var viewCount: Int { templateRotations.count }

    public init(
        formatVersion: Int = CADTemplateBank.currentFormatVersion,
        detectorModelName: String,
        detectorAdapter: String? = nil,
        descriptorDimension: Int,
        objectDiameter: Float,
        templateRotations: [simd_float3x3],
        templateMetadata: [TemplateViewMetadata],
        templateClsTokens: [[Float]],
        fgDescriptors: [Float],
        fgCount: Int,
        fgViewIds: [Int],
        bgDescriptors: [Float],
        bgCount: Int
    ) {
        self.formatVersion = formatVersion
        self.detectorModelName = detectorModelName
        self.detectorAdapter = detectorAdapter
        self.descriptorDimension = descriptorDimension
        self.objectDiameter = objectDiameter
        self.templateRotations = templateRotations
        self.templateMetadata = templateMetadata
        self.templateClsTokens = templateClsTokens
        self.fgDescriptors = fgDescriptors
        self.fgCount = fgCount
        self.fgViewIds = fgViewIds
        self.bgDescriptors = bgDescriptors
        self.bgCount = bgCount
    }

    static func error(_ code: Int, _ message: String) -> NSError {
        NSError(domain: "CADTemplateBank", code: code, userInfo: [NSLocalizedDescriptionKey: message])
    }

    /// Validate a template view rotation is a finite proper SO(3) matrix:
    /// `|R^T R - I|_max < 1e-2` and `det(R) > 0.95`.
    static func validateTemplateRotation(_ rotation: simd_float3x3, index: Int) throws {
        let elements = [
            rotation.columns.0.x, rotation.columns.0.y, rotation.columns.0.z,
            rotation.columns.1.x, rotation.columns.1.y, rotation.columns.1.z,
            rotation.columns.2.x, rotation.columns.2.y, rotation.columns.2.z,
        ]
        guard elements.allSatisfy(\.isFinite) else {
            throw error(14, "Template bank rotation[\(index)] contains non-finite values")
        }
        let gram = rotation.transpose * rotation
        let tolerance: Float = 1e-2
        for col in 0..<3 {
            for row in 0..<3 {
                let expected: Float = col == row ? 1 : 0
                guard abs(gram[col][row] - expected) < tolerance else {
                    throw error(14, "Template bank rotation[\(index)] is not orthonormal (|R^T R - I|_max >= \(tolerance))")
                }
            }
        }
        let determinant = simd_determinant(rotation)
        guard determinant.isFinite, determinant > 0.95 else {
            throw error(14, "Template bank rotation[\(index)] must be a proper rotation with det(R) > 0.95; got \(determinant)")
        }
    }

    /// Validate structural invariants, finite values, unit-norm CLS tokens, and optionally the
    /// active detector's descriptor dimension.
    public func validate(expectedDescriptorDimension: Int? = nil) throws {
        guard formatVersion == Self.currentFormatVersion else {
            throw Self.error(
                1,
                "Unsupported template bank format version \(formatVersion); expected \(Self.currentFormatVersion)"
            )
        }
        guard descriptorDimension > 0 else {
            throw Self.error(2, "Template bank descriptorDimension must be positive; got \(descriptorDimension)")
        }
        if let expectedDescriptorDimension, descriptorDimension != expectedDescriptorDimension {
            throw Self.error(
                3,
                "Template bank descriptor dimension \(descriptorDimension) does not match active detector dimension \(expectedDescriptorDimension)"
            )
        }
        guard objectDiameter.isFinite, objectDiameter > 0 else {
            throw Self.error(4, "Template bank objectDiameter must be finite and positive; got \(objectDiameter)")
        }
        let views = viewCount
        guard views > 0 else {
            throw Self.error(5, "Template bank must contain at least one template view")
        }
        guard templateMetadata.count == views else {
            throw Self.error(
                6,
                "Template bank metadata count \(templateMetadata.count) does not match view count \(views)"
            )
        }
        guard templateClsTokens.count == views else {
            throw Self.error(
                7,
                "Template bank CLS token count \(templateClsTokens.count) does not match view count \(views)"
            )
        }
        guard fgCount > 0 else {
            throw Self.error(8, "Template bank must contain at least one foreground descriptor")
        }
        guard bgCount > 0 else {
            throw Self.error(9, "Template bank must contain at least one background descriptor")
        }
        let (expectedFgCount, fgCountOverflow) = fgCount.multipliedReportingOverflow(by: descriptorDimension)
        guard !fgCountOverflow else {
            throw Self.error(
                10,
                "Template bank foreground descriptor count fgCount * descriptorDimension overflows Int (fgCount \(fgCount), dimension \(descriptorDimension))"
            )
        }
        guard fgDescriptors.count == expectedFgCount else {
            throw Self.error(
                10,
                "Template bank foreground descriptor count \(fgDescriptors.count) does not match fgCount * descriptorDimension = \(expectedFgCount)"
            )
        }
        guard fgViewIds.count == fgCount else {
            throw Self.error(
                11,
                "Template bank fgViewIds count \(fgViewIds.count) does not match fgCount \(fgCount)"
            )
        }
        let (expectedBgCount, bgCountOverflow) = bgCount.multipliedReportingOverflow(by: descriptorDimension)
        guard !bgCountOverflow else {
            throw Self.error(
                12,
                "Template bank background descriptor count bgCount * descriptorDimension overflows Int (bgCount \(bgCount), dimension \(descriptorDimension))"
            )
        }
        guard bgDescriptors.count == expectedBgCount else {
            throw Self.error(
                12,
                "Template bank background descriptor count \(bgDescriptors.count) does not match bgCount * descriptorDimension = \(expectedBgCount)"
            )
        }
        for (index, viewId) in fgViewIds.enumerated() where viewId < 0 || viewId >= views {
            throw Self.error(
                13,
                "Template bank fgViewIds[\(index)] = \(viewId) is out of range 0..<\(views)"
            )
        }
        for (index, rotation) in templateRotations.enumerated() {
            try Self.validateTemplateRotation(rotation, index: index)
        }
        for (index, token) in templateClsTokens.enumerated() {
            guard token.count == descriptorDimension else {
                throw Self.error(
                    15,
                    "Template bank CLS token[\(index)] has length \(token.count); expected \(descriptorDimension)"
                )
            }
            guard token.allSatisfy(\.isFinite) else {
                throw Self.error(16, "Template bank CLS token[\(index)] contains non-finite values")
            }
            var normSquared: Float = 0
            for value in token { normSquared += value * value }
            let norm = sqrt(normSquared)
            guard norm.isFinite, norm >= 0.95, norm <= 1.05 else {
                throw Self.error(
                    17,
                    "Template bank CLS token[\(index)] is not L2-normalized (norm \(norm)); expected unit norm within [0.95, 1.05]"
                )
            }
        }
        guard fgDescriptors.allSatisfy(\.isFinite) else {
            throw Self.error(18, "Template bank foreground descriptors contain non-finite values")
        }
        guard bgDescriptors.allSatisfy(\.isFinite) else {
            throw Self.error(19, "Template bank background descriptors contain non-finite values")
        }
    }

    public enum DescriptorStorageType: String, Sendable, Codable {
        case float32
        case float16
    }
}

/// Convenience top-level alias for `CADTemplateBank.DescriptorStorageType`.
public typealias DescriptorStorageType = CADTemplateBank.DescriptorStorageType

/// Selects where the active detector's template bank comes from.
public enum TemplateBankSource: Sendable {
    /// Render and DINO-encode Fibonacci viewpoints on Metal + CoreML at load time.
    /// The standard ring is unchanged; when `closeUpViewCount > 0` a second ring of
    /// closer magnified viewpoints is generated and gated at detection time by per-patch
    /// LiDAR projected diameter fraction.
    case autoGenerated(
        viewCount: Int = 24,
        distanceScale: Float = 1.45,
        closeUpViewCount: Int = 12,
        closeUpDistanceScale: Float = 0.72
    )
    /// Author your own 224x224 RGB/mask snapshots with `R_cam_from_cad` poses.
    case snapshots([CADViewpointSnapshot])
    /// Use a precomputed, already-encoded bank (no Metal rendering, no DINO encoding).
    case precomputed(CADTemplateBank)
    /// Load a portable `.meshlockbank` directory bundle from disk.
    case precomputedBundle(URL)

    /// Short stable tag for logging.
    public var logName: String {
        switch self {
        case .autoGenerated:
            return "autoGenerated"
        case .snapshots:
            return "snapshots"
        case .precomputed:
            return "precomputed"
        case .precomputedBundle:
            return "precomputedBundle"
        }
    }
}
