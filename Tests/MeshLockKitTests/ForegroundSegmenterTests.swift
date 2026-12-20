import CoreVideo
import Metal
import simd
import XCTest
@testable import MeshLockKit

final class ForegroundSegmenterTests: XCTestCase {
    private func makeDepthIntrinsics(width: Int = 256, height: Int = 192) -> simd_float3x3 {
        simd_float3x3(columns: (
            SIMD3<Float>(210, 0, 0),
            SIMD3<Float>(0, 210, 0),
            SIMD3<Float>(Float(width) * 0.5, Float(height) * 0.5, 1)
        ))
    }

    private func makeYCbCrBuffer(width: Int, height: Int, lumaFill: (Int, Int) -> UInt8) throws -> CVPixelBuffer {
        var pb: CVPixelBuffer?
        let status = CVPixelBufferCreate(
            nil, width, height, kCVPixelFormatType_420YpCbCr8BiPlanarFullRange, nil, &pb
        )
        XCTAssertEqual(status, kCVReturnSuccess)
        let buffer = try XCTUnwrap(pb)
        CVPixelBufferLockBaseAddress(buffer, [])
        defer { CVPixelBufferUnlockBaseAddress(buffer, []) }

        let yBase = try XCTUnwrap(CVPixelBufferGetBaseAddressOfPlane(buffer, 0)).assumingMemoryBound(to: UInt8.self)
        let yStride = CVPixelBufferGetBytesPerRowOfPlane(buffer, 0)
        for y in 0..<height {
            for x in 0..<width {
                yBase[y * yStride + x] = lumaFill(x, y)
            }
        }
        let cBase = try XCTUnwrap(CVPixelBufferGetBaseAddressOfPlane(buffer, 1)).assumingMemoryBound(to: UInt8.self)
        let cW = CVPixelBufferGetWidthOfPlane(buffer, 1)
        let cH = CVPixelBufferGetHeightOfPlane(buffer, 1)
        let cStride = CVPixelBufferGetBytesPerRowOfPlane(buffer, 1)
        for y in 0..<cH {
            for x in 0..<(cW * 2) {
                cBase[y * cStride + x] = 128
            }
        }
        return buffer
    }

    func testSupportPlaneDetectionRecoversDeskAndIgnoresSmallFloatingObject() {
        let w = 256, h = 192
        let K = makeDepthIntrinsics(width: w, height: h)
        // Gravity up in OpenCV camera space: camera tilted 35 deg downward toward a flat desk
        let tilt = Float(35.0 * .pi / 180.0)
        let up = simd_normalize(SIMD3<Float>(0, -cos(tilt), -sin(tilt)))
        let deskPlaneH: Float = -0.30 // dot(P, up) = -0.30 m

        var depth = [Float](repeating: .nan, count: w * h)
        let fx = K[0][0], fy = K[1][1], cx = K[2][0], cy = K[2][1]
        for vy in 0..<h {
            for ux in 0..<w {
                let ray = SIMD3<Float>((Float(ux) - cx) / fx, (Float(vy) - cy) / fy, 1.0)
                let denom = simd_dot(ray, up)
                if denom < -0.15 {
                    let z = deskPlaneH / denom
                    if z > 0.12 && z < 2.0 { depth[vy * w + ux] = z }
                }
            }
        }
        let refPt = SIMD3<Float>(0, 0.02, 0.50)
        let detected = depth.withUnsafeBufferPointer { buf in
            LiDARForegroundSegmenter.detectSupportPlane(
                depthPtr: buf.baseAddress!, width: w, height: h, stride: w,
                KDepth: K, gravityUp: up, referencePoint: refPt, objectDiameter: 0.16
            )
        }
        XCTAssertNotNil(detected)
        if let detected {
            XCTAssertEqual(detected, deskPlaneH, accuracy: 0.004)
        }

        // Only a small 40x30 floating object (no wide desk) must NOT be misclassified as a support plane.
        var smallOnly = [Float](repeating: .nan, count: w * h)
        for vy in 80..<110 {
            for ux in 108..<148 { smallOnly[vy * w + ux] = depth[vy * w + ux] }
        }
        let smallDetected = smallOnly.withUnsafeBufferPointer { buf in
            LiDARForegroundSegmenter.detectSupportPlane(
                depthPtr: buf.baseAddress!, width: w, height: h, stride: w,
                KDepth: K, gravityUp: up, referencePoint: refPt, objectDiameter: 0.16
            )
        }
        XCTAssertNil(smallDetected)
    }

    func testSegmenterStripsDeskAndCutsTouchingDarkClutter() throws {
        let w = 256, h = 192
        let K = makeDepthIntrinsics(width: w, height: h)
        let tilt = Float(35.0 * .pi / 180.0)
        let up = simd_normalize(SIMD3<Float>(0, -cos(tilt), -sin(tilt)))
        let deskPlaneH: Float = -0.30
        let fx = K[0][0], fy = K[1][1], cx = K[2][0], cy = K[2][1]

        // 1. Fill scene with flat desk plane
        var depth = [Float](repeating: .nan, count: w * h)
        for vy in 0..<h {
            for ux in 0..<w {
                let ray = SIMD3<Float>((Float(ux) - cx) / fx, (Float(vy) - cy) / fy, 1.0)
                let denom = simd_dot(ray, up)
                if denom < -0.15 {
                    let z = deskPlaneH / denom
                    if z > 0.12 && z < 2.0 { depth[vy * w + ux] = z }
                }
            }
        }

        // 2. Place bright silver CAD box elevated 5 cm above desk (ux 100..136, vy 76..112)
        //    AND a touching matte-black mouse right next to it (ux 136..172, vy 76..112) at the SAME depth!
        let objZ: Float = 0.48
        for vy in 76..<112 {
            for ux in 100..<172 {
                depth[vy * w + ux] = objZ
            }
        }

        let rgb = try makeYCbCrBuffer(width: w, height: h) { x, y in
            if y >= 76 && y < 112 && x >= 100 && x < 136 { return 210 } // bright metal CAD
            if y >= 76 && y < 112 && x >= 136 && x < 172 { return 30 }  // touching black mouse
            return 100 // mid-grey desk
        }

        // DINOv2 hot + core patches centered on the bright CAD (ux 100..130 -> px 6..7, py 6..9)
        var hot = [Bool](repeating: false, count: 256)
        var core = [Bool](repeating: false, count: 256)
        for py in 6...8 {
            for px in 6...7 {
                hot[py * 16 + px] = true
                core[py * 16 + px] = true
            }
        }
        let refSeed = SIMD3<Float>((118 - cx) * objZ / fx, (94 - cy) * objZ / fy, objZ)

        let res = depth.withUnsafeBufferPointer { buf in
            LiDARForegroundSegmenter.segment(
                depthPtr: buf.baseAddress!, depthWidth: w, depthHeight: h, depthStride: w,
                rgbBuffer: rgb, KDepth: K, gravityUp: up,
                referenceSeed: refSeed, objectDiameter: 0.16,
                hotPatchMask: hot, corePatchMask: core,
                cropRectDisplay: SIMD4<Float>(0, 0, 1, 1), rotation90CW: 0
            )
        }

        XCTAssertNotNil(res.supportPlaneHeight)
        XCTAssertGreaterThan(res.foregroundPixelCount, 400)
        // Desk pixel must be stripped (0)
        XCTAssertEqual(res.mask[160 * w + 40], 0)
        // Bright CAD center must be isolated foreground (255)
        XCTAssertEqual(res.mask[94 * w + 118], 255)
        // Touching matte-black mouse outside DINOv2 hot zone must NOT be merged into CAD foreground
        XCTAssertNotEqual(res.mask[94 * w + 156], 255)
        // Isolated foreground center X must stay on the CAD (negative X) and not pull onto the right-side mouse (+X)
        let center = try XCTUnwrap(res.foregroundCenterCam)
        XCTAssertLessThan(center.x, 0.0)
    }

    func testSegmenterEstimatesRobustMetricForegroundExtent() throws {
        let w = 256, h = 192
        let K = makeDepthIntrinsics(width: w, height: h)
        let x0 = 100, y0 = 74, boxW = 56, boxH = 44
        let zNear: Float = 0.47
        let zFar: Float = 0.53
        var depth = [Float](repeating: .nan, count: w * h)
        for vy in y0..<(y0 + boxH) {
            for ux in x0..<(x0 + boxW) {
                let t = Float(ux - x0) / Float(boxW - 1)
                depth[vy * w + ux] = zNear + (zFar - zNear) * t
            }
        }

        var hot = [Bool](repeating: false, count: 256)
        var core = [Bool](repeating: false, count: 256)
        for py in 5...10 {
            for px in 5...10 {
                hot[py * 16 + px] = true
                core[py * 16 + px] = true
            }
        }
        let centerU = Float(x0 + boxW / 2)
        let centerV = Float(y0 + boxH / 2)
        let centerZ = (zNear + zFar) * 0.5
        let refSeed = SIMD3<Float>(
            (centerU - K[2][0]) * centerZ / K[0][0],
            (centerV - K[2][1]) * centerZ / K[1][1],
            centerZ
        )
        let result = depth.withUnsafeBufferPointer { buf in
            LiDARForegroundSegmenter.segment(
                depthPtr: buf.baseAddress!, depthWidth: w, depthHeight: h, depthStride: w,
                rgbBuffer: nil, KDepth: K, gravityUp: SIMD3<Float>(repeating: 0),
                referenceSeed: refSeed, objectDiameter: 0.20,
                hotPatchMask: hot, corePatchMask: core,
                cropRectDisplay: SIMD4<Float>(0, 0, 1, 1), rotation90CW: 0
            )
        }

        XCTAssertGreaterThanOrEqual(result.foregroundPixelCount, 40)
        let extent = try XCTUnwrap(result.foregroundExtentMeters)
        // The synthetic box spans approximately 13 × 10 × 6 cm in camera space.
        let expectedDiameter: Float = hypot(hypot(0.13, 0.10), 0.06)
        XCTAssertEqual(extent, expectedDiameter, accuracy: expectedDiameter * 0.15)
    }

    func testPhysicalAndGlobalPreGateIsConservative() {
        let diameter: Float = 0.20

        XCTAssertTrue(DINOv2CadDetector.passesPhysicalAndGlobalPreGate(
            objectDiameter: diameter, foregroundExtentMeters: 0.20,
            globalClsSimilarity: 0.55, isPartialOrClipped: false,
            hasSupportPlane: true, peakScore: 0.52
        ), "A plausible full CAD observation should pass")
        XCTAssertTrue(DINOv2CadDetector.passesPhysicalAndGlobalPreGate(
            objectDiameter: diameter, foregroundExtentMeters: 0.03,
            globalClsSimilarity: 0.05, isPartialOrClipped: true,
            hasSupportPlane: true, peakScore: 0.20
        ), "Clipping/occlusion must disable rejection")
        XCTAssertTrue(DINOv2CadDetector.passesPhysicalAndGlobalPreGate(
            objectDiameter: diameter, foregroundExtentMeters: 0.45,
            globalClsSimilarity: 0.30, isPartialOrClipped: false,
            hasSupportPlane: true, peakScore: 0.50
        ), "A strong peak can tolerate modestly merged clutter")

        XCTAssertFalse(DINOv2CadDetector.passesPhysicalAndGlobalPreGate(
            objectDiameter: diameter, foregroundExtentMeters: diameter * 0.15,
            globalClsSimilarity: 0.60, isPartialOrClipped: false,
            hasSupportPlane: true, peakScore: 0.50
        ), "An extreme tiny physical mismatch should be rejected")
        XCTAssertFalse(DINOv2CadDetector.passesPhysicalAndGlobalPreGate(
            objectDiameter: diameter, foregroundExtentMeters: diameter * 3.0,
            globalClsSimilarity: 0.60, isPartialOrClipped: false,
            hasSupportPlane: true, peakScore: 0.40
        ), "An extreme large physical mismatch with a weak peak should be rejected")
        XCTAssertTrue(DINOv2CadDetector.passesPhysicalAndGlobalPreGate(
            objectDiameter: diameter, foregroundExtentMeters: diameter * 3.0,
            globalClsSimilarity: 0.60, isPartialOrClipped: false,
            hasSupportPlane: true, peakScore: 0.50
        ), "A strong peak should tolerate a possible merged/cluttered extent")
        XCTAssertFalse(DINOv2CadDetector.passesPhysicalAndGlobalPreGate(
            objectDiameter: diameter, foregroundExtentMeters: nil,
            globalClsSimilarity: 0.10, isPartialOrClipped: false,
            hasSupportPlane: false, peakScore: 0.35
        ), "Weak global appearance and weak patch evidence should be rejected")
        XCTAssertTrue(DINOv2CadDetector.passesPhysicalAndGlobalPreGate(
            objectDiameter: diameter, foregroundExtentMeters: 0.03,
            globalClsSimilarity: 0.30, isPartialOrClipped: false,
            hasSupportPlane: false, peakScore: 0.35
        ), "Without support-plane evidence, metric size alone should not reject")
    }

    func testProjectedDiameterFractionFlagsCloseUpLargeParts() {
        let small = DINOv2CadDetector.projectedDiameterFraction(
            objectDiameter: 0.20, focalPx: 1_000, depthMeters: 0.5,
            frameWidth: 1_920, frameHeight: 1_440
        )
        XCTAssertEqual(small, 1_000 * 0.20 / (0.5 * 1_440), accuracy: 1e-5)
        XCTAssertFalse(DINOv2CadDetector.isCloseUpLargeObject(projectedDiameterFraction: small))

        let largePartCloseUp = DINOv2CadDetector.projectedDiameterFraction(
            objectDiameter: 3.0, focalPx: 1_000, depthMeters: 0.4,
            frameWidth: 1_920, frameHeight: 1_440
        )
        XCTAssertGreaterThan(largePartCloseUp, 1.0)
        XCTAssertTrue(DINOv2CadDetector.isCloseUpLargeObject(projectedDiameterFraction: largePartCloseUp))

        XCTAssertEqual(DINOv2CadDetector.projectedDiameterFraction(
            objectDiameter: 0.20, focalPx: 1_000, depthMeters: 0,
            frameWidth: 1_920, frameHeight: 1_440
        ), 0)
        XCTAssertFalse(DINOv2CadDetector.isCloseUpLargeObject(projectedDiameterFraction: .nan))
    }

    func testSoftCenterAndDistancePriorsKeepNormalCenteredFramingUnchanged() {
        XCTAssertEqual(DINOv2CadDetector.centerPriorWeight(normalizedX: 0.5, normalizedY: 0.5), 1.0, accuracy: 1e-6)
        XCTAssertEqual(
            DINOv2CadDetector.centerPriorWeight(normalizedX: 0.0, normalizedY: 0.0),
            0.70, accuracy: 1e-5
        )
        XCTAssertGreaterThan(
            DINOv2CadDetector.centerPriorWeight(normalizedX: 0.5, normalizedY: 0.55),
            DINOv2CadDetector.centerPriorWeight(normalizedX: 0.1, normalizedY: 0.1)
        )
        XCTAssertEqual(
            DINOv2CadDetector.centerPriorWeight(
                normalizedX: 0.0, normalizedY: 0.0, maxPenalty: 0.20
            ),
            0.80, accuracy: 1e-5
        )

        let normal = DINOv2CadDetector.workingDistancePriorWeight(
            depthMeters: 0.6, objectDiameter: 0.20,
            focalPx: 1_000, frameWidth: 1_920, frameHeight: 1_440
        )
        XCTAssertEqual(normal, 1.0, accuracy: 1e-6)

        let tooFar = DINOv2CadDetector.workingDistancePriorWeight(
            depthMeters: 3.0, objectDiameter: 0.05,
            focalPx: 1_000, frameWidth: 1_920, frameHeight: 1_440
        )
        XCTAssertLessThan(tooFar, 1.0)
        XCTAssertGreaterThanOrEqual(tooFar, 0.65)

        let closeUp = DINOv2CadDetector.workingDistancePriorWeight(
            depthMeters: 0.25, objectDiameter: 3.0,
            focalPx: 1_000, frameWidth: 1_920, frameHeight: 1_440
        )
        XCTAssertLessThan(closeUp, 1.0)
        XCTAssertGreaterThanOrEqual(closeUp, 0.80)
    }

    func testMetalTranslationSearchDiscountsBackgroundMaskPixels() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Metal unavailable") }
        let renderer = try MetalCropRenderer(device: device, size: 160, maxBatch: 1)
        guard renderer.supportsTranslationSearch() else { throw XCTSkip("Requires 32-lane SIMD groups") }

        let plane = 160 * 160
        let buffer = renderer.renderBatchBuffer
        memset(buffer.contents(), 0, buffer.length)
        let pixels = buffer.contents().assumingMemoryBound(to: Float.self)
        for i in 0..<plane { pixels[5 * plane + i] = 0.001 } // valid non-zero surface at seed z

        func makeFloatTex(_ value: Float) throws -> MTLTexture {
            let desc = MTLTextureDescriptor.texture2DDescriptor(
                pixelFormat: .r32Float, width: 2, height: 2, mipmapped: false
            )
            let tex = try XCTUnwrap(device.makeTexture(descriptor: desc))
            var vals = [Float](repeating: value, count: 4)
            tex.replace(region: MTLRegionMake2D(0, 0, 2, 2), mipmapLevel: 0,
                        withBytes: &vals, bytesPerRow: 2 * MemoryLayout<Float>.stride)
            return tex
        }
        let k = simd_float3x3(rows: [SIMD3(2, 0, 1), SIMD3(0, 2, 1), SIMD3(0, 0, 1)])
        let frame = GPUFrameSnapshot(
            yTex: try makeFloatTex(0), cbcrTex: try makeFloatTex(0), depthTex: try makeFloatTex(0.5),
            obsWidth: 2, obsHeight: 2, depthWidth: 2, depthHeight: 2, K: k,
            arkitWorldFromCam: matrix_identity_float4x4, timestamp: 0
        )

        // All-foreground mask (255) vs all-desk background mask (0) at exact depth match
        let fgFrame = renderer.withForegroundMask(ForegroundSegmentationResult(
            width: 2, height: 2, mask: [255, 255, 255, 255],
            supportPlaneHeight: nil, foregroundCenterCam: nil, foregroundPixelCount: 16, elapsedMs: 0
        ), on: frame)
        let fgRank = try renderer.searchTranslations(frame: fgFrame, seed: SIMD3(0, 0, 0.5), radius: 0.1, count: 1)[0].w

        let bgFrame = renderer.withForegroundMask(ForegroundSegmentationResult(
            width: 2, height: 2, mask: [0, 0, 0, 0],
            supportPlaneHeight: nil, foregroundCenterCam: nil, foregroundPixelCount: 16, elapsedMs: 0
        ), on: frame)
        let bgRank = try renderer.searchTranslations(frame: bgFrame, seed: SIMD3(0, 0, 0.5), radius: 0.1, count: 1)[0].w

        XCTAssertGreaterThan(fgRank, bgRank * 3.0, "Foreground mask must strongly prefer foreground over desk/background pixels")
    }

    func testConfigAdoptsModelMetadataMinScoreUnlessExplicitlyOverridden() {
        let defaultCfg = MeshLockConfig()
        XCTAssertEqual(defaultCfg.resolvedMinimumDetectionScore(modelRecommended: nil), 0.245, accuracy: 1e-5)
        XCTAssertEqual(defaultCfg.resolvedMinimumDetectionScore(modelRecommended: 0.34), 0.34, accuracy: 1e-5)
        XCTAssertFalse(defaultCfg.acceptsDetection(peak: 0.31, modelRecommended: 0.34))
        XCTAssertTrue(defaultCfg.acceptsDetection(peak: 0.35, modelRecommended: 0.34))

        let customCfg = MeshLockConfig(minimumDetectionScore: 0.28)
        XCTAssertEqual(customCfg.resolvedMinimumDetectionScore(modelRecommended: 0.34), 0.28, accuracy: 1e-5)
        XCTAssertTrue(customCfg.acceptsDetection(peak: 0.29, modelRecommended: 0.34))
    }
}
