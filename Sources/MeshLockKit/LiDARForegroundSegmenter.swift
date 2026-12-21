import CoreVideo
import Foundation
import simd

/// Output of fast depth-aware + DINOv2-guided foreground segmentation on the LiDAR depth grid.
struct ForegroundSegmentationResult: Sendable {
    let width: Int
    let height: Int
    /// Per-LiDAR-pixel classification (`width * height`):
    /// - `255`: confirmed target foreground (connected to DINOv2 core, off support plane)
    /// - `128`: elevated non-table object / uncertain foreground
    /// - `0`: dominant horizontal support plane (desk/table/floor) or distant background
    let mask: [UInt8]
    /// Detected horizontal support plane height `dot(P, gravityUp)` in metres, if present.
    let supportPlaneHeight: Float?
    /// Clean 3D bounding center of the isolated foreground component in OpenCV camera space.
    let foregroundCenterCam: SIMD3<Float>?
    /// Number of `255`-labeled LiDAR pixels in the target foreground mask.
    let foregroundPixelCount: Int
    /// Robust 5th–95th percentile 3D diameter of confirmed foreground points, in metres.
    let foregroundExtentMeters: Float?
    let elapsedMs: Double

    init(
        width: Int,
        height: Int,
        mask: [UInt8],
        supportPlaneHeight: Float?,
        foregroundCenterCam: SIMD3<Float>?,
        foregroundPixelCount: Int,
        foregroundExtentMeters: Float? = nil,
        elapsedMs: Double
    ) {
        self.width = width
        self.height = height
        self.mask = mask
        self.supportPlaneHeight = supportPlaneHeight
        self.foregroundCenterCam = foregroundCenterCam
        self.foregroundPixelCount = foregroundPixelCount
        self.foregroundExtentMeters = foregroundExtentMeters
        self.elapsedMs = elapsedMs
    }
}

/// Fast (< 0.8 ms) zero-dependency RGB-D foreground segmenter operating directly on
/// native `256×192` LiDAR depth + ARKit YCbCr 420f camera planes + gravity vector.
///
/// Combines three physical cues without requiring an extra neural network:
/// 1. **Gravity-aligned support plane (desk/table) detection** via 1D `dot(P, gravityUp)`
///    histogram + horizontal extent verification.
/// 2. **DINOv2-seeded 3D connected-component growth** with depth-discontinuity cuts (`< 18 mm`)
///    and 3D bounding-sphere capping (`0.78 * objectDiameter`).
/// 3. **Fringe appearance-seam gating**: inside the DINOv2 hot zone, internal color edges
///    (e.g. black-and-white controllers) are allowed freely; outside the hot zone, expansion
///    requires YCbCr luma/chroma consistency with the core so thin metal flanges are kept
///    while touching clutter (e.g. a dark vertical mouse) is cut cleanly at the seam.
enum LiDARForegroundSegmenter {

    /// Maximum LiDAR depth considered for support-plane and foreground segmentation.
    /// Keeps the 2.5 m tabletop ceiling for small parts while scaling up to 4.5 m
    /// (LiDAR usable range / `maxLiDARDetectionDepth`) for large parts viewed at 2–4 m.
    static func maxDepthMeters(objectDiameter: Float, referenceZ: Float = 0) -> Float {
        let diameterBound = (objectDiameter.isFinite && objectDiameter > 0)
            ? objectDiameter * 2.5
            : 2.5
        let refMargin: Float = (objectDiameter.isFinite && objectDiameter > 0)
            ? max(0.5, objectDiameter)
            : 0.5
        let refBound = (referenceZ.isFinite && referenceZ > 0)
            ? referenceZ + refMargin
            : 2.5
        return min(4.5, max(2.5, max(diameterBound, refBound)))
    }

    /// Estimate the dominant horizontal support plane (table/desk/floor) in OpenCV camera space
    /// using `h = dot(P, upN)` where `upN = normalize(gravityUpInCvCam)`.
    ///
    /// Returns the plane height `h` (metres) when a broad horizontal surface lies near or below
    /// `referenceHeight`, otherwise `nil`.
    static func detectSupportPlane(
        depthPtr: UnsafePointer<Float>,
        width: Int,
        height: Int,
        stride: Int,
        KDepth: simd_float3x3,
        gravityUp: SIMD3<Float>,
        referencePoint: SIMD3<Float>,
        objectDiameter: Float
    ) -> Float? {
        let upLen = simd_length(gravityUp)
        guard upLen > 0.5 else { return nil }
        let upN = gravityUp / upLen
        let refH = simd_dot(referencePoint, upN)
        let refZ = referencePoint.z

        // Search horizontal planes from 22 cm below the object's reference point up to +2 cm above it
        // (covers thin flat parts sitting on a desk as well as propped/tilted parts resting on clutter).
        let minH = refH - max(0.22, objectDiameter * 1.1)
        let maxH = refH + 0.025
        let binSize: Float = 0.006 // 6 mm bins
        let numBins = max(1, Int(ceil((maxH - minH) / binSize)))
        var hist = [Int](repeating: 0, count: numBins)

        let fx = KDepth[0][0], fy = KDepth[1][1]
        let cx = KDepth[2][0], cy = KDepth[2][1]
        let maxDistFromRef = max(0.65, objectDiameter * 3.5)
        let maxDepth = maxDepthMeters(objectDiameter: objectDiameter, referenceZ: refZ)

        // Stride by 2 in x/y (~12k samples -> ~0.12 ms)
        for vy in Swift.stride(from: 0, to: height, by: 2) {
            let row = depthPtr.advanced(by: vy * stride)
            for ux in Swift.stride(from: 0, to: width, by: 2) {
                let z = row[ux]
                guard z.isFinite, z > 0.08, z < maxDepth, abs(z - refZ) < maxDistFromRef else { continue }
                let px = (Float(ux) - cx) * z / fx
                let py = (Float(vy) - cy) * z / fy
                let h = px * upN.x + py * upN.y + z * upN.z
                if h >= minH && h < maxH {
                    let b = Int((h - minH) / binSize)
                    if b >= 0 && b < numBins { hist[b] += 1 }
                }
            }
        }

        // Smooth with 3-bin window (18 mm band) to pick dominant horizontal support plane
        var bestBin = -1
        var bestCount = 0
        for b in 0..<numBins {
            let c = hist[b] + (b > 0 ? hist[b - 1] : 0) + (b + 1 < numBins ? hist[b + 1] : 0)
            if c > bestCount {
                bestCount = c
                bestBin = b
            }
        }
        // Require a substantial surface (>= 160 subsampled LiDAR points -> ~640 full pixels)
        guard bestBin >= 0, bestCount >= 160 else { return nil }
        let roughH = minH + (Float(bestBin) + 0.5) * binSize

        // Refine plane height with weighted mean and verify horizontal spread exceeds the object itself
        // (prevents mistaking a large flat CAD top face for a desk plane!).
        let refAxisX: SIMD3<Float> = abs(upN.z) < 0.9 ? simd_normalize(simd_cross(SIMD3(0, 0, 1), upN)) : simd_normalize(simd_cross(SIMD3(1, 0, 0), upN))
        let refAxisY = simd_normalize(simd_cross(upN, refAxisX))
        var hSum: Float = 0
        var nIn = 0
        var minX: Float = .greatestFiniteMagnitude, maxX: Float = -.greatestFiniteMagnitude
        var minY: Float = .greatestFiniteMagnitude, maxY: Float = -.greatestFiniteMagnitude

        for vy in Swift.stride(from: 0, to: height, by: 2) {
            let row = depthPtr.advanced(by: vy * stride)
            for ux in Swift.stride(from: 0, to: width, by: 2) {
                let z = row[ux]
                guard z.isFinite, z > 0.08, z < maxDepth, abs(z - refZ) < maxDistFromRef else { continue }
                let p = SIMD3<Float>((Float(ux) - cx) * z / fx, (Float(vy) - cy) * z / fy, z)
                let h = simd_dot(p, upN)
                if abs(h - roughH) <= 0.012 {
                    hSum += h
                    nIn += 1
                    let hx = simd_dot(p, refAxisX)
                    let hy = simd_dot(p, refAxisY)
                    minX = min(minX, hx); maxX = max(maxX, hx)
                    minY = min(minY, hy); maxY = max(maxY, hy)
                }
            }
        }
        guard nIn >= 160 else { return nil }
        let spread = hypot(maxX - minX, maxY - minY)
        guard spread >= max(objectDiameter * 1.45, 0.22) else { return nil }
        return hSum / Float(nIn)
    }

    /// Build a depth + appearance foreground mask around the primary DINOv2 detection.
    ///
    /// - Parameters:
    ///   - depthPtr: Locked base pointer of the Float32 LiDAR depth buffer.
    ///   - rgbBuffer: Native `420f` bi-planar YCbCr camera buffer for appearance-seam gating.
    ///   - hotPatchMask: `[256]` booleans marking DINOv2 patches in the primary connected component.
    ///   - corePatchMask: `[256]` booleans marking high-confidence core DINOv2 patches.
    ///   - cropRectDisplay: Normalized display crop rect `[u0, v0, u1, v1]` used by DINOv2.
    ///   - rotation90CW: Display-to-sensor quarter turns.
    static func segment(
        depthPtr: UnsafePointer<Float>,
        depthWidth dW: Int,
        depthHeight dH: Int,
        depthStride dStride: Int,
        rgbBuffer: CVPixelBuffer?,
        KDepth: simd_float3x3,
        gravityUp: SIMD3<Float>,
        referenceSeed: SIMD3<Float>,
        objectDiameter: Float,
        hotPatchMask: [Bool],
        corePatchMask: [Bool],
        cropRectDisplay: SIMD4<Float>,
        rotation90CW: UInt32
    ) -> ForegroundSegmentationResult {
        let t0 = CFAbsoluteTimeGetCurrent()
        let count = dW * dH
        var mask = [UInt8](repeating: 0, count: count)

        let upLen = simd_length(gravityUp)
        let upN: SIMD3<Float>? = upLen > 0.5 ? (gravityUp / upLen) : nil
        let tableH: Float? = upN != nil ? detectSupportPlane(
            depthPtr: depthPtr, width: dW, height: dH, stride: dStride,
            KDepth: KDepth, gravityUp: gravityUp,
            referencePoint: referenceSeed, objectDiameter: objectDiameter
        ) : nil

        let fx = KDepth[0][0], fy = KDepth[1][1]
        let cx = KDepth[2][0], cy = KDepth[2][1]
        let spanU = max(cropRectDisplay.z - cropRectDisplay.x, 1e-4)
        let spanV = max(cropRectDisplay.w - cropRectDisplay.y, 1e-4)

        func sensorToDisplayUV(_ suN: Float, _ svN: Float) -> (Float, Float) {
            switch rotation90CW {
            case 1:  return (1.0 - svN, suN)
            case 2:  return (1.0 - suN, 1.0 - svN)
            case 3:  return (svN, 1.0 - suN)
            default: return (suN, svN)
            }
        }

        func patchIndex(ux: Int, vy: Int) -> Int? {
            let suN = (Float(ux) + 0.5) / Float(dW)
            let svN = (Float(vy) + 0.5) / Float(dH)
            let (dx, dy) = sensorToDisplayUV(suN, svN)
            let gx = (dx - cropRectDisplay.x) / spanU
            let gy = (dy - cropRectDisplay.y) / spanV
            guard gx >= 0, gx < 1, gy >= 0, gy < 1 else { return nil }
            let px = min(max(Int(gx * 16.0), 0), 15)
            let py = min(max(Int(gy * 16.0), 0), 15)
            return py * 16 + px
        }

        // Lock optional YCbCr planes once for zero-allocation O(1) color lookup at depth pixels.
        var yBase: UnsafeMutablePointer<UInt8>?
        var cbcrBase: UnsafeMutablePointer<UInt8>?
        var yW = 0, yH = 0, yStride = 0
        var cW = 0, cH = 0, cStride = 0
        var lockedRGB = false
        if let rgbBuffer,
           CVPixelBufferIsPlanar(rgbBuffer),
           CVPixelBufferGetPlaneCount(rgbBuffer) >= 2,
           CVPixelBufferLockBaseAddress(rgbBuffer, .readOnly) == kCVReturnSuccess {
            lockedRGB = true
            yBase = CVPixelBufferGetBaseAddressOfPlane(rgbBuffer, 0)?.assumingMemoryBound(to: UInt8.self)
            cbcrBase = CVPixelBufferGetBaseAddressOfPlane(rgbBuffer, 1)?.assumingMemoryBound(to: UInt8.self)
            yW = CVPixelBufferGetWidthOfPlane(rgbBuffer, 0)
            yH = CVPixelBufferGetHeightOfPlane(rgbBuffer, 0)
            yStride = CVPixelBufferGetBytesPerRowOfPlane(rgbBuffer, 0)
            cW = CVPixelBufferGetWidthOfPlane(rgbBuffer, 1)
            cH = CVPixelBufferGetHeightOfPlane(rgbBuffer, 1)
            cStride = CVPixelBufferGetBytesPerRowOfPlane(rgbBuffer, 1)
        }
        defer {
            if lockedRGB, let rgbBuffer {
                CVPixelBufferUnlockBaseAddress(rgbBuffer, .readOnly)
            }
        }

        func sampleYCbCr(ux: Int, vy: Int) -> SIMD3<Float>? {
            guard let yBase, let cbcrBase, yW > 0, yH > 0, cW > 0, cH > 0 else { return nil }
            let yu = min(max((ux * yW) / dW, 0), yW - 1)
            let yv = min(max((vy * yH) / dH, 0), yH - 1)
            let cu = min(max((ux * cW) / dW, 0), cW - 1)
            let cv = min(max((vy * cH) / dH, 0), cH - 1)
            let luma = Float(yBase[yv * yStride + yu]) / 255.0
            let cb = Float(cbcrBase[cv * cStride + cu * 2]) / 255.0
            let cr = Float(cbcrBase[cv * cStride + cu * 2 + 1]) / 255.0
            return SIMD3<Float>(luma, cb, cr)
        }

        // 1. Pre-classify pixels as elevated (`128`) vs support-plane / out-of-range (`0`),
        //    and gather core foreground seed pixels inside the DINOv2 core.
        let maxDepth = maxDepthMeters(objectDiameter: objectDiameter, referenceZ: referenceSeed.z)
        let maxRangeFromSeed = max(objectDiameter * 1.15, 0.24)
        let tableMargin: Float = 0.008 // 8 mm above detected support plane
        var coreSeeds: [Int] = []
        coreSeeds.reserveCapacity(512)
        var coreColorSum = SIMD3<Float>(repeating: 0)
        var coreColorSqSum = SIMD3<Float>(repeating: 0)
        var coreColorCount = 0

        for vy in 0..<dH {
            let row = depthPtr.advanced(by: vy * dStride)
            let outRow = vy * dW
            for ux in 0..<dW {
                let z = row[ux]
                guard z.isFinite, z > 0.08, z < maxDepth else { continue }
                let p = SIMD3<Float>((Float(ux) - cx) * z / fx, (Float(vy) - cy) * z / fy, z)
                guard simd_distance(p, referenceSeed) <= maxRangeFromSeed else { continue }

                var onTable = false
                if let upN, let tableH {
                    let h = simd_dot(p, upN)
                    if h <= tableH + tableMargin {
                        onTable = true
                    }
                }
                if !onTable {
                    mask[outRow + ux] = 128
                }
                if let pIdx = patchIndex(ux: ux, vy: vy), corePatchMask[pIdx] {
                    // For very flat objects resting directly on the desk, allow core pixels
                    // if no elevated pixels exist; otherwise seed strictly above the table.
                    if !onTable {
                        coreSeeds.append(outRow + ux)
                        if let col = sampleYCbCr(ux: ux, vy: vy) {
                            coreColorSum += col
                            coreColorSqSum += col * col
                            coreColorCount += 1
                        }
                    }
                }
            }
        }

        // Fallback for ultra-thin flat objects (< 8 mm tall) whose entire core lies near the table plane
        if coreSeeds.count < 8 {
            for vy in 0..<dH {
                let row = depthPtr.advanced(by: vy * dStride)
                let outRow = vy * dW
                for ux in 0..<dW {
                    let z = row[ux]
                    guard z.isFinite, z > 0.08, z < maxDepth else { continue }
                    let p = SIMD3<Float>((Float(ux) - cx) * z / fx, (Float(vy) - cy) * z / fy, z)
                    guard simd_distance(p, referenceSeed) <= objectDiameter * 0.65 else { continue }
                    if let pIdx = patchIndex(ux: ux, vy: vy), corePatchMask[pIdx] {
                        mask[outRow + ux] = 128
                        coreSeeds.append(outRow + ux)
                        if let col = sampleYCbCr(ux: ux, vy: vy) {
                            coreColorSum += col
                            coreColorSqSum += col * col
                            coreColorCount += 1
                        }
                    }
                }
            }
        }

        guard !coreSeeds.isEmpty else {
            return ForegroundSegmentationResult(
                width: dW, height: dH, mask: mask,
                supportPlaneHeight: tableH, foregroundCenterCam: nil,
                foregroundPixelCount: 0,
                elapsedMs: (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
            )
        }

        // Core appearance statistics (mean & generous std) for fringe clutter-seam rejection.
        let hasColor = coreColorCount >= 6
        let coreMean = hasColor ? coreColorSum / Float(coreColorCount) : SIMD3<Float>(repeating: 0.5)
        let coreVar = hasColor ? simd_max(coreColorSqSum / Float(coreColorCount) - coreMean * coreMean, SIMD3<Float>(repeating: 0)) : SIMD3<Float>(repeating: 0.04)
        let lumaTol = min(max(sqrt(coreVar.x) * 2.2 + 0.10, 0.16), 0.34)
        let chromaTol = min(max(max(sqrt(coreVar.y), sqrt(coreVar.z)) * 2.4 + 0.06, 0.08), 0.20)

        // 2. BFS 3D depth-connected region growing from core seeds.
        let maxGrowRadius = max(objectDiameter * 0.78, 0.12)
        let hotStepDz: Float = 0.020     // 20 mm continuity inside DINOv2 hot zone
        let fringeStepDz: Float = 0.014  // 14 mm continuity outside DINOv2 hot zone
        var queue = [Int]()
        queue.reserveCapacity(4096)

        // Trim depth outliers from initial core seeds (keep within 45 mm of foreground p25 depth)
        var seedZs: [Float] = []
        seedZs.reserveCapacity(coreSeeds.count)
        for idx in coreSeeds {
            seedZs.append(depthPtr[(idx / dW) * dStride + (idx % dW)])
        }
        let seedFrontZ = DepthSelection.sample(&seedZs, at: Int(Float(seedZs.count) * 0.25))
        for idx in coreSeeds {
            let z = depthPtr[(idx / dW) * dStride + (idx % dW)]
            if z <= seedFrontZ + max(0.055, objectDiameter * 0.45) {
                mask[idx] = 255
                queue.append(idx)
            }
        }

        var head = 0
        var fgMin = SIMD3<Float>(repeating: .greatestFiniteMagnitude)
        var fgMax = SIMD3<Float>(repeating: -.greatestFiniteMagnitude)
        var fgSum = SIMD3<Float>(repeating: 0)
        var fgCount = 0
        // Reservoir sample the points as they are visited; no second depth/mask pass is needed.
        // At most 512 points (~8 KiB) are retained for robust percentile estimation.
        let extentSampleCapacity = 512
        var extentSamples: [SIMD3<Float>] = []
        extentSamples.reserveCapacity(extentSampleCapacity)
        var extentSampleSeen = 0
        var extentSampleState: UInt32 = 0x9E37_79B9

        let dxs = [1, -1, 0, 0]
        let dys = [0, 0, 1, -1]

        while head < queue.count {
            let cur = queue[head]
            head += 1
            let cxPix = cur % dW
            let cyPix = cur / dW
            let cz = depthPtr[cyPix * dStride + cxPix]
            let cp = SIMD3<Float>((Float(cxPix) - cx) * cz / fx, (Float(cyPix) - cy) * cz / fy, cz)

            fgMin = simd_min(fgMin, cp)
            fgMax = simd_max(fgMax, cp)
            fgSum += cp
            fgCount += 1
            if extentSamples.count < extentSampleCapacity {
                extentSamples.append(cp)
            } else {
                extentSampleState = extentSampleState &* 1_664_525 &+ 1_013_904_223
                let replacement = Int(extentSampleState % UInt32(extentSampleSeen + 1))
                if replacement < extentSampleCapacity {
                    extentSamples[replacement] = cp
                }
            }
            extentSampleSeen += 1

            for k in 0..<4 {
                let nx = cxPix + dxs[k]
                let ny = cyPix + dys[k]
                guard nx >= 0, nx < dW, ny >= 0, ny < dH else { continue }
                let nIdx = ny * dW + nx
                guard mask[nIdx] == 128 else { continue } // only expand into elevated unvisited pixels

                let nz = depthPtr[ny * dStride + nx]
                guard nz.isFinite, nz > 0.08, nz < maxDepth else { continue }
                let inHot = patchIndex(ux: nx, vy: ny).map { hotPatchMask[$0] } ?? false
                let maxDz = inHot ? hotStepDz : fringeStepDz
                guard abs(nz - cz) <= maxDz else { continue }

                let np = SIMD3<Float>((Float(nx) - cx) * nz / fx, (Float(ny) - cy) * nz / fy, nz)
                guard simd_distance(np, referenceSeed) <= maxGrowRadius else { continue }

                if !inHot && hasColor, let col = sampleYCbCr(ux: nx, vy: ny) {
                    // Reject touching foreign clutter outside the DINOv2 hot zone when appearance
                    // jumps sharply away from the foreground core (e.g. bright steel touching a black mouse).
                    if abs(col.x - coreMean.x) > lumaTol
                        || abs(col.y - coreMean.y) > chromaTol
                        || abs(col.z - coreMean.z) > chromaTol {
                        continue
                    }
                }

                mask[nIdx] = 255
                queue.append(nIdx)
            }
        }

        // Compute clean 3D foreground center (blend of bounding-box midpoint and point centroid
        // pushed slightly along view direction for single-sided surface observations).
        var fgCenter: SIMD3<Float>? = nil
        if fgCount >= 16 {
            let bboxMid = (fgMin + fgMax) * 0.5
            let meanPt = fgSum / Float(fgCount)
            let surf = bboxMid * 0.65 + meanPt * 0.35
            let obsSpan = simd_length(fgMax - fgMin)
            // If we only see the front shell, push slightly inward along camera ray (capped cleanly).
            let missingDepth = max(0, objectDiameter * 0.5 - obsSpan * 0.35)
            let push = min(missingDepth * 0.45, objectDiameter * 0.14)
            fgCenter = surf + simd_normalize(surf) * push
        }

        var foregroundExtentMeters: Float? = nil
        if fgCount >= 40, extentSamples.count >= 40 {
            let last = Float(extentSamples.count - 1)
            let lo = Int(last * 0.05), hi = Int(last * 0.95)
            var coordinates = [Float](repeating: 0, count: extentSamples.count)
            func robustSpan(_ axis: Int) -> Float {
                for i in extentSamples.indices { coordinates[i] = extentSamples[i][axis] }
                return max(0, DepthSelection.span(&coordinates, low: lo, high: hi))
            }
            let dx = robustSpan(0)
            let dy = robustSpan(1)
            let dz = robustSpan(2)
            foregroundExtentMeters = hypot(hypot(dx, dy), dz)
        }

        return ForegroundSegmentationResult(
            width: dW,
            height: dH,
            mask: mask,
            supportPlaneHeight: tableH,
            foregroundCenterCam: fgCenter,
            foregroundPixelCount: fgCount,
            foregroundExtentMeters: foregroundExtentMeters,
            elapsedMs: (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
        )
    }
}
