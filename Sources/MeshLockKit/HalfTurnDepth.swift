import Metal
import simd

/// A box can fit in several orientations. Compare the *relief* on the visible
/// faces after removing a small common depth bias and tilt. The fitted plane
/// is used for scoring only, never to move a pose or relax the LiDAR gates.
enum HalfTurnDepth {
    // A gain of 0.01 is equivalent to recovering 1% of the visible face
    // at full confidence. Smaller differences are common on flat surfaces.
    static let minimumGain: Float = 0.01
    private static let scale: Float = 0.006 // half the 12 mm inlier tolerance

    struct Fit {
        let score: Float
        let plane: SIMD3<Float>
    }

    /// Aligned normalized Z channels in one score crop. Treat zero (also used
    /// for missing and out-of-range values) as unknown, even on a flat face.
    struct Crop {
        let size: Int
        let radius: Float
        let observed: UnsafeBufferPointer<Float>
        let reference: UnsafeBufferPointer<Float>

        private var valid: Bool {
            size >= 3 && size <= observed.count / size && size <= reference.count / size
                && radius.isFinite && radius > 0
        }

        private func known(_ z: Float) -> Bool { z.isFinite && z != 0 }

        private func interior(_ z: UnsafeBufferPointer<Float>, _ i: Int) -> Bool {
            known(z[i]) && known(z[i - 1]) && known(z[i + 1]) && known(z[i - size]) && known(z[i + size])
        }

        private func coordinate(_ x: Int, _ y: Int) -> SIMD3<Float> {
            SIMD3((Float(x) + 0.5) / Float(size) - 0.5, (Float(y) + 0.5) / Float(size) - 0.5, 1)
        }

        /// Robust plane fit on the eroded interior. Score against the entire
        /// interior, so sparse coverage cannot win by ignoring difficult pixels.
        func fit(_ z: UnsafeBufferPointer<Float>, requireRelief: Bool = false) -> Fit? {
            guard valid, z.count >= size * size else { return nil }
            var samples = [SIMD4<Float>]()
            samples.reserveCapacity(size * size / 2)
            var area = 0, intersection = 0, union = 0, separated = 0
            for y in 1..<(size - 1) {
                for x in 1..<(size - 1) {
                    let i = y * size + x
                    if known(z[i]) || known(reference[i]) { union += 1 }
                    if known(z[i]) && known(reference[i]) {
                        intersection += 1
                        if requireRelief && abs(z[i] - reference[i]) * radius > 0.5 * scale {
                            separated += 1
                        }
                    }
                    guard interior(z, i) else { continue }
                    area += 1
                    let depth = observed[i]
                    guard known(depth) else { continue }
                    let dz = min(0.025, max(-0.025, (depth - z[i]) * radius))
                    samples.append(SIMD4(coordinate(x, y), dz))
                }
            }
            guard samples.count >= 256, samples.count * 2 >= area else { return nil }
            // Skip indistinguishable faces before neural refinement. Use half
            // the final evidence threshold to allow for a small pose error.
            guard !requireRelief || separated >= 16 else { return nil }
            // Only challenge near-symmetries with much the same silhouette.
            guard Float(intersection) >= 0.85 * Float(union) else { return nil }
            // One ordinary least-squares fit followed by two Cauchy-weighted
            // fits. The diagonal prior keeps thin visible strips well conditioned.
            var plane = SIMD4<Float>(0, 0, 0, -1)
            for iteration in 0..<3 {
                var a = SIMD4<Float>(12, 0, 0, 0)
                var b = SIMD4<Float>(0, 12, 0, 0)
                var c = SIMD4<Float>(0, 0, 4, 0)
                for p in samples {
                    let q = iteration == 0 ? p : p * weight(simd_dot(p, plane))
                    a += q * p.x
                    b += q * p.y
                    c += q
                }
                let normal = simd_float3x3(SIMD3(a.x, a.y, a.z), SIMD3(b.x, b.y, b.z), SIMD3(c.x, c.y, c.z))
                plane = SIMD4(normal.inverse * SIMD3(a.w, b.w, c.w), -1)
            }
            var sum: Float = 0
            for p in samples { sum += weight(simd_dot(p, plane)) }
            guard sum.isFinite else { return nil }
            return Fit(score: sum / Float(area), plane: SIMD3(plane.x, plane.y, plane.z))
        }

        /// Check the refined orientation against its inverse half turn from the
        /// same center. Count evidence only where both surfaces would be visible
        /// and predict depths separated by more than the residual scale.
        func confirms(_ preferred: Fit, over alternative: Fit, other: UnsafeBufferPointer<Float>) -> Bool {
            guard valid, other.count >= size * size,
                  preferred.score >= alternative.score + minimumGain else { return false }
            var common = 0, distinct = 0
            var gain: Float = 0
            for y in 1..<(size - 1) {
                for x in 1..<(size - 1) {
                    let i = y * size + x
                    guard interior(reference, i), interior(other, i),
                          known(observed[i]) else { continue }
                    common += 1
                    guard abs(reference[i] - other[i]) * radius > scale else { continue }
                    let uv = coordinate(x, y)
                    gain += weight((observed[i] - reference[i]) * radius - simd_dot(uv, preferred.plane))
                          - weight((observed[i] - other[i]) * radius - simd_dot(uv, alternative.plane))
                    distinct += 1
                }
            }
            // Reject both unresolved detail and unrelated surfaces. Require
            // an independent advantage on the distinguishing pixels.
            return distinct >= 32 && distinct * 100 >= common && distinct * 10 <= 3 * common
                && gain > 0.04 * Float(distinct)
        }
    }

    private static func weight(_ residual: Float) -> Float {
        let x = residual / scale
        return 1 / (1 + x * x)
    }
}

extension MetalCropRenderer {
    /// Half turns preserve the translation of the centered mesh, so each
    /// pose in the batch uses exactly the same observation and crop window.
    /// Access the packed Z planes only after synchronous rendering completes.
    private func withDepthPlanes<T>(
        radius: Float, count: Int,
        _ body: (HalfTurnDepth.Crop, [UnsafeBufferPointer<Float>]) -> T
    ) -> T {
        precondition((1...maxBatch).contains(count))
        return withExtendedLifetime((renderBatchBuffer, obsBatchBuffer)) { render, observation in
            let plane = size * size
            let a = render.contents().assumingMemoryBound(to: Float.self)
            let b = observation.contents().assumingMemoryBound(to: Float.self)
            let surfaces = (0..<count).map {
                UnsafeBufferPointer(start: a + (6 * $0 + 5) * plane, count: plane)
            }
            let crop = HalfTurnDepth.Crop(
                size: size, radius: radius,
                observed: UnsafeBufferPointer(start: b + 5 * plane, count: plane),
                reference: surfaces[0]
            )
            return body(crop, surfaces)
        }
    }

    /// The reference is followed by local X, Y and Z half turns.
    func halfTurnScores(radius: Float) -> [Float?] {
        withDepthPlanes(radius: radius, count: 4) { crop, surfaces in
            surfaces.enumerated().map { index, z in
                crop.fit(z, requireRelief: index > 0)?.score
            }
        }
    }

    /// The refined challenger is followed by its inverse turn.
    func confirmedHalfTurnScore(radius: Float) -> Float? {
        withDepthPlanes(radius: radius, count: 2) { crop, surfaces in
            guard let preferred = crop.fit(surfaces[0]), let inverse = crop.fit(surfaces[1]),
                  crop.confirms(preferred, over: inverse, other: surfaces[1]) else { return nil }
            return preferred.score
        }
    }
}
