import Foundation
import Metal
import simd

/// Tuning parameters for automatic local sub-CAD zone partitioning of large meshes.
struct CADZonePartitionConfig: Sendable {
    static let `default` = CADZonePartitionConfig()

    /// Minimum bounding-box diagonal (metres) that triggers local sub-CAD partitioning.
    /// Normal tabletop/handheld parts (`< 1.6 m`) produce zero zones (0 ms overhead).
    let triggerDiameterMeters: Float
    /// Meshes larger than this diagonal (e.g. 6–12 m bus chassis) route directly through
    /// local zones without spending time on a doomed full-CAD pass.
    let directZoneRoutingDiameterMeters: Float
    /// Target per-zone span along any partitioned axis (metres).
    let targetZoneSpanMeters: Float
    /// An axis is split into multiple zones when its bounding-box span exceeds this length.
    let splitAxisThresholdMeters: Float
    /// Overlap fraction between adjacent zones along a split axis (`0.35` = 35% overlap).
    let overlapFraction: Float
    /// Span fraction for each half when a `>= 1.6 m` diagonal mesh has all individual axes
    /// within `splitAxisThresholdMeters` (splits the longest axis into two 65%-span halves).
    let fallbackTwoZoneSpanFraction: Float
    /// Upper cap on total zones generated per CAD model.
    let maxZones: Int
    /// Minimum clipped triangle index count required for a zone to be kept (`30` = 10 tris).
    let minZoneIndices: Int
    /// Minimum clipped zone bounding-box diagonal (metres) required for a zone to be kept.
    let minZoneDiameterMeters: Float

    init(
        triggerDiameterMeters: Float = 1.6,
        directZoneRoutingDiameterMeters: Float = 2.5,
        targetZoneSpanMeters: Float = 1.8,
        splitAxisThresholdMeters: Float = 2.35,
        overlapFraction: Float = 0.35,
        fallbackTwoZoneSpanFraction: Float = 0.65,
        maxZones: Int = 12,
        minZoneIndices: Int = 30,
        minZoneDiameterMeters: Float = 0.15
    ) {
        self.triggerDiameterMeters = triggerDiameterMeters
        self.directZoneRoutingDiameterMeters = directZoneRoutingDiameterMeters
        self.targetZoneSpanMeters = targetZoneSpanMeters
        self.splitAxisThresholdMeters = splitAxisThresholdMeters
        self.overlapFraction = overlapFraction
        self.fallbackTwoZoneSpanFraction = fallbackTwoZoneSpanFraction
        self.maxZones = maxZones
        self.minZoneIndices = minZoneIndices
        self.minZoneDiameterMeters = minZoneDiameterMeters
    }
}

/// One overlapping local sub-CAD zone extracted in original full-CAD coordinates.
///
/// Because `mesh` stores clipped vertices in original full-CAD coordinates:
/// - `mesh.modelCenter` is the zone's centroid in full-CAD coordinates,
/// - `mesh.diameter` is the local zone diagonal (~1.4–2.9 m instead of 6–12 m), and
/// - `PoseMath.originalCADPose(fromCentered: poseCentered, modelCenter: mesh.modelCenter)`
///   directly yields `T_cv_cam_from_fullCAD` with zero extra rigid transform.
struct CADZone: @unchecked Sendable {
    let id: Int
    let name: String
    let minBounds: SIMD3<Float>
    let maxBounds: SIMD3<Float>
    let mesh: CADTrackingMesh
}

/// Pure CPU geometry result of Sutherland-Hodgman AABB triangle clipping.
struct ClippedMeshGeometry {
    let vertices: [SIMD3<Float>]
    let normals: [SIMD3<Float>]
    let colors: [SIMD3<Float>]
    let indices: [UInt32]
}

/// Spatial partitioner that slices large CAD meshes (`diameter >= 1.6 m`) into overlapping
/// local sub-CAD zones using exact 6-plane Sutherland-Hodgman AABB triangle clipping.
enum CADZonePartitioner {

    private struct ClipVertex {
        var position: SIMD3<Float>
        var normal: SIMD3<Float>
        var color: SIMD3<Float>
    }

    /// Compute overlapping local zone AABBs for a mesh bounding box.
    /// Returns an empty array for meshes with `diameter < config.triggerDiameterMeters`.
    static func computeZoneAABBs(
        minBounds: SIMD3<Float>,
        maxBounds: SIMD3<Float>,
        config: CADZonePartitionConfig = .default
    ) -> [(name: String, min: SIMD3<Float>, max: SIMD3<Float>)] {
        let extent = maxBounds - minBounds
        let diameter = simd_length(extent)
        guard diameter.isFinite, diameter >= config.triggerDiameterMeters else {
            return []
        }

        let ov = min(max(config.overlapFraction, 0.05), 0.49)
        let overlapMeters = config.targetZoneSpanMeters * ov
        let strideMeters = max(config.targetZoneSpanMeters - overlapMeters, 0.1)

        var counts = [1, 1, 1]
        for axis in 0..<3 {
            let span = extent[axis]
            if span > config.splitAxisThresholdMeters {
                let n = Int(ceil((span - overlapMeters) / strideMeters))
                counts[axis] = max(2, n)
            }
        }

        // Fallback for 1.6–2.35 m diagonal frames (e.g. 1.5 x 0.8 x 0.6 m):
        // split the longest axis into 2 overlapping halves so close-up corner views
        // still get dedicated local zones.
        if counts[0] * counts[1] * counts[2] == 1 {
            var longestAxis = 0
            if extent.y > extent[longestAxis] { longestAxis = 1 }
            if extent.z > extent[longestAxis] { longestAxis = 2 }
            let longestSpan = extent[longestAxis]
            guard longestSpan > 1e-3 else { return [] }
            let halfSpan = longestSpan * min(max(config.fallbackTwoZoneSpanFraction, 0.55), 0.85)
            let lo0 = minBounds
            var hi0 = maxBounds
            hi0[longestAxis] = minBounds[longestAxis] + halfSpan
            var lo1 = minBounds
            let hi1 = maxBounds
            lo1[longestAxis] = maxBounds[longestAxis] - halfSpan
            return [
                (name: "zone_0", min: lo0, max: hi0),
                (name: "zone_1", min: lo1, max: hi1),
            ]
        }

        // Enforce the total zone cap while keeping per-axis zone spans as balanced as possible.
        let maxZones = max(config.maxZones, 2)
        while counts[0] * counts[1] * counts[2] > maxZones {
            var bestAxis = -1
            var smallestResultingSpan = Float.greatestFiniteMagnitude
            for axis in 0..<3 where counts[axis] > 1 {
                let nextCount = counts[axis] - 1
                let nextSpan = extent[axis] / (1.0 + Float(nextCount - 1) * (1.0 - ov))
                if nextSpan < smallestResultingSpan {
                    smallestResultingSpan = nextSpan
                    bestAxis = axis
                }
            }
            guard bestAxis >= 0 else { break }
            counts[bestAxis] -= 1
        }

        func axisIntervals(axis: Int) -> [(Float, Float)] {
            let n = counts[axis]
            let lo = minBounds[axis]
            let hi = maxBounds[axis]
            if n <= 1 { return [(lo, hi)] }
            let span = hi - lo
            let width = span / (1.0 + Float(n - 1) * (1.0 - ov))
            let step = width * (1.0 - ov)
            var intervals: [(Float, Float)] = []
            intervals.reserveCapacity(n)
            for i in 0..<n {
                let aMin = (i == 0) ? lo : (lo + Float(i) * step)
                let aMax = (i == n - 1) ? hi : min(hi, aMin + width)
                intervals.append((aMin, aMax))
            }
            return intervals
        }

        let xIntervals = axisIntervals(axis: 0)
        let yIntervals = axisIntervals(axis: 1)
        let zIntervals = axisIntervals(axis: 2)

        var result: [(name: String, min: SIMD3<Float>, max: SIMD3<Float>)] = []
        result.reserveCapacity(xIntervals.count * yIntervals.count * zIntervals.count)
        for (ix, (x0, x1)) in xIntervals.enumerated() {
            for (iy, (y0, y1)) in yIntervals.enumerated() {
                for (iz, (z0, z1)) in zIntervals.enumerated() {
                    result.append((
                        name: "zone_\(ix)_\(iy)_\(iz)",
                        min: SIMD3<Float>(x0, y0, z0),
                        max: SIMD3<Float>(x1, y1, z1)
                    ))
                }
            }
        }
        return result
    }

    /// Clip a triangle mesh strictly against an axis-aligned bounding box `[lo, hi]` using
    /// 6-plane Sutherland-Hodgman polygon clipping. Interpolates `(position, normal, color)`
    /// at every plane intersection, re-normalizes normals, fan-triangulates clipped convex
    /// polygons, and discards degenerate zero-area triangles.
    static func clipMeshToAABB(
        vertices: [SIMD3<Float>],
        normals: [SIMD3<Float>],
        colors: [SIMD3<Float>],
        indices: [UInt32],
        minBounds lo: SIMD3<Float>,
        maxBounds hi: SIMD3<Float>
    ) -> ClippedMeshGeometry {
        var outVerts: [SIMD3<Float>] = []
        var outNormals: [SIMD3<Float>] = []
        var outColors: [SIMD3<Float>] = []
        var outIndices: [UInt32] = []

        var interiorRemap: [Int: UInt32] = [:]
        var polyA: [ClipVertex] = []
        var polyB: [ClipVertex] = []
        var cleaned: [ClipVertex] = []
        polyA.reserveCapacity(12)
        polyB.reserveCapacity(12)
        cleaned.reserveCapacity(12)

        let degenerateCrossSqThreshold: Float = 1e-14

        func mappedInteriorIndex(_ origIdx: Int) -> UInt32 {
            if let existing = interiorRemap[origIdx] {
                return existing
            }
            let newIdx = UInt32(outVerts.count)
            outVerts.append(vertices[origIdx])
            outNormals.append(normalizedOrFallback(normals[origIdx]))
            outColors.append(colors[origIdx])
            interiorRemap[origIdx] = newIdx
            return newIdx
        }

        let triCount = indices.count / 3
        for t in 0..<triCount {
            let i0 = Int(indices[t * 3])
            let i1 = Int(indices[t * 3 + 1])
            let i2 = Int(indices[t * 3 + 2])
            guard i0 < vertices.count, i1 < vertices.count, i2 < vertices.count else { continue }

            let p0 = vertices[i0]
            let p1 = vertices[i1]
            let p2 = vertices[i2]

            let triMin = simd_min(p0, simd_min(p1, p2))
            let triMax = simd_max(p0, simd_max(p1, p2))

            // Fast AABB rejection
            if triMax.x < lo.x || triMin.x > hi.x ||
               triMax.y < lo.y || triMin.y > hi.y ||
               triMax.z < lo.z || triMin.z > hi.z {
                continue
            }

            // Fast interior acceptance (preserves vertex sharing, zero re-interpolation)
            if triMin.x >= lo.x && triMax.x <= hi.x &&
               triMin.y >= lo.y && triMax.y <= hi.y &&
               triMin.z >= lo.z && triMax.z <= hi.z {
                let cross = simd_cross(p1 - p0, p2 - p0)
                if simd_length_squared(cross) <= degenerateCrossSqThreshold {
                    continue
                }
                outIndices.append(mappedInteriorIndex(i0))
                outIndices.append(mappedInteriorIndex(i1))
                outIndices.append(mappedInteriorIndex(i2))
                continue
            }

            // Sutherland-Hodgman clipping against all 6 AABB planes
            polyA.removeAll(keepingCapacity: true)
            polyA.append(ClipVertex(position: p0, normal: normals[i0], color: colors[i0]))
            polyA.append(ClipVertex(position: p1, normal: normals[i1], color: colors[i1]))
            polyA.append(ClipVertex(position: p2, normal: normals[i2], color: colors[i2]))

            clipAgainstPlane(polyA, into: &polyB, axis: 0, bound: lo.x, isMin: true)
            if polyB.count < 3 { continue }
            clipAgainstPlane(polyB, into: &polyA, axis: 0, bound: hi.x, isMin: false)
            if polyA.count < 3 { continue }
            clipAgainstPlane(polyA, into: &polyB, axis: 1, bound: lo.y, isMin: true)
            if polyB.count < 3 { continue }
            clipAgainstPlane(polyB, into: &polyA, axis: 1, bound: hi.y, isMin: false)
            if polyA.count < 3 { continue }
            clipAgainstPlane(polyA, into: &polyB, axis: 2, bound: lo.z, isMin: true)
            if polyB.count < 3 { continue }
            clipAgainstPlane(polyB, into: &polyA, axis: 2, bound: hi.z, isMin: false)
            if polyA.count < 3 { continue }

            // Deduplicate consecutive coincident vertices (including wrap-around)
            cleaned.removeAll(keepingCapacity: true)
            for v in polyA {
                var clamped = v
                clamped.position = simd_clamp(v.position, lo, hi)
                clamped.normal = normalizedOrFallback(v.normal)
                if let last = cleaned.last, simd_distance_squared(last.position, clamped.position) < 1e-12 {
                    continue
                }
                cleaned.append(clamped)
            }
            if cleaned.count >= 2,
               simd_distance_squared(cleaned[0].position, cleaned[cleaned.count - 1].position) < 1e-12 {
                cleaned.removeLast()
            }
            guard cleaned.count >= 3 else { continue }

            // Fan-triangulate convex polygon, allocating vertex slots lazily for non-degenerate tris
            var polySlotIndices = [Int](repeating: -1, count: cleaned.count)
            func emitVertex(_ localIdx: Int) -> UInt32 {
                if polySlotIndices[localIdx] >= 0 {
                    return UInt32(polySlotIndices[localIdx])
                }
                let newIdx = outVerts.count
                let v = cleaned[localIdx]
                outVerts.append(v.position)
                outNormals.append(v.normal)
                outColors.append(v.color)
                polySlotIndices[localIdx] = newIdx
                return UInt32(newIdx)
            }

            let rootPos = cleaned[0].position
            for k in 1..<(cleaned.count - 1) {
                let cross = simd_cross(cleaned[k].position - rootPos, cleaned[k + 1].position - rootPos)
                if simd_length_squared(cross) <= degenerateCrossSqThreshold {
                    continue
                }
                outIndices.append(emitVertex(0))
                outIndices.append(emitVertex(k))
                outIndices.append(emitVertex(k + 1))
            }
        }

        return ClippedMeshGeometry(
            vertices: outVerts,
            normals: outNormals,
            colors: outColors,
            indices: outIndices
        )
    }

    /// Partition a `CADTrackingMesh` into overlapping local `CADZone` meshes on `device`.
    /// Returns `[]` for small meshes (`diameter < config.triggerDiameterMeters`) or if fewer
    /// than 2 valid zones contain enough geometry.
    static func partition(
        mesh: CADTrackingMesh,
        device: MTLDevice,
        config: CADZonePartitionConfig = .default
    ) -> [CADZone] {
        let aabbs = computeZoneAABBs(
            minBounds: mesh.minBounds,
            maxBounds: mesh.maxBounds,
            config: config
        )
        guard aabbs.count >= 2 else { return [] }

        var zones: [CADZone] = []
        zones.reserveCapacity(aabbs.count)
        for aabb in aabbs {
            let clipped = clipMeshToAABB(
                vertices: mesh.vertices,
                normals: mesh.normals,
                colors: mesh.colors,
                indices: mesh.indices,
                minBounds: aabb.min,
                maxBounds: aabb.max
            )
            guard clipped.indices.count >= config.minZoneIndices else { continue }
            guard let zoneMesh = try? CADTrackingMesh(
                vertices: clipped.vertices,
                normals: clipped.normals,
                colors: clipped.colors,
                indices: clipped.indices,
                device: device
            ) else { continue }
            guard zoneMesh.diameter >= config.minZoneDiameterMeters else { continue }
            zones.append(CADZone(
                id: zones.count,
                name: aabb.name,
                minBounds: aabb.min,
                maxBounds: aabb.max,
                mesh: zoneMesh
            ))
        }
        return zones.count >= 2 ? zones : []
    }

    private static func clipAgainstPlane(
        _ input: [ClipVertex],
        into output: inout [ClipVertex],
        axis: Int,
        bound: Float,
        isMin: Bool
    ) {
        output.removeAll(keepingCapacity: true)
        guard !input.isEmpty else { return }

        var prev = input[input.count - 1]
        var prevDist = isMin ? (prev.position[axis] - bound) : (bound - prev.position[axis])
        var prevInside = prevDist >= 0

        for curr in input {
            let currDist = isMin ? (curr.position[axis] - bound) : (bound - curr.position[axis])
            let currInside = currDist >= 0
            if currInside {
                if !prevInside {
                    output.append(interpolate(prev, curr, prevDist: prevDist, currDist: currDist, axis: axis, bound: bound))
                }
                output.append(curr)
            } else if prevInside {
                output.append(interpolate(prev, curr, prevDist: prevDist, currDist: currDist, axis: axis, bound: bound))
            }
            prev = curr
            prevDist = currDist
            prevInside = currInside
        }
    }

    private static func interpolate(
        _ a: ClipVertex,
        _ b: ClipVertex,
        prevDist: Float,
        currDist: Float,
        axis: Int,
        bound: Float
    ) -> ClipVertex {
        let denom = prevDist - currDist
        let t: Float = abs(denom) > 1e-12 ? min(max(prevDist / denom, 0), 1) : 0.5
        var pos = a.position + t * (b.position - a.position)
        pos[axis] = bound
        let rawN = a.normal + t * (b.normal - a.normal)
        let nLenSq = simd_length_squared(rawN)
        let normal: SIMD3<Float>
        if nLenSq > 1e-12 {
            normal = rawN / sqrt(nLenSq)
        } else {
            normal = normalizedOrFallback(a.normal)
        }
        let color = a.color + t * (b.color - a.color)
        return ClipVertex(position: pos, normal: normal, color: color)
    }

    private static func normalizedOrFallback(_ n: SIMD3<Float>) -> SIMD3<Float> {
        let lenSq = simd_length_squared(n)
        if lenSq.isFinite && lenSq > 1e-12 {
            return n / sqrt(lenSq)
        }
        return SIMD3<Float>(0, 0, 1)
    }
}
