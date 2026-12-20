import Foundation
import simd

/// Pure-Swift binary glTF 2.0 (`.glb`) mesh extractor (zero external glTF library required).
enum GLBMeshLoader {
    static func load(from url: URL) throws -> UniversalMeshLoader.RawGeometry {
        let data = try Data(contentsOf: url)
        guard data.count >= 20 else {
            throw NSError(domain: "UniversalMeshLoader", code: 20, userInfo: [NSLocalizedDescriptionKey: "GLB file too small"])
        }
        func readU32(_ offset: Int) -> UInt32 {
            var v: UInt32 = 0
            _ = data.withUnsafeBytes { raw in
                memcpy(&v, raw.baseAddress!.advanced(by: offset), 4)
            }
            return UInt32(littleEndian: v)
        }
        guard readU32(0) == 0x46546C67 else { // "glTF"
            throw NSError(domain: "UniversalMeshLoader", code: 21, userInfo: [NSLocalizedDescriptionKey: "Invalid GLB magic header"])
        }

        var jsonData: Data?
        var binData: Data?
        var offset = 12
        while offset + 8 <= data.count {
            let chunkLen = Int(readU32(offset))
            let chunkType = readU32(offset + 4)
            let start = offset + 8
            let end = min(start + chunkLen, data.count)
            if chunkType == 0x4E4F534A { // "JSON"
                jsonData = data.subdata(in: start..<end)
            } else if chunkType == 0x004E4942 { // "BIN\0"
                binData = data.subdata(in: start..<end)
            }
            offset = end
        }
        guard let jsonData, let binData,
              let doc = try JSONSerialization.jsonObject(with: jsonData) as? [String: Any] else {
            throw NSError(domain: "UniversalMeshLoader", code: 22, userInfo: [NSLocalizedDescriptionKey: "Malformed GLB chunks"])
        }

        let accessors = doc["accessors"] as? [[String: Any]] ?? []
        let bufferViews = doc["bufferViews"] as? [[String: Any]] ?? []
        let meshes = doc["meshes"] as? [[String: Any]] ?? []
        let nodes = doc["nodes"] as? [[String: Any]] ?? []
        let materials = doc["materials"] as? [[String: Any]] ?? []
        let scenes = doc["scenes"] as? [[String: Any]] ?? []

        func readVec3Accessor(_ idx: Int) -> [SIMD3<Float>] {
            guard idx >= 0, idx < accessors.count else { return [] }
            let acc = accessors[idx]
            guard let bvIdx = acc["bufferView"] as? Int, bvIdx < bufferViews.count,
                  let count = acc["count"] as? Int else { return [] }
            let bv = bufferViews[bvIdx]
            let baseOff = (bv["byteOffset"] as? Int ?? 0) + (acc["byteOffset"] as? Int ?? 0)
            let stride = max(bv["byteStride"] as? Int ?? 12, 12)
            var out = [SIMD3<Float>]()
            out.reserveCapacity(count)
            binData.withUnsafeBytes { raw in
                guard let base = raw.baseAddress else { return }
                for i in 0..<count {
                    let o = baseOff + i * stride
                    guard o + 12 <= binData.count else { break }
                    var v = SIMD3<Float>(0, 0, 0)
                    memcpy(&v, base.advanced(by: o), 12)
                    out.append(v)
                }
            }
            return out
        }

        func readIndexAccessor(_ idx: Int) -> [UInt32] {
            guard idx >= 0, idx < accessors.count else { return [] }
            let acc = accessors[idx]
            guard let bvIdx = acc["bufferView"] as? Int, bvIdx < bufferViews.count,
                  let count = acc["count"] as? Int,
                  let compType = acc["componentType"] as? Int else { return [] }
            let bv = bufferViews[bvIdx]
            let baseOff = (bv["byteOffset"] as? Int ?? 0) + (acc["byteOffset"] as? Int ?? 0)
            let compBytes: Int = (compType == 5121) ? 1 : ((compType == 5123) ? 2 : 4)
            let stride = max(bv["byteStride"] as? Int ?? compBytes, compBytes)
            var out = [UInt32]()
            out.reserveCapacity(count)
            binData.withUnsafeBytes { raw in
                guard let base = raw.baseAddress else { return }
                for i in 0..<count {
                    let o = baseOff + i * stride
                    guard o + compBytes <= binData.count else { break }
                    if compType == 5121 {
                        out.append(UInt32(base.load(fromByteOffset: o, as: UInt8.self)))
                    } else if compType == 5123 {
                        var v: UInt16 = 0; memcpy(&v, base.advanced(by: o), 2); out.append(UInt32(UInt16(littleEndian: v)))
                    } else {
                        var v: UInt32 = 0; memcpy(&v, base.advanced(by: o), 4); out.append(UInt32(littleEndian: v))
                    }
                }
            }
            return out
        }

        func nodeLocalMatrix(_ node: [String: Any]) -> simd_float4x4 {
            if let m = node["matrix"] as? [NSNumber], m.count == 16 {
                let f = m.map { $0.floatValue }
                return simd_float4x4(columns: (
                    SIMD4<Float>(f[0], f[1], f[2], f[3]),
                    SIMD4<Float>(f[4], f[5], f[6], f[7]),
                    SIMD4<Float>(f[8], f[9], f[10], f[11]),
                    SIMD4<Float>(f[12], f[13], f[14], f[15])
                ))
            }
            var t = SIMD3<Float>(0, 0, 0)
            if let tv = node["translation"] as? [NSNumber], tv.count == 3 {
                t = SIMD3<Float>(tv[0].floatValue, tv[1].floatValue, tv[2].floatValue)
            }
            var q = simd_quatf(ix: 0, iy: 0, iz: 0, r: 1)
            if let rv = node["rotation"] as? [NSNumber], rv.count == 4 {
                q = simd_quatf(ix: rv[0].floatValue, iy: rv[1].floatValue, iz: rv[2].floatValue, r: rv[3].floatValue)
            }
            var s = SIMD3<Float>(1, 1, 1)
            if let sv = node["scale"] as? [NSNumber], sv.count == 3 {
                s = SIMD3<Float>(sv[0].floatValue, sv[1].floatValue, sv[2].floatValue)
            }
            let rMat = simd_float3x3(q)
            return simd_float4x4(columns: (
                SIMD4<Float>(rMat.columns.0 * s.x, 0),
                SIMD4<Float>(rMat.columns.1 * s.y, 0),
                SIMD4<Float>(rMat.columns.2 * s.z, 0),
                SIMD4<Float>(t, 1)
            ))
        }

        var outVerts: [SIMD3<Float>] = []
        var outNormals: [SIMD3<Float>] = []
        var outColors: [SIMD3<Float>] = []
        var outIndices: [UInt32] = []

        func appendMesh(_ meshIdx: Int, world: simd_float4x4) {
            guard meshIdx >= 0, meshIdx < meshes.count else { return }
            let prims = meshes[meshIdx]["primitives"] as? [[String: Any]] ?? []
            let nMat = simd_float3x3(columns: (
                SIMD3<Float>(world.columns.0.x, world.columns.0.y, world.columns.0.z),
                SIMD3<Float>(world.columns.1.x, world.columns.1.y, world.columns.1.z),
                SIMD3<Float>(world.columns.2.x, world.columns.2.y, world.columns.2.z)
            ))
            for prim in prims {
                let mode = prim["mode"] as? Int ?? 4 // 4 = TRIANGLES
                guard mode == 4,
                      let attrs = prim["attributes"] as? [String: Any],
                      let posAcc = attrs["POSITION"] as? Int else { continue }
                let pos = readVec3Accessor(posAcc)
                guard !pos.isEmpty else { continue }
                let nrm = (attrs["NORMAL"] as? Int).map(readVec3Accessor) ?? []

                var matTint = SIMD3<Float>(0.85, 0.86, 0.88)
                if let mIdx = prim["material"] as? Int, mIdx < materials.count,
                   let pbr = materials[mIdx]["pbrMetallicRoughness"] as? [String: Any],
                   let bc = pbr["baseColorFactor"] as? [NSNumber], bc.count >= 3 {
                    matTint = SIMD3<Float>(bc[0].floatValue, bc[1].floatValue, bc[2].floatValue)
                }

                let baseV = UInt32(outVerts.count)
                for i in 0..<pos.count {
                    let pw = world * SIMD4<Float>(pos[i].x, pos[i].y, pos[i].z, 1.0)
                    outVerts.append(SIMD3<Float>(pw.x, pw.y, pw.z))
                    if i < nrm.count {
                        let nw = nMat * nrm[i]
                        let l = simd_length(nw)
                        outNormals.append(l > 1e-6 ? nw / l : SIMD3<Float>(0, 0, 1))
                    } else {
                        outNormals.append(.zero)
                    }
                    outColors.append(matTint)
                }

                if let idxAcc = prim["indices"] as? Int {
                    let idx = readIndexAccessor(idxAcc)
                    for k in stride(from: 0, to: idx.count - 2, by: 3) {
                        let i0 = idx[k], i1 = idx[k + 1], i2 = idx[k + 2]
                        if Int(max(i0, max(i1, i2))) < pos.count {
                            outIndices.append(baseV + i0)
                            outIndices.append(baseV + i1)
                            outIndices.append(baseV + i2)
                        }
                    }
                } else {
                    for k in stride(from: 0, to: pos.count - 2, by: 3) {
                        outIndices.append(baseV + UInt32(k))
                        outIndices.append(baseV + UInt32(k + 1))
                        outIndices.append(baseV + UInt32(k + 2))
                    }
                }
            }
        }

        func walkNode(_ nodeIdx: Int, parent: simd_float4x4) {
            guard nodeIdx >= 0, nodeIdx < nodes.count else { return }
            let node = nodes[nodeIdx]
            let world = parent * nodeLocalMatrix(node)
            if let meshIdx = node["mesh"] as? Int {
                appendMesh(meshIdx, world: world)
            }
            if let children = node["children"] as? [Int] {
                for c in children { walkNode(c, parent: world) }
            }
        }

        let sceneIdx = doc["scene"] as? Int ?? 0
        if sceneIdx < scenes.count, let rootNodes = scenes[sceneIdx]["nodes"] as? [Int] {
            for r in rootNodes { walkNode(r, parent: matrix_identity_float4x4) }
        } else {
            for i in 0..<nodes.count { walkNode(i, parent: matrix_identity_float4x4) }
        }

        return UniversalMeshLoader.RawGeometry(vertices: outVerts, normals: outNormals, colors: outColors, indices: outIndices)
    }
}
