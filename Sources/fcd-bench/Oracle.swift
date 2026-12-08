import Foundation
import simd
import FastCollision

/// Frozen, independent exact CPU spatial-hash oracle for VT and EE self-collision.
/// Never depends on StKnn.metal or Bvh8.metal so both GPU backends are graded fairly.
struct ExactOracleResult {
    /// Exact VT pairs within queryRadius (per-vertex Top-K closest, K=4)
    let vtTopK: Set<UInt64>
    /// Exact critical VT pairs with d < 0.5 * queryRadius (per-vertex Top-K)
    let vtCrit: Set<UInt64>
    /// Exact EE pairs within queryRadius (canonical e0 < e1, per-edge Top-K)
    let eeTopK: Set<UInt64>
    /// Exact critical EE pairs with d < 0.5 * queryRadius (canonical e0 < e1)
    let eeCrit: Set<UInt64>
    /// Total exact pairs within queryRadius (for bloat ratio)
    let vtAllCount: Int
    let eeAllCount: Int
}

enum ExactCpuOracle {
    @inline(__always)
    static func packKey(_ a: UInt32, _ b: UInt32) -> UInt64 {
        (UInt64(a) << 32) | UInt64(b)
    }

    @inline(__always)
    static func readV3(_ pos: [Float], _ i: Int) -> SIMD3<Float> {
        SIMD3<Float>(pos[i * 3], pos[i * 3 + 1], pos[i * 3 + 2])
    }

    @inline(__always)
    static func triDistSq(_ a: SIMD3<Float>, _ b: SIMD3<Float>, _ c: SIMD3<Float>, _ p: SIMD3<Float>) -> Float {
        let ab = b - a, ac = c - a, ap = p - a
        let d1 = simd_dot(ab, ap), d2 = simd_dot(ac, ap)
        if d1 <= 0 && d2 <= 0 { return simd_length_squared(ap) }
        let bp = p - b
        let d3 = simd_dot(ab, bp), d4 = simd_dot(ac, bp)
        if d3 >= 0 && d4 <= d3 { return simd_length_squared(bp) }
        let vc = d1 * d4 - d3 * d2
        if vc <= 0 && d1 >= 0 && d3 <= 0 {
            return simd_length_squared(ap - (d1 / (d1 - d3)) * ab)
        }
        let cp = p - c
        let d5 = simd_dot(ab, cp), d6 = simd_dot(ac, cp)
        if d6 >= 0 && d5 <= d6 { return simd_length_squared(cp) }
        let vb = d5 * d2 - d1 * d6
        if vb <= 0 && d2 >= 0 && d6 <= 0 {
            return simd_length_squared(ap - (d2 / (d2 - d6)) * ac)
        }
        let va = d3 * d6 - d5 * d4
        if va <= 0 && (d4 - d3) >= 0 && (d5 - d6) >= 0 {
            let w = (d4 - d3) / ((d4 - d3) + (d5 - d6))
            return simd_length_squared(bp - w * (c - b))
        }
        let denom = 1.0 / (va + vb + vc)
        let diff = ap - ab * (vb * denom) - ac * (vc * denom)
        return simd_length_squared(diff)
    }

    @inline(__always)
    static func edgeDistSq(_ p1: SIMD3<Float>, _ q1: SIMD3<Float>, _ p2: SIMD3<Float>, _ q2: SIMD3<Float>) -> Float {
        let d1 = q1 - p1, d2 = q2 - p2, r = p1 - p2
        let a = simd_dot(d1, d1), e = simd_dot(d2, d2), f = simd_dot(d2, r)
        var s: Float = 0, t: Float = 0
        let eps: Float = 1e-12
        if a <= eps && e <= eps { return simd_length_squared(r) }
        if a <= eps {
            t = min(max(f / max(e, eps), 0), 1)
        } else {
            let c = simd_dot(d1, r)
            if e <= eps {
                s = min(max(-c / max(a, eps), 0), 1)
            } else {
                let b = simd_dot(d1, d2)
                let denom = a * e - b * b
                s = (denom > 1e-12 * a * e) ? min(max((b * f - c * e) / denom, 0), 1) : 0
                t = (b * s + f) / e
                if t < 0 { t = 0; s = min(max(-c / a, 0), 1) }
                else if t > 1 { t = 1; s = min(max((b - c) / a, 0), 1) }
            }
        }
        return simd_length_squared((p1 + d1 * s) - (p2 + d2 * t))
    }

    @inline(__always)
    static func cellKey(_ x: Int32, _ y: Int32, _ z: Int32) -> Int64 {
        (Int64(x & 0x1FFFFF) << 42) | (Int64(y & 0x1FFFFF) << 21) | Int64(z & 0x1FFFFF)
    }

    @inline(__always)
    static func is1Ring(_ adj8: [UInt32], _ v: Int, _ target: UInt32) -> Bool {
        let base = v * 8
        for k in 0..<8 {
            let nb = adj8[base + k]
            if nb == UInt32.max { return false }
            if nb == target { return true }
        }
        return false
    }

    /// Compute exact VT + EE ground truth on a single frame using an exact CPU 3D spatial hash.
    static func evaluate(mesh: CollisionMesh, pos: [Float], queryRadius: Float, topK: Int = 4, creaseRadius: Float = 0.0024) -> ExactOracleResult {
        let creaseR2 = creaseRadius * creaseRadius
        let vCount = mesh.vertexCount
        let fCount = mesh.faceCount
        let eCount = mesh.edgeCount
        let r = queryRadius
        let r2 = r * r
        let critR2 = (0.5 * r) * (0.5 * r)
        let cell = max(r * 1.5, mesh.avgEdgeLen * 1.5)
        let invCell = 1.0 / cell

        // 1) Exact Face Hash (insert every cell overlapped by each triangle's AABB)
        var faceGrid = [Int64: [Int]]()
        faceGrid.reserveCapacity(fCount * 2)
        for f in 0..<fCount {
            let a = readV3(pos, Int(mesh.faces[f * 3]))
            let b = readV3(pos, Int(mesh.faces[f * 3 + 1]))
            let c = readV3(pos, Int(mesh.faces[f * 3 + 2]))
            let lo = simd_min(a, simd_min(b, c))
            let hi = simd_max(a, simd_max(b, c))
            let x0 = Int32(floor(lo.x * invCell)), x1 = Int32(floor(hi.x * invCell))
            let y0 = Int32(floor(lo.y * invCell)), y1 = Int32(floor(hi.y * invCell))
            let z0 = Int32(floor(lo.z * invCell)), z1 = Int32(floor(hi.z * invCell))
            for gz in z0...z1 {
                for gy in y0...y1 {
                    for gx in x0...x1 {
                        faceGrid[cellKey(gx, gy, gz), default: []].append(f)
                    }
                }
            }
        }

        // Exact VT query
        var vtTopK = Set<UInt64>()
        var vtCrit = Set<UInt64>()
        var vtAllCount = 0
        var seenStamp = [Int32](repeating: -1, count: fCount)

        for v in 0..<vCount {
            let p = readV3(pos, v)
            let vu = UInt32(v)
            let x0 = Int32(floor((p.x - r) * invCell)), x1 = Int32(floor((p.x + r) * invCell))
            let y0 = Int32(floor((p.y - r) * invCell)), y1 = Int32(floor((p.y + r) * invCell))
            let z0 = Int32(floor((p.z - r) * invCell)), z1 = Int32(floor((p.z + r) * invCell))

            var hits = [(Float, UInt32)]()
            let stamp = Int32(v)
            for gz in z0...z1 {
                for gy in y0...y1 {
                    for gx in x0...x1 {
                        guard let list = faceGrid[cellKey(gx, gy, gz)] else { continue }
                        for f in list {
                            if seenStamp[f] == stamp { continue }
                            seenStamp[f] = stamp
                            let f0 = mesh.faces[f * 3], f1 = mesh.faces[f * 3 + 1], f2 = mesh.faces[f * 3 + 2]
                            if f0 == vu || f1 == vu || f2 == vu { continue }
                            let a = readV3(pos, Int(f0)), b = readV3(pos, Int(f1)), c = readV3(pos, Int(f2))
                            let d2 = triDistSq(a, b, c, p)
                            if d2 >= r2 { continue }
                            // Match 1-ring exclusion with crease guard
                            let isAdj = is1Ring(mesh.vertAdj8, v, f0) || is1Ring(mesh.vertAdj8, v, f1) || is1Ring(mesh.vertAdj8, v, f2)
                            if isAdj && d2 >= creaseR2 { continue }
                            hits.append((d2, UInt32(f)))
                        }
                    }
                }
            }
            if hits.isEmpty { continue }
            vtAllCount += hits.count
            hits.sort { $0.0 < $1.0 }
            for i in 0..<min(topK, hits.count) {
                let k = packKey(vu, hits[i].1)
                vtTopK.insert(k)
                if hits[i].0 < critR2 { vtCrit.insert(k) }
            }
        }

        // 2) Exact Edge Hash
        var edgeGrid = [Int64: [Int]]()
        edgeGrid.reserveCapacity(eCount * 2)
        for e in 0..<eCount {
            let a = readV3(pos, Int(mesh.edges[e * 2]))
            let b = readV3(pos, Int(mesh.edges[e * 2 + 1]))
            let lo = simd_min(a, b), hi = simd_max(a, b)
            let x0 = Int32(floor(lo.x * invCell)), x1 = Int32(floor(hi.x * invCell))
            let y0 = Int32(floor(lo.y * invCell)), y1 = Int32(floor(hi.y * invCell))
            let z0 = Int32(floor(lo.z * invCell)), z1 = Int32(floor(hi.z * invCell))
            for gz in z0...z1 {
                for gy in y0...y1 {
                    for gx in x0...x1 {
                        edgeGrid[cellKey(gx, gy, gz), default: []].append(e)
                    }
                }
            }
        }

        // Exact EE query (canonical e0 < e1)
        var eeTopK = Set<UInt64>()
        var eeCrit = Set<UInt64>()
        var eeAllCount = 0
        var seenE = [Int32](repeating: -1, count: eCount)

        for e in 0..<eCount {
            let u0 = mesh.edges[e * 2], u1 = mesh.edges[e * 2 + 1]
            let p0 = readV3(pos, Int(u0)), p1 = readV3(pos, Int(u1))
            let lo = simd_min(p0, p1), hi = simd_max(p0, p1)
            let x0 = Int32(floor((lo.x - r) * invCell)), x1 = Int32(floor((hi.x + r) * invCell))
            let y0 = Int32(floor((lo.y - r) * invCell)), y1 = Int32(floor((hi.y + r) * invCell))
            let z0 = Int32(floor((lo.z - r) * invCell)), z1 = Int32(floor((hi.z + r) * invCell))

            var hits = [(Float, UInt32)]()
            let stamp = Int32(e)
            for gz in z0...z1 {
                for gy in y0...y1 {
                    for gx in x0...x1 {
                        guard let list = edgeGrid[cellKey(gx, gy, gz)] else { continue }
                        for o in list {
                            if o <= e || seenE[o] == stamp { continue }
                            seenE[o] = stamp
                            let v0 = mesh.edges[o * 2], v1 = mesh.edges[o * 2 + 1]
                            if u0 == v0 || u0 == v1 || u1 == v0 || u1 == v1 { continue }
                            let q0 = readV3(pos, Int(v0)), q1 = readV3(pos, Int(v1))
                            let d2 = edgeDistSq(p0, p1, q0, q1)
                            if d2 >= r2 { continue }
                            let isAdj = is1Ring(mesh.vertAdj8, Int(u0), v0) || is1Ring(mesh.vertAdj8, Int(u0), v1) ||
                                        is1Ring(mesh.vertAdj8, Int(u1), v0) || is1Ring(mesh.vertAdj8, Int(u1), v1)
                            if isAdj && d2 >= creaseR2 { continue }
                            hits.append((d2, UInt32(o)))
                        }
                    }
                }
            }
            if hits.isEmpty { continue }
            eeAllCount += hits.count
            hits.sort { $0.0 < $1.0 }
            for i in 0..<min(topK, hits.count) {
                let k = packKey(UInt32(e), hits[i].1)
                eeTopK.insert(k)
                if hits[i].0 < critR2 { eeCrit.insert(k) }
            }
        }

        return ExactOracleResult(
            vtTopK: vtTopK,
            vtCrit: vtCrit,
            eeTopK: eeTopK,
            eeCrit: eeCrit,
            vtAllCount: vtAllCount,
            eeAllCount: eeAllCount
        )
    }
}
