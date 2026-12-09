import Foundation
import Metal
import FastCollision

/// `fcd-prof --dump <file>`: writes a digest of every step's sorted VT and EE pair sets for all
/// scenes/backends, so two builds can be compared for bit-identical detection output.
func runDump(device: MTLDevice, path: String) {
    var out = ""
    let specs: [(String, CollisionBackend, Int, Int)] = [
        ("bvh8 s=1", .bvh8, 2, 1), ("bvh8 s=2", .bvh8, 2, 2),
        ("st-knn s=2", .stKnn, 2, 1), ("st-knn s=1", .stKnn, 1, 1),
    ]
    for sc in makeScenarios() {
        let mesh = CollisionMesh(restPositions: sc.restPos, faces: sc.faces)
        for spec in specs {
            let cfg = CollisionConfig(backend: spec.1, queryRadius: sc.queryRadius, hashStride: spec.2, bvhStride: spec.3)
            let eng = try! FastCollisionEngine(device: device, mesh: mesh, config: cfg)
            eng.reset()
            var differ = 0
            for s in 0..<sc.steps {
                let r = eng.detect(positions: sc.makeFrame(s), queryRadius: sc.queryRadius)
                var vt = [UInt64](); vt.reserveCapacity(r.vtV.count)
                for k in 0..<r.vtV.count { vt.append(UInt64(r.vtV[k]) << 32 | UInt64(r.vtF[k])) }
                var ee = [UInt64](); ee.reserveCapacity(r.ee0.count)
                for k in 0..<r.ee0.count { ee.append(UInt64(min(r.ee0[k], r.ee1[k])) << 32 | UInt64(max(r.ee0[k], r.ee1[k]))) }
                vt.sort(); ee.sort()
                var h: UInt64 = 1469598103934665603
                for x in vt { h = (h ^ x) &* 1099511628211 }
                var g: UInt64 = 1469598103934665603
                for x in ee { g = (g ^ x) &* 1099511628211 }
                out += "\(sc.name)|\(spec.0)|\(s)|vt=\(vt.count):\(String(h, radix: 16))|ee=\(ee.count):\(String(g, radix: 16))\n"
                differ += 1
            }
        }
    }
    try! out.write(toFile: path, atomically: true, encoding: .utf8)
    print("wrote \(path)")
}
