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

/// `fcd-prof --occ <metal file>...`: compile and print per-kernel max threads/threadgroup (register-limited).
func runOcc(device: MTLDevice, paths: [String]) {
    let opts = MTLCompileOptions()
    opts.languageVersion = .version3_0
    opts.fastMathEnabled = true
    for p in paths {
        let src = try! String(contentsOfFile: p, encoding: .utf8)
        let lib = try! device.makeLibrary(source: src, options: opts)
        for n in lib.functionNames.sorted() {
            let pso = try! device.makeComputePipelineState(function: lib.makeFunction(name: n)!)
            print("\(p.split(separator: "/").last!) \(n): maxThreads/TG=\(pso.maxTotalThreadsPerThreadgroup) simdWidth=\(pso.threadExecutionWidth) tgMem=\(pso.staticThreadgroupMemoryLength)")
        }
    }
}

/// `fcd-prof --ab <envVar> <srcA> <srcB> [runs]`: in-process interleaved A/B. Two engines are built with the
/// kernel source override env var set to A and B; steps alternate A/B (order flipped every step) so both
/// see the same GPU contention. Prints per-scene medians of per-step GPU ms and the B/A ratio.
func runAB(device: MTLDevice, envVar: String, a: String, b: String, runs: Int, backend: CollisionBackend) {
    let queue = device.makeCommandQueue()!
    let specs: [(String, Int, Int)] = backend == .bvh8 ? [("bvh8 s=1", 2, 1)] : [("st-knn s=2", 2, 1), ("st-knn s=1", 1, 1)]
    func med(_ x: [Double]) -> Double { let s = x.sorted(); return s.isEmpty ? 0 : s[s.count / 2] }
    for spec in specs {
        var sumA = 0.0, sumB = 0.0
        for sc in makeScenarios() {
            let mesh = CollisionMesh(restPositions: sc.restPos, faces: sc.faces)
            let frames = (0..<sc.steps).map { sc.makeFrame($0) }
            let cfg = CollisionConfig(backend: backend, queryRadius: sc.queryRadius, hashStride: spec.1, bvhStride: spec.2)
            setenv(envVar, a, 1); let eA = try! FastCollisionEngine(device: device, queue: queue, mesh: mesh, config: cfg)
            setenv(envVar, b, 1); let eB = try! FastCollisionEngine(device: device, queue: queue, mesh: mesh, config: cfg)
            unsetenv(envVar)
            var tA = [Double](), tB = [Double]()
            for _ in 0..<runs {
                eA.reset(); eB.reset()
                for s in 0..<sc.steps {
                    let order: [(FastCollisionEngine, Bool)] = (s & 1) == 0 ? [(eA, true), (eB, false)] : [(eB, false), (eA, true)]
                    for (eng, isA) in order {
                        let r = eng.detect(positions: frames[s], queryRadius: sc.queryRadius)
                        if s >= 5 { if isA { tA.append(r.gpuMs) } else { tB.append(r.gpuMs) } }
                    }
                }
            }
            let ma = med(tA), mb = med(tB)
            sumA += ma; sumB += mb
            print(String(format: "AB|%@|%@|A %.4f [min %.4f]|B %.4f [min %.4f]|B/A %.3f", spec.0 as NSString, sc.name as NSString, ma, tA.min()!, mb, tB.min()!, mb / ma))
        }
        print(String(format: "AB|%@|SUM|A %.4f|B %.4f|speedup A/B %.3fx", spec.0 as NSString, sumA, sumB, sumA / sumB))
    }
}

/// `fcd-prof --count <src>`: runs st-knn s=2 with an instrumented kernel source and prints per-edge-step averages
/// of the debug counters in pairCounts[2..9].
func runCount(device: MTLDevice, src: String) {
    setenv("FCD_STKNN_SRC", src, 1)
    let queue = device.makeCommandQueue()!
    for sc in makeScenarios() {
        let mesh = CollisionMesh(restPositions: sc.restPos, faces: sc.faces)
        let eng = try! FastCollisionEngine(device: device, queue: queue, mesh: mesh,
                                           config: CollisionConfig(backend: .stKnn, queryRadius: sc.queryRadius, hashStride: 2))
        let posBuf = device.makeBuffer(length: mesh.vertexCount * 12, options: .storageModeShared)!
        let pv = device.makeBuffer(length: eng.maxVtPairs * 4)!, pf = device.makeBuffer(length: eng.maxVtPairs * 4)!
        let e0 = device.makeBuffer(length: eng.maxEePairs * 4)!, e1 = device.makeBuffer(length: eng.maxEePairs * 4)!
        let cnt = device.makeBuffer(length: 64, options: .storageModeShared)!
        memset(cnt.contents(), 0, 64)
        eng.reset()
        for s in 0..<sc.steps {
            sc.makeFrame(s).withUnsafeBytes { posBuf.contents().copyMemory(from: $0.baseAddress!, byteCount: $0.count) }
            let cmd = queue.makeCommandBuffer()!
            let enc = cmd.makeComputeCommandEncoder(dispatchType: .concurrent)!
            eng.encodeDetect(encoder: enc, positions: posBuf, queryRadius: sc.queryRadius, vtPairV: pv, vtPairF: pf, eePair0: e0, eePair1: e1, counters: cnt)
            enc.endEncoding(); cmd.commit(); cmd.waitUntilCompleted()
        }
        let c = cnt.contents().bindMemory(to: UInt32.self, capacity: 16)
        let d = Double(mesh.edgeCount * sc.steps)
        print(String(format: "%@: per edge-step calls %.2f valid %.2f loaded %.2f gapPass %.2f dist %.2f insert %.2f | reachFace %.2f faceCands %.2f",
                     sc.name as NSString, Double(c[2]) / d, Double(c[3]) / d, Double(c[4]) / d, Double(c[5]) / d, Double(c[6]) / d, Double(c[7]) / d, Double(c[8]) / d, Double(c[9]) / d))
    }
}
