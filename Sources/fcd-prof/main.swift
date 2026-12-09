import Foundation
import Metal
import FastCollision

// Local-only per-kernel profiler: splits each dispatch into its own compute pass with
// stage-boundary timestamp sampling. Not part of any PR.

guard let device = MTLCreateSystemDefaultDevice() else { exit(2) }
let queue = device.makeCommandQueue()!
guard let tsSet = device.counterSets?.first(where: { $0.name == MTLCommonCounterSet.timestamp.rawValue }) else {
    print("no timestamp counter set"); exit(3)
}
print("# fcd-prof on \(device.name); stageBoundary=\(device.supportsCounterSampling(.atStageBoundary)) dispatchBoundary=\(device.supportsCounterSampling(.atDispatchBoundary))")

let sbDesc = MTLCounterSampleBufferDescriptor()
sbDesc.counterSet = tsSet
sbDesc.sampleCount = 64
sbDesc.storageMode = .shared
let sampleBuf = try! device.makeCounterSampleBuffer(descriptor: sbDesc)

// GPU tick -> ns calibration
let (c0, g0) = device.sampleTimestamps()
usleep(200_000)
let (c1, g1) = device.sampleTimestamps()
let nsPerTick = Double(c1 - c0) / Double(max(1, g1 - g0))

func median(_ a: [Double]) -> Double { if a.isEmpty { return 0 }; let s = a.sorted(); return s[s.count / 2] }

if let i = CommandLine.arguments.firstIndex(of: "--ab") {
    let a = CommandLine.arguments
    let env = a[i + 1]
    runAB(device: device, envVar: env, a: a[i + 2], b: a[i + 3], runs: a.count > i + 4 ? Int(a[i + 4])! : 5, backend: env.contains("BVH") ? .bvh8 : .stKnn); exit(0)
}
if let i = CommandLine.arguments.firstIndex(of: "--count") {
    runCount(device: device, src: CommandLine.arguments[i + 1]); exit(0)
}
if let i = CommandLine.arguments.firstIndex(of: "--occ") {
    runOcc(device: device, paths: Array(CommandLine.arguments[(i + 1)...])); exit(0)
}
if let i = CommandLine.arguments.firstIndex(of: "--dump"), i + 1 < CommandLine.arguments.count {
    runDump(device: device, path: CommandLine.arguments[i + 1]); exit(0)
}
let only = CommandLine.arguments.dropFirst().first
let scenarios = makeScenarios()
let specs: [(String, CollisionBackend, Int, Int)] = [
    ("bvh8 s=1", .bvh8, 2, 1),
    ("st-knn s=2", .stKnn, 2, 1),
    ("st-knn s=1", .stKnn, 1, 1),
]

// Floor: one trivial dispatch per command buffer
do {
    let src = "#include <metal_stdlib>\nusing namespace metal;\nkernel void k(device uint* a [[buffer(0)]], uint i [[thread_position_in_grid]]) { if (i == 0) a[0] = 1; }"
    let lib = try! device.makeLibrary(source: src, options: nil)
    let pso = try! device.makeComputePipelineState(function: lib.makeFunction(name: "k")!)
    let b = device.makeBuffer(length: 16)!
    for nd in [1, 3, 4] {
        var t = [Double]()
        for _ in 0..<200 {
            let cmd = queue.makeCommandBuffer()!
            let enc = cmd.makeComputeCommandEncoder(dispatchType: .concurrent)!
            for d in 0..<nd {
                enc.setComputePipelineState(pso); enc.setBuffer(b, offset: 0, index: 0)
                enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
                if d + 1 < nd { enc.memoryBarrier(scope: .buffers) }
            }
            enc.endEncoding(); cmd.commit(); cmd.waitUntilCompleted()
            t.append((cmd.gpuEndTime - cmd.gpuStartTime) * 1000)
        }
        print(String(format: "floor: %d trivial dispatch(es) + barriers: median %.4f ms", nd, median(t)))
    }
}

for sc in scenarios {
    if let o = only, !sc.name.contains(o) { continue }
    let mesh = CollisionMesh(restPositions: sc.restPos, faces: sc.faces)
    let frames = (0..<sc.steps).map { sc.makeFrame($0) }
    print("\n## \(sc.name) V=\(mesh.vertexCount) F=\(mesh.faceCount) E=\(mesh.edgeCount)")
    for spec in specs {
        let cfg = CollisionConfig(backend: spec.1, queryRadius: sc.queryRadius, hashStride: spec.2, bvhStride: spec.3)
        let eng = try! FastCollisionEngine(device: device, mesh: mesh, config: cfg)
        let posBuf = device.makeBuffer(length: mesh.vertexCount * 12, options: .storageModeShared)!
        let pv = device.makeBuffer(length: eng.maxVtPairs * 4)!, pf = device.makeBuffer(length: eng.maxVtPairs * 4)!
        let e0 = device.makeBuffer(length: eng.maxEePairs * 4)!, e1 = device.makeBuffer(length: eng.maxEePairs * 4)!
        let cnt = device.makeBuffer(length: 64)!

        var wholeMs = [Double]()
        var stageMs = [String: [Double]]()
        var stageSum = [Double]()
        for run in 0..<3 {
            eng.reset()
            for s in 0..<sc.steps {
                frames[s].withUnsafeBytes { posBuf.contents().copyMemory(from: $0.baseAddress!, byteCount: $0.count) }
                let profile = (run == 2)
                let cmd = queue.makeCommandBuffer()!
                var names = [String]()
                var cur: MTLComputeCommandEncoder
                if profile {
                    cur = cmd.makeComputeCommandEncoder(dispatchType: .concurrent)!
                    eng.stageHook = { name, e in
                        e.endEncoding()
                        let pd = MTLComputePassDescriptor()
                        pd.dispatchType = .concurrent
                        let idx = names.count
                        pd.sampleBufferAttachments[0].sampleBuffer = sampleBuf
                        pd.sampleBufferAttachments[0].startOfEncoderSampleIndex = idx * 2
                        pd.sampleBufferAttachments[0].endOfEncoderSampleIndex = idx * 2 + 1
                        names.append(name)
                        let ne = cmd.makeComputeCommandEncoder(descriptor: pd)!
                        cur = ne
                        return ne
                    }
                } else {
                    eng.stageHook = nil
                    cur = cmd.makeComputeCommandEncoder(dispatchType: .concurrent)!
                }
                eng.encodeDetect(encoder: cur, positions: posBuf, queryRadius: sc.queryRadius,
                                 vtPairV: pv, vtPairF: pf, eePair0: e0, eePair1: e1, counters: cnt)
                cur.endEncoding()
                cmd.commit(); cmd.waitUntilCompleted()
                if s < 5 { continue }
                if !profile {
                    wholeMs.append((cmd.gpuEndTime - cmd.gpuStartTime) * 1000)
                } else if !names.isEmpty {
                    let data = try! sampleBuf.resolveCounterRange(0..<(names.count * 2))!
                    let ts = data.withUnsafeBytes { Array($0.bindMemory(to: MTLCounterResultTimestamp.self)) }
                    var per = [String: Double]()
                    var sum = 0.0
                    for (i, n) in names.enumerated() {
                        let a = ts[i * 2].timestamp, b = ts[i * 2 + 1].timestamp
                        let ms = (b > a && a != MTLCounterErrorValue) ? Double(b - a) * nsPerTick / 1e6 : 0
                        per[n, default: 0] += ms
                        sum += ms
                    }
                    for (n, v) in per { stageMs[n, default: []].append(v) }
                    stageSum.append(sum)
                }
            }
        }
        var line = String(format: "%-11@ whole(1 enc) med %.4f ms [min %.4f max %.4f] | split-sum med %.4f |", spec.0 as NSString, median(wholeMs), wholeMs.min() ?? 0, wholeMs.max() ?? 0, median(stageSum))
        for n in stageMs.keys.sorted() {
            line += String(format: " %@ %.4f (n=%d)", n.replacingOccurrences(of: "pso", with: "") as NSString, median(stageMs[n]!), stageMs[n]!.count)
        }
        print(line)
    }
}
