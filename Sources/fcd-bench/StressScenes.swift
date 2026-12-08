import Foundation

func makeStressCases() -> [StressCase] {
    let dt: Float = 1.0 / 300.0
    var cases = [StressCase]()

    // 32K Two-Layer Shear, short run: checks GPU memory held by one engine (all buffers it allocates).
    let gridN = 128
    let (r32, f32) = makeTwoLayerCloth(gridN: gridN, size: 0.6, gap: 0.0045)
    let mem = Scenario(
        name: "32K Two-Layer Shear (memory)",
        restPos: r32, faces: f32, queryRadius: 0.0075, steps: 12, evalSteps: [11]
    ) { step in
        var out = r32
        let t = Float(step) * dt
        let n = gridN * gridN
        for layer in 0..<2 {
            let sign: Float = (layer == 0) ? 1.0 : -1.0
            for idx in 0..<n {
                let v = layer * n + idx
                let x = r32[v * 3], z = r32[v * 3 + 2]
                out[v * 3 + 0] = x + sign * 0.15 * t
                out[v * 3 + 1] = r32[v * 3 + 1] + 0.0032 * sin(12.0 * x + 18.0 * t * sign) * cos(10.0 * z)
                out[v * 3 + 2] = z + sign * 0.08 * sin(6.0 * t)
            }
        }
        return out
    }
    cases.append(StressCase(scenario: mem, expectations: [
        StressExpectation(scene: mem.name, backend: "st-knn (hash s=2)", metric: "engine_mb", atLeast: nil, atMost: 30.0),
    ]))
    return cases
}
