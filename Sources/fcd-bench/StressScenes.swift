import Foundation

func makeStressCases() -> [StressCase] {
    let dt: Float = 1.0 / 300.0
    var cases = [StressCase]()

    // Lift-off & return: top layer separates beyond qR, then re-contacts while sliding.
    // Exercises EE pairs that only one of the two edges keeps in its Top-4 cache.
    let (r8, f8) = makeTwoLayerCloth(gridN: 64, size: 0.6, gap: 0.0045)
    let liftOff = Scenario(
        name: "8K Lift-Off & Return",
        restPos: r8, faces: f8, queryRadius: 0.0075, steps: 40, evalSteps: [28, 31, 34, 37, 39]
    ) { step in
        var out = r8
        let t = Float(step) * dt
        let n = 64 * 64
        let lift = 0.0045 * max(0.0, sin(Float.pi * Float(step) / 26.0))
        for idx in 0..<n {
            let v = n + idx
            let x = r8[v * 3], z = r8[v * 3 + 2]
            out[v * 3 + 0] = x + 0.15 * t
            out[v * 3 + 1] = r8[v * 3 + 1] + lift + 0.0022 * sin(14.0 * x + 22.0 * t) * cos(10.0 * z)
        }
        return out
    }
    cases.append(StressCase(scenario: liftOff, expectations: [
        StressExpectation(scene: liftOff.name, backend: "st-knn (hash s=2)", metric: "ee_crit", atLeast: 95.0, atMost: nil),
        StressExpectation(scene: liftOff.name, backend: "st-knn (hash s=1)", metric: "ee_crit", atLeast: 95.0, atMost: nil),
        StressExpectation(scene: liftOff.name, backend: "st-knn (hash s=2)", metric: "invalid", atLeast: nil, atMost: 0),
    ]))
    return cases
}
