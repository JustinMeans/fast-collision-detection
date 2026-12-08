import Foundation

func makeStressCases() -> [StressCase] {
    let dt: Float = 1.0 / 300.0
    var cases = [StressCase]()

    // Dense, nearly static two-layer stack: ~1.9 mm edges vs a 12.9 mm hash cell, so each
    // 8-slot bucket receives ~100+ face centroids and overflows every frame.
    let gridN = 160
    let (rQ, fQ) = makeTwoLayerCloth(gridN: gridN, size: 0.3, gap: 0.003)
    let quiet = Scenario(
        name: "51K Dense Quiet Stack",
        restPos: rQ, faces: fQ, queryRadius: 0.0075, steps: 40, evalSteps: [8, 16, 24, 32, 39]
    ) { step in
        var out = rQ
        let t = Float(step) * dt
        let n = gridN * gridN
        for v in n..<(2 * n) {
            let x = rQ[v * 3], z = rQ[v * 3 + 2]
            out[v * 3 + 1] = rQ[v * 3 + 1] + 0.0005 * sin(14.0 * x + 6.0 * t) * cos(10.0 * z)
        }
        return out
    }
    cases.append(StressCase(scenario: quiet, expectations: [
        StressExpectation(scene: quiet.name, backend: "st-knn (hash s=2)", metric: "vt_crit", atLeast: 59.0, atMost: nil),
        StressExpectation(scene: quiet.name, backend: "st-knn (hash s=1)", metric: "vt_crit", atLeast: 67.0, atMost: nil),
    ]))
    return cases
}
