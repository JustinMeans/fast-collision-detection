import Foundation

// "8K Single-Layer Fold" with every length (mesh, motion, qR, crease radius) scaled by `s`.
// A unit-consistent detector must score the same at any scale.
func makeScaledFold(scale s: Float) -> Scenario {
    let dt: Float = 1.0 / 300.0
    let (rFold, fFold) = makeSingleLayerCloth(gridN: 90, size: 0.6)
    var sc = Scenario(
        name: "8K Single-Layer Fold (x\(s) scale)",
        restPos: rFold.map { $0 * s }, faces: fFold, queryRadius: 0.0075 * s, steps: 30, evalSteps: [15, 20, 25, 29]
    ) { step in
        var out = rFold
        let t = Float(step) * dt
        let bendR: Float = 0.0022
        let slide = 0.06 * sin(10.0 * t)
        for v in 0..<(90 * 90) {
            let x = rFold[v * 3], z = rFold[v * 3 + 2]
            if x < -bendR {
                out[v * 3 + 0] = -x - bendR
                out[v * 3 + 1] = 0.0
            } else if x <= bendR {
                let ang = ((x + bendR) / (2.0 * bendR)) * Float.pi
                out[v * 3 + 0] = -sin(ang) * bendR
                out[v * 3 + 1] = (1.0 - cos(ang)) * bendR
            } else {
                out[v * 3 + 0] = (x - bendR) + slide
                out[v * 3 + 1] = 2.0 * bendR + 0.0018 * sin(14.0 * x + 16.0 * t) * cos(10.0 * z)
            }
            out[v * 3 + 2] = z
        }
        return out.map { $0 * s }
    }
    sc.creaseRadius = 0.0024 * s
    return sc
}

func makeStressCases() -> [StressCase] {
    var cases = [StressCase]()
    let small = makeScaledFold(scale: 0.1)
    let large = makeScaledFold(scale: 10.0)
    for sc in [small, large] {
        cases.append(StressCase(scenario: sc, expectations: [
            StressExpectation(scene: sc.name, backend: "st-knn (hash s=2)", metric: "vt_crit", atLeast: 99.0, atMost: nil),
            StressExpectation(scene: sc.name, backend: "st-knn (hash s=2)", metric: "vt_top4", atLeast: 95.0, atMost: nil),
            StressExpectation(scene: sc.name, backend: "st-knn (hash s=1)", metric: "vt_crit", atLeast: 99.0, atMost: nil),
            StressExpectation(scene: sc.name, backend: "st-knn (hash s=1)", metric: "vt_top4", atLeast: 95.0, atMost: nil),
        ]))
    }
    return cases
}
