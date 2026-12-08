import Foundation

// Two-layer cloth whose quads alternate diagonals (checkerboard), so interior vertices
// have valence 4 or 8 instead of the regular grid's 6 (typical of remeshed garments).
func makeIrregularTwoLayerCloth(gridN: Int, size: Float, gap: Float) -> ([Float], [UInt32]) {
    let (pos, _) = makeTwoLayerCloth(gridN: gridN, size: size, gap: gap)
    var faces = [UInt32]()
    let vertsPerLayer = gridN * gridN
    for layer in 0..<2 {
        let vOff = UInt32(layer * vertsPerLayer)
        for j in 0..<(gridN - 1) {
            for i in 0..<(gridN - 1) {
                let a = vOff + UInt32(j * gridN + i)
                let b = a + 1
                let c = a + UInt32(gridN)
                let d = c + 1
                if (i + j) % 2 == 1 {
                    faces.append(contentsOf: [a, c, d, a, d, b])
                } else {
                    faces.append(contentsOf: [a, c, b, b, c, d])
                }
            }
        }
    }
    return (pos, faces)
}

func makeStressCases() -> [StressCase] {
    let dt: Float = 1.0 / 300.0
    var cases = [StressCase]()

    let gridN = 96
    let (rIrr, fIrr) = makeIrregularTwoLayerCloth(gridN: gridN, size: 0.6, gap: 0.0045)
    let irregular = Scenario(
        name: "18K Irregular-Valence Shear",
        restPos: rIrr, faces: fIrr, queryRadius: 0.0075, steps: 30, evalSteps: [15, 20, 25, 29]
    ) { step in
        var out = rIrr
        let t = Float(step) * dt
        let n = gridN * gridN
        for layer in 0..<2 {
            let sign: Float = (layer == 0) ? 1.0 : -1.0
            for idx in 0..<n {
                let v = layer * n + idx
                let x = rIrr[v * 3], z = rIrr[v * 3 + 2]
                out[v * 3 + 0] = x + sign * 0.15 * t
                out[v * 3 + 1] = rIrr[v * 3 + 1] + 0.0032 * sin(12.0 * x + 18.0 * t * sign) * cos(10.0 * z)
                out[v * 3 + 2] = z + sign * 0.08 * sin(6.0 * t)
            }
        }
        return out
    }
    var ex = [StressExpectation]()
    for b in ["st-knn (hash s=2)", "st-knn (hash s=1)"] {
        ex.append(StressExpectation(scene: irregular.name, backend: b, metric: "invalid", atLeast: nil, atMost: 0))
        ex.append(StressExpectation(scene: irregular.name, backend: b, metric: "vt_top4", atLeast: 95.0, atMost: nil))
    }
    cases.append(StressCase(scenario: irregular, expectations: ex))
    return cases
}
