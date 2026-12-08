import Foundation
import Metal
import FastCollision

struct Scenario {
    let name: String
    let restPos: [Float]
    let faces: [UInt32]
    let queryRadius: Float
    let steps: Int
    let evalSteps: [Int]
    let makeFrame: (Int) -> [Float]
}

func makeTwoLayerCloth(gridN: Int, size: Float = 0.6, gap: Float = 0.0045) -> ([Float], [UInt32]) {
    var pos = [Float]()
    var faces = [UInt32]()
    let vertsPerLayer = gridN * gridN
    pos.reserveCapacity(vertsPerLayer * 2 * 3)
    faces.reserveCapacity((gridN - 1) * (gridN - 1) * 4 * 3)

    for layer in 0..<2 {
        let yBase = Float(layer) * gap
        for j in 0..<gridN {
            for i in 0..<gridN {
                let u = Float(i) / Float(gridN - 1) - 0.5
                let v = Float(j) / Float(gridN - 1) - 0.5
                pos.append(u * size)
                pos.append(yBase)
                pos.append(v * size)
            }
        }
        let vOff = UInt32(layer * vertsPerLayer)
        for j in 0..<(gridN - 1) {
            for i in 0..<(gridN - 1) {
                let a = vOff + UInt32(j * gridN + i)
                let b = a + 1
                let c = a + UInt32(gridN)
                let d = c + 1
                faces.append(contentsOf: [a, c, b, b, c, d])
            }
        }
    }
    return (pos, faces)
}

func makeSingleLayerCloth(gridN: Int, size: Float = 0.6) -> ([Float], [UInt32]) {
    var pos = [Float]()
    var faces = [UInt32]()
    pos.reserveCapacity(gridN * gridN * 3)
    faces.reserveCapacity((gridN - 1) * (gridN - 1) * 2 * 3)
    for j in 0..<gridN {
        for i in 0..<gridN {
            let u = Float(i) / Float(gridN - 1) - 0.5
            let v = Float(j) / Float(gridN - 1) - 0.5
            pos.append(u * size)
            pos.append(0.0)
            pos.append(v * size)
        }
    }
    for j in 0..<(gridN - 1) {
        for i in 0..<(gridN - 1) {
            let a = UInt32(j * gridN + i)
            let b = a + 1
            let c = a + UInt32(gridN)
            let d = c + 1
            faces.append(contentsOf: [a, c, b, b, c, d])
        }
    }
    return (pos, faces)
}

func makeScenarios() -> [Scenario] {
    let dt: Float = 1.0 / 300.0

    // S1: 8K Two-Layer Shear
    let (r8, f8) = makeTwoLayerCloth(gridN: 64, size: 0.6, gap: 0.0045)
    let s1 = Scenario(
        name: "8K Two-Layer Shear",
        restPos: r8, faces: f8, queryRadius: 0.0075, steps: 30, evalSteps: [15, 20, 25, 29]
    ) { step in
        var out = r8
        let t = Float(step) * dt
        let n = 64 * 64
        for layer in 0..<2 {
            let sign: Float = (layer == 0) ? 1.0 : -1.0
            for idx in 0..<n {
                let v = layer * n + idx
                let x = r8[v * 3], z = r8[v * 3 + 2]
                out[v * 3 + 0] = x + sign * 0.15 * t
                out[v * 3 + 1] = r8[v * 3 + 1] + 0.0032 * sin(12.0 * x + 18.0 * t * sign) * cos(10.0 * z)
                out[v * 3 + 2] = z + sign * 0.08 * sin(6.0 * t)
            }
        }
        return out
    }

    // S2: 8K Folding Impact (top layer drops from 1.6 cm down onto bottom layer)
    let s2 = Scenario(
        name: "8K Folding Impact",
        restPos: r8, faces: f8, queryRadius: 0.0075, steps: 30, evalSteps: [18, 22, 26, 29]
    ) { step in
        var out = r8
        let t = Float(step) * dt
        let n = 64 * 64
        let drop = max(0.0, 0.016 - 0.35 * t)
        for idx in 0..<n {
            let v = n + idx
            let x = r8[v * 3], z = r8[v * 3 + 2]
            out[v * 3 + 1] = r8[v * 3 + 1] + drop + 0.0022 * sin(14.0 * x + 22.0 * t) * cos(10.0 * z)
        }
        return out
    }

    // S3: 8K Single-Layer Self-Fold (sharp 2.2mm U-crease testing 1-ring exclusion & crease guard)
    let (rFold, fFold) = makeSingleLayerCloth(gridN: 90, size: 0.6)
    let s3 = Scenario(
        name: "8K Single-Layer Fold",
        restPos: rFold, faces: fFold, queryRadius: 0.0075, steps: 30, evalSteps: [15, 20, 25, 29]
    ) { step in
        var out = rFold
        let t = Float(step) * dt
        let vCnt = 90 * 90
        let bendR: Float = 0.0022
        let slide = 0.06 * sin(10.0 * t)
        for v in 0..<vCnt {
            let x = rFold[v * 3]
            let z = rFold[v * 3 + 2]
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
        return out
    }

    // S4: 8K Rotated High-Speed Crossing (adversarial: 45-deg tilted, smaller scale & qR=0.005, faster shear!)
    let (rRotBase, fRot) = makeTwoLayerCloth(gridN: 64, size: 0.42, gap: 0.0032)
    let cosA: Float = 0.70710678, sinA: Float = 0.70710678
    let cosB: Float = 0.86602540, sinB: Float = 0.5
    func rotPoint(_ x: Float, _ y: Float, _ z: Float) -> (Float, Float, Float) {
        // Rotate 45 deg around Z, then 30 deg around X -> fully non-axis-aligned!
        let x1 = x * cosA - y * sinA
        let y1 = x * sinA + y * cosA
        let y2 = y1 * cosB - z * sinB
        let z2 = y1 * sinB + z * cosB
        return (x1, y2, z2)
    }
    var rRot = rRotBase
    for v in 0..<(rRotBase.count / 3) {
        let p = rotPoint(rRotBase[v * 3], rRotBase[v * 3 + 1], rRotBase[v * 3 + 2])
        rRot[v * 3] = p.0; rRot[v * 3 + 1] = p.1; rRot[v * 3 + 2] = p.2
    }
    let s4 = Scenario(
        name: "8K Rotated Crossing",
        restPos: rRot, faces: fRot, queryRadius: 0.0050, steps: 30, evalSteps: [15, 20, 25, 29]
    ) { step in
        var out = rRot
        let t = Float(step) * dt
        let n = 64 * 64
        for layer in 0..<2 {
            let sign: Float = (layer == 0) ? 1.0 : -1.0
            for idx in 0..<n {
                let v = layer * n + idx
                let bx = rRotBase[v * 3], by = rRotBase[v * 3 + 1], bz = rRotBase[v * 3 + 2]
                let lx = bx + sign * 0.24 * t
                let ly = by + 0.0022 * sin(18.0 * bx + 26.0 * t * sign) * cos(14.0 * bz)
                let lz = bz - sign * 0.16 * t
                let p = rotPoint(lx, ly, lz)
                out[v * 3] = p.0; out[v * 3 + 1] = p.1; out[v * 3 + 2] = p.2
            }
        }
        return out
    }

    // S5: 32K Two-Layer Shear (large-mesh GPU bandwidth & scaling test)
    let (r32, f32) = makeTwoLayerCloth(gridN: 128, size: 0.6, gap: 0.0045)
    let s5 = Scenario(
        name: "32K Two-Layer Shear",
        restPos: r32, faces: f32, queryRadius: 0.0075, steps: 25, evalSteps: [15, 20, 24]
    ) { step in
        var out = r32
        let t = Float(step) * dt
        let n = 128 * 128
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

    return [s1, s2, s3, s4, s5]
}

