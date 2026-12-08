import Foundation

/// Opt-in regression suite (`fcd-bench --stress`). These scenes are NOT part of the 5-scene
/// leaderboard; each one targets a specific failure mode and carries hard pass/fail expectations.
struct StressExpectation {
    let scene: String
    let backend: String
    let metric: String      // JSON key: vt_crit, ee_crit, vt_top4, ee_top4, bloat, invalid
    let atLeast: Double?
    let atMost: Double?
}

struct StressCase {
    let scenario: Scenario
    let expectations: [StressExpectation]
}

let stressCases: [StressCase] = makeStressCases()

func makeStressScenarios() -> [Scenario] {
    stressCases.map { $0.scenario }
}

/// Returns true when every stress expectation holds.
func checkStressExpectations(_ scenes: [[String: Any]]) -> Bool {
    var ok = true
    print("### Stress Expectations")
    print("| Scene | Backend | Metric | Value | Expected | Result |")
    print("|---|---|---|---:|---|---|")
    for c in stressCases {
        for ex in c.expectations {
            let rows = scenes.first { ($0["name"] as? String) == ex.scene }?["results"] as? [[String: Any]] ?? []
            guard let row = rows.first(where: { ($0["backend"] as? String) == ex.backend }) else {
                print("| \(ex.scene) | \(ex.backend) | \(ex.metric) | - | - | MISSING |")
                ok = false
                continue
            }
            let value = (row[ex.metric] as? Double) ?? Double((row[ex.metric] as? Int) ?? 0)
            var pass = true
            var expStr = ""
            if let lo = ex.atLeast { pass = pass && value >= lo; expStr += ">= \(lo)" }
            if let hi = ex.atMost { pass = pass && value <= hi; expStr += (expStr.isEmpty ? "" : ", ") + "<= \(hi)" }
            if !pass { ok = false }
            print("| \(ex.scene) | \(ex.backend) | \(ex.metric) | \(String(format: "%.2f", value)) | \(expStr) | \(pass ? "PASS" : "FAIL") |")
        }
    }
    print("")
    return ok
}
