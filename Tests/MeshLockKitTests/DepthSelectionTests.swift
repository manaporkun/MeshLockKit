import XCTest
@testable import MeshLockKit

final class DepthSelectionTests: XCTestCase {
    func testRanksAndPrefixMatchSorting() {
        var state: UInt32 = 0x412897
        for n in [1, 2, 6, 8, 10, 25, 40, 221, 512, 4097] {
            let ramp = (0..<n).map { Float($0) - Float(n / 2) }
            let repeated = ramp.map { _ -> Float in
                state = state &* 1_664_525 &+ 1_013_904_223
                return Float((state >> 16) % 31)
            }
            for input in [ramp, Array(ramp.reversed()), repeated, Array(repeating: 0.6, count: n)] {
                let expected = input.sorted()
                for k in [0, n / 4, n / 2, n - 1] {
                    var samples = input
                    XCTAssertEqual(DepthSelection.sample(&samples, at: k), expected[k])
                    XCTAssertTrue(samples.prefix(k).allSatisfy { $0 <= expected[k] })
                    XCTAssertTrue(samples.suffix(n - k - 1).allSatisfy { $0 >= expected[k] })
                }
                guard n >= 8 else { continue }
                var samples = input
                let p08 = Int(Float(n) * 0.08), p30 = Int(Float(n) * 0.30)
                XCTAssertEqual(DepthSelection.sample(&samples, at: p30), expected[p30])
                XCTAssertEqual(DepthSelection.sample(&samples, at: p08, prefix: p30), expected[p08])
                for scale in [Float(n), Float(n - 1)] {
                    let lo = Int(scale * 0.05), hi = Int(scale * 0.95)
                    XCTAssertEqual(DepthSelection.span(&samples, low: lo, high: hi), expected[hi] - expected[lo])
                }
            }
        }
    }
}
