import Foundation
import BrawlCore

func XCTAssertEqual<T: Equatable>(_ actual: T, _ expected: T) {
    precondition(actual == expected, "Expected \(expected), got \(actual)")
}
func XCTAssertThrowsError<T>(_ expression: @autoclosure () throws -> T, _ message: String = "") {
    do { _ = try expression() } catch { return }
    preconditionFailure("Expected rejection: \(message)")
}
func XCTAssertTrue(_ value: Bool) { precondition(value) }
func XCTAssertFalse(_ value: Bool) { precondition(!value) }

struct ControlsTests {
    func testOnlyGameControlKeys() throws {
        XCTAssertEqual(try parseKeys("D, space"), ["d", "space"])
        XCTAssertEqual(try parseKeys("none"), [])
        for unsafe in ["cmd,q", "escape", "d,d", "d,", "", "return", "option"] {
            XCTAssertThrowsError(try parseKeys(unsafe), unsafe)
        }
    }
    func testNoUnboundedActions() throws {
        for value in ["nan", "inf", "-1", "1001", "hello"] {
            XCTAssertThrowsError(try boundedNumber(value, name: "ms", range: 10...1000))
        }
        XCTAssertEqual(try boundedNumber("100", name: "ms", range: 10...1000), 100)
    }
    func testAmbiguousCLIRejected() throws {
        for args in [["--ms"], ["--ms", "10", "--ms", "20"], ["--unknown", "x"], ["--ms", "--keys"]] {
            XCTAssertThrowsError(try validateOptions(args, allowed: ["--ms", "--keys"]))
        }
        XCTAssertEqual(try validateOptions(["--keys", "d", "--ms", "50"], allowed: ["--keys", "--ms"])["--ms"], "50")
    }
    func testUnrelatedAppsExcluded() {
        XCTAssertTrue(isBrawlhalla(name: "Brawlhalla", bundleID: "air.com.ubisoft.game"))
        XCTAssertFalse(isBrawlhalla(name: "Arc", bundleID: "company.thebrowser.Browser"))
        XCTAssertFalse(isBrawlhalla(name: "Steam", bundleID: "com.valvesoftware.steam"))
    }
}

@main struct CheckRunner {
    static func main() throws {
        let tests = ControlsTests()
        try tests.testOnlyGameControlKeys()
        try tests.testNoUnboundedActions()
        try tests.testAmbiguousCLIRejected()
        tests.testUnrelatedAppsExcluded()
        print("PASS: control allowlist, duration bounds, CLI ambiguity, application targeting")
    }
}
