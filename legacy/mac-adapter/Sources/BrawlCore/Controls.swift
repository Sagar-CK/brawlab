import Foundation

public enum BrawlError: Error, CustomStringConvertible {
    case invalid(String)
    public var description: String {
        switch self { case .invalid(let message): return message }
    }
}

// macOS physical key codes. These are control keys, never arbitrary text or shortcuts.
public let controlKeys: [String: UInt16] = [
    "a": 0, "s": 1, "d": 2, "f": 3, "h": 4, "g": 5,
    "z": 6, "x": 7, "c": 8, "v": 9, "b": 11, "q": 12,
    "w": 13, "e": 14, "r": 15, "y": 16, "t": 17,
    "o": 31, "u": 32, "i": 34, "p": 35, "l": 37,
    "j": 38, "k": 40, "n": 45, "m": 46, "space": 49,
    "left": 123, "right": 124, "down": 125, "up": 126
]

public func parseKeys(_ text: String) throws -> [String] {
    if text == "none" { return [] }
    let keys = text.lowercased().split(separator: ",", omittingEmptySubsequences: false)
        .map { $0.trimmingCharacters(in: .whitespaces) }
    guard !keys.isEmpty, keys.allSatisfy({ controlKeys[$0] != nil }) else {
        throw BrawlError.invalid("Unknown control key. Use comma-separated letters, arrows, space, or none.")
    }
    guard Set(keys).count == keys.count else {
        throw BrawlError.invalid("Duplicate keys are not allowed.")
    }
    return keys.sorted()
}

public func boundedNumber(_ text: String, name: String, range: ClosedRange<Double>) throws -> Double {
    guard let value = Double(text), value.isFinite, range.contains(value) else {
        throw BrawlError.invalid("\(name) must be a finite number in \(range).")
    }
    return value
}

public func validateOptions(_ args: [String], allowed: Set<String>) throws -> [String: String] {
    var result: [String: String] = [:]
    var index = 0
    while index < args.count {
        let option = args[index]
        guard allowed.contains(option), index + 1 < args.count,
              !args[index + 1].hasPrefix("--"), result[option] == nil else {
            throw BrawlError.invalid("Unknown, duplicate, or incomplete option: \(option)")
        }
        result[option] = args[index + 1]
        index += 2
    }
    return result
}

public func isBrawlhalla(name: String, bundleID: String) -> Bool {
    name.lowercased().contains("brawlhalla") || bundleID.lowercased().contains("brawlhalla")
}
