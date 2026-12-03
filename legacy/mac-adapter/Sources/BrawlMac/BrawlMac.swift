import AppKit
import ApplicationServices
import BrawlCore
import CoreGraphics
import Foundation
import ImageIO
import ScreenCaptureKit
import UniformTypeIdentifiers
import Vision

// The signal handler only sets a flag. Regular code releases keys and closes files.
private var interrupted: sig_atomic_t = 0
private func now() -> Double { ProcessInfo.processInfo.systemUptime }
private func emit(_ value: [String: Any]) throws {
    let data = try JSONSerialization.data(withJSONObject: value, options: [.sortedKeys])
    FileHandle.standardOutput.write(data + Data([10]))
}
private func note(_ text: String) { FileHandle.standardError.write(Data((text + "\n").utf8)) }

private func requireScreen() throws {
    guard CGPreflightScreenCaptureAccess() else {
        throw BrawlError.invalid("Screen Recording permission is missing. Run permissions, enable the invoking app in System Settings, then restart it.")
    }
}
private func requireInput() throws {
    guard CGPreflightListenEventAccess() else {
        throw BrawlError.invalid("Input Monitoring permission is missing. Run permissions, enable the invoking app, then restart it.")
    }
}
private func requireFocus(_ pid: pid_t) throws {
    let frontmost = NSWorkspace.shared.frontmostApplication
    guard frontmost?.processIdentifier == pid else {
        let name = frontmost?.localizedName ?? "unknown"
        throw BrawlError.invalid("Brawlhalla lost focus (frontmost: \(name)). Recording/control stopped; bring the game to the front and retry.")
    }
    guard interrupted == 0, !CGEventSource.keyState(.combinedSessionState, key: 53) else {
        throw BrawlError.invalid("Stopped by Escape or interrupt.")
    }
}

// Opt-in activation happens once at startup. Never reacquire focus after the
// user switches away; all existing focus checks remain active during control.
@MainActor
private func prepareFocus(_ pid: pid_t, activate: String?) async throws {
    guard activate == nil || activate == "true" || activate == "false" else {
        throw BrawlError.invalid("--activate must be true or false")
    }
    if activate == "true" {
        guard interrupted == 0, !CGEventSource.keyState(.combinedSessionState, key: 53) else {
            throw BrawlError.invalid("Stopped by Escape or interrupt.")
        }
        guard let application = NSRunningApplication(processIdentifier: pid),
              application.activate(options: []) else {
            throw BrawlError.invalid("Could not activate the selected Brawlhalla application.")
        }
        let deadline = now() + 2
        while NSWorkspace.shared.frontmostApplication?.processIdentifier != pid && now() < deadline {
            try await Task.sleep(nanoseconds: 20_000_000)
        }
    }
    try requireFocus(pid)
}

private struct GameWindow {
    let window: SCWindow
    let pid: pid_t
    let name: String
    let bundleID: String
    var json: [String: Any] {
        ["window_id": window.windowID, "pid": pid, "application": name,
         "bundle_id": bundleID, "width_points": window.frame.width,
         "height_points": window.frame.height]
    }
}

private func gameWindows() async throws -> [GameWindow] {
    try requireScreen()
    let content = try await SCShareableContent.excludingDesktopWindows(true, onScreenWindowsOnly: true)
    return content.windows.compactMap { window in
        guard let app = window.owningApplication,
              isBrawlhalla(name: app.applicationName, bundleID: app.bundleIdentifier),
              window.frame.width >= 100, window.frame.height >= 100 else { return nil }
        return GameWindow(window: window, pid: app.processID, name: app.applicationName, bundleID: app.bundleIdentifier)
    }.sorted { $0.window.windowID < $1.window.windowID }
}

private func selectWindow(_ id: String?) async throws -> GameWindow {
    let windows = try await gameWindows()
    if let id {
        guard let number = UInt32(id), let match = windows.first(where: { $0.window.windowID == number }) else {
            throw BrawlError.invalid("No visible Brawlhalla window with ID \(id). Run windows to list candidates.")
        }
        return match
    }
    guard windows.count == 1, let window = windows.first else {
        throw BrawlError.invalid(windows.isEmpty
            ? "No visible Brawlhalla window. Install and launch the game, then use windowed mode."
            : "Multiple Brawlhalla windows found. Specify --window-id from the windows command.")
    }
    return window
}

private final class ImageCompletion: @unchecked Sendable {
    private let lock = NSLock()
    private var continuation: CheckedContinuation<CGImage, Error>?
    init(_ continuation: CheckedContinuation<CGImage, Error>) { self.continuation = continuation }
    func finish(_ result: Result<CGImage, Error>) {
        lock.lock()
        let pending = continuation
        continuation = nil
        lock.unlock()
        pending?.resume(with: result)
    }
}

private final class Capture {
    let filter: SCContentFilter
    let configuration: SCStreamConfiguration
    init(_ game: GameWindow, width: Int) {
        filter = SCContentFilter(desktopIndependentWindow: game.window)
        configuration = SCStreamConfiguration()
        configuration.width = width
        configuration.height = max(1, Int(Double(width) * game.window.frame.height / game.window.frame.width))
        configuration.showsCursor = false
        configuration.ignoreShadowsSingleWindow = true
        configuration.scalesToFit = true
    }
    func image() async throws -> CGImage {
        try await withCheckedThrowingContinuation { continuation in
            let completion = ImageCompletion(continuation)
            DispatchQueue.global().asyncAfter(deadline: .now() + 5) {
                completion.finish(.failure(BrawlError.invalid("Window capture timed out after 5 seconds; stop concurrent capture processes and retry.")))
            }
            SCScreenshotManager.captureImage(contentFilter: filter, configuration: configuration) { image, error in
                if let error { completion.finish(.failure(error)) }
                else if let image { completion.finish(.success(image)) }
                else { completion.finish(.failure(BrawlError.invalid("Window capture returned no image"))) }
            }
        }
    }
}

private func writeImage(_ image: CGImage, to url: URL) throws {
    guard !FileManager.default.fileExists(atPath: url.path) else {
        throw BrawlError.invalid("Refusing to overwrite \(url.path)")
    }
    guard let destination = CGImageDestinationCreateWithURL(url as CFURL, UTType.jpeg.identifier as CFString, 1, nil) else {
        throw BrawlError.invalid("Cannot create JPEG at \(url.path)")
    }
    CGImageDestinationAddImage(destination, image, [kCGImageDestinationLossyCompressionQuality: 0.9] as CFDictionary)
    guard CGImageDestinationFinalize(destination) else { throw BrawlError.invalid("JPEG encoding failed.") }
}

private final class JSONLWriter {
    private let lock = NSLock()
    private let file: FileHandle
    init(_ url: URL) throws {
        guard !FileManager.default.fileExists(atPath: url.path),
              FileManager.default.createFile(atPath: url.path, contents: nil) else {
            throw BrawlError.invalid("Cannot create a new log at \(url.path)")
        }
        file = try FileHandle(forWritingTo: url)
    }
    func append(_ value: [String: Any]) throws {
        let data = try JSONSerialization.data(withJSONObject: value, options: [.sortedKeys]) + Data([10])
        lock.lock(); defer { lock.unlock() }
        try file.write(contentsOf: data)
    }
    func close() { lock.lock(); defer { lock.unlock() }; try? file.synchronize(); try? file.close() }
}

// Sample only the configured game controls, only while the selected game is foreground.
// This is polling, not an exact record of the game's consumed inputs.
private final class KeySampler {
    private let queue = DispatchQueue(label: "brawllab.key-sampler")
    private var timer: DispatchSourceTimer?
    private var previous: [String] = []
    private var lastTime: Double?
    private var maxGap: Double = 0
    private var problem: String?
    private let pid: pid_t
    private let keys: [String]
    private let log: JSONLWriter
    init(pid: pid_t, keys: [String], log: JSONLWriter) { self.pid = pid; self.keys = keys; self.log = log }
    func start() {
        queue.sync { sample() }
        let timer = DispatchSource.makeTimerSource(queue: queue)
        timer.schedule(deadline: .now(), repeating: .milliseconds(5), leeway: .milliseconds(1))
        timer.setEventHandler { [weak self] in self?.sample() }
        self.timer = timer
        timer.resume()
    }
    private func sample() {
        guard problem == nil else { return }
        do {
            try requireFocus(pid)
            let time = now()
            if let lastTime { maxGap = max(maxGap, time - lastTime) }
            let current = keys.filter { CGEventSource.keyState(.combinedSessionState, key: controlKeys[$0]!) }
            if lastTime == nil || current != previous {
                try log.append(["kind": "key_state", "monotonic_s": time, "keys": current,
                                "source": "polled_keyboard", "pid": pid])
                previous = current
            }
            lastTime = time
        } catch { problem = String(describing: error) }
    }
    func check() throws {
        if let problem = queue.sync(execute: { problem }) { throw BrawlError.invalid(problem) }
    }
    func stop() -> Double {
        timer?.cancel()
        return queue.sync { maxGap }
    }
}

@main
struct BrawlMac {
    @MainActor
    static func main() async {
        // Window-scoped ScreenCaptureKit capture needs an initialized AppKit
        // connection even though this executable has no application window.
        NSApplication.shared.setActivationPolicy(.prohibited)
        signal(SIGINT) { _ in interrupted = 1 }
        signal(SIGTERM) { _ in interrupted = 1 }
        do { try await run(Array(CommandLine.arguments.dropFirst())) }
        catch { try? emit(["ok": false, "error": String(describing: error)]); exit(1) }
    }

    static func run(_ args: [String]) async throws {
        guard let command = args.first else { help(); return }
        let rest = Array(args.dropFirst())
        switch command {
        case "help", "--help", "-h": help()
        case "doctor":
            guard rest.isEmpty else { throw BrawlError.invalid("doctor takes no options") }
            try emit(["ok": true, "macos": ProcessInfo.processInfo.operatingSystemVersionString,
                      "screen_recording": CGPreflightScreenCaptureAccess(),
                      "input_monitoring": CGPreflightListenEventAccess(),
                      "accessibility": AXIsProcessTrusted(),
                      "steam_installed": FileManager.default.fileExists(atPath: "/Applications/Steam.app"),
                      "brawlhalla_running": NSWorkspace.shared.runningApplications.contains {
                          isBrawlhalla(name: $0.localizedName ?? "", bundleID: $0.bundleIdentifier ?? "")
                      }])
        case "permissions":
            guard rest.isEmpty else { throw BrawlError.invalid("permissions takes no options") }
            let screen = CGRequestScreenCaptureAccess()
            let input = CGRequestListenEventAccess()
            let accessibility = AXIsProcessTrustedWithOptions([kAXTrustedCheckOptionPrompt.takeUnretainedValue() as String: true] as CFDictionary)
            try emit(["screen_recording": screen, "input_monitoring": input, "accessibility": accessibility,
                      "next": "Enable missing permissions for the invoking app in System Settings, then restart that app."])
        case "windows":
            guard rest.isEmpty else { throw BrawlError.invalid("windows takes no options") }
            try emit(["ok": true, "windows": try await gameWindows().map(\.json)])
        case "observe":
            let opts = try validateOptions(rest, allowed: ["--window-id", "--out", "--width"])
            guard let output = opts["--out"] else { throw BrawlError.invalid("observe requires --out image.jpg") }
            let width = Int(try boundedNumber(opts["--width"] ?? "256", name: "width", range: 64...1920))
            let game = try await selectWindow(opts["--window-id"])
            let capture = Capture(game, width: width)
            let started = now()
            let image = try await capture.image()
            let completed = now()
            try writeImage(image, to: URL(fileURLWithPath: output))
            try emit(["ok": true, "path": URL(fileURLWithPath: output).path,
                      "capture_request_s": started, "capture_complete_s": completed,
                      "width": image.width, "height": image.height, "window": game.json])
        case "record": try await record(rest)
        case "watch": try await watch(rest)
        case "act": try await act(rest)
        case "serve": try await serve(rest)
        case "serve-replay": try await serve(rest, replay: true)
        default: throw BrawlError.invalid("Unknown command: \(command). Run help.")
        }
    }

    // A persistent local JSON-lines transport avoids process startup and window
    // discovery on every decision. It still runs against a real-time game.
    static func serve(_ args: [String], replay: Bool = false) async throws {
        let opts = try validateOptions(args, allowed: ["--window-id", "--out", "--width", "--countdown", "--activate"])
        guard let output = opts["--out"] else { throw BrawlError.invalid("serve requires --out NEW_DIRECTORY") }
        let width = Int(try boundedNumber(opts["--width"] ?? "512", name: "width", range: 64...1920))
        let countdown = try boundedNumber(opts["--countdown"] ?? "5", name: "countdown", range: 0...30)
        guard AXIsProcessTrusted() else { throw BrawlError.invalid("Accessibility permission is required") }
        try requireInput()
        let game = try await selectWindow(opts["--window-id"])
        let root = URL(fileURLWithPath: output, isDirectory: true)
        guard !FileManager.default.fileExists(atPath: root.path) else { throw BrawlError.invalid("Session directory already exists") }
        note("Persistent control starts in \(countdown) seconds. Focus Brawlhalla; Escape or focus loss stops an operation.")
        try await Task.sleep(nanoseconds: UInt64(countdown * 1e9))
        try await prepareFocus(game.pid, activate: opts["--activate"])
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        let capture = Capture(game, width: width)
        var index = 0
        try emit(["ok": true, "ready": true, "window": game.json, "protocol": 1,
                  "mode": replay ? "replay" : "gameplay"])

        func apply(_ names: [String], milliseconds: Double, menu: Bool) async throws -> [String: Any] {
            var mapping = controlKeys
            if menu { mapping["return"] = 36 }
            guard Set(names).count == names.count, names.allSatisfy({ mapping[$0] != nil }) else {
                throw BrawlError.invalid("Unsupported or duplicate control")
            }
            let duration = try boundedNumber(String(milliseconds), name: "milliseconds", range: 10...1000) / 1000
            try requireFocus(game.pid)
            guard names.allSatisfy({ !CGEventSource.keyState(.combinedSessionState, key: mapping[$0]!) }) else {
                throw BrawlError.invalid("Release physical keys before automated control")
            }
            let source = CGEventSource(stateID: .privateState)
            func post(_ name: String, down: Bool) throws {
                guard let event = CGEvent(keyboardEventSource: source, virtualKey: mapping[name]!, keyDown: down) else {
                    throw BrawlError.invalid("Could not construct keyboard event")
                }
                event.flags = []
                event.postToPid(game.pid)
            }
            defer { for name in names { try? post(name, down: false) } }
            let start = now()
            for name in names { try post(name, down: true) }
            let delivered = now()
            while now() - start < duration {
                try requireFocus(game.pid)
                try await Task.sleep(nanoseconds: 5_000_000)
            }
            for name in names { try post(name, down: false) }
            return ["action_start_s": start, "action_end_s": now(), "input_dispatch_span_s": delivered - start,
                    "requested_keys": names, "game_consumption_verified": false]
        }

        while interrupted == 0, let line = readLine() {
            var identifier = "unknown"
            do {
                guard line.utf8.count < 8192, let data = line.data(using: .utf8),
                      let request = try JSONSerialization.jsonObject(with: data) as? [String: Any],
                      let id = request["id"] as? String, let command = request["command"] as? String else {
                    throw BrawlError.invalid("Invalid protocol request")
                }
                identifier = id
                if command == "close" { try emit(["id": id, "ok": true]); break }
                try requireFocus(game.pid)
                var response: [String: Any] = ["id": id, "ok": true, "source": "real_brawlhalla_macos",
                                                "exact_simulation_ticks": false]
                if replay && command == "replay_step" {
                    guard let count = request["count"] as? Int, (1...600).contains(count),
                          let direction = request["direction"] as? String,
                          ["forward", "backward"].contains(direction) else {
                        throw BrawlError.invalid("replay_step requires count 1...600 and forward/backward direction")
                    }
                    let holdMs = request["hold_ms"] as? Int ?? 20, gapMs = request["gap_ms"] as? Int ?? 20
                    guard (10...200).contains(holdMs), (10...500).contains(gapMs) else {
                        throw BrawlError.invalid("replay_step hold_ms must be 10...200 and gap_ms 10...500")
                    }
                    let key: UInt16 = direction == "forward" ? 97 : 96 // F6 / F5
                    let source = CGEventSource(stateID: .privateState)
                    func post(_ down: Bool) throws {
                        guard let event = CGEvent(keyboardEventSource: source, virtualKey: key, keyDown: down) else {
                            throw BrawlError.invalid("Cannot create replay step event")
                        }
                        event.flags = []
                        event.postToPid(game.pid)
                    }
                    guard !CGEventSource.keyState(.combinedSessionState, key: key) else {
                        throw BrawlError.invalid("Release the replay step key before automation")
                    }
                    defer { try? post(false) }
                    let start = now()
                    for _ in 0..<count {
                        try requireFocus(game.pid)
                        try post(true)
                        try await Task.sleep(nanoseconds: UInt64(holdMs) * 1_000_000)
                        try post(false)
                        try await Task.sleep(nanoseconds: UInt64(gapMs) * 1_000_000)
                    }
                    try await Task.sleep(nanoseconds: 60_000_000)
                    response.merge(["requested_replay_steps": count, "direction": direction,
                                    "action_start_s": start, "action_end_s": now(),
                                    "game_consumption_verified": false]) { _, new in new }
                } else if !replay && command == "step" {
                    guard let players = request["players"] as? [[String]], players.count == 2,
                          let ms = request["ms"] as? Double else { throw BrawlError.invalid("step requires two players and ms") }
                    guard Set(players[0]).isDisjoint(with: Set(players[1])) else { throw BrawlError.invalid("Player controls overlap") }
                    response.merge(try await apply(players.flatMap { $0 }, milliseconds: ms, menu: false)) { _, new in new }
                    response["players"] = players
                } else if !replay && command == "menu" {
                    guard let keys = request["keys"] as? [String], let ms = request["ms"] as? Double else {
                        throw BrawlError.invalid("menu requires keys and ms")
                    }
                    response.merge(try await apply(keys, milliseconds: ms, menu: true)) { _, new in new }
                } else if command != "observe" { throw BrawlError.invalid("Unknown protocol command") }
                let started = now()
                let image = try await capture.image()
                let completed = now()
                try requireFocus(game.pid)
                let path = root.appendingPathComponent(String(format: "%08d.jpg", index))
                try writeImage(image, to: path)
                if replay {
                    // Read only the replay toolbar. This is a visible UI clock,
                    // not engine state and not proof that every step was consumed.
                    let request = VNRecognizeTextRequest()
                    request.recognitionLevel = .accurate
                    request.usesLanguageCorrection = false
                    request.regionOfInterest = CGRect(x: 0.34, y: 0, width: 0.66, height: 0.09)
                    try VNImageRequestHandler(cgImage: image).perform([request])
                    response["replay_ui_text"] = (request.results ?? []).compactMap { $0.topCandidates(1).first?.string }
                }
                index += 1
                response.merge(["path": path.path, "capture_request_s": started, "capture_complete_s": completed,
                                "width": image.width, "height": image.height]) { _, new in new }
                try emit(response)
            } catch {
                try emit(["id": identifier, "ok": false, "error": String(describing: error)])
                break
            }
        }
    }

    // Observation-only sessions never activate the game or inspect keyboard
    // state. This allows replay/bot footage while the user works in other apps.
    static func watch(_ args: [String]) async throws {
        let opts = try validateOptions(args, allowed: ["--window-id", "--out", "--seconds", "--fps", "--width"])
        guard let output = opts["--out"] else { throw BrawlError.invalid("watch requires --out NEW_SESSION_DIRECTORY") }
        let seconds = try boundedNumber(opts["--seconds"] ?? "60", name: "seconds", range: 1...3600)
        let fps = try boundedNumber(opts["--fps"] ?? "20", name: "fps", range: 1...30)
        let width = Int(try boundedNumber(opts["--width"] ?? "512", name: "width", range: 64...1920))
        let game = try await selectWindow(opts["--window-id"])
        let root = URL(fileURLWithPath: output, isDirectory: true)
        guard !FileManager.default.fileExists(atPath: root.path) else { throw BrawlError.invalid("Session directory already exists") }
        let capture = Capture(game, width: width)
        try FileManager.default.createDirectory(at: root.appendingPathComponent("frames"), withIntermediateDirectories: true)
        let manifest: [String: Any] = ["schema_version": 1, "source": "real_brawlhalla_macos_video",
            "created_utc": ISO8601DateFormatter().string(from: Date()), "window": game.json,
            "requested_fps": fps, "requested_seconds": seconds, "image_width": width,
            "recorded_keys": [], "input_source": "unobserved", "player_actions": NSNull(),
            "exact_simulation_ticks": false, "capture_clock": "system_uptime_seconds",
            "reward_source": "unavailable", "terminal_source": "unavailable"]
        try JSONSerialization.data(withJSONObject: manifest, options: [.prettyPrinted, .sortedKeys])
            .write(to: root.appendingPathComponent("manifest.json"), options: .atomic)
        let log = try JSONLWriter(root.appendingPathComponent("events.jsonl"))
        defer { log.close() }
        let start = now()
        var next = start
        var frames = 0
        var missed = 0
        var failure: Error?
        do {
            while now() - start < seconds && interrupted == 0 {
                let requested = now()
                let image = try await capture.image()
                let completed = now()
                let path = String(format: "frames/%06d.jpg", frames)
                try writeImage(image, to: root.appendingPathComponent(path))
                try log.append(["kind": "frame", "index": frames, "path": path,
                    "capture_request_s": requested, "capture_complete_s": completed,
                    "width": image.width, "height": image.height])
                frames += 1
                next += 1 / fps
                let remaining = next - now()
                if remaining > 0 { try await Task.sleep(nanoseconds: UInt64(remaining * 1e9)) }
                else { missed += 1; next = now() }
            }
        } catch { failure = error }
        let elapsed = now() - start
        let summary: [String: Any] = ["ok": failure == nil, "frames": frames,
            "elapsed_s": elapsed, "actual_fps": Double(frames) / max(elapsed, 0.001),
            "missed_frame_deadlines": missed, "input_source": "unobserved",
            "reason": failure.map { String(describing: $0) } ?? (interrupted != 0 ? "interrupted" : "duration_reached"),
            "session": root.path]
        try JSONSerialization.data(withJSONObject: summary, options: [.prettyPrinted, .sortedKeys])
            .write(to: root.appendingPathComponent("summary.json"), options: .atomic)
        try emit(summary)
        if let failure { throw failure }
    }

    static func record(_ args: [String]) async throws {
        let opts = try validateOptions(args, allowed: ["--window-id", "--out", "--seconds", "--fps", "--width", "--keys", "--countdown", "--activate"])
        guard let output = opts["--out"] else { throw BrawlError.invalid("record requires --out NEW_SESSION_DIRECTORY") }
        let seconds = try boundedNumber(opts["--seconds"] ?? "30", name: "seconds", range: 1...3600)
        let fps = try boundedNumber(opts["--fps"] ?? "10", name: "fps", range: 1...30)
        let width = Int(try boundedNumber(opts["--width"] ?? "256", name: "width", range: 64...1920))
        let countdown = try boundedNumber(opts["--countdown"] ?? "5", name: "countdown", range: 0...30)
        let keys = try parseKeys(opts["--keys"] ?? "a,s,d,w,j,k,l,space,up,down,left,right,z,x,c")
        guard !keys.isEmpty else { throw BrawlError.invalid("record needs at least one control key") }
        try requireInput()
        let game = try await selectWindow(opts["--window-id"])
        let root = URL(fileURLWithPath: output, isDirectory: true)
        guard !FileManager.default.fileExists(atPath: root.path) else { throw BrawlError.invalid("Session directory already exists") }
        let capture = Capture(game, width: width)
        note("Recording starts in \(countdown) seconds. Focus Brawlhalla. Escape or switching away stops it.")
        try await Task.sleep(nanoseconds: UInt64(countdown * 1e9))
        try await prepareFocus(game.pid, activate: opts["--activate"])
        try FileManager.default.createDirectory(at: root.appendingPathComponent("frames"), withIntermediateDirectories: true)
        let manifest: [String: Any] = ["schema_version": 1, "source": "real_brawlhalla_macos",
            "created_utc": ISO8601DateFormatter().string(from: Date()), "window": game.json,
            "requested_fps": fps, "requested_seconds": seconds, "image_width": width,
            "recorded_keys": keys, "input_source": "polled_keyboard", "input_poll_target_hz": 200,
            "opponent_actions": "unobserved_unless_bound_to_recorded_local_keyboard_keys",
            "exact_simulation_ticks": false, "capture_clock": "system_uptime_seconds",
            "reward_source": "unavailable", "terminal_source": "unavailable"]
        try JSONSerialization.data(withJSONObject: manifest, options: [.prettyPrinted, .sortedKeys])
            .write(to: root.appendingPathComponent("manifest.json"), options: .atomic)
        let log = try JSONLWriter(root.appendingPathComponent("events.jsonl"))
        defer { log.close() }
        let sampler = KeySampler(pid: game.pid, keys: keys, log: log)
        let start = now()
        sampler.start()
        var frames = 0
        var droppedDeadlines = 0
        var reason = "duration_reached"
        var recordingError: Error?
        var next = start
        do {
            while now() - start < seconds {
                try sampler.check()
                try requireFocus(game.pid)
                let requested = now()
                let image = try await capture.image()
                let completed = now()
                try requireFocus(game.pid)
                let path = String(format: "frames/%06d.jpg", frames)
                try writeImage(image, to: root.appendingPathComponent(path))
                try log.append(["kind": "frame", "index": frames, "path": path,
                                "capture_request_s": requested, "capture_complete_s": completed,
                                "width": image.width, "height": image.height])
                frames += 1
                next += 1 / fps
                let remaining = next - now()
                if remaining > 0 { try await Task.sleep(nanoseconds: UInt64(remaining * 1e9)) }
                else { droppedDeadlines += 1; next = now() }
            }
        } catch {
            reason = String(describing: error)
            recordingError = error
        }
        let maxGap = sampler.stop()
        let elapsed = now() - start
        let summary: [String: Any] = ["ok": recordingError == nil, "frames": frames,
            "elapsed_s": elapsed, "actual_fps": Double(frames) / max(elapsed, 0.001),
            "missed_frame_deadlines": droppedDeadlines, "max_input_poll_gap_s": maxGap,
            "reason": reason, "session": root.path]
        try JSONSerialization.data(withJSONObject: summary, options: [.prettyPrinted, .sortedKeys])
            .write(to: root.appendingPathComponent("summary.json"), options: .atomic)
        try emit(summary)
        if let recordingError { throw recordingError }
    }

    static func act(_ args: [String]) async throws {
        let opts = try validateOptions(args, allowed: ["--window-id", "--keys", "--ms", "--countdown", "--activate"])
        let keys = try parseKeys(opts["--keys"] ?? "none")
        let duration = try boundedNumber(opts["--ms"] ?? "100", name: "ms", range: 10...1000) / 1000
        let countdown = try boundedNumber(opts["--countdown"] ?? "0", name: "countdown", range: 0...30)
        guard AXIsProcessTrusted() else { throw BrawlError.invalid("Accessibility permission is required to send game controls.") }
        try requireInput()
        let game = try await selectWindow(opts["--window-id"])
        if countdown > 0 {
            note("Control starts in \(countdown) seconds. Focus Brawlhalla.")
            try await Task.sleep(nanoseconds: UInt64(countdown * 1e9))
        }
        try await prepareFocus(game.pid, activate: opts["--activate"])
        let source = CGEventSource(stateID: .privateState)
        func post(_ name: String, down: Bool) {
            let event = CGEvent(keyboardEventSource: source, virtualKey: controlKeys[name]!, keyDown: down)
            event?.flags = []
            event?.postToPid(game.pid)
        }
        // Do not release a physical key the user is holding.
        guard keys.allSatisfy({ !CGEventSource.keyState(.combinedSessionState, key: controlKeys[$0]!) }) else {
            throw BrawlError.invalid("Release the requested keys before scripted control.")
        }
        defer { for key in keys { post(key, down: false) } }
        let start = now()
        for key in keys { post(key, down: true) }
        while now() - start < duration {
            try requireFocus(game.pid)
            try await Task.sleep(nanoseconds: 5_000_000)
        }
        for key in keys { post(key, down: false) }
        try emit(["ok": true, "source": "requested_synthetic_input", "keys": keys,
                  "action_start_s": start, "action_end_s": now(),
                  "requested_duration_s": duration, "pid": game.pid,
                  "game_consumption_verified": false])
    }

    static func help() {
        print("""
        brawl-mac: macOS Brawlhalla recording and control (macOS 14+)

        doctor                         Read permission and installation status
        permissions                    Ask macOS for capture/input/control permissions
        windows                        List visible Brawlhalla windows only
        observe --out frame.jpg         Capture one game image; --width 256
        watch --out NEW_DIR             Capture only the game window; no keyboard sampling
          --seconds 60 --fps 20 --width 512   Works without foreground focus
        record --out NEW_DIR            Record frames and selected keyboard controls
          --seconds 30 --fps 10 --width 256 --countdown 5
          --keys a,s,d,w,j,k,l,space,up,down,left,right,z,x,c
        act --keys d --ms 100           Send a short control to the focused game
          --countdown 5                Allow time to focus the game
        serve --out NEW_DIR              Persistent JSON-lines two-player transport
        serve-replay --out NEW_DIR       Replay-only observe/F5/F6 transport; not exact simulation stepping
          --width 512 --countdown 5      Used by the Python self-play collector

        observe, watch, record, act, serve accept --window-id ID. Use local Training/Offline Play.
        record, act, serve accept --activate true to focus the selected game once at startup.
        Escape, Ctrl-C, or focus loss stops recording/control. Existing files are never overwritten.
        Observation-only watch stops on Ctrl-C, termination, or its duration limit.
        This interface runs in real time. It does not pause physics, restore arbitrary
        states, identify rewards, or verify the game's consumption of synthetic inputs.
        """)
    }
}
