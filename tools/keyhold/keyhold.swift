// keyhold: hold and release control keys in one game process, for a scripted player (brawl_lab.state_scripted).
//   keyhold PID          then stdin lines: +KEY (press), -KEY (release), keys K1,K2 (exactly these held),
//                        release, focus (click the game window's title bar once), front? , quit
// Events go to that process only (postToPid), only while it is the frontmost app; when it is not, every held key is
// released and nothing is posted. A physical Escape stops it. Control keys only (letters, arrows, space).
// Build: swiftc -O tools/keyhold/keyhold.swift -o .build/keyhold
import Cocoa

let codes: [String: UInt16] = [
    "a": 0, "s": 1, "d": 2, "f": 3, "h": 4, "g": 5, "z": 6, "x": 7, "c": 8, "v": 9, "b": 11, "q": 12,
    "w": 13, "e": 14, "r": 15, "y": 16, "t": 17, "o": 31, "u": 32, "i": 34, "p": 35, "l": 37,
    "j": 38, "k": 40, "n": 45, "m": 46, "space": 49, "left": 123, "right": 124, "down": 125, "up": 126,
]
guard CommandLine.arguments.count == 2, let pid = pid_t(CommandLine.arguments[1]) else {
    FileHandle.standardError.write("usage: keyhold PID\n".data(using: .utf8)!)
    exit(2)
}
setvbuf(stdout, nil, _IOLBF, 0)
let source = CGEventSource(stateID: .privateState)
var held = Set<String>()

func post(_ key: String, _ down: Bool) {
    guard let event = CGEvent(keyboardEventSource: source, virtualKey: codes[key]!, keyDown: down) else { return }
    event.flags = []
    event.postToPid(pid)
}

func releaseAll() {
    for key in held { post(key, false) }
    held.removeAll()
}

func isFront() -> Bool {
    RunLoop.current.run(mode: .default, before: Date())  // let NSWorkspace update the frontmost app
    return NSWorkspace.shared.frontmostApplication?.processIdentifier == pid
}

func windowBounds() -> CGRect? {
    let list = CGWindowListCopyWindowInfo([.optionOnScreenOnly, .excludeDesktopElements], kCGNullWindowID) as? [[String: Any]]
    for info in list ?? [] where (info[kCGWindowOwnerPID as String] as? pid_t) == pid
        && (info[kCGWindowLayer as String] as? Int) == 0 {
        if let b = info[kCGWindowBounds as String] as? [String: CGFloat] {
            return CGRect(x: b["X"]!, y: b["Y"]!, width: b["Width"]!, height: b["Height"]!)
        }
    }
    return nil
}

func focus() -> String {
    if isFront() { return "front" }
    guard let b = windowBounds() else { return "no window" }
    let point = CGPoint(x: b.midX, y: b.minY + 12)  // the title bar: activates the app without touching the game
    let mouse = CGEventSource(stateID: .hidSystemState)
    for type in [CGEventType.leftMouseDown, .leftMouseUp] {
        CGEvent(mouseEventSource: mouse, mouseType: type, mouseCursorPosition: point, mouseButton: .left)?.post(tap: .cghidEventTap)
        usleep(30_000)
    }
    for _ in 0..<50 where !isFront() { usleep(20_000) }
    return isFront() ? "front" : "not front"
}

while let line = readLine() {
    if CGEventSource.keyState(.combinedSessionState, key: 53) {  // physical Escape
        releaseAll()
        print("escape")
        break
    }
    switch line {
    case "quit": releaseAll(); exit(0)
    case "release": releaseAll(); continue
    case "focus": print(focus()); continue
    case "front?": print(isFront() ? "front" : "back"); continue
    default: break
    }
    var want = held
    if line.hasPrefix("keys ") {
        want = Set(line.dropFirst(5).split(separator: ",").map(String.init).filter { codes[$0] != nil })
    } else if let sign = line.first, sign == "+" || sign == "-", codes[String(line.dropFirst())] != nil {
        let key = String(line.dropFirst())
        if sign == "+" { want.insert(key) } else { want.remove(key) }
    } else {
        print("bad \(line)")
        continue
    }
    if !isFront() {
        releaseAll()
        continue
    }
    for key in held.subtracting(want) { post(key, false) }
    for key in want.subtracting(held) { post(key, true) }
    held = want
}
releaseAll()
