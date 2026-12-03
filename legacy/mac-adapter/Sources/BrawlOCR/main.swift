// Offline OCR of already captured replay frames. No screen or input access.
import Foundation
import ImageIO
import Vision

let args = Array(CommandLine.arguments.dropFirst())
guard args.count == 2 else {
    fputs("Usage: BrawlOCR CAPTURE_EVENTS.jsonl NEW_OUTPUT.jsonl\n", stderr)
    exit(2)
}
let eventsURL = URL(fileURLWithPath: args[0])
let output = URL(fileURLWithPath: args[1])
guard !FileManager.default.fileExists(atPath: output.path),
      FileManager.default.createFile(atPath: output.path, contents: nil) else {
    fputs("Output already exists or cannot be created\n", stderr); exit(2)
}
let activity = ProcessInfo.processInfo.beginActivity(options: .userInitiatedAllowingIdleSystemSleep,
                                                     reason: "Read local replay timestamps")
defer { ProcessInfo.processInfo.endActivity(activity) }
let writer = try FileHandle(forWritingTo: output)
defer { try? writer.close() }
let lines = try String(contentsOf: eventsURL, encoding: .utf8).split(separator: "\n")
for (index, line) in lines.enumerated() {
    try autoreleasepool {
        guard let event = try JSONSerialization.jsonObject(with: Data(line.utf8)) as? [String: Any],
              event["kind"] as? String == "frame", let relativePath = event["path"] as? String else { return }
        let imageURL = eventsURL.deletingLastPathComponent().appendingPathComponent(relativePath)
        guard imageURL.standardizedFileURL.path.hasPrefix(eventsURL.deletingLastPathComponent().standardizedFileURL.path + "/"),
              let source = CGImageSourceCreateWithURL(imageURL as CFURL, nil),
              let image = CGImageSourceCreateImageAtIndex(source, 0, nil) else {
            throw NSError(domain: "BrawlOCR", code: 1, userInfo: [NSLocalizedDescriptionKey: "Invalid image path"])
        }
        let request = VNRecognizeTextRequest()
        request.recognitionLevel = .accurate
        request.usesLanguageCorrection = false
        request.regionOfInterest = CGRect(x: 0.34, y: 0, width: 0.66, height: 0.09)
        try VNImageRequestHandler(cgImage: image).perform([request])
        let observations: [[String: Any]] = (request.results ?? []).compactMap {
            guard let text = $0.topCandidates(1).first else { return nil }
            return ["text": text.string, "confidence": text.confidence,
                    "box": [$0.boundingBox.minX, $0.boundingBox.minY, $0.boundingBox.width, $0.boundingBox.height]]
        }
        let row: [String: Any] = ["index": event["index"] ?? index, "path": relativePath, "texts": observations]
        try writer.write(contentsOf: JSONSerialization.data(withJSONObject: row, options: [.sortedKeys]) + Data([10]))
        if index % 100 == 0 { print("OCR \(index)/\(lines.count)") }
    }
}
try writer.synchronize()
