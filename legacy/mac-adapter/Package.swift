// swift-tools-version: 5.9
import PackageDescription

let package = Package(
    name: "BrawlLab",
    platforms: [.macOS(.v14)],
    products: [.executable(name: "brawl-mac", targets: ["BrawlMac"])],
    targets: [
        .target(name: "BrawlCore"),
        .executableTarget(name: "BrawlMac", dependencies: ["BrawlCore"]),
        .executableTarget(name: "BrawlOCR", path: "Sources/BrawlOCR"),
        .executableTarget(name: "BrawlCoreChecks", dependencies: ["BrawlCore"], path: "Tests/BrawlCoreTests")
    ]
)
