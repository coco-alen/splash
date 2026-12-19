// swift-tools-version: 6.0
// Splash Skydive: MiniSkydive's native macOS companion app (Apache-2.0, MiG-NJU), restyled
// and pointed at Splash. The module names are MiniSkydive's.
import Foundation
import PackageDescription

let swift5Mode: [SwiftSetting] = [.swiftLanguageMode(.v5)]

let package = Package(
    name: "SplashSkydive",
    platforms: [.macOS(.v14)],
    products: [
        .library(name: "MiniSkydiveKit", targets: ["MiniSkydiveKit"]),
        .executable(name: "MiniSkydiveApp", targets: ["MiniSkydiveApp"]),
    ],
    targets: [
        .target(
            name: "MiniSkydiveKit",
            swiftSettings: swift5Mode,
            linkerSettings: [
                .linkedFramework("AppKit"),
                .linkedFramework("ApplicationServices"),
                .linkedFramework("AVFoundation"),
                .linkedFramework("Carbon"),
                .linkedFramework("CoreMedia"),
                .linkedFramework("CoreText"),
                .linkedFramework("CoreVideo"),
                .linkedFramework("Metal"),
                .linkedFramework("MetalKit"),
                .linkedFramework("NaturalLanguage"),
                .linkedFramework("QuartzCore"),
                .linkedFramework("ScreenCaptureKit"),
            ]
        ),
        .executableTarget(
            name: "MiniSkydiveApp",
            dependencies: ["MiniSkydiveKit"],
            swiftSettings: swift5Mode,
            linkerSettings: [
                .linkedFramework("AppKit"),
                .linkedFramework("Carbon"),
                .linkedFramework("Security"),
            ]
        ),
    ]
)
