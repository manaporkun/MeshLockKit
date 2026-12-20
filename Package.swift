// swift-tools-version: 5.9
import PackageDescription

let package = Package(
    name: "MeshLockKit",
    platforms: [
        .iOS(.v17),
        .macOS(.v14),
    ],
    products: [
        .library(name: "MeshLockKit", targets: ["MeshLockKit"]),
        .library(name: "MeshLockARKit", targets: ["MeshLockARKit"]),
    ],
    targets: [
        .target(
            name: "MeshLockKit",
            path: "Sources/MeshLockKit",
            resources: [
                .process("CropRasterizer.metal"),
            ]
        ),
        .target(
            name: "MeshLockARKit",
            dependencies: ["MeshLockKit"],
            path: "Sources/MeshLockARKit"
        ),
        .testTarget(
            name: "MeshLockKitTests",
            dependencies: ["MeshLockKit"],
            path: "Tests/MeshLockKitTests"
        ),
        .testTarget(
            name: "MeshLockARKitTests",
            dependencies: ["MeshLockARKit", "MeshLockKit"],
            path: "Tests/MeshLockARKitTests"
        ),
    ]
)
