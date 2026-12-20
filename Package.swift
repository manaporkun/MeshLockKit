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
    ],
    targets: [
        .target(
            name: "CMeshOptimizer",
            path: "Sources/CMeshOptimizer",
            publicHeadersPath: "include"
        ),
        .target(
            name: "MeshLockKit",
            dependencies: ["CMeshOptimizer"],
            path: "Sources/MeshLockKit",
            resources: [
                .process("CropRasterizer.metal"),
            ]
        ),
        .testTarget(
            name: "MeshLockKitTests",
            dependencies: ["MeshLockKit"],
            path: "Tests/MeshLockKitTests"
        ),
    ],
    cxxLanguageStandard: .cxx11
)
