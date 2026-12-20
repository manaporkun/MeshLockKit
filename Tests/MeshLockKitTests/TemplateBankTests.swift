import CoreGraphics
import CoreVideo
import Metal
import simd
import XCTest
@testable import MeshLockKit

final class TemplateBankTests: XCTestCase {
    private let domain = "CADTemplateBank"

    // MARK: - Pure unit test helpers

    private func rotation(angle: Float, axis: SIMD3<Float> = SIMD3(0.3, 0.7, 0.5)) -> simd_float3x3 {
        simd_float3x3(simd_quatf(angle: angle, axis: simd_normalize(axis)))
    }

    private func makeBank(
        dimension: Int = 384,
        viewCount: Int = 3,
        fgCount: Int = 5,
        bgCount: Int = 7,
        formatVersion: Int = CADTemplateBank.currentFormatVersion,
        modelName: String = "DINOv2Small",
        adapter: String? = "test-adapter-v1",
        objectDiameter: Float = 0.18,
        fgViewIds: [Int]? = nil
    ) -> CADTemplateBank {
        func descriptorRow(_ index: Int) -> [Float] {
            (0..<dimension).map { d in
                Float(((index * 37 + d * 13) % 101) - 50) / 100.0
            }
        }
        let rotations = (0..<viewCount).map { rotation(angle: Float($0) * 0.37 + 0.11) }
        let metadata = (0..<viewCount).map { view in
            TemplateViewMetadata(
                distanceMeters: 0.25 + Float(view) * 0.075,
                label: "view_\(view)"
            )
        }
        let clsTokens: [[Float]] = (0..<viewCount).map { view in
            var token = [Float](repeating: 0, count: dimension)
            let first = view % dimension
            let second = (view + 1) % dimension
            token[first] = 0.6
            token[second] = 0.8
            return token
        }
        let fgDescriptors = (0..<fgCount).flatMap { descriptorRow($0) }
        let bgDescriptors = (0..<bgCount).flatMap { descriptorRow($0 + 100) }
        let viewIds = fgViewIds ?? (0..<fgCount).map { $0 % viewCount }
        return CADTemplateBank(
            formatVersion: formatVersion,
            detectorModelName: modelName,
            detectorAdapter: adapter,
            descriptorDimension: dimension,
            objectDiameter: objectDiameter,
            templateRotations: rotations,
            templateMetadata: metadata,
            templateClsTokens: clsTokens,
            fgDescriptors: fgDescriptors,
            fgCount: fgCount,
            fgViewIds: viewIds,
            bgDescriptors: bgDescriptors,
            bgCount: bgCount
        )
    }

    private func makeSyntheticSnapshot(index: Int) throws -> CADViewpointSnapshot {
        let size = CADViewpointSnapshot.imageSize
        var rgba = [UInt8](repeating: 0, count: size * size * 4)
        let squareStart = 56
        let squareEnd = 168
        let rValues: [UInt8] = [220, 60, 80, 200]
        let gValues: [UInt8] = [60, 200, 120, 80]
        let bValues: [UInt8] = [40, 50, 220, 100]
        for y in 0..<size {
            for x in 0..<size {
                let base = (y * size + x) * 4
                let inside = x >= squareStart && x < squareEnd && y >= squareStart && y < squareEnd
                if inside {
                    rgba[base] = rValues[index % rValues.count]
                    rgba[base + 1] = gValues[index % gValues.count]
                    rgba[base + 2] = bValues[index % bValues.count]
                    rgba[base + 3] = 255
                } else {
                    // Straight-alpha background RGB with zero alpha (mask derives from alpha).
                    rgba[base] = UInt8(30 + (index * 17) % 60)
                    rgba[base + 1] = 45
                    rgba[base + 2] = 55
                    rgba[base + 3] = 0
                }
            }
        }
        let metadata = TemplateViewMetadata(
            distanceMeters: 0.30 + Float(index) * 0.05,
            label: "custom_\(index)"
        )
        return try CADViewpointSnapshot(
            rgbaBytes: rgba,
            width: size,
            height: size,
            rotationCamFromCAD: rotation(angle: Float(index) * 0.8 + 0.2),
            metadata: metadata
        )
    }

    private func makeAligner(coreMLDirectory: URL) throws -> MeshLockAligner {
        guard MTLCreateSystemDefaultDevice() != nil else {
            throw XCTSkip("Metal device unavailable on this system")
        }
        return try MeshLockAligner(
            configuration: MeshLockConfig(coreMLDirectory: coreMLDirectory, preset: .pro)
        )
    }

    private func makeCubeMesh(aligner: MeshLockAligner) throws -> CADTrackingMesh {
        let vertices: [SIMD3<Float>] = [
            SIMD3(-0.5, -0.5, -0.5), SIMD3(0.5, -0.5, -0.5),
            SIMD3(0.5, 0.5, -0.5), SIMD3(-0.5, 0.5, -0.5),
            SIMD3(-0.5, -0.5, 0.5), SIMD3(0.5, -0.5, 0.5),
            SIMD3(0.5, 0.5, 0.5), SIMD3(-0.5, 0.5, 0.5),
        ]
        let indices: [UInt32] = [
            0, 1, 2, 0, 2, 3,
            4, 6, 5, 4, 7, 6,
            0, 4, 5, 0, 5, 1,
            2, 6, 7, 2, 7, 3,
            0, 3, 7, 0, 7, 4,
            1, 5, 6, 1, 6, 2,
        ]
        let normals = vertices.map { simd_normalize($0) }
        let colors = [SIMD3<Float>](repeating: SIMD3(0.72, 0.72, 0.72), count: vertices.count)
        return try aligner.makePreparedMesh(
            vertices: vertices,
            normals: normals,
            colors: colors,
            indices: indices
        )
    }

    private func makeSyntheticFrame(width: Int = 256, height: Int = 192) throws -> RGBDInputFrame {
        var rgb: CVPixelBuffer?
        let rgbStatus = CVPixelBufferCreate(
            nil, width, height, kCVPixelFormatType_420YpCbCr8BiPlanarFullRange, nil, &rgb
        )
        XCTAssertEqual(rgbStatus, kCVReturnSuccess)
        let rgbBuffer = try XCTUnwrap(rgb)
        CVPixelBufferLockBaseAddress(rgbBuffer, [])
        defer { CVPixelBufferUnlockBaseAddress(rgbBuffer, []) }
        let yBase = try XCTUnwrap(CVPixelBufferGetBaseAddressOfPlane(rgbBuffer, 0))
            .assumingMemoryBound(to: UInt8.self)
        let yStride = CVPixelBufferGetBytesPerRowOfPlane(rgbBuffer, 0)
        for y in 0..<height {
            for x in 0..<width {
                let inCenter = x >= width / 4 && x < (3 * width) / 4 && y >= height / 4 && y < (3 * height) / 4
                yBase[y * yStride + x] = inCenter ? 190 : 70
            }
        }
        let cBase = try XCTUnwrap(CVPixelBufferGetBaseAddressOfPlane(rgbBuffer, 1))
            .assumingMemoryBound(to: UInt8.self)
        let cW = CVPixelBufferGetWidthOfPlane(rgbBuffer, 1)
        let cH = CVPixelBufferGetHeightOfPlane(rgbBuffer, 1)
        let cStride = CVPixelBufferGetBytesPerRowOfPlane(rgbBuffer, 1)
        for y in 0..<cH {
            for x in 0..<(cW * 2) { cBase[y * cStride + x] = 128 }
        }

        var depth: CVPixelBuffer?
        let depthStatus = CVPixelBufferCreate(
            kCFAllocatorDefault, width, height,
            kCVPixelFormatType_DepthFloat32, nil, &depth
        )
        XCTAssertEqual(depthStatus, kCVReturnSuccess)
        let depthBuffer = try XCTUnwrap(depth)
        CVPixelBufferLockBaseAddress(depthBuffer, [])
        defer { CVPixelBufferUnlockBaseAddress(depthBuffer, []) }
        let dBase = try XCTUnwrap(CVPixelBufferGetBaseAddress(depthBuffer))
            .assumingMemoryBound(to: Float.self)
        let dStride = CVPixelBufferGetBytesPerRow(depthBuffer) / MemoryLayout<Float>.stride
        for y in 0..<height {
            for x in 0..<width { dBase[y * dStride + x] = 0.45 }
        }

        let K = simd_float3x3(columns: (
            SIMD3<Float>(220, 0, 0),
            SIMD3<Float>(0, 220, 0),
            SIMD3<Float>(Float(width) * 0.5, Float(height) * 0.5, 1)
        ))
        return RGBDInputFrame(
            rgbBuffer: rgbBuffer,
            depthBuffer: depthBuffer,
            intrinsics: K,
            gravityUpInCvCam: SIMD3(0, -1, 0),
            rotation90CW: 0,
            timestamp: 0
        )
    }

    // MARK: - Live CoreML helpers

    private func repoRoot() -> URL {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
    }

    private func hasModel(_ name: String, in directory: URL) -> Bool {
        let fm = FileManager.default
        return fm.fileExists(atPath: directory.appendingPathComponent("\(name).mlmodelc").path)
            || fm.fileExists(atPath: directory.appendingPathComponent("\(name).mlpackage").path)
    }

    private func stagedCoreMLDirectory(
        requireFoundationPose: Bool = true,
        requireModels: [String] = ["DINOv2Small"]
    ) throws -> URL {
        var candidates: [URL] = []
        if let env = ProcessInfo.processInfo.environment["MESHLOCK_TEST_COREML_DIR"], !env.isEmpty {
            candidates.append(URL(fileURLWithPath: env, isDirectory: true))
        }
        let root = repoRoot()
        candidates.append(root.appendingPathComponent("examples/ios-demo/Resources/CoreML", isDirectory: true))
        candidates.append(root.appendingPathComponent(".fp-cache/coreml-models", isDirectory: true))
        candidates.append(root.appendingPathComponent(".fp-cache/coreml", isDirectory: true))

        let required = requireFoundationPose
            ? ["FoundationPoseRefine", "FoundationPoseScoreFeature", "FoundationPoseScoreCross"] + requireModels
            : requireModels
        for directory in candidates {
            var isDirectory: ObjCBool = false
            guard FileManager.default.fileExists(atPath: directory.path, isDirectory: &isDirectory),
                  isDirectory.boolValue else { continue }
            if required.allSatisfy({ hasModel($0, in: directory) }) {
                return directory
            }
        }
        throw XCTSkip("Optional local CoreML models not found (set MESHLOCK_TEST_COREML_DIR or stage examples/ios-demo/Resources/CoreML)")
    }

    // MARK: - CADViewpointSnapshot validation

    func testSnapshotValidatesPlanarInputs() throws {
        let pixels = 224 * 224
        let rgb = (0..<(3 * pixels)).map { Float($0 % 256) / 255.0 }
        let mask = [Float](repeating: 0, count: pixels)
        let metadata = TemplateViewMetadata(distanceMeters: 0.42, label: "ring_full_00")
        let matrix = rotation(angle: 0.5)
        let snapshot = try CADViewpointSnapshot(
            rgbPlanarCHW: rgb,
            foregroundMask: mask,
            rotationCamFromCAD: matrix,
            metadata: metadata
        )
        XCTAssertEqual(snapshot.rgbPlanarCHW, rgb)
        XCTAssertEqual(snapshot.foregroundMask, mask)
        XCTAssertEqual(snapshot.metadata, metadata)
        XCTAssertEqual(snapshot.metadata.label, "ring_full_00")
        XCTAssertEqual(snapshot.metadata.distanceMeters, 0.42)
        for col in 0..<3 {
            for row in 0..<3 {
                XCTAssertEqual(snapshot.rotationCamFromCAD[col][row], matrix[col][row])
            }
        }
        XCTAssertEqual(CADViewpointSnapshot.imageSize, 224)
    }

    func testSnapshotRejectsInvalidPlanarInputs() {
        let pixels = 224 * 224
        let rgb = [Float](repeating: 0.5, count: 3 * pixels)
        let mask = [Float](repeating: 0, count: pixels)
        let identity = matrix_identity_float3x3

        XCTAssertThrowsError(try CADViewpointSnapshot(
            rgbPlanarCHW: [Float](repeating: 0, count: 3 * pixels - 1),
            foregroundMask: mask,
            rotationCamFromCAD: identity
        )) { error in
            XCTAssertEqual((error as NSError).domain, self.domain)
        }
        XCTAssertThrowsError(try CADViewpointSnapshot(
            rgbPlanarCHW: rgb,
            foregroundMask: [Float](repeating: 0, count: pixels - 1),
            rotationCamFromCAD: identity
        )) { error in
            XCTAssertEqual((error as NSError).domain, self.domain)
        }

        var nonFiniteRGB = rgb
        nonFiniteRGB[17] = .nan
        XCTAssertThrowsError(try CADViewpointSnapshot(
            rgbPlanarCHW: nonFiniteRGB,
            foregroundMask: mask,
            rotationCamFromCAD: identity
        )) { error in
            XCTAssertEqual((error as NSError).domain, self.domain)
            XCTAssertTrue((error as NSError).localizedDescription.contains("non-finite"))
        }

        var nonFiniteMask = mask
        nonFiniteMask[3] = .infinity
        XCTAssertThrowsError(try CADViewpointSnapshot(
            rgbPlanarCHW: rgb,
            foregroundMask: nonFiniteMask,
            rotationCamFromCAD: identity
        )) { error in
            XCTAssertEqual((error as NSError).domain, self.domain)
            XCTAssertTrue((error as NSError).localizedDescription.contains("non-finite"))
        }

        // Reflection (determinant -1) is not a rotation matrix.
        let reflection = simd_float3x3(diagonal: SIMD3<Float>(-1, 1, 1))
        XCTAssertThrowsError(try CADViewpointSnapshot(
            rgbPlanarCHW: rgb,
            foregroundMask: mask,
            rotationCamFromCAD: reflection
        )) { error in
            XCTAssertEqual((error as NSError).domain, self.domain)
        }

        // Scaled matrix is not orthonormal.
        let scaled = simd_float3x3(diagonal: SIMD3<Float>(2, 2, 2))
        XCTAssertThrowsError(try CADViewpointSnapshot(
            rgbPlanarCHW: rgb,
            foregroundMask: mask,
            rotationCamFromCAD: scaled
        )) { error in
            XCTAssertEqual((error as NSError).domain, self.domain)
        }

        var nonFiniteRotation = identity
        nonFiniteRotation.columns.0.x = .nan
        XCTAssertThrowsError(try CADViewpointSnapshot(
            rgbPlanarCHW: rgb,
            foregroundMask: mask,
            rotationCamFromCAD: nonFiniteRotation
        )) { error in
            XCTAssertEqual((error as NSError).domain, self.domain)
        }
    }

    func testSnapshotRGBA8Exact224ConvertsPlanarAndAlphaMask() throws {
        let size = 224
        let pixels = size * size
        var rgba = [UInt8](repeating: 0, count: pixels * 4)
        for y in 0..<size {
            for x in 0..<size {
                let base = (y * size + x) * 4
                let isTop = y < size / 2
                rgba[base] = 255
                rgba[base + 1] = 128
                rgba[base + 2] = 0
                rgba[base + 3] = isTop ? 255 : 64
            }
        }
        let snapshot = try CADViewpointSnapshot(
            rgbaBytes: rgba,
            width: size,
            height: size,
            rotationCamFromCAD: matrix_identity_float3x3
        )
        XCTAssertEqual(snapshot.rgbPlanarCHW.count, 3 * pixels)
        XCTAssertEqual(snapshot.foregroundMask.count, pixels)
        XCTAssertEqual(snapshot.rgbPlanarCHW[0], 1.0)
        XCTAssertEqual(snapshot.rgbPlanarCHW[pixels], Float(128) / 255.0, accuracy: 1e-6)
        XCTAssertEqual(snapshot.rgbPlanarCHW[2 * pixels], 0.0)
        XCTAssertEqual(snapshot.foregroundMask[0], 1.0)
        XCTAssertEqual(snapshot.foregroundMask[(size - 1) * size], 0.0)
        // Custom alpha threshold drops the 64-alpha bottom half.
        let snapshotLowThreshold = try CADViewpointSnapshot(
            rgbaBytes: rgba,
            width: size,
            height: size,
            rotationCamFromCAD: matrix_identity_float3x3,
            alphaThreshold: 32
        )
        XCTAssertEqual(snapshotLowThreshold.foregroundMask[(size - 1) * size], 1.0)

        XCTAssertThrowsError(try CADViewpointSnapshot(
            rgbaBytes: [UInt8](repeating: 0, count: rgba.count - 4),
            width: size,
            height: size,
            rotationCamFromCAD: matrix_identity_float3x3
        )) { error in
            XCTAssertEqual((error as NSError).domain, self.domain)
        }
        XCTAssertThrowsError(try CADViewpointSnapshot(
            rgbaBytes: rgba,
            width: 0,
            height: size,
            rotationCamFromCAD: matrix_identity_float3x3
        )) { error in
            XCTAssertEqual((error as NSError).domain, self.domain)
        }
    }

    func testSnapshotRGBA8ResamplesNon224AndMasks() throws {
        let srcSize = 448
        var rgba = [UInt8](repeating: 0, count: srcSize * srcSize * 4)
        for y in 0..<srcSize {
            for x in 0..<srcSize {
                let base = (y * srcSize + x) * 4
                if y < srcSize / 2 {
                    rgba[base] = 255
                    rgba[base + 1] = 0
                    rgba[base + 2] = 0
                    rgba[base + 3] = 255
                } else {
                    rgba[base] = 0
                    rgba[base + 1] = 0
                    rgba[base + 2] = 255
                    rgba[base + 3] = 0
                }
            }
        }
        let snapshot = try CADViewpointSnapshot(
            rgbaBytes: rgba,
            width: srcSize,
            height: srcSize,
            rotationCamFromCAD: matrix_identity_float3x3
        )
        let pixels = 224 * 224
        let topIndex = 20 * 224 + 112
        let bottomIndex = 200 * 224 + 112
        XCTAssertEqual(snapshot.rgbPlanarCHW[topIndex], 1.0, accuracy: 1e-5)
        XCTAssertEqual(snapshot.rgbPlanarCHW[pixels + topIndex], 0.0, accuracy: 1e-5)
        XCTAssertEqual(snapshot.rgbPlanarCHW[2 * pixels + topIndex], 0.0, accuracy: 1e-5)
        XCTAssertEqual(snapshot.foregroundMask[topIndex], 1.0)
        XCTAssertEqual(snapshot.rgbPlanarCHW[2 * pixels + bottomIndex], 1.0, accuracy: 1e-5)
        XCTAssertEqual(snapshot.foregroundMask[bottomIndex], 0.0)

        // Supplied mask at source resolution is resampled along with the image.
        var sourceMask = [Float](repeating: 0, count: srcSize * srcSize)
        for y in 0..<srcSize {
            for x in 0..<srcSize where x < srcSize / 2 {
                sourceMask[y * srcSize + x] = 1
            }
        }
        let withResampledMask = try CADViewpointSnapshot(
            rgbaBytes: rgba,
            width: srcSize,
            height: srcSize,
            rotationCamFromCAD: matrix_identity_float3x3,
            foregroundMask: sourceMask
        )
        XCTAssertEqual(withResampledMask.foregroundMask[100 * 224 + 50], 1.0)
        XCTAssertEqual(withResampledMask.foregroundMask[100 * 224 + 180], 0.0)

        // Supplied 224x224 mask is accepted directly even when source image is non-224.
        let smallW = 112, smallH = 64
        let smallRGBA = [UInt8](repeating: 128, count: smallW * smallH * 4)
        var directMask = [Float](repeating: 0, count: pixels)
        directMask[0] = 0.5
        directMask[pixels - 1] = 1.0
        let withDirectMask = try CADViewpointSnapshot(
            rgbaBytes: smallRGBA,
            width: smallW,
            height: smallH,
            rotationCamFromCAD: matrix_identity_float3x3,
            foregroundMask: directMask
        )
        XCTAssertEqual(withDirectMask.foregroundMask[0], 0.5)
        XCTAssertEqual(withDirectMask.foregroundMask[pixels - 1], 1.0)

        // Wrong mask length is rejected.
        XCTAssertThrowsError(try CADViewpointSnapshot(
            rgbaBytes: smallRGBA,
            width: smallW,
            height: smallH,
            rotationCamFromCAD: matrix_identity_float3x3,
            foregroundMask: [Float](repeating: 0, count: 123)
        )) { error in
            XCTAssertEqual((error as NSError).domain, self.domain)
        }
    }

    func testSnapshotCGImageSolidAndTransparentAlphaUnpremultiplication() throws {
        let colorSpace = try XCTUnwrap(CGColorSpace(name: CGColorSpace.sRGB))
        let bitmapInfo = CGImageAlphaInfo.premultipliedLast.rawValue | CGBitmapInfo.byteOrder32Big.rawValue

        func makeImage(size: Int, draw: (CGContext) -> Void) throws -> CGImage {
            let context = try XCTUnwrap(CGContext(
                data: nil,
                width: size,
                height: size,
                bitsPerComponent: 8,
                bytesPerRow: size * 4,
                space: colorSpace,
                bitmapInfo: bitmapInfo
            ))
            context.clear(CGRect(x: 0, y: 0, width: size, height: size))
            draw(context)
            return try XCTUnwrap(context.makeImage())
        }

        let red = try XCTUnwrap(CGColor(colorSpace: colorSpace, components: [1, 0, 0, 1]))
        let halfRed = try XCTUnwrap(CGColor(colorSpace: colorSpace, components: [1, 0, 0, 0.5]))

        // Solid opaque red across the whole image.
        let solidImage = try makeImage(size: 32) { context in
            context.setFillColor(red)
            context.fill(CGRect(x: 0, y: 0, width: 32, height: 32))
        }
        let solid = try CADViewpointSnapshot(
            cgImage: solidImage,
            rotationCamFromCAD: matrix_identity_float3x3
        )
        let pixels = 224 * 224
        XCTAssertEqual(solid.rgbPlanarCHW.count, 3 * pixels)
        XCTAssertEqual(solid.foregroundMask.count, pixels)
        XCTAssertTrue(solid.foregroundMask.allSatisfy { $0 == 1.0 })
        XCTAssertEqual(solid.rgbPlanarCHW[0], 1.0, accuracy: 0.01)
        XCTAssertEqual(solid.rgbPlanarCHW[pixels], 0.0, accuracy: 0.01)
        XCTAssertEqual(solid.rgbPlanarCHW[2 * pixels], 0.0, accuracy: 0.01)

        // Semi-transparent red: premultiplied RGB (~128, 0, 0) must be un-premultiplied to ~(1, 0, 0).
        let halfImage = try makeImage(size: 32) { context in
            context.setFillColor(halfRed)
            context.fill(CGRect(x: 0, y: 0, width: 32, height: 32))
        }
        let half = try CADViewpointSnapshot(
            cgImage: halfImage,
            rotationCamFromCAD: matrix_identity_float3x3,
            alphaThreshold: 64
        )
        XCTAssertGreaterThan(half.rgbPlanarCHW[pixels / 2], 0.95)
        XCTAssertLessThan(half.rgbPlanarCHW[pixels + pixels / 2], 0.05)
        XCTAssertEqual(half.foregroundMask[pixels / 2], 1.0)

        // Transparent background is zeroed to black RGB, opaque center stays red.
        let centeredImage = try makeImage(size: 32) { context in
            context.setFillColor(red)
            context.fill(CGRect(x: 8, y: 8, width: 16, height: 16))
        }
        let centered = try CADViewpointSnapshot(
            cgImage: centeredImage,
            rotationCamFromCAD: matrix_identity_float3x3
        )
        XCTAssertEqual(centered.rgbPlanarCHW[0], 0.0, accuracy: 1e-6)
        XCTAssertEqual(centered.rgbPlanarCHW[pixels], 0.0, accuracy: 1e-6)
        XCTAssertEqual(centered.rgbPlanarCHW[2 * pixels], 0.0, accuracy: 1e-6)
        XCTAssertEqual(centered.foregroundMask[0], 0.0)
        let center = 112 * 224 + 112
        XCTAssertEqual(centered.rgbPlanarCHW[center], 1.0, accuracy: 0.01)
        XCTAssertEqual(centered.foregroundMask[center], 1.0)
    }

    // MARK: - CADTemplateBank validation

    func testBankValidationAccepts384And768Dimensions() throws {
        let bank384 = makeBank(dimension: 384)
        XCTAssertNoThrow(try bank384.validate())
        XCTAssertNoThrow(try bank384.validate(expectedDescriptorDimension: 384))
        XCTAssertEqual(bank384.viewCount, 3)

        let bank768 = makeBank(dimension: 768)
        XCTAssertNoThrow(try bank768.validate())
        XCTAssertNoThrow(try bank768.validate(expectedDescriptorDimension: 768))
    }

    func testBankValidationRejectsDimensionMismatch() {
        let bank768 = makeBank(dimension: 768)
        XCTAssertThrowsError(try bank768.validate(expectedDescriptorDimension: 384)) { error in
            let nsError = error as NSError
            XCTAssertEqual(nsError.domain, self.domain)
            XCTAssertEqual(
                nsError.localizedDescription,
                "Template bank descriptor dimension 768 does not match active detector dimension 384"
            )
        }
        let bank384 = makeBank(dimension: 384)
        XCTAssertThrowsError(try bank384.validate(expectedDescriptorDimension: 768)) { error in
            let nsError = error as NSError
            XCTAssertEqual(nsError.domain, self.domain)
            XCTAssertTrue(nsError.localizedDescription.contains("descriptor dimension 384 does not match active detector dimension 768"))
        }
    }

    func testBankValidationRejectsOutOfRangeViewIDs() {
        let outOfRange = makeBank(fgViewIds: [0, 3, 1, 2, 0])
        XCTAssertThrowsError(try outOfRange.validate()) { error in
            let nsError = error as NSError
            XCTAssertEqual(nsError.domain, self.domain)
            XCTAssertTrue(nsError.localizedDescription.contains("out of range"))
        }
        let negative = makeBank(fgViewIds: [0, -1, 1, 2, 0])
        XCTAssertThrowsError(try negative.validate()) { error in
            XCTAssertTrue((error as NSError).localizedDescription.contains("out of range"))
        }
    }

    func testBankValidationRejectsNonFiniteValues() {
        let base = makeBank()
        var fg = base.fgDescriptors
        fg[3] = .nan
        let badFG = CADTemplateBank(
            detectorModelName: base.detectorModelName,
            detectorAdapter: base.detectorAdapter,
            descriptorDimension: base.descriptorDimension,
            objectDiameter: base.objectDiameter,
            templateRotations: base.templateRotations,
            templateMetadata: base.templateMetadata,
            templateClsTokens: base.templateClsTokens,
            fgDescriptors: fg,
            fgCount: base.fgCount,
            fgViewIds: base.fgViewIds,
            bgDescriptors: base.bgDescriptors,
            bgCount: base.bgCount
        )
        XCTAssertThrowsError(try badFG.validate()) { error in
            let nsError = error as NSError
            XCTAssertEqual(nsError.domain, self.domain)
            XCTAssertTrue(nsError.localizedDescription.contains("foreground descriptors"))
        }

        var bg = base.bgDescriptors
        bg[1] = .infinity
        let badBG = CADTemplateBank(
            detectorModelName: base.detectorModelName,
            detectorAdapter: base.detectorAdapter,
            descriptorDimension: base.descriptorDimension,
            objectDiameter: base.objectDiameter,
            templateRotations: base.templateRotations,
            templateMetadata: base.templateMetadata,
            templateClsTokens: base.templateClsTokens,
            fgDescriptors: base.fgDescriptors,
            fgCount: base.fgCount,
            fgViewIds: base.fgViewIds,
            bgDescriptors: bg,
            bgCount: base.bgCount
        )
        XCTAssertThrowsError(try badBG.validate()) { error in
            XCTAssertTrue((error as NSError).localizedDescription.contains("background descriptors"))
        }

        var tokens = base.templateClsTokens
        tokens[0][4] = .nan
        let badCls = CADTemplateBank(
            detectorModelName: base.detectorModelName,
            detectorAdapter: base.detectorAdapter,
            descriptorDimension: base.descriptorDimension,
            objectDiameter: base.objectDiameter,
            templateRotations: base.templateRotations,
            templateMetadata: base.templateMetadata,
            templateClsTokens: tokens,
            fgDescriptors: base.fgDescriptors,
            fgCount: base.fgCount,
            fgViewIds: base.fgViewIds,
            bgDescriptors: base.bgDescriptors,
            bgCount: base.bgCount
        )
        XCTAssertThrowsError(try badCls.validate()) { error in
            XCTAssertTrue((error as NSError).localizedDescription.contains("CLS token[0]"))
        }

        var rotations = base.templateRotations
        var badMatrix = rotations[1]
        badMatrix.columns.0.y = .infinity
        rotations[1] = badMatrix
        let badRotation = CADTemplateBank(
            detectorModelName: base.detectorModelName,
            detectorAdapter: base.detectorAdapter,
            descriptorDimension: base.descriptorDimension,
            objectDiameter: base.objectDiameter,
            templateRotations: rotations,
            templateMetadata: base.templateMetadata,
            templateClsTokens: base.templateClsTokens,
            fgDescriptors: base.fgDescriptors,
            fgCount: base.fgCount,
            fgViewIds: base.fgViewIds,
            bgDescriptors: base.bgDescriptors,
            bgCount: base.bgCount
        )
        XCTAssertThrowsError(try badRotation.validate()) { error in
            XCTAssertTrue((error as NSError).localizedDescription.contains("rotation[1]"))
        }
    }

    func testBankValidationRejectsMismatchedCounts() {
        let base = makeBank()
        XCTAssertThrowsError(try CADTemplateBank(
            detectorModelName: base.detectorModelName,
            detectorAdapter: base.detectorAdapter,
            descriptorDimension: base.descriptorDimension,
            objectDiameter: base.objectDiameter,
            templateRotations: base.templateRotations,
            templateMetadata: Array(base.templateMetadata.dropLast()),
            templateClsTokens: base.templateClsTokens,
            fgDescriptors: base.fgDescriptors,
            fgCount: base.fgCount,
            fgViewIds: base.fgViewIds,
            bgDescriptors: base.bgDescriptors,
            bgCount: base.bgCount
        ).validate())

        XCTAssertThrowsError(try CADTemplateBank(
            detectorModelName: base.detectorModelName,
            detectorAdapter: base.detectorAdapter,
            descriptorDimension: base.descriptorDimension,
            objectDiameter: base.objectDiameter,
            templateRotations: base.templateRotations,
            templateMetadata: base.templateMetadata,
            templateClsTokens: Array(base.templateClsTokens.dropLast()),
            fgDescriptors: base.fgDescriptors,
            fgCount: base.fgCount,
            fgViewIds: base.fgViewIds,
            bgDescriptors: base.bgDescriptors,
            bgCount: base.bgCount
        ).validate())

        XCTAssertThrowsError(try CADTemplateBank(
            detectorModelName: base.detectorModelName,
            detectorAdapter: base.detectorAdapter,
            descriptorDimension: base.descriptorDimension,
            objectDiameter: base.objectDiameter,
            templateRotations: base.templateRotations,
            templateMetadata: base.templateMetadata,
            templateClsTokens: base.templateClsTokens,
            fgDescriptors: Array(base.fgDescriptors.dropLast()),
            fgCount: base.fgCount,
            fgViewIds: base.fgViewIds,
            bgDescriptors: base.bgDescriptors,
            bgCount: base.bgCount
        ).validate())

        XCTAssertThrowsError(try CADTemplateBank(
            detectorModelName: base.detectorModelName,
            detectorAdapter: base.detectorAdapter,
            descriptorDimension: base.descriptorDimension,
            objectDiameter: base.objectDiameter,
            templateRotations: base.templateRotations,
            templateMetadata: base.templateMetadata,
            templateClsTokens: base.templateClsTokens,
            fgDescriptors: base.fgDescriptors,
            fgCount: base.fgCount,
            fgViewIds: Array(base.fgViewIds.dropLast()),
            bgDescriptors: base.bgDescriptors,
            bgCount: base.bgCount
        ).validate())

        XCTAssertThrowsError(try CADTemplateBank(
            detectorModelName: base.detectorModelName,
            detectorAdapter: base.detectorAdapter,
            descriptorDimension: base.descriptorDimension,
            objectDiameter: base.objectDiameter,
            templateRotations: base.templateRotations,
            templateMetadata: base.templateMetadata,
            templateClsTokens: base.templateClsTokens,
            fgDescriptors: base.fgDescriptors,
            fgCount: base.fgCount,
            fgViewIds: base.fgViewIds,
            bgDescriptors: Array(base.bgDescriptors.dropLast()),
            bgCount: base.bgCount
        ).validate())

        XCTAssertThrowsError(try CADTemplateBank(
            detectorModelName: base.detectorModelName,
            detectorAdapter: base.detectorAdapter,
            descriptorDimension: base.descriptorDimension,
            objectDiameter: base.objectDiameter,
            templateRotations: [],
            templateMetadata: [],
            templateClsTokens: [],
            fgDescriptors: base.fgDescriptors,
            fgCount: base.fgCount,
            fgViewIds: base.fgViewIds,
            bgDescriptors: base.bgDescriptors,
            bgCount: base.bgCount
        ).validate())

        XCTAssertThrowsError(try CADTemplateBank(
            detectorModelName: base.detectorModelName,
            detectorAdapter: base.detectorAdapter,
            descriptorDimension: base.descriptorDimension,
            objectDiameter: 0,
            templateRotations: base.templateRotations,
            templateMetadata: base.templateMetadata,
            templateClsTokens: base.templateClsTokens,
            fgDescriptors: base.fgDescriptors,
            fgCount: base.fgCount,
            fgViewIds: base.fgViewIds,
            bgDescriptors: base.bgDescriptors,
            bgCount: base.bgCount
        ).validate())

        XCTAssertThrowsError(try CADTemplateBank(
            formatVersion: 99,
            detectorModelName: base.detectorModelName,
            detectorAdapter: base.detectorAdapter,
            descriptorDimension: base.descriptorDimension,
            objectDiameter: base.objectDiameter,
            templateRotations: base.templateRotations,
            templateMetadata: base.templateMetadata,
            templateClsTokens: base.templateClsTokens,
            fgDescriptors: base.fgDescriptors,
            fgCount: base.fgCount,
            fgViewIds: base.fgViewIds,
            bgDescriptors: base.bgDescriptors,
            bgCount: base.bgCount
        ).validate())
    }

    func testBankValidationRejectsBadCLSNorms() {
        let base = makeBank()
        var zeroTokens = base.templateClsTokens
        zeroTokens[1] = [Float](repeating: 0, count: base.descriptorDimension)
        let zeroBank = CADTemplateBank(
            detectorModelName: base.detectorModelName,
            detectorAdapter: base.detectorAdapter,
            descriptorDimension: base.descriptorDimension,
            objectDiameter: base.objectDiameter,
            templateRotations: base.templateRotations,
            templateMetadata: base.templateMetadata,
            templateClsTokens: zeroTokens,
            fgDescriptors: base.fgDescriptors,
            fgCount: base.fgCount,
            fgViewIds: base.fgViewIds,
            bgDescriptors: base.bgDescriptors,
            bgCount: base.bgCount
        )
        XCTAssertThrowsError(try zeroBank.validate()) { error in
            let nsError = error as NSError
            XCTAssertEqual(nsError.domain, self.domain)
            XCTAssertTrue(nsError.localizedDescription.contains("CLS token[1]"))
        }

        var scaledTokens = base.templateClsTokens
        scaledTokens[0] = scaledTokens[0].map { $0 * 2.0 }
        let scaledBank = CADTemplateBank(
            detectorModelName: base.detectorModelName,
            detectorAdapter: base.detectorAdapter,
            descriptorDimension: base.descriptorDimension,
            objectDiameter: base.objectDiameter,
            templateRotations: base.templateRotations,
            templateMetadata: base.templateMetadata,
            templateClsTokens: scaledTokens,
            fgDescriptors: base.fgDescriptors,
            fgCount: base.fgCount,
            fgViewIds: base.fgViewIds,
            bgDescriptors: base.bgDescriptors,
            bgCount: base.bgCount
        )
        XCTAssertThrowsError(try scaledBank.validate()) { error in
            XCTAssertTrue((error as NSError).localizedDescription.contains("L2-normalized"))
        }

        var wrongLength = base.templateClsTokens
        wrongLength[0] = Array(wrongLength[0].dropLast())
        let wrongLengthBank = CADTemplateBank(
            detectorModelName: base.detectorModelName,
            detectorAdapter: base.detectorAdapter,
            descriptorDimension: base.descriptorDimension,
            objectDiameter: base.objectDiameter,
            templateRotations: base.templateRotations,
            templateMetadata: base.templateMetadata,
            templateClsTokens: wrongLength,
            fgDescriptors: base.fgDescriptors,
            fgCount: base.fgCount,
            fgViewIds: base.fgViewIds,
            bgDescriptors: base.bgDescriptors,
            bgCount: base.bgCount
        )
        XCTAssertThrowsError(try wrongLengthBank.validate()) { error in
            XCTAssertTrue((error as NSError).localizedDescription.contains("has length"))
        }
    }

    func testBankValidationRejectsNonOrthonormalAndReflectionRotations() {
        let base = makeBank()
        var rotations = base.templateRotations
        // Reflection: det = -1, orthonormal but not a proper rotation.
        rotations[0] = simd_float3x3(diagonal: SIMD3<Float>(-1, 1, 1))
        let reflectionBank = CADTemplateBank(
            detectorModelName: base.detectorModelName,
            detectorAdapter: base.detectorAdapter,
            descriptorDimension: base.descriptorDimension,
            objectDiameter: base.objectDiameter,
            templateRotations: rotations,
            templateMetadata: base.templateMetadata,
            templateClsTokens: base.templateClsTokens,
            fgDescriptors: base.fgDescriptors,
            fgCount: base.fgCount,
            fgViewIds: base.fgViewIds,
            bgDescriptors: base.bgDescriptors,
            bgCount: base.bgCount
        )
        XCTAssertThrowsError(try reflectionBank.validate()) { error in
            let nsError = error as NSError
            XCTAssertEqual(nsError.domain, self.domain)
            XCTAssertTrue(nsError.localizedDescription.contains("rotation[0]"))
        }

        var scaled = base.templateRotations
        scaled[1] = simd_float3x3(diagonal: SIMD3<Float>(2, 2, 2))
        let scaledBank = CADTemplateBank(
            detectorModelName: base.detectorModelName,
            detectorAdapter: base.detectorAdapter,
            descriptorDimension: base.descriptorDimension,
            objectDiameter: base.objectDiameter,
            templateRotations: scaled,
            templateMetadata: base.templateMetadata,
            templateClsTokens: base.templateClsTokens,
            fgDescriptors: base.fgDescriptors,
            fgCount: base.fgCount,
            fgViewIds: base.fgViewIds,
            bgDescriptors: base.bgDescriptors,
            bgCount: base.bgCount
        )
        XCTAssertThrowsError(try scaledBank.validate()) { error in
            let nsError = error as NSError
            XCTAssertEqual(nsError.domain, self.domain)
            XCTAssertTrue(nsError.localizedDescription.contains("rotation[1]"))
        }
    }

    func testBankValidationRejectsOverflowingDescriptorCounts() {
        let base = makeBank()
        let overflowBank = CADTemplateBank(
            detectorModelName: base.detectorModelName,
            detectorAdapter: base.detectorAdapter,
            descriptorDimension: base.descriptorDimension,
            objectDiameter: base.objectDiameter,
            templateRotations: base.templateRotations,
            templateMetadata: base.templateMetadata,
            templateClsTokens: base.templateClsTokens,
            fgDescriptors: base.fgDescriptors,
            fgCount: Int.max,
            fgViewIds: base.fgViewIds,
            bgDescriptors: base.bgDescriptors,
            bgCount: base.bgCount
        )
        XCTAssertThrowsError(try overflowBank.validate()) { error in
            let nsError = error as NSError
            XCTAssertEqual(nsError.domain, self.domain)
            XCTAssertTrue(nsError.localizedDescription.contains("overflows"))
        }

        let bgOverflowBank = CADTemplateBank(
            detectorModelName: base.detectorModelName,
            detectorAdapter: base.detectorAdapter,
            descriptorDimension: base.descriptorDimension,
            objectDiameter: base.objectDiameter,
            templateRotations: base.templateRotations,
            templateMetadata: base.templateMetadata,
            templateClsTokens: base.templateClsTokens,
            fgDescriptors: base.fgDescriptors,
            fgCount: base.fgCount,
            fgViewIds: base.fgViewIds,
            bgDescriptors: base.bgDescriptors,
            bgCount: Int.max
        )
        XCTAssertThrowsError(try bgOverflowBank.validate()) { error in
            let nsError = error as NSError
            XCTAssertEqual(nsError.domain, self.domain)
            XCTAssertTrue(nsError.localizedDescription.contains("overflows"))
        }
    }

    func testBundleManifestRejectsReflectionRotationAndOverflowCount() throws {
        let bank = makeBank()
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("meshlock-bank-manifest-hardening-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        try bank.save(to: directory, storageType: .float32)
        let manifestURL = directory.appendingPathComponent("manifest.json")
        let originalManifest = try JSONSerialization.jsonObject(with: Data(contentsOf: manifestURL)) as? [String: Any]

        // Reflection matrix (det = -1) in manifest.json must be rejected cleanly.
        var reflectionManifest = try XCTUnwrap(originalManifest)
        var rotations = try XCTUnwrap(reflectionManifest["template_rotations"] as? [[Double]])
        rotations[0] = [-1, 0, 0, 0, 1, 0, 0, 0, 1]
        reflectionManifest["template_rotations"] = rotations
        try JSONSerialization.data(withJSONObject: reflectionManifest, options: [.prettyPrinted, .sortedKeys])
            .write(to: manifestURL, options: .atomic)
        XCTAssertThrowsError(try CADTemplateBank(contentsOf: directory)) { error in
            let nsError = error as NSError
            XCTAssertEqual(nsError.domain, self.domain)
            XCTAssertTrue(nsError.localizedDescription.contains("rotation[0]"))
        }

        // Hostile Int.max descriptor count must throw instead of trapping on Int overflow.
        var overflowManifest = try XCTUnwrap(originalManifest)
        overflowManifest["fg_count"] = Int.max
        try JSONSerialization.data(withJSONObject: overflowManifest, options: [.prettyPrinted, .sortedKeys])
            .write(to: manifestURL, options: .atomic)
        XCTAssertThrowsError(try CADTemplateBank(contentsOf: directory)) { error in
            let nsError = error as NSError
            XCTAssertEqual(nsError.domain, self.domain)
            XCTAssertTrue(nsError.localizedDescription.contains("overflow"))
        }
    }

    // MARK: - Portable bundle persistence

    func testBundleRoundTripFloat32IsBitExact() throws {
        let bank = makeBank(
            dimension: 384,
            viewCount: 4,
            fgCount: 9,
            bgCount: 11,
            modelName: "DINOv2Small",
            adapter: "lora-adapter-v1",
            objectDiameter: 0.173
        )
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("meshlock-bank-f32-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: directory) }

        try bank.save(to: directory, storageType: .float32)

        let fm = FileManager.default
        for name in ["manifest.json", "fg_descriptors.bin", "bg_descriptors.bin", "cls_tokens.bin", "fg_view_ids.bin"] {
            XCTAssertTrue(fm.fileExists(atPath: directory.appendingPathComponent(name).path), "Missing \(name)")
        }
        let manifestData = try Data(contentsOf: directory.appendingPathComponent("manifest.json"))
        let manifestText = try XCTUnwrap(String(data: manifestData, encoding: .utf8))
        XCTAssertTrue(manifestText.contains("\"format_version\" : 1"))
        XCTAssertTrue(manifestText.contains("\"descriptor_storage_type\" : \"float32\""))
        XCTAssertTrue(manifestText.contains("\"checksums\""))

        let loaded = try CADTemplateBank(contentsOf: directory)
        XCTAssertEqual(loaded.formatVersion, bank.formatVersion)
        XCTAssertEqual(loaded.detectorModelName, bank.detectorModelName)
        XCTAssertEqual(loaded.detectorAdapter, bank.detectorAdapter)
        XCTAssertEqual(loaded.descriptorDimension, bank.descriptorDimension)
        XCTAssertEqual(loaded.objectDiameter, bank.objectDiameter)
        XCTAssertEqual(loaded.viewCount, bank.viewCount)
        XCTAssertEqual(loaded.templateMetadata, bank.templateMetadata)
        XCTAssertEqual(loaded.fgCount, bank.fgCount)
        XCTAssertEqual(loaded.bgCount, bank.bgCount)
        XCTAssertEqual(loaded.fgViewIds, bank.fgViewIds)
        XCTAssertEqual(loaded.fgDescriptors.count, bank.fgDescriptors.count)
        for (expected, actual) in zip(bank.fgDescriptors, loaded.fgDescriptors) {
            XCTAssertEqual(actual.bitPattern, expected.bitPattern)
        }
        for (expected, actual) in zip(bank.bgDescriptors, loaded.bgDescriptors) {
            XCTAssertEqual(actual.bitPattern, expected.bitPattern)
        }
        for (expectedToken, actualToken) in zip(bank.templateClsTokens, loaded.templateClsTokens) {
            XCTAssertEqual(actualToken.count, expectedToken.count)
            for (expected, actual) in zip(expectedToken, actualToken) {
                XCTAssertEqual(actual.bitPattern, expected.bitPattern)
            }
        }
        for (expectedRotation, actualRotation) in zip(bank.templateRotations, loaded.templateRotations) {
            for col in 0..<3 {
                XCTAssertEqual(actualRotation[col].x.bitPattern, expectedRotation[col].x.bitPattern)
                XCTAssertEqual(actualRotation[col].y.bitPattern, expectedRotation[col].y.bitPattern)
                XCTAssertEqual(actualRotation[col].z.bitPattern, expectedRotation[col].z.bitPattern)
            }
        }
        XCTAssertEqual(loaded.templateMetadata[2].label, "view_2")
        XCTAssertEqual(loaded.templateMetadata[2].distanceMeters ?? 0, 0.25 + 0.15, accuracy: 1e-6)
    }

    func testBundleRoundTripFloat16BeatsFloat32SizeAndAccuracy() throws {
        let bank = makeBank(dimension: 384, viewCount: 3, fgCount: 8, bgCount: 9)
        let base = FileManager.default.temporaryDirectory
            .appendingPathComponent("meshlock-bank-\(UUID().uuidString)", isDirectory: true)
        let dir32 = base.appendingPathComponent("f32", isDirectory: true)
        let dir16 = base.appendingPathComponent("f16", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: base) }

        try bank.save(to: dir32, storageType: .float32)
        try bank.save(to: dir16, storageType: .float16)

        let fm = FileManager.default
        let fg32Size = try XCTUnwrap(try fm.attributesOfItem(atPath: dir32.appendingPathComponent("fg_descriptors.bin").path)[.size] as? Int)
        let fg16Size = try XCTUnwrap(try fm.attributesOfItem(atPath: dir16.appendingPathComponent("fg_descriptors.bin").path)[.size] as? Int)
        let bg32Size = try XCTUnwrap(try fm.attributesOfItem(atPath: dir32.appendingPathComponent("bg_descriptors.bin").path)[.size] as? Int)
        let bg16Size = try XCTUnwrap(try fm.attributesOfItem(atPath: dir16.appendingPathComponent("bg_descriptors.bin").path)[.size] as? Int)
        XCTAssertEqual(fg16Size * 2, fg32Size)
        XCTAssertEqual(bg16Size * 2, bg32Size)
        XCTAssertLessThan(fg16Size + bg16Size, fg32Size + bg32Size)

        let loaded = try CADTemplateBank(contentsOf: dir16)
        XCTAssertEqual(loaded.descriptorDimension, bank.descriptorDimension)
        XCTAssertEqual(loaded.fgCount, bank.fgCount)
        XCTAssertEqual(loaded.bgCount, bank.bgCount)
        XCTAssertEqual(loaded.fgViewIds, bank.fgViewIds)
        XCTAssertEqual(loaded.templateMetadata, bank.templateMetadata)
        let fgMaxError = zip(bank.fgDescriptors, loaded.fgDescriptors).map { abs($0 - $1) }.max() ?? 0
        let bgMaxError = zip(bank.bgDescriptors, loaded.bgDescriptors).map { abs($0 - $1) }.max() ?? 0
        XCTAssertLessThan(fgMaxError, 2e-3)
        XCTAssertLessThan(bgMaxError, 2e-3)
        // CLS tokens are stored as Float32 in both storage modes and stay bit-exact.
        for (expectedToken, actualToken) in zip(bank.templateClsTokens, loaded.templateClsTokens) {
            for (expected, actual) in zip(expectedToken, actualToken) {
                XCTAssertEqual(actual.bitPattern, expected.bitPattern)
            }
        }
    }

    func testBundleRejectsCorruptedPayloadAndMissingFile() throws {
        let bank = makeBank()
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("meshlock-bank-corrupt-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        try bank.save(to: directory, storageType: .float32)

        let payloadURL = directory.appendingPathComponent("fg_descriptors.bin")
        var data = try Data(contentsOf: payloadURL)
        data[0] ^= 0xFF
        try data.write(to: payloadURL, options: .atomic)

        XCTAssertThrowsError(try CADTemplateBank(contentsOf: directory)) { error in
            let nsError = error as NSError
            XCTAssertEqual(nsError.domain, self.domain)
            XCTAssertTrue(nsError.localizedDescription.contains("checksum"))
            XCTAssertTrue(nsError.localizedDescription.contains("fg_descriptors.bin"))
        }

        let directory2 = FileManager.default.temporaryDirectory
            .appendingPathComponent("meshlock-bank-missing-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: directory2) }
        try bank.save(to: directory2, storageType: .float32)
        try FileManager.default.removeItem(at: directory2.appendingPathComponent("cls_tokens.bin"))
        XCTAssertThrowsError(try CADTemplateBank(contentsOf: directory2)) { error in
            let nsError = error as NSError
            XCTAssertEqual(nsError.domain, self.domain)
            XCTAssertTrue(nsError.localizedDescription.contains("cls_tokens.bin"))
        }
    }

    func testBundleRejectsUnsupportedFormatVersion() throws {
        let bank = makeBank()
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("meshlock-bank-version-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        try bank.save(to: directory, storageType: .float32)

        let manifestURL = directory.appendingPathComponent("manifest.json")
        let data = try Data(contentsOf: manifestURL)
        var manifest = try XCTUnwrap(JSONSerialization.jsonObject(with: data) as? [String: Any])
        manifest["format_version"] = 99
        let rewritten = try JSONSerialization.data(withJSONObject: manifest, options: [.prettyPrinted, .sortedKeys])
        try rewritten.write(to: manifestURL, options: .atomic)

        XCTAssertThrowsError(try CADTemplateBank(contentsOf: directory)) { error in
            let nsError = error as NSError
            XCTAssertEqual(nsError.domain, self.domain)
            XCTAssertTrue(nsError.localizedDescription.contains("Unsupported template bank format version 99"))
        }
    }

    // MARK: - Prepared mesh entry point

    func testMakePreparedMeshCreatesCubeWithoutFileIO() throws {
        guard MTLCreateSystemDefaultDevice() != nil else {
            throw XCTSkip("Metal device unavailable on this system")
        }
        let aligner = try MeshLockAligner()
        let mesh = try makeCubeMesh(aligner: aligner)
        XCTAssertEqual(mesh.vertices.count, 8)
        XCTAssertEqual(mesh.normals.count, 8)
        XCTAssertEqual(mesh.colors.count, 8)
        XCTAssertEqual(mesh.indices.count, 36)
        XCTAssertEqual(mesh.triangleCount, 12)
        XCTAssertEqual(mesh.dimensionsMeters.x, 1.0, accuracy: 1e-6)
        XCTAssertEqual(mesh.dimensionsMeters.y, 1.0, accuracy: 1e-6)
        XCTAssertEqual(mesh.dimensionsMeters.z, 1.0, accuracy: 1e-6)
        XCTAssertEqual(mesh.diameter, sqrt(3.0), accuracy: 1e-5)
        XCTAssertEqual(mesh.radius, sqrt(3.0) * 0.5, accuracy: 1e-5)
        XCTAssertEqual(mesh.modelCenter.x, 0.0, accuracy: 1e-6)

        XCTAssertThrowsError(try aligner.makePreparedMesh(
            vertices: [SIMD3(0, 0, 0), SIMD3(1, 0, 0), SIMD3(0, 1, 0)],
            normals: [SIMD3(0, 0, 1)],
            colors: [SIMD3(1, 1, 1), SIMD3(1, 1, 1), SIMD3(1, 1, 1)],
            indices: [0, 1, 2]
        )) { error in
            XCTAssertEqual((error as NSError).domain, "MeshLockAligner")
        }
        XCTAssertThrowsError(try aligner.makePreparedMesh(
            vertices: [SIMD3(0, 0, 0), SIMD3(1, 0, 0), SIMD3(0, 1, 0)],
            normals: [SIMD3(0, 0, 1), SIMD3(0, 0, 1), SIMD3(0, 0, 1)],
            colors: [SIMD3(1, 1, 1), SIMD3(1, 1, 1), SIMD3(1, 1, 1)],
            indices: [0, 1, 3]
        )) { error in
            XCTAssertEqual((error as NSError).domain, "MeshLockAligner")
        }
    }

    func testTemplateBankSourceDefaultsAndNames() {
        if case let .autoGenerated(viewCount, distanceScale, closeUpViewCount, closeUpDistanceScale) = TemplateBankSource.autoGenerated() {
            XCTAssertEqual(viewCount, 24)
            XCTAssertEqual(distanceScale, 1.45, accuracy: 1e-6)
            XCTAssertEqual(closeUpViewCount, 12)
            XCTAssertEqual(closeUpDistanceScale, 0.72, accuracy: 1e-6)
        } else {
            XCTFail("Unexpected default TemplateBankSource")
        }
        XCTAssertEqual(TemplateBankSource.autoGenerated().logName, "autoGenerated")
        XCTAssertEqual(TemplateBankSource.snapshots([]).logName, "snapshots")
        let bank = makeBank()
        XCTAssertEqual(TemplateBankSource.precomputed(bank).logName, "precomputed")
        XCTAssertEqual(TemplateBankSource.precomputedBundle(URL(fileURLWithPath: "/tmp/x")).logName, "precomputedBundle")
        let storage: DescriptorStorageType = .float16
        XCTAssertEqual(storage.rawValue, "float16")
    }

    // MARK: - Live CoreML integration tests

    func testLiveTemplateBankExportSaveReloadTimingAndParity() throws {
        let coreMLDirectory = try stagedCoreMLDirectory(
            requireFoundationPose: true,
            requireModels: ["DINOv2Small"]
        )
        let aligner = try makeAligner(coreMLDirectory: coreMLDirectory)
        let mesh = try makeCubeMesh(aligner: aligner)

        let autoLoadStart = CFAbsoluteTimeGetCurrent()
        try aligner.loadPreparedMesh(mesh, templates: .autoGenerated())
        let autoLoadMs = (CFAbsoluteTimeGetCurrent() - autoLoadStart) * 1000.0

        let exported = try aligner.exportActiveTemplateBank()
        XCTAssertEqual(exported.viewCount, 36)
        XCTAssertEqual(exported.descriptorDimension, 384)
        XCTAssertEqual(exported.detectorModelName, "DINOv2Small")
        XCTAssertEqual(exported.templateMetadata.count, 36)
        XCTAssertEqual(exported.templateMetadata.first?.label, "auto_00")
        XCTAssertEqual(exported.templateMetadata.last?.label, "closeup_11")
        XCTAssertEqual(exported.closeUpViewMask.filter { $0 }.count, 12)
        XCTAssertTrue(exported.templateMetadata.allSatisfy { $0.distanceMeters != nil })
        XCTAssertGreaterThan(exported.fgCount, 0)
        XCTAssertGreaterThan(exported.bgCount, 0)
        XCTAssertTrue(exported.fgViewIds.contains(where: { $0 >= 24 }))
        XCTAssertTrue(exported.fgViewIds.contains(where: { $0 < 24 }))
        try exported.validate(expectedDescriptorDimension: 384)

        let bundleURL = FileManager.default.temporaryDirectory
            .appendingPathComponent("meshlock-live-\(UUID().uuidString).meshlockbank", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: bundleURL) }
        try exported.save(to: bundleURL, storageType: .float32)

        let autoRebuildStart = CFAbsoluteTimeGetCurrent()
        try aligner.setTemplateBank(.autoGenerated())
        let autoRebuildMs = (CFAbsoluteTimeGetCurrent() - autoRebuildStart) * 1000.0

        let bundleLoadStart = CFAbsoluteTimeGetCurrent()
        try aligner.setTemplateBank(.precomputedBundle(bundleURL))
        let bundleLoadMs = (CFAbsoluteTimeGetCurrent() - bundleLoadStart) * 1000.0

        let frame = try makeSyntheticFrame()
        try aligner.setTemplateBank(.autoGenerated())
        let peakAuto = try aligner.quickPresenceCheck(frame: frame)
        try aligner.setTemplateBank(.precomputedBundle(bundleURL))
        let peakBundle = try aligner.quickPresenceCheck(frame: frame)

        print(String(
            format: "TEMPLATE_TIMING auto_load_ms=%.2f auto_rebuild_ms=%.2f bundle_load_ms=%.2f peak_auto=%.6f peak_bundle=%.6f",
            autoLoadMs, autoRebuildMs, bundleLoadMs, peakAuto, peakBundle
        ))

        XCTAssertEqual(peakAuto, peakBundle, accuracy: 1e-5)
        XCTAssertTrue(peakAuto.isFinite)
        XCTAssertLessThan(bundleLoadMs, 10.0, "Precomputed bundle template load took \(bundleLoadMs) ms")
        XCTAssertLessThan(
            bundleLoadMs * 4.0,
            autoRebuildMs,
            "Bundle load \(bundleLoadMs) ms was not dramatically faster than auto rebuild \(autoRebuildMs) ms"
        )

        // Reload via loadPreparedMesh(_:templates: .precomputedBundle(...)) on the loaded
        // pipeline (model already resident) versus automatic Metal+CoreML regeneration.
        let prepareAutoStart = CFAbsoluteTimeGetCurrent()
        try aligner.loadPreparedMesh(mesh, templates: .autoGenerated())
        let loadPreparedAutoMs = (CFAbsoluteTimeGetCurrent() - prepareAutoStart) * 1000.0
        let prepareBundleStart = CFAbsoluteTimeGetCurrent()
        try aligner.loadPreparedMesh(mesh, templates: .precomputedBundle(bundleURL))
        let loadPreparedBundleMs = (CFAbsoluteTimeGetCurrent() - prepareBundleStart) * 1000.0
        print(String(
            format: "TEMPLATE_TIMING load_prepared_auto_ms=%.2f load_prepared_bundle_ms=%.2f",
            loadPreparedAutoMs, loadPreparedBundleMs
        ))
        XCTAssertLessThan(loadPreparedBundleMs, 10.0, "loadPreparedMesh bundle took \(loadPreparedBundleMs) ms")
        XCTAssertLessThan(
            loadPreparedBundleMs * 4.0,
            loadPreparedAutoMs,
            "loadPreparedMesh bundle \(loadPreparedBundleMs) ms was not dramatically faster than auto \(loadPreparedAutoMs) ms"
        )

        // Fresh aligner reload through loadPreparedMesh(_:templates: .precomputedBundle(...)).
        // Cold CoreML .mlpackage compilation dominates both cold loads; we log both timings and
        // verify the reloaded bank matches the exported bank exactly.
        let freshAligner = try makeAligner(coreMLDirectory: coreMLDirectory)
        let freshStart = CFAbsoluteTimeGetCurrent()
        try freshAligner.loadPreparedMesh(mesh, templates: .precomputedBundle(bundleURL))
        let freshBundleLoadMs = (CFAbsoluteTimeGetCurrent() - freshStart) * 1000.0
        let freshBank = try freshAligner.exportActiveTemplateBank()
        print(String(
            format: "TEMPLATE_TIMING fresh_auto_load_ms=%.2f fresh_bundle_load_ms=%.2f",
            autoLoadMs, freshBundleLoadMs
        ))
        XCTAssertEqual(freshBank.viewCount, exported.viewCount)
        XCTAssertEqual(freshBank.fgCount, exported.fgCount)
        XCTAssertEqual(freshBank.bgCount, exported.bgCount)
        XCTAssertEqual(freshBank.fgViewIds, exported.fgViewIds)
        XCTAssertEqual(freshBank.templateMetadata, exported.templateMetadata)

        // Direct detector parity (peakScore, seedCentersCam, priorRotations) on the synthetic frame.
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let renderer = try MetalCropRenderer(device: device)
        let detector = try DINOv2CadDetector(
            mesh: mesh,
            renderer: renderer,
            coreMLDirectory: coreMLDirectory,
            modelName: "DINOv2Small"
        )
        let snapshot = try XCTUnwrap(renderer.makeFrameSnapshot(
            rgbBuffer: frame.rgbBuffer,
            depthBuffer: frame.depthBuffer,
            K: frame.intrinsics,
            arkitWorldFromCam: matrix_identity_float4x4,
            timestamp: frame.timestamp
        ))
        let autoDetection = try detector.detect(
            gpuFrame: snapshot,
            depthBuffer: frame.depthBuffer,
            rgbBuffer: frame.rgbBuffer,
            K: frame.intrinsics,
            gravityUpInCvCam: frame.gravityUpInCvCam,
            renderer: renderer,
            rotation90CW: frame.rotation90CW
        )
        let detectorBank = try detector.exportActiveTemplateBank()
        try detector.applyTemplateBank(.precomputed(detectorBank), mesh: mesh, renderer: renderer)
        let precomputedDetection = try detector.detect(
            gpuFrame: snapshot,
            depthBuffer: frame.depthBuffer,
            rgbBuffer: frame.rgbBuffer,
            K: frame.intrinsics,
            gravityUpInCvCam: frame.gravityUpInCvCam,
            renderer: renderer,
            rotation90CW: frame.rotation90CW
        )
        print("TEMPLATE_PARITY auto_detect_nil=\(autoDetection == nil) precomputed_detect_nil=\(precomputedDetection == nil)")
        if let autoDetection, let precomputedDetection {
            XCTAssertEqual(autoDetection.peakScore, precomputedDetection.peakScore, accuracy: 1e-5)
            XCTAssertEqual(autoDetection.seedCentersCam, precomputedDetection.seedCentersCam)
            XCTAssertEqual(autoDetection.priorViewIds, precomputedDetection.priorViewIds)
            XCTAssertEqual(autoDetection.priorRotations.count, precomputedDetection.priorRotations.count)
            for (expected, actual) in zip(autoDetection.priorRotations, precomputedDetection.priorRotations) {
                for col in 0..<3 {
                    XCTAssertEqual(actual[col].x, expected[col].x)
                    XCTAssertEqual(actual[col].y, expected[col].y)
                    XCTAssertEqual(actual[col].z, expected[col].z)
                }
            }
        } else {
            XCTAssertNil(autoDetection)
            XCTAssertNil(precomputedDetection)
        }
    }

    func testLiveCustomSnapshotsExportMetadataAndCounts() throws {
        let coreMLDirectory = try stagedCoreMLDirectory(requireFoundationPose: true)
        let aligner = try makeAligner(coreMLDirectory: coreMLDirectory)
        let mesh = try makeCubeMesh(aligner: aligner)
        let snapshots = try (0..<3).map { try makeSyntheticSnapshot(index: $0) }

        try aligner.loadPreparedMesh(mesh, templates: .snapshots(snapshots))
        let bank = try aligner.exportActiveTemplateBank()
        XCTAssertEqual(bank.viewCount, 3)
        XCTAssertEqual(bank.descriptorDimension, 384)
        XCTAssertEqual(bank.detectorModelName, "DINOv2Small")
        XCTAssertEqual(bank.viewCount, snapshots.count)
        XCTAssertEqual(bank.templateMetadata, snapshots.map(\.metadata))
        XCTAssertEqual(bank.templateMetadata.map(\.label), ["custom_0", "custom_1", "custom_2"])
        XCTAssertEqual(bank.templateMetadata[1].distanceMeters ?? 0, 0.35, accuracy: 1e-5)
        XCTAssertGreaterThan(bank.fgCount, 0)
        XCTAssertGreaterThan(bank.bgCount, 0)
        XCTAssertEqual(bank.fgViewIds.count, bank.fgCount)
        XCTAssertTrue(bank.fgViewIds.allSatisfy { (0..<3).contains($0) })
        XCTAssertEqual(Set(bank.fgViewIds), Set([0, 1, 2]))
        for (loadedRotation, snapshot) in zip(bank.templateRotations, snapshots) {
            for col in 0..<3 {
                XCTAssertEqual(loadedRotation[col].x, snapshot.rotationCamFromCAD[col].x)
                XCTAssertEqual(loadedRotation[col].y, snapshot.rotationCamFromCAD[col].y)
                XCTAssertEqual(loadedRotation[col].z, snapshot.rotationCamFromCAD[col].z)
            }
        }
        try bank.validate(expectedDescriptorDimension: 384)

        // buildTemplateBank(from:) returns a portable bank without changing the active bank.
        let built = try aligner.buildTemplateBank(from: snapshots)
        XCTAssertEqual(built.viewCount, bank.viewCount)
        XCTAssertEqual(built.templateMetadata, bank.templateMetadata)
        XCTAssertEqual(built.fgCount, bank.fgCount)
        XCTAssertEqual(built.bgCount, bank.bgCount)
        XCTAssertEqual(built.fgViewIds, bank.fgViewIds)
        XCTAssertEqual(built.templateClsTokens, bank.templateClsTokens)
        XCTAssertEqual(built.fgDescriptors, bank.fgDescriptors)
        XCTAssertEqual(built.bgDescriptors, bank.bgDescriptors)
        let activeAfterBuild = try aligner.exportActiveTemplateBank()
        XCTAssertEqual(activeAfterBuild.viewCount, 3)
    }

    func testLiveMismatchedPrecomputedBankThrowsDimensionMismatch() throws {
        let coreMLDirectory = try stagedCoreMLDirectory(requireFoundationPose: true)
        let aligner = try makeAligner(coreMLDirectory: coreMLDirectory)
        let mesh = try makeCubeMesh(aligner: aligner)
        try aligner.loadPreparedMesh(mesh)
        XCTAssertEqual(aligner.activeDetectorDescriptorDim, 384)
        let before = try aligner.exportActiveTemplateBank()

        let fake768 = makeBank(dimension: 768, viewCount: 2, fgCount: 2, bgCount: 2)
        XCTAssertNoThrow(try fake768.validate())

        XCTAssertThrowsError(try aligner.setTemplateBank(.precomputed(fake768))) { error in
            let nsError = error as NSError
            XCTAssertEqual(nsError.domain, self.domain)
            XCTAssertEqual(
                nsError.localizedDescription,
                "Template bank descriptor dimension 768 does not match active detector dimension 384"
            )
        }
        // Failed hot-swap leaves the previous bank untouched.
        let after = try aligner.exportActiveTemplateBank()
        XCTAssertEqual(after.viewCount, before.viewCount)
        XCTAssertEqual(after.descriptorDimension, 384)
        XCTAssertEqual(after.templateMetadata, before.templateMetadata)
    }

    func testLiveSwitchDetectorPreservesCustomSnapshots() throws {
        let coreMLDirectory = try stagedCoreMLDirectory(
            requireFoundationPose: true,
            requireModels: ["DINOv2Small"]
        )
        let alternateCandidates = ["DINOv3Small", "DINOv2Small_stock"]
        guard let alternate = alternateCandidates.first(where: { hasModel($0, in: coreMLDirectory) }) else {
            throw XCTSkip("No alternate detector bundle (DINOv3Small or DINOv2Small_stock) present")
        }

        let aligner = try makeAligner(coreMLDirectory: coreMLDirectory)
        let mesh = try makeCubeMesh(aligner: aligner)
        let snapshots = try (0..<3).map { try makeSyntheticSnapshot(index: $0) }
        try aligner.loadPreparedMesh(mesh, templates: .snapshots(snapshots))
        XCTAssertEqual(aligner.activeDetectorName, "DINOv2Small")

        try aligner.switchDetector(named: alternate)
        XCTAssertEqual(aligner.activeDetectorName, alternate)
        XCTAssertEqual(aligner.configuration.detectorModelName, alternate)
        let bank = try aligner.exportActiveTemplateBank()
        XCTAssertEqual(bank.viewCount, snapshots.count)
        XCTAssertEqual(bank.templateMetadata, snapshots.map(\.metadata))
        XCTAssertEqual(bank.detectorModelName, alternate)
        XCTAssertEqual(bank.descriptorDimension, aligner.activeDetectorDescriptorDim)
        XCTAssertGreaterThan(bank.fgCount, 0)
        XCTAssertGreaterThan(bank.bgCount, 0)
        try bank.validate(expectedDescriptorDimension: aligner.activeDetectorDescriptorDim)
    }
}
