import Foundation
import simd
import XCTest
@testable import MeshLockKit

final class CloseUpTemplateRingTests: XCTestCase {
    // MARK: - LiDAR distance gate

    func testCloseUpRingWeightZeroBelowGateAndOneAtFullCloseUp() {
        XCTAssertEqual(DINOv2CadDetector.closeUpRingWeight(projectedDiameterFraction: -1), 0)
        XCTAssertEqual(DINOv2CadDetector.closeUpRingWeight(projectedDiameterFraction: 0), 0)
        XCTAssertEqual(DINOv2CadDetector.closeUpRingWeight(projectedDiameterFraction: 0.79), 0)
        XCTAssertEqual(DINOv2CadDetector.closeUpRingWeight(projectedDiameterFraction: 0.80), 0)
        XCTAssertEqual(DINOv2CadDetector.closeUpRingWeight(projectedDiameterFraction: 1.05), 1)
        XCTAssertEqual(DINOv2CadDetector.closeUpRingWeight(projectedDiameterFraction: 3.0), 1)
        XCTAssertEqual(DINOv2CadDetector.closeUpRingWeight(projectedDiameterFraction: .nan), 0)
        XCTAssertEqual(DINOv2CadDetector.closeUpRingWeight(projectedDiameterFraction: .infinity), 0)
        XCTAssertEqual(
            DINOv2CadDetector.closeUpRingWeight(projectedDiameterFraction: 0.85),
            0.2,
            accuracy: 1e-5
        )
        XCTAssertEqual(
            DINOv2CadDetector.closeUpRingWeight(projectedDiameterFraction: 0.925),
            0.5,
            accuracy: 1e-5
        )
        XCTAssertEqual(
            DINOv2CadDetector.closeUpRingWeight(projectedDiameterFraction: 1.0),
            0.8,
            accuracy: 1e-5
        )
    }

    func testCloseUpRingWeightIsMonotonicAcrossRamp() {
        var previous: Float = -1
        for step in 0...200 {
            let fraction = Float(step) * 0.01
            let weight = DINOv2CadDetector.closeUpRingWeight(projectedDiameterFraction: fraction)
            XCTAssertGreaterThanOrEqual(weight, previous)
            XCTAssertGreaterThanOrEqual(weight, 0)
            XCTAssertLessThanOrEqual(weight, 1)
            if fraction < 0.80 { XCTAssertEqual(weight, 0) }
            if fraction >= 1.05 { XCTAssertEqual(weight, 1) }
            previous = weight
        }
    }

    func testMaxLiDARDetectionDepthScalesOnlyForLargeParts() {
        XCTAssertEqual(DINOv2CadDetector.maxLiDARDetectionDepth(objectDiameter: -1), 2.2)
        XCTAssertEqual(DINOv2CadDetector.maxLiDARDetectionDepth(objectDiameter: 0), 2.2)
        XCTAssertEqual(DINOv2CadDetector.maxLiDARDetectionDepth(objectDiameter: .nan), 2.2)
        XCTAssertEqual(DINOv2CadDetector.maxLiDARDetectionDepth(objectDiameter: .infinity), 2.2)
        XCTAssertEqual(DINOv2CadDetector.maxLiDARDetectionDepth(objectDiameter: 0.15), 2.2, accuracy: 1e-5)
        XCTAssertEqual(DINOv2CadDetector.maxLiDARDetectionDepth(objectDiameter: 0.88), 2.2, accuracy: 1e-5)
        XCTAssertEqual(DINOv2CadDetector.maxLiDARDetectionDepth(objectDiameter: 1.2), 3.0, accuracy: 1e-5)
        XCTAssertEqual(DINOv2CadDetector.maxLiDARDetectionDepth(objectDiameter: 3.0), 4.5, accuracy: 1e-5)
        XCTAssertEqual(DINOv2CadDetector.maxLiDARDetectionDepth(objectDiameter: 10.0), 4.5, accuracy: 1e-5)
    }

    func testBlendCloseUpScoreIsBitExactAtZeroWeightAndMaxAtFullWeight() {
        let standard: Float = 0.2137
        XCTAssertEqual(
            DINOv2CadDetector.blendCloseUpScore(standard: standard, closeUp: 0.5, weight: 0).bitPattern,
            standard.bitPattern
        )
        XCTAssertEqual(
            DINOv2CadDetector.blendCloseUpScore(standard: standard, closeUp: 0.5, weight: -1).bitPattern,
            standard.bitPattern
        )
        XCTAssertEqual(
            DINOv2CadDetector.blendCloseUpScore(standard: standard, closeUp: 0.5, weight: 1),
            0.5,
            accuracy: 1e-6
        )
        XCTAssertEqual(
            DINOv2CadDetector.blendCloseUpScore(standard: standard, closeUp: 0.1, weight: 1),
            standard,
            accuracy: 1e-6
        )
        XCTAssertEqual(
            DINOv2CadDetector.blendCloseUpScore(standard: 0.2, closeUp: 0.4, weight: 0.25),
            0.25,
            accuracy: 1e-6
        )
    }

    // MARK: - Metadata classification

    func testCloseUpDistanceClassification() {
        let diameter: Float = 0.2
        XCTAssertTrue(CADTemplateBank.isCloseUpDistance(0.2 * 0.72, objectDiameter: diameter))
        XCTAssertTrue(CADTemplateBank.isCloseUpDistance(0.2 * 1.05 - 0.0001, objectDiameter: diameter))
        XCTAssertFalse(CADTemplateBank.isCloseUpDistance(0.2 * 1.05, objectDiameter: diameter))
        XCTAssertFalse(CADTemplateBank.isCloseUpDistance(0.2 * 1.45, objectDiameter: diameter))
        XCTAssertFalse(CADTemplateBank.isCloseUpDistance(nil, objectDiameter: diameter))
        XCTAssertFalse(CADTemplateBank.isCloseUpDistance(0, objectDiameter: diameter))
        XCTAssertFalse(CADTemplateBank.isCloseUpDistance(-0.1, objectDiameter: diameter))
        XCTAssertFalse(CADTemplateBank.isCloseUpDistance(.nan, objectDiameter: diameter))
        XCTAssertFalse(CADTemplateBank.isCloseUpDistance(.infinity, objectDiameter: diameter))
        XCTAssertFalse(CADTemplateBank.isCloseUpDistance(0.05, objectDiameter: 0))
        XCTAssertFalse(CADTemplateBank.isCloseUpDistance(0.05, objectDiameter: .nan))
        XCTAssertFalse(CADTemplateBank.isCloseUpDistance(0.05, objectDiameter: -1))
    }

    // MARK: - Multi-ring bank serialization

    private func makeMixedBank(objectDiameter: Float = 0.18) -> CADTemplateBank {
        let dimension = 16
        let viewCount = 4
        let fgCount = 8
        let bgCount = 3
        func row(_ index: Int) -> [Float] {
            (0..<dimension).map { d in Float(((index * 7 + d * 3) % 23) - 11) / 32.0 }
        }
        let rotations = (0..<viewCount).map { index in
            simd_float3x3(simd_quatf(angle: Float(index) * 0.4 + 0.1, axis: simd_normalize(SIMD3<Float>(0.2, 0.5, 0.7))))
        }
        let metadata: [TemplateViewMetadata] = [
            TemplateViewMetadata(distanceMeters: objectDiameter * 1.45, label: "auto_00"),
            TemplateViewMetadata(distanceMeters: objectDiameter * 1.45, label: "auto_01"),
            TemplateViewMetadata(distanceMeters: objectDiameter * 0.72, label: "closeup_00"),
            TemplateViewMetadata(distanceMeters: objectDiameter * 0.72, label: "closeup_01"),
        ]
        let clsTokens: [[Float]] = (0..<viewCount).map { view in
            var token = [Float](repeating: 0, count: dimension)
            token[view % dimension] = 0.6
            token[(view + 1) % dimension] = 0.8
            return token
        }
        let fgDescriptors = (0..<fgCount).flatMap { row($0) }
        let bgDescriptors = (0..<bgCount).flatMap { row($0 + 100) }
        let fgViewIds = [0, 0, 1, 1, 2, 2, 3, 3]
        return CADTemplateBank(
            detectorModelName: "DINOv2Small",
            descriptorDimension: dimension,
            objectDiameter: objectDiameter,
            templateRotations: rotations,
            templateMetadata: metadata,
            templateClsTokens: clsTokens,
            fgDescriptors: fgDescriptors,
            fgCount: fgCount,
            fgViewIds: fgViewIds,
            bgDescriptors: bgDescriptors,
            bgCount: bgCount
        )
    }

    func testMixedBankCloseUpMaskClassification() throws {
        let bank = makeMixedBank()
        try bank.validate(expectedDescriptorDimension: 16)
        XCTAssertEqual(bank.closeUpViewMask, [false, false, true, true])
        XCTAssertFalse(bank.isCloseUpView(at: 0))
        XCTAssertFalse(bank.isCloseUpView(at: 1))
        XCTAssertTrue(bank.isCloseUpView(at: 2))
        XCTAssertTrue(bank.isCloseUpView(at: 3))
        XCTAssertFalse(bank.isCloseUpView(at: 99))
        XCTAssertEqual(bank.closeUpViewMask.filter { $0 }.count, 2)
    }

    func testMixedBankSaveReloadPreservesRingsWithoutSchemaBreak() throws {
        let bank = makeMixedBank()
        try bank.validate()
        for storageType in [DescriptorStorageType.float32, .float16] {
            let url = FileManager.default.temporaryDirectory
                .appendingPathComponent("meshlock-closeup-\(UUID().uuidString).meshlockbank", isDirectory: true)
            defer { try? FileManager.default.removeItem(at: url) }
            try bank.save(to: url, storageType: storageType)
            let manifest = try String(
                contentsOf: url.appendingPathComponent("manifest.json"), encoding: .utf8
            )
            XCTAssertTrue(manifest.contains("\"format_version\" : 1") || manifest.contains("\"format_version\":1"))
            let loaded = try CADTemplateBank(contentsOf: url)
            XCTAssertEqual(loaded.formatVersion, CADTemplateBank.currentFormatVersion)
            XCTAssertEqual(loaded.objectDiameter, bank.objectDiameter, accuracy: 1e-6)
            XCTAssertEqual(loaded.viewCount, bank.viewCount)
            XCTAssertEqual(loaded.fgCount, bank.fgCount)
            XCTAssertEqual(loaded.bgCount, bank.bgCount)
            XCTAssertEqual(loaded.fgViewIds, bank.fgViewIds)
            XCTAssertEqual(loaded.templateMetadata, bank.templateMetadata)
            XCTAssertEqual(loaded.closeUpViewMask, bank.closeUpViewMask)
            XCTAssertEqual(loaded.closeUpViewMask, [false, false, true, true])
            if storageType == .float32 {
                XCTAssertEqual(loaded.fgDescriptors, bank.fgDescriptors)
                XCTAssertEqual(loaded.bgDescriptors, bank.bgDescriptors)
                XCTAssertEqual(loaded.templateClsTokens, bank.templateClsTokens)
            }
        }
    }
}
