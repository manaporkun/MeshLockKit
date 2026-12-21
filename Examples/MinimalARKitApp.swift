// MinimalARKitApp.swift — MeshLockKit + MeshLockARKit quickstart (iOS 17+, LiDAR device)
// From a blank Xcode iOS App project (SwiftUI interface):
//   1. Add the MeshLockKit package and link `MeshLockKit` + `MeshLockARKit`.
//   2. Add your CoreML bundles (docs/MODELS.md) and `part.stl` to the app target.
//      `.usdz`/`.obj`/`.ply` work too (change the extension), or use `makePreparedMesh`.
//   3. Replace your generated App.swift + ContentView.swift with this file (or drop @main below).
#if os(iOS)
import ARKit
import AVFoundation
import MeshLockARKit
import MeshLockKit
import RealityKit
import SwiftUI
import UIKit

enum SessionState: Equatable {
    case checkingPermission
    case cameraPermissionDenied
    case cameraPermissionRestricted
    case missingLiDAR
    case warmingUp
    case trackingLimited(MeshLockARKitTrackingIssue)
    case interrupted
    case failed(String)
    case ready
}

private final class SessionDelegateProxy: NSObject, ARSessionDelegate {
    weak var model: AlignModel?
    private var lastHasDepth: Bool?

    init(model: AlignModel) {
        self.model = model
    }

    func session(_ session: ARSession, didFailWithError error: Error) {
        let isCameraUnauthorized = (error as? ARError)?.code == .cameraUnauthorized
        let message = error.localizedDescription
        lastHasDepth = nil
        Task { @MainActor [weak model] in
            if isCameraUnauthorized {
                model?.handleCameraPermissionDenied()
            } else {
                model?.handleSessionFailure(message)
            }
        }
    }

    func sessionWasInterrupted(_ session: ARSession) {
        lastHasDepth = nil
        Task { @MainActor [weak model] in
            model?.handleSessionInterrupted()
        }
    }

    func sessionInterruptionEnded(_ session: ARSession) {
        lastHasDepth = nil
        Task { @MainActor [weak model] in
            model?.handleSessionInterruptionEnded()
        }
    }

    func session(_ session: ARSession, cameraDidChangeTrackingState camera: ARCamera) {
        let trackingIssue = camera.trackingState.meshLockTrackingIssue
        Task { @MainActor [weak model] in
            model?.handleTrackingStateChange(trackingIssue)
        }
    }

    func session(_ session: ARSession, didUpdate frame: ARFrame) {
        let hasDepth = frame.sceneDepth?.depthMap != nil
        guard hasDepth != lastHasDepth else { return }
        lastHasDepth = hasDepth
        Task { @MainActor [weak model] in
            model?.handleDepthAvailabilityChange(hasDepth)
        }
    }
}

@MainActor
final class AlignModel: ObservableObject {
    @Published var status = "Checking camera access…"
    @Published var grade: LockConfidenceGrade?
    @Published var sessionState: SessionState = .checkingPermission
    @Published var isWorking = false
    @Published var isCADLoaded = false
    let missingLiDAR = !ARWorldTrackingConfiguration.supportsFrameSemantics(.sceneDepth)
    let arView = ARView(frame: .zero, cameraMode: .ar, automaticallyConfigureSession: false)
    private(set) var aligner: MeshLockAligner?
    private var previewAnchor: AnchorEntity?
    private var sessionDelegate: SessionDelegateProxy?
    private var hasStartedSession = false
    private var isTrackingNormal = false
    private var hasSceneDepth = false
    private var isSessionInterrupted = false
    private var sessionFailureMessage: String?
    private var cadErrorMessage: String?
    private let worker = DispatchQueue(label: "meshlock.worker")

    init() {
        let delegate = SessionDelegateProxy(model: self)
        self.sessionDelegate = delegate
        arView.session.delegate = delegate

        if missingLiDAR {
            sessionState = .missingLiDAR
            status = "LiDAR required — sceneDepth is unavailable on this device."
            return
        }

        checkCameraPermissionAndStartSession()

        do {
            let aligner = try MeshLockAligner(configuration: MeshLockConfig())
            self.aligner = aligner
            loadCAD(aligner)
        } catch {
            let message = "Aligner init failed: \(error.localizedDescription)"
            cadErrorMessage = message
            if sessionState == .ready || sessionState == .warmingUp {
                status = message
            }
        }
    }

    private func checkCameraPermissionAndStartSession() {
        switch AVCaptureDevice.authorizationStatus(for: .video) {
        case .authorized:
            startSession()
        case .notDetermined:
            sessionState = .checkingPermission
            status = "Requesting camera access…"
            AVCaptureDevice.requestAccess(for: .video) { [weak self] granted in
                Task { @MainActor [weak self] in
                    guard let self else { return }
                    if granted {
                        self.startSession()
                    } else {
                        self.handleCameraPermissionDenied()
                    }
                }
            }
        case .denied:
            handleCameraPermissionDenied()
        case .restricted:
            sessionState = .cameraPermissionRestricted
            grade = nil
            status = "Camera access is restricted on this device. Review restrictions in Settings."
        @unknown default:
            handleCameraPermissionDenied()
        }
    }

    private func startSession() {
        guard !missingLiDAR else { return }
        hasStartedSession = true
        isSessionInterrupted = false
        sessionFailureMessage = nil
        isTrackingNormal = false
        hasSceneDepth = false
        sessionState = .warmingUp
        status = "Warming up AR tracking and LiDAR depth…"
        let configuration = ARWorldTrackingConfiguration.makeMeshLockConfiguration()
        arView.session.run(configuration, options: [.resetTracking, .removeExistingAnchors])
    }

    func openSettings() {
        guard let url = URL(string: UIApplication.openSettingsURLString) else { return }
        UIApplication.shared.open(url)
    }

    var showsOpenSettingsButton: Bool {
        sessionState == .cameraPermissionDenied || sessionState == .cameraPermissionRestricted
    }

    var canAlign: Bool {
        !isWorking && isCADLoaded && sessionState == .ready
    }

    func handleCameraPermissionDenied() {
        sessionState = .cameraPermissionDenied
        grade = nil
        status = "Camera access is required for AR alignment. Enable Camera in Settings."
    }

    func handleSessionFailure(_ message: String) {
        sessionFailureMessage = message
        sessionState = .failed(message)
        grade = nil
        status = "AR session error: \(message)"
    }

    func handleSessionInterrupted() {
        isSessionInterrupted = true
        isTrackingNormal = false
        hasSceneDepth = false
        sessionState = .interrupted
        grade = nil
        status = "AR session paused. Return to the app to resume tracking."
    }

    func handleSessionInterruptionEnded() {
        isSessionInterrupted = false
        sessionFailureMessage = nil
        sessionState = .warmingUp
        status = "Resuming AR tracking and LiDAR depth…"
        updateSessionReadiness()
    }

    func handleTrackingStateChange(_ trackingIssue: MeshLockARKitTrackingIssue?) {
        guard hasStartedSession, !isSessionInterrupted, sessionFailureMessage == nil else { return }
        isTrackingNormal = (trackingIssue == nil)
        if let issue = trackingIssue {
            sessionState = .trackingLimited(issue)
            grade = nil
            status = issue.recoveryMessage
        } else {
            updateSessionReadiness()
        }
    }

    func handleDepthAvailabilityChange(_ available: Bool) {
        hasSceneDepth = available
        guard hasStartedSession, !isSessionInterrupted, sessionFailureMessage == nil, isTrackingNormal else { return }
        updateSessionReadiness()
    }

    private func updateSessionReadiness() {
        guard hasStartedSession, !isSessionInterrupted, sessionFailureMessage == nil else { return }
        guard isTrackingNormal else { return }
        guard hasSceneDepth else {
            sessionState = .warmingUp
            if !isWorking {
                status = "Waiting for LiDAR depth to warm up…"
            }
            return
        }
        let wasReady = (sessionState == .ready)
        sessionState = .ready
        if !wasReady && !isWorking && grade == nil {
            if let cadErrorMessage {
                status = cadErrorMessage
            } else {
                status = isCADLoaded
                    ? "Ready — point at the part and tap Align CAD."
                    : "Loading CAD & building templates…"
            }
        }
    }

    private func loadCAD(_ aligner: MeshLockAligner) {
        guard let url = Bundle.main.url(forResource: "part", withExtension: "stl") else {
            let message = "Add part.stl to the app bundle."
            cadErrorMessage = message
            if sessionState == .ready { status = message }
            return
        }
        if sessionState == .ready {
            status = "Loading CAD & building templates…"
        }
        worker.async { [weak self] in
            do {
                try aligner.loadCAD(from: url)
                Task { @MainActor in
                    guard let self else { return }
                    self.isCADLoaded = true
                    self.cadErrorMessage = nil
                    if self.sessionState == .ready && !self.isWorking && self.grade == nil {
                        self.status = "Ready — point at the part and tap Align CAD."
                    }
                }
            } catch {
                Task { @MainActor in
                    guard let self else { return }
                    let message = "CAD load failed: \(error.localizedDescription)"
                    self.cadErrorMessage = message
                    if self.sessionState == .ready {
                        self.status = message
                    }
                }
            }
        }
    }

    func align() {
        guard let aligner, canAlign, let frame = arView.session.currentFrame else { return }
        let input: RGBDInputFrame
        do {
            // Copies live ARKit RGB and depth buffers by default so off-thread alignment
            // never retains ARKit's camera pixel buffer pool.
            input = try frame.makeMeshLockInputFrame(orientation: currentOrientation)
        } catch {
            grade = nil
            status = error.localizedDescription
            previewAnchor?.removeFromParent()
            previewAnchor = nil
            return
        }
        let worldFromCam = frame.camera.transform
        let intrinsics = frame.camera.intrinsics
        let timestamp = frame.timestamp
        isWorking = true
        grade = nil
        status = "Aligning…"
        worker.async { [weak self] in
            do {
                guard let hit = try aligner.align(frame: input) else {
                    Task { @MainActor in self?.finish("No CAD detected — reframe and retry.", grade: nil) }
                    return
                }
                let handoff = TrackerHandoffPayload.makeIfReady(
                    from: hit, modelID: "part", arkitWorldFromCam: worldFromCam,
                    intrinsics: intrinsics, timestamp: timestamp)
                Task { @MainActor in
                    guard let self else { return }
                    let text = handoff == nil
                        ? self.recoveryGuidance(for: hit)
                        : "Tracker Ready — CAD placed."
                    self.finish(text, grade: hit.grade, handoff: handoff)
                }
            } catch {
                Task { @MainActor in self?.finish(error.localizedDescription, grade: nil) }
            }
        }
    }

    private func recoveryGuidance(for hit: AlignmentResult) -> String {
        let q = hit.quality
        if hit.isCloseUpView {
            return "Too close — step back so the full part fits in view and retry."
        }
        if hit.isPartialOrClipped {
            return "Part is clipped or obstructed — center the whole part in view and retry."
        }
        if q.validDepthFraction < 0.20 {
            if q.distanceMeters > 1.2 {
                return "Too far for reliable LiDAR depth — move closer and retry."
            }
            return "Not enough LiDAR depth on the part — move closer and aim directly at it."
        }
        if q.freeSpaceViolationFraction > 0.20 {
            return "Alignment conflicted with empty space — clear obstructions or try another angle."
        }
        if q.visibleInlierFraction < 0.50 {
            if q.distanceMeters > 1.2 {
                return "Weak surface match at this distance — move closer and retry."
            }
            return "Weak surface match — reframe the part directly and retry."
        }
        if q.visibleEdgeScore < 0.12 {
            return "Part edges are hard to see — improve lighting or shift angle slightly."
        }
        if let agreeing = q.agreeingHypotheses, agreeing < 3 {
            return "Ambiguous view — shift to a clearer angle showing distinct features."
        }
        if q.burstTotalFrames > 0 && (q.burstAcceptedFrames < 2 || q.burstMaxJitterMm > 16.0) {
            return "Camera moved during alignment — hold steady and retry."
        }
        switch hit.grade {
        case .rejected:
            return "Low confidence match — reframe the part cleanly and retry."
        case .marginal:
            return "Match needs a clearer view — adjust angle or distance and retry."
        case .trackerReady:
            return "Tracker Ready — CAD placed."
        }
    }

    private func finish(_ text: String, grade: LockConfidenceGrade?, handoff: TrackerHandoffPayload? = nil) {
        isWorking = false
        self.grade = grade
        status = text
        guard let handoff, let mesh = aligner?.activeMesh else {
            previewAnchor?.removeFromParent()
            previewAnchor = nil
            return
        }
        var descriptor = MeshDescriptor(name: "cad-preview")
        descriptor.positions = MeshBuffer(mesh.vertices)
        descriptor.normals = MeshBuffer(mesh.normals)
        descriptor.primitives = .triangles(mesh.indices)
        do {
            let entity = ModelEntity(
                mesh: try MeshResource.generate(from: [descriptor]),
                materials: [SimpleMaterial(color: .orange.withAlphaComponent(0.7), isMetallic: false)]
            )
            entity.transform = handoff.realityKitTransform
            let anchor = AnchorEntity(world: .zero)
            anchor.addChild(entity)
            previewAnchor?.removeFromParent()
            arView.scene.addAnchor(anchor)
            previewAnchor = anchor
        } catch {
            previewAnchor?.removeFromParent()
            previewAnchor = nil
            status = "Preview failed: \(error.localizedDescription)"
        }
    }

    private var currentOrientation: UIInterfaceOrientation {
        UIApplication.shared.connectedScenes.compactMap { $0 as? UIWindowScene }
            .first { $0.activationState == .foregroundActive }?.interfaceOrientation ?? .portrait
    }

    var banner: (text: String, tint: Color) {
        switch sessionState {
        case .missingLiDAR:
            return ("Missing LiDAR", .red)
        case .cameraPermissionDenied, .cameraPermissionRestricted:
            return ("Camera Needed", .red)
        case .failed:
            return ("Session Error", .red)
        case .interrupted:
            return ("Paused", .orange)
        case .checkingPermission, .warmingUp:
            return ("Warming Up", .orange)
        case .trackingLimited:
            return ("Tracking", .orange)
        case .ready:
            switch grade {
            case .trackerReady: return ("Tracker Ready", .green)
            case .marginal: return ("Check Fit", .yellow)
            case .rejected: return ("Low Conf", .red)
            case nil: return (isCADLoaded ? "Ready" : "Loading CAD", isCADLoaded ? .blue : .gray)
            }
        }
    }
}

struct ContentView: View {
    @StateObject private var model = AlignModel()

    var body: some View {
        ZStack {
            ARViewContainer(arView: model.arView).ignoresSafeArea()
            VStack(spacing: 12) {
                let banner = model.banner
                HStack(spacing: 8) {
                    Circle().fill(banner.tint).frame(width: 10, height: 10)
                    Text(banner.text).font(.caption.bold()).foregroundStyle(banner.tint)
                    Text(model.status).font(.footnote).foregroundStyle(.white).lineLimit(3)
                    Spacer(minLength: 0)
                }
                .padding(12)
                .background(.black.opacity(0.72), in: RoundedRectangle(cornerRadius: 16))
                if model.showsOpenSettingsButton {
                    Button(action: model.openSettings) {
                        Text("Open Settings")
                            .font(.subheadline.weight(.semibold))
                            .foregroundStyle(.black)
                            .padding(.horizontal, 20).padding(.vertical, 10)
                            .background(Color.white, in: Capsule())
                    }
                }
                Spacer()
                Button(action: model.align) {
                    Text(model.isWorking ? "Aligning…" : "Align CAD")
                        .font(.headline).foregroundStyle(.black)
                        .padding(.horizontal, 28).padding(.vertical, 14)
                        .background(Color.yellow, in: Capsule())
                }
                .opacity(model.canAlign ? 1.0 : 0.45)
                .disabled(!model.canAlign)
            }
            .padding()
        }
        .preferredColorScheme(.dark)
    }
}

struct ARViewContainer: UIViewRepresentable {
    let arView: ARView
    func makeUIView(context: Context) -> ARView { arView }
    func updateUIView(_ uiView: ARView, context: Context) {}
}

@main
struct MinimalARKitApp: App {
    var body: some SwiftUI.Scene { WindowGroup { ContentView() } }
}
#endif
