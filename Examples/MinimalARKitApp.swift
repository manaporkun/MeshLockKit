// MinimalARKitApp.swift — MeshLockKit + MeshLockARKit quickstart (iOS 17+, LiDAR device)
// From a blank Xcode iOS App project (SwiftUI interface):
//   1. Add the MeshLockKit package and link `MeshLockKit` + `MeshLockARKit`.
//   2. Add your CoreML bundles (docs/MODELS.md) and `part.stl` to the app target.
//      `.usdz`/`.obj`/`.ply` work too (change the extension), or use `makePreparedMesh`.
//   3. Replace your generated App.swift + ContentView.swift with this file (or drop @main below).
#if os(iOS)
import ARKit
import MeshLockARKit
import MeshLockKit
import RealityKit
import SwiftUI

@MainActor
final class AlignModel: ObservableObject {
    @Published var status = "Starting camera…"
    @Published var grade: LockConfidenceGrade?
    @Published var isWorking = false
    @Published var isCADLoaded = false
    let missingLiDAR = !ARWorldTrackingConfiguration.supportsFrameSemantics(.sceneDepth)
    let arView = ARView(frame: .zero, cameraMode: .ar, automaticallyConfigureSession: false)
    private(set) var aligner: MeshLockAligner?
    private var previewAnchor: AnchorEntity?
    private let worker = DispatchQueue(label: "meshlock.worker")

    init() {
        let configuration = ARWorldTrackingConfiguration.makeMeshLockConfiguration()
        arView.session.run(configuration, options: [.resetTracking, .removeExistingAnchors])
        if missingLiDAR {
            status = "LiDAR required — sceneDepth is unavailable on this device."
            return
        }
        do {
            let aligner = try MeshLockAligner(configuration: MeshLockConfig())
            self.aligner = aligner
            loadCAD(aligner)
        } catch { status = "Aligner init failed: \(error.localizedDescription)" }
    }

    private func loadCAD(_ aligner: MeshLockAligner) {
        guard let url = Bundle.main.url(forResource: "part", withExtension: "stl") else {
            status = "Add part.stl to the app bundle."
            return
        }
        status = "Loading CAD & building templates…"
        worker.async { [weak self] in
            do {
                try aligner.loadCAD(from: url)
                Task { @MainActor in
                    self?.isCADLoaded = true
                    self?.status = "CAD loaded — point at the part and tap Align CAD."
                }
            } catch {
                Task { @MainActor in self?.status = "CAD load failed: \(error.localizedDescription)" }
            }
        }
    }

    func align() {
        guard let aligner, !isWorking, let frame = arView.session.currentFrame else { return }
        let input: RGBDInputFrame
        do { input = try frame.makeMeshLockInputFrame(orientation: currentOrientation) }
        catch {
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
                    let text = handoff == nil ? "\(hit.grade.rawValue): \(hit.quality.compactSummary)"
                                              : "Tracker Ready — CAD placed."
                    self?.finish(text, grade: hit.grade, handoff: handoff)
                }
            } catch {
                Task { @MainActor in self?.finish(error.localizedDescription, grade: nil) }
            }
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
        switch grade {
        case .trackerReady: return ("Tracker Ready", .green)
        case .marginal: return ("Check Fit", .yellow)
        case .rejected: return ("Low Conf", .red)
        case nil: return missingLiDAR ? ("Missing LiDAR", .red) : ("Idle", .gray)
        }
    }
}

struct ContentView: View {
    @StateObject private var model = AlignModel()

    var body: some View {
        ZStack {
            ARViewContainer(arView: model.arView).ignoresSafeArea()
            VStack {
                let banner = model.banner
                HStack(spacing: 8) {
                    Circle().fill(banner.tint).frame(width: 10, height: 10)
                    Text(banner.text).font(.caption.bold()).foregroundStyle(banner.tint)
                    Text(model.status).font(.footnote).foregroundStyle(.white).lineLimit(2)
                    Spacer(minLength: 0)
                }
                .padding(12)
                .background(.black.opacity(0.72), in: RoundedRectangle(cornerRadius: 16))
                Spacer()
                Button(action: model.align) {
                    Text(model.isWorking ? "Aligning…" : "Align CAD")
                        .font(.headline).foregroundStyle(.black)
                        .padding(.horizontal, 28).padding(.vertical, 14)
                        .background(Color.yellow, in: Capsule())
                }
                .opacity((model.isWorking || !model.isCADLoaded || model.missingLiDAR) ? 0.45 : 1.0)
                .disabled(model.isWorking || !model.isCADLoaded || model.missingLiDAR)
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
