import MWDATCore
import SwiftUI

@main
struct ChessVisionApp: App {
    @StateObject private var glasses = GlassesController()
    @StateObject private var mac = MacLink()
    @StateObject private var camera = GlassesCamera()
    @StateObject private var background = BackgroundAudio()
    @Environment(\.scenePhase) private var scenePhase

    init() {
        do {
            try Wearables.configure()
        } catch {
            print("Wearables.configure failed: \(error)")
        }
    }

    var body: some Scene {
        WindowGroup {
            RootView()
                .environmentObject(glasses)
                .environmentObject(background)
                .environmentObject(mac)
                .environmentObject(camera)
                .onOpenURL { url in
                    // The Meta AI app returns here after registration.
                    let items = URLComponents(url: url, resolvingAgainstBaseURL: false)?.queryItems ?? []
                    if items.contains(where: { $0.name == "metaWearablesAction" }) {
                        glasses.handleCallback(url)
                    }
                }
                .onChange(of: scenePhase, initial: true) { _, phase in
                    // iOS pauses apps that aren't on screen, so stop the phone auto-locking
                    // mid-game while Chess Vision is open. Normal locking resumes when you leave.
                    UIApplication.shared.isIdleTimerDisabled = phase == .active
                }
                .task {
                    background.start()  // if "Keep running in background" is on
                    glasses.startObserving()
                    mac.onNewSuggestion = { image in glasses.show(image) }
                    mac.onNothingToShow = { glasses.clear() }
                    glasses.onCommand = { command in mac.handle(command) }
                    glasses.onPinch = { camera.capture() }
                    glasses.onSessionReady = { session in
                        if let session { camera.attach(session) } else { camera.detach() }
                    }
                    mac.report = {
                        [
                            "display": glasses.displayReady ? "ready" : "not connected",
                            "band": glasses.inputsState,
                            "gesture": glasses.lastGesture ?? "",
                            "camera": camera.permission,
                            "lens": glasses.lensReport,
                            "background": background.running ? "on" : "off",
                            "app": "1",
                        ]
                    }
                    camera.onPhoto = { data in
                        mac.uploadPhoto(data, seconds: camera.timings.first?.total,
                                        timing: camera.timings.first?.header) { answer in
                            // A suggestion has already gone to the lens through MacLink.
                            if let answer, answer.ok, answer.status == "suggestion" { return }
                            let title = answer.map { $0.ok ? ($0.message.isEmpty ? $0.status : $0.message) : "Couldn't read the board" }
                                ?? "Mac not reachable"
                            let detail = answer.map { $0.ok ? "" : $0.message } ?? "Is the Chess Vision server running?"
                            glasses.show(LensMessage.image(title: title, detail: detail))
                            camera.onLensDone?()
                        }
                    }
                    camera.onLensMessage = { title, detail in
                        glasses.show(LensMessage.image(title: title, detail: detail))
                    }
                    camera.onLensDone = {
                        // Leave the result up for 3 s, then go back to the move (unless another photo started).
                        Task {
                            try? await Task.sleep(for: .seconds(3))
                            guard !camera.busy else { return }
                            if let image = mac.image { glasses.show(image) } else { glasses.clear() }
                        }
                    }
                    mac.start()
                    #if DEBUG
                    // `-autoMock` launch argument: pair simulated glasses and connect
                    // the display automatically (used for automated simulator tests).
                    if ProcessInfo.processInfo.arguments.contains("-autoMock") {
                        glasses.useMockGlasses()
                        for _ in 0..<50 where !glasses.isRegistered {
                            try? await Task.sleep(for: .milliseconds(100))
                        }
                        glasses.connectDisplay()
                    }
                    #endif
                }
        }
    }
}
