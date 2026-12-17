import SwiftUI

@main
struct ChessVisionMacApp: App {
    @NSApplicationDelegateAdaptor(AppDelegate.self) private var delegate
    @StateObject private var model = Model.shared

    var body: some Scene {
        Window("Chess Vision", id: "main") {
            MainView()
                .environmentObject(model)
                .preferredColorScheme(.dark)
                .task { model.start() }
        }
        .defaultSize(width: 1360, height: 900)

        MenuBarExtra {
            MenuBarView()
                .environmentObject(model)
                .preferredColorScheme(.dark)
                .task { model.start() }
        } label: {
            Image(systemName: model.engineState == "failed" || !model.reachable ? "crown" : "crown.fill")
        }
        .menuBarExtraStyle(.window)
    }
}

final class AppDelegate: NSObject, NSApplicationDelegate {
    /// Closing the window keeps Chess Vision running in the menu bar.
    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool { false }

    /// Quitting stops the server and Stockfish (unless the server was started outside the app).
    func applicationWillTerminate(_ notification: Notification) {
        MainActor.assumeIsolated { Model.shared.server.stop() }
    }
}
