import SwiftUI

/// The popover under the menu bar icon: current move, connection lights, quick controls.
struct MenuBarView: View {
    @EnvironmentObject private var model: Model
    @Environment(\.openWindow) private var openWindow

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            VStack(alignment: .leading, spacing: 14) {
                HStack {
                    Text("Chess Vision").font(.system(size: 14, weight: .semibold))
                    Spacer()
                    Text(pill.text).font(.system(size: 11)).foregroundStyle(pill.color)
                        .padding(.horizontal, 10).padding(.vertical, 3)
                        .background(pill.color.opacity(0.15), in: Capsule())
                }
                HStack(spacing: 14) {
                    ZStack {
                        RoundedRectangle(cornerRadius: 8).fill(.black)
                        if let image = model.pageImages[model.pages.first?.key ?? ""] {
                            Image(nsImage: image).resizable().scaledToFit().padding(4)
                        } else {
                            Image(systemName: "eyeglasses").foregroundStyle(Theme.cyan)
                        }
                    }
                    .frame(width: 104, height: 104)
                    VStack(alignment: .leading, spacing: 4) {
                        if let best = model.pages.first {
                            HStack(alignment: .firstTextBaseline, spacing: 6) {
                                Text(best.san).font(.system(size: 24, weight: .semibold))
                                Text(best.score).font(.system(size: 14)).foregroundStyle(Theme.yellow)
                            }
                            Text(best.description).font(.system(size: 12)).foregroundStyle(Theme.cyan).lineLimit(2)
                        } else {
                            Text(model.status?.message.isEmpty == false ? model.status!.message : "No move yet")
                                .font(.system(size: 13)).foregroundStyle(Theme.secondary).lineLimit(3)
                        }
                        if let at = model.info?.photo.at {
                            Text("From your pinch \(Wording.ago(at))").font(.system(size: 11)).foregroundStyle(Theme.secondary)
                        }
                    }
                }
                LazyVGrid(columns: [GridItem(.flexible()), GridItem(.flexible())], alignment: .leading, spacing: 6) {
                    light("iPhone", model.info?.phone.connected == true)
                    light("Glasses camera", model.info?.phone.camera == "allowed")
                    light("Neural Band", model.info?.phone.band == "active")
                    light("Stockfish", ["running", "thinking"].contains(model.engineState))
                }
            }
            .padding(14)
            .background(Theme.card, in: RoundedRectangle(cornerRadius: 12))
            .overlay(RoundedRectangle(cornerRadius: 12).stroke(Theme.border))

            VStack(alignment: .leading, spacing: 0) {
                item("Open Chess Vision window") { open() }
                item(model.paused ? "Resume (read pinches)" : "Pause (ignore pinches)") { model.setPaused(!model.paused) }
                item("New game") { model.newGame() }
                item("Calibrate…") {
                    open()
                    NotificationCenter.default.post(name: .showCalibrate, object: nil)
                }
                Divider().overlay(Theme.border).padding(.vertical, 4)
                item("Quit Chess Vision", secondary: true) { NSApp.terminate(nil) }
            }
        }
        .padding(12)
        .frame(width: 360)
        .background(Theme.window)
        .foregroundStyle(Theme.text)
    }

    private var pill: (text: String, color: Color) {
        if !model.reachable { return ("Server off", Theme.yellow) }
        if model.engineState == "failed" { return ("Engine stopped", Theme.red) }
        if model.paused { return ("Paused", Theme.yellow) }
        return ("Ready · \(model.sideLabel)", Theme.green)
    }

    private func light(_ name: String, _ on: Bool) -> some View {
        HStack(spacing: 6) {
            Circle().fill(on ? Theme.green : Theme.faint).frame(width: 8, height: 8)
            Text(name).font(.system(size: 12))
        }
        .accessibilityElement(children: .combine)
        .accessibilityValue(on ? "on" : "off")
    }

    private func item(_ title: String, secondary: Bool = false, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            Text(title).font(.system(size: 13)).foregroundStyle(secondary ? Theme.secondary : Theme.text)
                .frame(maxWidth: .infinity, minHeight: 32, alignment: .leading).padding(.horizontal, 8)
                .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
    }

    private func open() {
        openWindow(id: "main")
        NSApp.activate(ignoringOtherApps: true)
    }
}
