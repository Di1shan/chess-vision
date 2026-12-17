import SwiftUI

/// Colours from the design (dark, matching the lens: cyan = piece to move,
/// green = destination / OK, yellow = moves, red = threats and problems).
enum Theme {
    static let window = Color(hex: 0x0B0C0E)
    static let panel = Color(hex: 0x111316)
    static let card = Color(hex: 0x17191C)
    static let control = Color(hex: 0x1C1F23)
    static let border = Color(hex: 0x2A2D31)
    static let divider = Color(hex: 0x23262A)
    static let text = Color(hex: 0xECEDEE)
    static let secondary = Color(hex: 0xA3A7AD)
    static let faint = Color(hex: 0x8B8F95)
    static let cyan = Color(hex: 0x5CC8FF)
    static let green = Color(hex: 0x7BE08A)
    static let yellow = Color(hex: 0xFFD54A)
    static let red = Color(hex: 0xFF6B6B)
    static let redText = Color(hex: 0xFFB3B3)
    static let redBox = Color(hex: 0x2B1416)
    static let purple = Color(hex: 0xC3A6FF)  // opening (book) moves
}

extension Color {
    init(hex: UInt32) {
        self.init(red: Double((hex >> 16) & 0xFF) / 255, green: Double((hex >> 8) & 0xFF) / 255,
                  blue: Double(hex & 0xFF) / 255)
    }
}

/// A rounded panel with a small uppercase heading, as in the design.
struct Card<Content: View>: View {
    let title: String
    var trailing: String? = nil
    var trailingColor: Color = Theme.green
    /// Stretch to the height of the row it's in (its content stays at the top).
    var fillsHeight = false
    @ViewBuilder var content: Content

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack(alignment: .firstTextBaseline) {
                Text(title.uppercased())
                    .font(.system(size: 12, weight: .semibold))
                    .tracking(0.8)
                    .foregroundStyle(Theme.secondary)
                Spacer()
                if let trailing {
                    Text(trailing).font(.system(size: 12)).foregroundStyle(trailingColor)
                }
            }
            content
        }
        .padding(16)
        .frame(maxWidth: .infinity, maxHeight: fillsHeight ? .infinity : nil, alignment: .topLeading)
        .background(Theme.card, in: RoundedRectangle(cornerRadius: 10))
        .overlay(RoundedRectangle(cornerRadius: 10).stroke(Theme.border))
    }
}

/// A card whose heading folds it away: click to collapse or expand. Collapsed, it shows
/// a one-line summary instead. The choice is remembered (per card) between launches.
struct CollapsibleCard<Content: View, Summary: View>: View {
    let title: String
    @AppStorage private var collapsed: Bool
    @ViewBuilder var summary: Summary
    @ViewBuilder var content: Content

    init(title: String, key: String, startsCollapsed: Bool = false,
         @ViewBuilder summary: () -> Summary, @ViewBuilder content: () -> Content) {
        self.title = title
        _collapsed = AppStorage(wrappedValue: startsCollapsed, "card.\(key).collapsed")
        self.summary = summary()
        self.content = content()
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            Button {
                withAnimation(.easeInOut(duration: 0.2)) { collapsed.toggle() }
            } label: {
                HStack(alignment: .center, spacing: 8) {
                    Text(title.uppercased())
                        .font(.system(size: 12, weight: .semibold))
                        .tracking(0.8)
                        .foregroundStyle(Theme.secondary)
                    Spacer(minLength: 8)
                    if collapsed { summary }
                    Image(systemName: "chevron.down")
                        .font(.system(size: 11, weight: .semibold))
                        .foregroundStyle(Theme.secondary)
                        .rotationEffect(.degrees(collapsed ? -90 : 0))
                }
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .accessibilityLabel(title)
            .accessibilityValue(collapsed ? "collapsed" : "expanded")
            .accessibilityHint("Click to \(collapsed ? "show" : "hide") details")
            if !collapsed {
                content.transition(.opacity.combined(with: .move(edge: .top)))
            }
        }
        .padding(16)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(Theme.card, in: RoundedRectangle(cornerRadius: 10))
        .overlay(RoundedRectangle(cornerRadius: 10).stroke(Theme.border))
        .clipped()
    }
}

/// Dot + name + detail + state, used for Connections and the menu bar.
struct StatusRow: View {
    let name: String
    let detail: String
    let state: String
    let color: Color

    var body: some View {
        HStack(spacing: 12) {
            Circle().fill(color).frame(width: 10, height: 10)
            VStack(alignment: .leading, spacing: 2) {
                Text(name).font(.system(size: 13, weight: .medium))
                Text(detail).font(.system(size: 11)).foregroundStyle(Theme.secondary).lineLimit(2)
            }
            Spacer(minLength: 8)
            Text(state).font(.system(size: 12)).foregroundStyle(color)
        }
        .padding(.vertical, 6)
    }
}

/// Plain dark button in the design's style.
struct DarkButtonStyle: ButtonStyle {
    var prominent = false
    var destructive = false

    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .font(.system(size: 13, weight: prominent ? .semibold : .medium))
            .padding(.horizontal, 14)
            .frame(minHeight: 32)
            .foregroundStyle(prominent ? Color(hex: 0x06202E) : destructive ? Theme.redText : Theme.text)
            .background(prominent ? Theme.cyan : destructive ? Theme.redBox : Theme.control,
                        in: RoundedRectangle(cornerRadius: 8))
            .overlay(RoundedRectangle(cornerRadius: 8).stroke(prominent ? .clear : Theme.border))
            .opacity(configuration.isPressed ? 0.75 : 1)
    }
}

/// Friendly wording and colours for the states the server reports.
enum Wording {
    @MainActor static func engine(_ model: Model) -> (detail: String, state: String, color: Color) {
        let info = model.info?.engine
        let name = info?.name.isEmpty == false ? info!.name : "Stockfish"
        switch model.engineState {
        case "running":
            let last = info?.last_search?.seconds.map { String(format: "last search %.1f s", $0) } ?? "ready"
            return ("\(name) · \(last)", "Running", Theme.green)
        case "thinking": return ("Searching the position…", "Thinking", Theme.yellow)
        case "starting": return ("Loading the engine…", "Starting…", Theme.yellow)
        case "failed": return (info?.error ?? "Not running", "Stopped", Theme.red)
        default: return ("Waiting for the server", "Unknown", Theme.faint)
        }
    }

    static func ago(_ t: Double?) -> String {
        guard let t else { return "" }
        let s = Int(Date().timeIntervalSince1970 - t)
        if s < 60 { return "\(s) s ago" }
        if s < 3600 { return "\(s / 60) min ago" }
        return "\(s / 3600) h ago"
    }

    static func clock(_ t: Double) -> String {
        Date(timeIntervalSince1970: t).formatted(date: .omitted, time: .standard)
    }
}
