import SwiftUI

struct MainView: View {
    @EnvironmentObject private var model: Model
    @State private var showCalibrate = false
    @State private var showTraining = false

    var body: some View {
        VStack(spacing: 0) {
            toolbar
            banners
            ScrollView {
                HStack(alignment: .top, spacing: 16) {
                    // Left and middle end at the same line: the photo card and the
                    // evaluation card stretch to whichever of the two columns is taller.
                    HStack(alignment: .top, spacing: 16) {
                        VStack(spacing: 16) {
                            PickupCard()
                            GlassesCard()
                            EvalCard()
                        }
                        .frame(minWidth: 290, maxWidth: 360, maxHeight: .infinity, alignment: .top)
                        LastPhotoCard()
                            .frame(minWidth: 480, maxWidth: .infinity, maxHeight: .infinity, alignment: .top)
                    }
                    .fixedSize(horizontal: false, vertical: true)
                    VStack(spacing: 16) {
                        ConnectionsCard()
                        EngineCard()
                        OpeningsCard()
                        GameCard()
                    }
                    .frame(minWidth: 280, maxWidth: 360)
                }
                .padding(16)
            }
            ActivityLog()
        }
        .background(Theme.panel)
        .foregroundStyle(Theme.text)
        .frame(minWidth: 1180, minHeight: 760)
        .sheet(isPresented: $showCalibrate) { CalibrateView() }
        .onReceive(NotificationCenter.default.publisher(for: .showCalibrate)) { _ in showCalibrate = true }
        .sheet(isPresented: $showTraining) { TrainView() }
        .onReceive(NotificationCenter.default.publisher(for: .showTraining)) { _ in showTraining = true }
    }

    // MARK: Toolbar

    private var toolbar: some View {
        HStack(spacing: 14) {
            Text("Chess Vision").font(.system(size: 15, weight: .semibold))
            statusPill
            Spacer(minLength: 12)
            Picker("Side you play", selection: Binding(get: { model.side }, set: { model.setSide($0) })) {
                Text("Auto").tag("auto")
                Text("White").tag("white")
                Text("Black").tag("black")
                Text("Both").tag("both")
            }
            .pickerStyle(.segmented)
            .labelsHidden()
            .frame(width: 270)
            .help("Which side you play: moves are suggested on that side's turn. Auto: the colour at the bottom of the board, decided from the first photo of each game.")
            Button(model.paused ? "Resume" : "Pause") { model.setPaused(!model.paused) }
                .buttonStyle(DarkButtonStyle())
            Button("New game") { model.newGame() }
                .buttonStyle(DarkButtonStyle())
            Button("Calibrate…") { showCalibrate = true }
                .buttonStyle(DarkButtonStyle(prominent: true))
            Button("Exit") { model.exit() }
                .buttonStyle(DarkButtonStyle(destructive: true))
                .help("Stop Stockfish and the server, and quit. Opening Chess Vision again starts fresh.")
        }
        .padding(.horizontal, 16)
        .padding(.vertical, 10)
        .background(Color(hex: 0x15171A))
        .overlay(alignment: .bottom) { Theme.border.frame(height: 1) }
    }

    private var statusPill: some View {
        let (text, color, fill): (String, Color, Color) = {
            if !model.reachable { return (serverText, Theme.yellow, Color(hex: 0x2A2410)) }
            if model.engineState == "failed" { return ("Engine stopped", Theme.redText, Theme.redBox) }
            if model.paused { return ("Paused · pinches ignored", Theme.yellow, Color(hex: 0x2A2410)) }
            if model.info?.calibration.calibrated == false {
                return ("Calibrate: pinch at a starting position", Theme.yellow, Color(hex: 0x2A2410))
            }
            return ("Ready · pinch to read the board · \(model.side == "auto" && !model.sideLabel.hasSuffix("(auto)") ? "" : "you play ")\(model.sideLabel)", Theme.green, Color(hex: 0x12261A))
        }()
        return HStack(spacing: 8) {
            Circle().fill(color).frame(width: 8, height: 8)
            Text(text).font(.system(size: 12, weight: .medium)).lineLimit(1)
        }
        .foregroundStyle(color)
        .padding(.horizontal, 12)
        .padding(.vertical, 5)
        .background(fill, in: Capsule())
    }

    private var serverText: String {
        switch model.server.state {
        case .starting: return "Starting the server…"
        case .failed: return "Server not running"
        default: return "Connecting to the server…"
        }
    }

    // MARK: Problems

    @ViewBuilder private var banners: some View {
        if case let .failed(reason) = model.server.state {
            Banner(title: "The Chess Vision server isn't running. Nothing reaches your glasses.",
                   detail: reason, action: "Start server") { model.restartServer() }
        } else if model.engineState == "failed" {
            Banner(title: "Stockfish stopped. No moves are being suggested.",
                   detail: (model.info?.engine.error ?? "") + " Install it with Homebrew (brew install stockfish), then restart the engine.",
                   action: "Restart engine") { model.restartEngine() }
        }
    }
}

private struct Banner: View {
    let title: String
    let detail: String
    let action: String
    let perform: () -> Void

    var body: some View {
        HStack(spacing: 14) {
            Image(systemName: "exclamationmark.circle").font(.system(size: 18)).foregroundStyle(Theme.redText)
            VStack(alignment: .leading, spacing: 2) {
                Text(title).font(.system(size: 13, weight: .semibold)).foregroundStyle(Theme.redText)
                Text(detail).font(.system(size: 12)).foregroundStyle(Color(hex: 0xE3C4C6))
            }
            Spacer()
            Button(action, action: perform)
                .buttonStyle(.plain)
                .font(.system(size: 13, weight: .semibold))
                .padding(.horizontal, 14).frame(minHeight: 32)
                .foregroundStyle(Color(hex: 0x2B0A0C))
                .background(Color(hex: 0xFF8A8A), in: RoundedRectangle(cornerRadius: 8))
        }
        .padding(12)
        .background(Theme.redBox, in: RoundedRectangle(cornerRadius: 10))
        .overlay(RoundedRectangle(cornerRadius: 10).stroke(Color(hex: 0x6B2A2E)))
        .padding([.horizontal, .top], 16)
    }
}

// MARK: Left: last glasses photo

private struct LastPhotoCard: View {
    @EnvironmentObject private var model: Model

    var body: some View {
        let p = model.info?.photo
        Card(title: "Last glasses photo", fillsHeight: true) {
            Text(caption(p)).font(.system(size: 12)).foregroundStyle(Theme.secondary)
            // The photo takes whatever height is left, so the card ends level with the
            // left column instead of leaving a gap (it's never shorter than 240).
            Color.clear
                .frame(maxWidth: .infinity, minHeight: 240, maxHeight: .infinity)
                .overlay {
                    if let photo = model.photo {
                        Image(nsImage: photo).resizable().scaledToFit()
                            .clipShape(RoundedRectangle(cornerRadius: 6))
                            .overlay(alignment: .bottomLeading) { sizeBadge(p) }
                    } else {
                        Text("No pinch yet.\nPinch on the Neural Band while looking at the board.")
                            .multilineTextAlignment(.center).font(.system(size: 12)).foregroundStyle(Theme.secondary)
                            .frame(maxWidth: .infinity, maxHeight: .infinity)
                            .background(Color(hex: 0x2B2723), in: RoundedRectangle(cornerRadius: 6))
                    }
                }
            if let p, p.ok == false, let message = p.message {
                Text(message)
                    .font(.system(size: 12)).foregroundStyle(Theme.redText)
                    .padding(10).frame(maxWidth: .infinity, alignment: .leading)
                    .background(Theme.redBox, in: RoundedRectangle(cornerRadius: 8))
            }
            Grid(alignment: .topLeading, horizontalSpacing: 12, verticalSpacing: 6) {
                GridRow {
                    label("Board"); value(boardLine(p))
                    label("To move"); value(toMove)
                }
                GridRow {
                    label("Pieces"); value(piecesLine(p))
                    label("Calibration"); value(calibrationLine)
                }
            }
            .font(.system(size: 12))
        }
    }

    private func label(_ k: String) -> some View { Text(k).foregroundStyle(Theme.secondary) }
    private func value(_ v: String) -> some View {
        Text(v).fixedSize(horizontal: false, vertical: true).frame(maxWidth: .infinity, alignment: .leading)
    }

    @ViewBuilder private func sizeBadge(_ p: PhotoInfo?) -> some View {
        if let w = p?.width, let h = p?.height, w > 0 {
            Text("\(w) × \(h) · \(p?.kb ?? 0) KB")
                .font(.system(size: 11)).padding(.horizontal, 8).padding(.vertical, 2)
                .background(.black.opacity(0.55), in: RoundedRectangle(cornerRadius: 4))
                .padding(8)
        }
    }

    private func caption(_ p: PhotoInfo?) -> String {
        guard let p, let at = p.at else { return "Waiting for the first pinch" }
        var parts = ["Pinched \(Wording.clock(at))"]
        if let s = p.photo_seconds { parts.append(String(format: "photo %.1f s", s)) }
        if let r = p.read_seconds { parts.append(String(format: "read %.1f s", r)) }
        return parts.joined(separator: " · ")
    }

    private func boardLine(_ p: PhotoInfo?) -> String {
        guard let p, p.id != nil else { return "—" }
        if p.status == "paused" { return "Not read: paused" }
        return p.board_found == true ? (p.ok == true ? "Found · outlined in green" : "Found · outlined in red") : "Not found"
    }

    private func piecesLine(_ p: PhotoInfo?) -> String {
        guard let p, p.id != nil else { return "—" }
        if p.calibration == true { return "Learned from this photo (calibration)" }
        if p.ok != true { return (p.unsure?.isEmpty == false) ? "\(p.unsure!.count) unsure · not used" : "Not used" }
        if let filled = p.filled, !filled.isEmpty {
            return "All read · \(filled.joined(separator: ", ")) filled in from the game"
        }
        if let fixed = p.corrected, !fixed.isEmpty {
            return "Misread \(fixed.joined(separator: ", ")) · corrected from the game"
        }
        return "All read with confidence"
    }

    private var toMove: String {
        guard let g = model.info?.game, g.following else { return "Not following a game yet" }
        let last = g.moves.last.map { " · after \($0)" } ?? ""
        return g.to_move.capitalized + last
    }

    private var calibrationLine: String {
        guard let c = model.info?.calibration else { return "—" }
        guard c.calibrated else { return "Not calibrated yet" }
        let games = (c.learned ?? 0) > 0 ? " · \(c.learned!) squares from games" : ""
        let reader = c.reader.map { " · \($0)" } ?? ""
        let board = c.board_photos ?? 0
        let physical = board > 0 ? " · physical board: \(board) photo\(board == 1 ? "" : "s")" : ""
        if c.photos == 0 { return "Physical board: \(board) photo\(board == 1 ? "" : "s")" + games }
        return "Screen: \(c.photos) photo\(c.photos == 1 ? "" : "s")" + physical + games + reader
    }
}

// MARK: Centre: what the glasses show

private struct GlassesCard: View {
    @EnvironmentObject private var model: Model

    private var glassesView: some View {
        ZStack {
            RoundedRectangle(cornerRadius: 10).fill(.black)
            if let image = model.currentImage {
                Image(nsImage: image).resizable().scaledToFit().padding(10)
            } else {
                VStack(spacing: 8) {
                    Image(systemName: "eyeglasses").font(.system(size: 34)).foregroundStyle(Theme.cyan)
                    Text(model.status?.message.isEmpty == false ? model.status!.message : "Nothing on the glasses")
                        .font(.system(size: 14)).foregroundStyle(Theme.secondary).multilineTextAlignment(.center)
                }
                .padding(24)
            }
        }
    }

    var body: some View {
        Card(title: "In your glasses", trailing: trailing) {
            // A square as wide as the card (an empty square sizes from the width alone).
            Color.clear
                .aspectRatio(1, contentMode: .fit)
                .frame(maxWidth: .infinity)
                .overlay { glassesView }

            if !model.pages.isEmpty {
                LazyVGrid(columns: Array(repeating: GridItem(.flexible(), spacing: 8), count: min(2, model.pages.count)), spacing: 8) {
                    ForEach(model.pages) { page in
                        let on = page.key == model.currentPage?.key
                        Button { model.pick(page.key) } label: {
                            VStack(alignment: .leading, spacing: 2) {
                                Text(page.label).font(.system(size: 11)).foregroundStyle(Theme.secondary)
                                HStack(spacing: 4) {
                                    Text(page.san).font(.system(size: 14, weight: .semibold))
                                    Text(page.score).font(.system(size: 12)).foregroundStyle(page.isThreat ? Theme.red : page.isBook ? Theme.purple : Theme.yellow)
                                }
                            }
                            .padding(8).frame(maxWidth: .infinity, minHeight: 48, alignment: .leading)
                            .background(on ? Color(hex: 0x10232E) : Theme.control, in: RoundedRectangle(cornerRadius: 8))
                            .overlay(RoundedRectangle(cornerRadius: 8).stroke(on ? Theme.cyan : Theme.border))
                        }
                        .buttonStyle(.plain)
                        .accessibilityAddTraits(on ? .isSelected : [])
                    }
                }
            }
        }
    }

    private var trailing: String? {
        guard let s = model.status else { return nil }
        if s.status == "suggestion" { return model.currentPage.map { "Showing \($0.label)" } }
        return s.message.isEmpty ? nil : s.message
    }
}

// MARK: Right column

private struct ConnectionsCard: View {
    @EnvironmentObject private var model: Model

    var body: some View {
        let phone = model.info?.phone
        let engine = Wording.engine(model)
        let lights: [(String, Color)] = [
            ("Stockfish", engine.color),
            ("iPhone", phone?.connected == true ? Theme.green : Theme.red),
            ("Display", phone?.display == "ready" ? Theme.green : Theme.yellow),
            ("Band", phone?.band == "active" ? Theme.green : Theme.yellow),
            ("Camera", phone?.camera == "allowed" ? Theme.green : Theme.yellow),
        ]
        let okCount = lights.filter { $0.1 == Theme.green }.count
        CollapsibleCard(title: "Connections", key: "connections", startsCollapsed: true) {
            // Collapsed: one dot per connection, and how many are fine.
            HStack(spacing: 5) {
                ForEach(lights, id: \.0) { light in
                    Circle().fill(light.1).frame(width: 8, height: 8).help(light.0)
                }
                Text("\(okCount)/\(lights.count)").font(.system(size: 12))
                    .foregroundStyle(okCount == lights.count ? Theme.green : Theme.yellow)
            }
            .accessibilityElement(children: .ignore)
            .accessibilityLabel("\(okCount) of \(lights.count) connected")
        } content: {
            VStack(spacing: 0) {
                StatusRow(name: "Stockfish", detail: engine.detail, state: engine.state, color: engine.color)
                Divider().overlay(Theme.divider)
                StatusRow(name: "iPhone app", detail: phone?.connected == true ? "Checking in every second" : "Open Chess Vision on the iPhone",
                          state: phone?.connected == true ? "Connected" : "Not connected",
                          color: phone?.connected == true ? Theme.green : Theme.red)
                Divider().overlay(Theme.divider)
                StatusRow(name: "Glasses display", detail: "Meta Ray-Ban Display",
                          state: (phone?.display ?? "unknown").capitalized,
                          color: phone?.display == "ready" ? Theme.green : Theme.yellow)
                Divider().overlay(Theme.divider)
                StatusRow(name: "Neural Band", detail: phone?.gesture.map { "Last: \($0)" } ?? "No gesture yet",
                          state: (phone?.band ?? "unknown").capitalized,
                          color: phone?.band == "active" ? Theme.green : Theme.yellow)
                Divider().overlay(Theme.divider)
                StatusRow(name: "Glasses camera",
                          detail: model.info?.photo.photo_seconds.map { String(format: "Last photo %.1f s", $0) } ?? "No photo yet",
                          state: (phone?.camera ?? "unknown").capitalized,
                          color: phone?.camera == "allowed" ? Theme.green : Theme.yellow)
            }
        }
    }
}

private struct EngineCard: View {
    @EnvironmentObject private var model: Model
    private let times: [Double] = [0.3, 0.5, 1, 2]

    var body: some View {
        let think = model.info?.settings.think_time ?? 0.5
        let threat = model.info?.settings.threat ?? true
        CollapsibleCard(title: "Engine", key: "engine", startsCollapsed: true) {
            Text((think < 1 ? String(format: "%.1f s", think) : "\(Int(think)) s") + (threat ? " · threat on" : " · threat off"))
                .font(.system(size: 12)).foregroundStyle(Theme.secondary)
        } content: {
            Text("Think time per move").font(.system(size: 12))
            Picker("Think time", selection: Binding(get: { model.info?.settings.think_time ?? 0.5 },
                                                     set: { model.setThinkTime($0) })) {
                ForEach(times, id: \.self) { t in Text(t < 1 ? String(format: "%.1f s", t) : "\(Int(t)) s").tag(t) }
            }
            .pickerStyle(.segmented).labelsHidden()
            Toggle("Show opponent's threat page", isOn: Binding(get: { model.info?.settings.threat ?? true },
                                                                set: { model.setThreat($0) }))
                .toggleStyle(.switch).font(.system(size: 12))
            Text("Stockfish starts when Chess Vision opens and stops when you quit. Pause keeps it loaded.")
                .font(.system(size: 11)).foregroundStyle(Theme.secondary)
        }
    }
}

private struct OpeningsCard: View {
    @EnvironmentObject private var model: Model

    var body: some View {
        if let o = model.info?.openings {
            let ticked = (o.white + o.black).filter(\.on).count
            CollapsibleCard(title: "Openings", key: "openings", startsCollapsed: true) {
                Text(o.enabled ? "On · \(ticked) ticked" : "Off")
                    .font(.system(size: 12)).foregroundStyle(o.enabled ? Color(hex: 0xD9CCFF) : Theme.secondary)
            } content: {
                Toggle("Suggest openings", isOn: Binding(get: { o.enabled }, set: { model.setOpenings($0) }))
                    .toggleStyle(.switch).font(.system(size: 12)).tint(Color(hex: 0x7B5CD6))
                Text("Each new game picks 3 at random from the ones ticked. Swipe to choose, then play the move; Chess Vision follows that opening until it ends or your opponent leaves it.")
                    .font(.system(size: 11)).foregroundStyle(Theme.secondary).fixedSize(horizontal: false, vertical: true)
                if o.enabled {
                    group("When you play White", o.white)
                    group("When you play Black", o.black)
                    Divider().overlay(Theme.divider)
                    HStack(alignment: .firstTextBaseline) {
                        Text(o.this_game.isEmpty ? "No opening fits this game now" : "Next: " + o.this_game.joined(separator: " · "))
                            .font(.system(size: 11)).foregroundStyle(o.this_game.isEmpty ? Theme.secondary : Color(hex: 0xD9CCFF))
                            .fixedSize(horizontal: false, vertical: true)
                        Spacer(minLength: 8)
                        Button("Shuffle again") { model.shuffleOpenings() }.buttonStyle(DarkButtonStyle())
                    }
                }
            }
        }
    }

    private func group(_ title: String, _ choices: [OpeningsInfo.Choice]) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            Text(title).font(.system(size: 12))
            FlowLayout(spacing: 6) {
                ForEach(choices) { c in
                    Button { model.toggleOpening(c.name) } label: {
                        Label(c.name, systemImage: c.on ? "checkmark" : "plus")
                            .labelStyle(.titleAndIcon)
                            .font(.system(size: 11))
                            .padding(.horizontal, 9).padding(.vertical, 5)
                            .foregroundStyle(c.on ? Theme.text : Theme.secondary)
                            .background(c.on ? Color(hex: 0x211B33) : Theme.control, in: Capsule())
                            .overlay(Capsule().stroke(c.on ? Color(hex: 0x5A4A8A) : Theme.border))
                    }
                    .buttonStyle(.plain)
                    .accessibilityAddTraits(c.on ? .isSelected : [])
                }
            }
        }
    }
}

/// Lays chips out left to right, wrapping onto new lines.
struct FlowLayout: Layout {
    var spacing: CGFloat = 6

    func sizeThatFits(proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) -> CGSize {
        let width = proposal.width ?? 300
        var x: CGFloat = 0, y: CGFloat = 0, row: CGFloat = 0
        for v in subviews {
            let s = v.sizeThatFits(.unspecified)
            if x > 0 && x + s.width > width { x = 0; y += row + spacing; row = 0 }
            x += s.width + spacing
            row = max(row, s.height)
        }
        return CGSize(width: width, height: y + row)
    }

    func placeSubviews(in bounds: CGRect, proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) {
        var x = bounds.minX, y = bounds.minY, row: CGFloat = 0
        for v in subviews {
            let s = v.sizeThatFits(.unspecified)
            if x > bounds.minX && x + s.width > bounds.maxX { x = bounds.minX; y += row + spacing; row = 0 }
            v.place(at: CGPoint(x: x, y: y), proposal: ProposedViewSize(s))
            x += s.width + spacing
            row = max(row, s.height)
        }
    }
}

private struct GameCard: View {
    @EnvironmentObject private var model: Model

    var body: some View {
        Card(title: "This game") {
            let moves = model.info?.game.moves ?? []
            if moves.isEmpty {
                Text(model.info?.game.following == true ? "At the starting position" : "Not following a game yet. Pinch at the starting position.")
                    .font(.system(size: 12)).foregroundStyle(Theme.secondary)
            } else {
                Grid(alignment: .leading, horizontalSpacing: 10, verticalSpacing: 4) {
                    ForEach(0..<((moves.count + 1) / 2), id: \.self) { i in
                        GridRow {
                            Text("\(i + 1).").foregroundStyle(Theme.faint)
                            Text(moves[2 * i])
                            Text(2 * i + 1 < moves.count ? moves[2 * i + 1] : "")
                        }
                    }
                }
                .font(.system(size: 13, design: .monospaced))
            }
        }
    }
}

// MARK: Bottom: activity

private struct ActivityLog: View {
    @EnvironmentObject private var model: Model

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack {
                Text("ACTIVITY").font(.system(size: 12, weight: .semibold)).tracking(0.8).foregroundStyle(Theme.secondary)
                Spacer()
                Button("Open logs") { open("logs") }.buttonStyle(.link).font(.system(size: 12))
                    .help("Every run is saved in the project's logs folder")
                Button("Open photos") { open("captures") }.buttonStyle(.link).font(.system(size: 12))
                    .help("Every glasses photo, with a .json record of how it was read")
            }
            ScrollViewReader { proxy in
                ScrollView {
                    VStack(alignment: .leading, spacing: 3) {
                        ForEach(lines, id: \.self) { line in
                            Text(line).frame(maxWidth: .infinity, alignment: .leading).id(line)
                        }
                    }
                    .font(.system(size: 11, design: .monospaced))
                    .foregroundStyle(Color(hex: 0xC4C7CC))
                    .textSelection(.enabled)
                }
                .onChange(of: lines.last) { _, last in if let last { proxy.scrollTo(last, anchor: .bottom) } }
            }
        }
        .frame(height: 130)
        .padding(.horizontal, 16).padding(.vertical, 10)
        .background(Color(hex: 0x0F1113))
        .overlay(alignment: .top) { Theme.border.frame(height: 1) }
    }

    private func open(_ folder: String) {
        let url = ServerProcess.projectRoot.appendingPathComponent(folder)
        try? FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        NSWorkspace.shared.open(url)
    }

    private var lines: [String] {
        if let log = model.info?.log, !log.isEmpty {
            return log.map { "\(Wording.clock($0.t))  \($0.message)" }
        }
        return model.server.output.suffix(40)  // before the server answers: what it printed
    }
}

extension Notification.Name {
    static let showCalibrate = Notification.Name("ChessVisionShowCalibrate")
    static let showTraining = Notification.Name("ChessVisionShowTraining")
}
