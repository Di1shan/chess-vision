import MWDATCamera
import SwiftUI

// MARK: Look (same palette as the lens and the Mac app)

enum Palette {
    static let background = Color(red: 0.043, green: 0.047, blue: 0.055)
    static let card = Color(red: 0.090, green: 0.098, blue: 0.110)
    static let border = Color(red: 0.165, green: 0.176, blue: 0.192)
    static let secondary = Color(red: 0.639, green: 0.655, blue: 0.678)
    static let cyan = Color(red: 0.361, green: 0.784, blue: 1.0)
    static let green = Color(red: 0.482, green: 0.878, blue: 0.541)
    static let yellow = Color(red: 1.0, green: 0.835, blue: 0.290)
    static let red = Color(red: 1.0, green: 0.420, blue: 0.420)
}

struct RootView: View {
    var body: some View {
        TabView {
            LiveView().tabItem { Label("Live", systemImage: "square.grid.2x2") }
            SetupView().tabItem { Label("Setup", systemImage: "checkmark.circle") }
            SettingsView().tabItem { Label("Settings", systemImage: "gearshape") }
        }
        .tint(Palette.cyan)
        .preferredColorScheme(.dark)
    }
}

private struct CardBox<Content: View>: View {
    @ViewBuilder var content: Content
    var body: some View {
        VStack(alignment: .leading, spacing: 8) { content }
            .padding(14)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(Palette.card, in: RoundedRectangle(cornerRadius: 14))
            .overlay(RoundedRectangle(cornerRadius: 14).stroke(Palette.border))
    }
}

// MARK: Live

struct LiveView: View {
    @EnvironmentObject private var glasses: GlassesController
    @EnvironmentObject private var mac: MacLink
    @EnvironmentObject private var camera: GlassesCamera

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(spacing: 14) {
                    chips
                    lens
                    if mac.pages.count > 1 { pageButtons }
                    details
                }
                .padding(.horizontal, 18)
                .padding(.bottom, 16)
            }
            .background(Palette.background)
            .navigationTitle("Live")
            .toolbar {
                ToolbarItem(placement: .topBarTrailing) {
                    Button(paused ? "Resume" : "Pause") { mac.setPaused(!paused) }
                        .disabled(mac.macInfo == nil)
                }
            }
        }
    }

    private var paused: Bool { mac.macInfo?.settings.paused ?? false }

    private var chips: some View {
        HStack(spacing: 8) {
            chip("Mac", mac.status == nil ? "Not found" : paused ? "Paused" : "Ready",
                 mac.status == nil ? Palette.red : paused ? Palette.yellow : Palette.green)
            chip("Glasses", glasses.displayReady ? (glasses.lensImage == nil ? "Ready" : "Showing") : "Off",
                 glasses.displayReady ? Palette.green : Palette.red)
            chip("Band", glasses.inputsState == "active" ? "Active" : glasses.inputsState.capitalized,
                 glasses.inputsState == "active" ? Palette.green : Palette.yellow)
        }
    }

    private func chip(_ name: String, _ state: String, _ color: Color) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack(spacing: 6) {
                Circle().fill(color).frame(width: 8, height: 8)
                Text(name).font(.caption).foregroundStyle(Palette.secondary)
            }
            Text(state).font(.subheadline.weight(.semibold)).foregroundStyle(color).lineLimit(1).minimumScaleFactor(0.7)
        }
        .padding(10)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(Palette.card, in: RoundedRectangle(cornerRadius: 12))
        .overlay(RoundedRectangle(cornerRadius: 12).stroke(Palette.border))
        .accessibilityElement(children: .combine)
    }

    /// Exactly what the lens shows (move, "Taking photo…", or nothing).
    private var lens: some View {
        ZStack {
            RoundedRectangle(cornerRadius: 18).fill(.black)
            if let image = glasses.lensImage ?? mac.image {
                Image(uiImage: image).resizable().scaledToFit().padding(8)
                    .accessibilityLabel(mac.currentPage.map { "\($0.label): \($0.san) \($0.score)" } ?? "Lens picture")
            } else {
                VStack(spacing: 10) {
                    Image(systemName: "hand.pinch").font(.system(size: 40)).foregroundStyle(Palette.cyan)
                    Text(mac.status?.message.isEmpty == false ? mac.status!.message : "Pinch to read the board")
                        .font(.subheadline).foregroundStyle(Palette.secondary).multilineTextAlignment(.center)
                }
                .padding(24)
            }
        }
        .aspectRatio(1, contentMode: .fit)
        .overlay(RoundedRectangle(cornerRadius: 18).stroke(Palette.border))
    }

    private var pageButtons: some View {
        // Book pages, Stockfish's moves and the threat: up to 7, four to a row.
        LazyVGrid(columns: Array(repeating: GridItem(.flexible(), spacing: 6), count: min(4, mac.pages.count)), spacing: 6) {
            ForEach(mac.pages, id: \.key) { page in
                let on = page.key == mac.currentKey
                Button {
                    jump(to: page.key)
                } label: {
                    VStack(spacing: 2) {
                        Text(page.label).font(.caption2).foregroundStyle(page.key.hasPrefix("book") ? Color(red: 0.765, green: 0.651, blue: 1) : Palette.secondary)
                            .lineLimit(1).minimumScaleFactor(0.8)
                        Text(page.san).font(.subheadline.weight(.semibold))
                    }
                    .frame(maxWidth: .infinity, minHeight: 48)
                    .background(on ? Color(red: 0.063, green: 0.137, blue: 0.18) : Palette.card, in: RoundedRectangle(cornerRadius: 10))
                    .overlay(RoundedRectangle(cornerRadius: 10).stroke(on ? Palette.cyan : Palette.border))
                }
                .buttonStyle(.plain)
                .accessibilityAddTraits(on ? .isSelected : [])
            }
        }
    }

    /// Same as swiping on the Neural Band until that page is reached.
    private func jump(to key: String) {
        if key == "threat" { mac.handle(.threat); return }
        if mac.currentKey == "threat" { mac.handle(.back) }
        for _ in 0..<mac.pages.count where mac.currentKey != key { mac.handle(.next) }
    }

    private var details: some View {
        CardBox {
            row("Last pinch", lastPinch)
            row("Board", mac.photoUpload ?? (mac.macInfo?.game.following == true ? "Following the game" : "Not following a game yet"))
            row("Last gesture", glasses.lastGesture ?? "None yet")
            if let error = camera.lastError {
                Text(error).font(.footnote).foregroundStyle(Palette.red)
            }
        }
    }

    private var lastPinch: String {
        if camera.busy { return camera.state }
        guard let t = camera.timings.first else { return "None yet" }
        return String(format: "photo %.1f s", t.total)
    }

    private func row(_ name: String, _ value: String) -> some View {
        HStack(alignment: .top) {
            Text(name).foregroundStyle(Palette.secondary)
            Spacer(minLength: 12)
            Text(value).multilineTextAlignment(.trailing)
        }
        .font(.footnote)
    }
}

// MARK: Setup

struct SetupView: View {
    @EnvironmentObject private var glasses: GlassesController
    @EnvironmentObject private var mac: MacLink
    @EnvironmentObject private var camera: GlassesCamera
    @EnvironmentObject private var background: BackgroundAudio
    @State private var showDiagnostics = false

    var body: some View {
        NavigationStack {
            List {
                checklist
                tools
                if let preview = glasses.mockPreview {
                    Section("Simulated glasses display") { MockPreview(view: preview).frame(height: 300) }
                }
                diagnostics
            }
            .navigationTitle("Setup")
        }
    }

    private var checklist: some View {
                Section {
                    step(ok: mac.status != nil, "Mac found", mac.status != nil ? mac.connection : "Start Chess Vision on the Mac, same Wi-Fi")
                    step(ok: glasses.isRegistered, "Registered with Meta AI",
                         glasses.isRegistered ? "Developer Mode on" : glasses.registration,
                         action: glasses.isRegistered ? nil : StepAction("Register") { glasses.register() })
                    step(ok: glasses.displayReady, "Glasses display",
                         glasses.displayReady ? "Meta Ray-Ban Display · ready" : "Put the glasses on, then connect",
                         action: glasses.displayReady ? nil : StepAction("Connect") { glasses.connectDisplay() })
                    step(ok: glasses.inputsState == "active", "Neural Band",
                         glasses.inputsState == "active" ? "Active · pinch to read, swipe for pages" : "Turns on with the display (\(glasses.inputsState))",
                         action: glasses.inputsState == "active" || !glasses.displayReady ? nil
                             : StepAction("Restart") { glasses.restartNeuralBand() })
                    step(ok: camera.permission == "allowed", "Glasses camera",
                         camera.permission == "allowed" ? "Allowed in Meta AI · photos take about 5 s" : "Allowed on your first pinch (Meta AI asks)",
                         action: camera.permission == "allowed" || !glasses.displayReady ? nil : StepAction("Test") { camera.capture() })
                    step(ok: mac.macInfo?.calibration.calibrated == true, "Board calibrated",
                         calibrationDetail,
                         action: mac.macInfo == nil || (mac.macInfo?.calibration.photos ?? 0) >= 3 ? nil : StepAction("Next pinch") { mac.calibrateNextPinch() })
                    step(ok: background.running, "Works in the background",
                         background.running ? "Keeps going when the phone is locked" : "Off: keep Chess Vision open (Settings)")
                    step(ok: !AppInstall.expiresSoon, warn: true, "App install", AppInstall.summary)
                } header: {
                    Text(summary).textCase(nil).font(.subheadline)
                }
    }

    private var tools: some View {
                Section {
                    Button("Show test image on glasses") { glasses.show(TestPattern.image()) }
                        .disabled(!glasses.displayReady)
                    if glasses.displayReady {
                        Button("Disconnect glasses display", role: .destructive) { glasses.disconnect() }
                    }
                    #if DEBUG
                    if !glasses.usingMock {
                        Button("Use simulated glasses") { glasses.useMockGlasses() }
                    }
                    #endif
                    if let error = glasses.lastError {
                        Text(error).font(.footnote).foregroundStyle(Palette.red)
                    }
                }
    }

    private var diagnostics: some View {
                Section {
                    DisclosureGroup("Diagnostics", isExpanded: $showDiagnostics) {
                        LabeledContent("Session", value: glasses.sessionState)
                        LabeledContent("Display", value: glasses.displayState)
                        LabeledContent("Neural Band", value: glasses.inputsState)
                        LabeledContent("Camera", value: camera.state)
                        ForEach(glasses.deviceInfo, id: \.self) { Text($0).font(.caption) }
                        ForEach(camera.timings.prefix(6)) { Text($0.summary).font(.caption.monospacedDigit()) }
                    }
                } footer: {
                    Text("For practice, analysis and games against bots. Using engine help in rated games is cheating.")
                }
    }

    private var calibrationDetail: String {
        guard let c = mac.macInfo?.calibration else { return "Needs the Mac" }
        return c.calibrated ? "Learned from \(c.photos) photo\(c.photos == 1 ? "" : "s") of the starting position"
                            : "Pinch at the starting position, from 3 angles"
    }

    private var summary: String {
        let left = [mac.status != nil, glasses.isRegistered, glasses.displayReady, glasses.inputsState == "active",
                    mac.macInfo?.calibration.calibrated == true].filter { !$0 }.count
        return left == 0 ? "All set. Moves reach your glasses." : "\(left) step\(left == 1 ? "" : "s") left before moves reach your glasses"
    }

    private func step(ok: Bool, warn: Bool = false, _ title: String, _ detail: String,
                      action: StepAction? = nil) -> some View {
        HStack(spacing: 12) {
            Image(systemName: ok ? "checkmark.circle.fill" : warn ? "exclamationmark.circle.fill" : "circle")
                .font(.title3)
                .foregroundStyle(ok ? Palette.green : warn ? Palette.yellow : Palette.secondary)
            VStack(alignment: .leading, spacing: 2) {
                Text(title).font(.body.weight(.semibold))
                Text(detail).font(.caption).foregroundStyle(Palette.secondary)
            }
            Spacer(minLength: 8)
            if let action {
                Button(action.title, action: action.perform)
                    .buttonStyle(.borderedProminent)
                    .controlSize(.small)
            }
        }
        .accessibilityElement(children: .combine)
    }
}

struct StepAction {
    let title: String
    let perform: () -> Void
    init(_ title: String, perform: @escaping () -> Void) {
        self.title = title
        self.perform = perform
    }
}

// MARK: Settings

struct SettingsView: View {
    @EnvironmentObject private var glasses: GlassesController
    @EnvironmentObject private var mac: MacLink
    @EnvironmentObject private var camera: GlassesCamera
    @EnvironmentObject private var background: BackgroundAudio
    @State private var hostField = ""

    var body: some View {
        NavigationStack {
            Form {
                Section {
                    Toggle(isOn: $background.enabled) {
                        VStack(alignment: .leading, spacing: 2) {
                            Text("Keep running in background")
                            Text("Pinches still work with the phone locked (silent audio keeps the app awake)")
                                .font(.caption).foregroundStyle(Palette.secondary)
                        }
                    }
                } header: { Text("Background") }

                Section {
                    gesture("Pinch", "Read the board")
                    gesture("Swipe right", glasses.swapLeftRight ? "Previous move" : "Next move")
                    gesture("Swipe left", glasses.swapLeftRight ? "Next move" : "Previous move")
                    gesture("Swipe down", "Opponent's threat")
                    gesture("Swipe up", "Back")
                    Toggle("Swap left and right", isOn: $glasses.swapLeftRight)
                    Picker("Lens picture", selection: $glasses.lensSize) {
                        Text("Sharp (600)").tag(600)
                        Text("Faster (450)").tag(450)
                        Text("Fastest (300)").tag(300)
                    }
                    if let s = glasses.lastSendSeconds {
                        LabeledContent("Last swipe reached the glasses in", value: String(format: "%.2f s", s))
                    }
                } header: { Text("Neural Band") }

                Section {
                    Picker("Photo size", selection: $camera.resolution) {
                        Text("Small").tag(PhotoResolution.small)
                        Text("Medium").tag(PhotoResolution.medium)
                        Text("Large").tag(PhotoResolution.large)
                        Text("Full").tag(PhotoResolution.full)
                    }
                    Picker("Quality", selection: $camera.quality) {
                        Text("Low").tag(PhotoQuality.low)
                        Text("Medium").tag(PhotoQuality.medium)
                        Text("High").tag(PhotoQuality.high)
                    }
                } header: { Text("Glasses camera") } footer: {
                    Text("Medium and Large are wide crops that cut off the top and bottom of what the glasses see. For a board on a table, use Small (fast, sees more) or Full (the whole view, sharpest, slower).")
                }

                Section {
                    TextField("Found automatically", text: $hostField)
                        .textInputAutocapitalization(.never)
                        .autocorrectionDisabled()
                        .keyboardType(.URL)
                        .onSubmit { mac.setManualHost(hostField) }
                    LabeledContent("Status", value: mac.connection)
                    Button("New game") { mac.newGame() }.disabled(mac.macInfo == nil)
                } header: { Text("Mac") } footer: {
                    Text("Leave the address blank to find the Mac automatically.")
                }

                if glasses.displayReady {
                    Section {
                        Button("Disconnect glasses display", role: .destructive) { glasses.disconnect() }
                    }
                }
            }
            .navigationTitle("Settings")
            .onAppear { hostField = mac.manualHost }
        }
    }

    private func gesture(_ swipe: String, _ does: String) -> some View {
        LabeledContent(swipe, value: does)
    }
}
