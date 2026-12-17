import MWDATCore
import MWDATDisplay
import MWDATInputs
import SwiftUI
#if DEBUG
import MWDATMockDevice
#endif

/// Talks to the Meta glasses: registration with the Meta AI app, a device
/// session, and the display that shows each mini-board.
@MainActor
final class GlassesController: ObservableObject {
    @Published private(set) var registration = "unknown"
    @Published private(set) var isRegistered = false
    @Published private(set) var deviceCount = 0
    /// One line per known device: name, type, link state, display support.
    @Published private(set) var deviceInfo: [String] = []
    @Published private(set) var sessionState = "not started"
    @Published private(set) var displayState = "not started"
    @Published private(set) var displayReady = false
    @Published private(set) var lastError: String?
    @Published private(set) var lastSentAt: Date?
    @Published private(set) var mockPreview: UIView?
    @Published private(set) var usingMock = false
    /// Neural Band / touchpad input: state, and the last gesture seen.
    @Published private(set) var inputsState = "not started"
    @Published private(set) var lastGesture: String?
    /// The picture last sent to the lens (the Live screen shows the same).
    @Published private(set) var lensImage: UIImage?
    /// How long the last picture took to reach the glasses (reported to the Mac's log).
    @Published private(set) var lastSendSeconds: Double?
    /// Side of the picture sent to the lens, in pixels: smaller reaches the glasses sooner.
    @Published var lensSize = UserDefaults.standard.object(forKey: "lensSize") as? Int ?? 600 {
        didSet { UserDefaults.standard.set(lensSize, forKey: "lensSize") }
    }
    var lensReport: String {
        guard let s = lastSendSeconds else { return "" }
        return String(format: "%dpx sent in %.2f s", lensSize, s)
    }
    /// Some wearers' settings invert horizontal swipes.
    @Published var swapLeftRight = UserDefaults.standard.bool(forKey: "swapLeftRight") {
        didSet { UserDefaults.standard.set(swapLeftRight, forKey: "swapLeftRight") }
    }

    /// Called on the main actor for each swipe the wearer makes.
    var onCommand: ((PageCommand) -> Void)?
    /// A Neural Band pinch (select): takes a photo.
    var onPinch: (() -> Void)?
    /// The glasses session started or ended (the camera test attaches to it).
    var onSessionReady: ((DeviceSession?) -> Void)?

    private var session: DeviceSession?
    private var display: Display?
    private var inputs: Inputs?
    private var inputsWereStarting = false  // this band session got as far as activating
    private let tokens = ListenerTokenBag()
    private var pendingImage: UIImage?
    private var sending = false
    /// The last picture sent (PNG): the same picture again isn't re-sent.
    private var lastSentPNG: Data?
    private var inputsAttempts = 0

    // MARK: Registration

    func startObserving() {
        Task { [weak self] in
            for await state in Wearables.shared.registrationStateStream() {
                self?.registration = state.description
                self?.isRegistered = state == .registered
            }
        }
        Task { [weak self] in
            for await devices in Wearables.shared.devicesStream() {
                self?.deviceCount = devices.count
                self?.refreshDeviceInfo()
            }
        }
        // Link state changes don't always change the device list, so refresh now and then.
        Task { [weak self] in
            while !Task.isCancelled {
                try? await Task.sleep(for: .seconds(2))
                self?.refreshDeviceInfo()
            }
        }
    }

    private func refreshDeviceInfo() {
        let lines = Wearables.shared.devices.map { id -> String in
            guard let d = Wearables.shared.deviceForIdentifier(id) else { return "\(id): details unavailable" }
            return "\(d.nameOrId()) · \(d.deviceType().rawValue) · link \(d.linkState) · display \(d.supportsDisplay() ? "yes" : "no") · \(d.compatibility())"
        }
        if lines != deviceInfo {
            deviceInfo = lines
            log("devices: \(lines.isEmpty ? "none" : lines.joined(separator: " | "))")
        }
    }

    private func log(_ message: String) {
        print("[ChessVision] \(message)")
    }

    func register() {
        lastError = nil
        Task {
            do {
                try await Wearables.shared.startRegistration()
            } catch {
                lastError = "Registration: \(error.localizedDescription)"
            }
        }
    }

    func unregister() {
        Task {
            do {
                try await Wearables.shared.startUnregistration()
            } catch {
                lastError = "Unregistration: \(error.localizedDescription)"
            }
        }
    }

    func handleCallback(_ url: URL) {
        Task {
            do {
                _ = try await Wearables.shared.handleUrl(url)
            } catch {
                lastError = "Meta AI callback: \(error.localizedDescription)"
            }
        }
    }

    // MARK: Display

    func connectDisplay() {
        guard session == nil else { return }
        lastError = nil
        Task { await openDisplay() }
    }

    private func openDisplay() async {
        do {
            let selector = AutoDeviceSelector(wearables: Wearables.shared, filter: { $0.supportsDisplay() })
            // The selector only picks a device once it is connected and display-capable:
            // give freshly paired or waking glasses up to 10 seconds.
            sessionState = "waiting for glasses"
            for i in 0..<100 where selector.activeDevice == nil {
                if i % 10 == 0 { refreshDeviceInfo(); log("waiting for a display-capable device (\(i / 10)s)") }
                try await Task.sleep(for: .milliseconds(100))
            }
            guard let chosen = selector.activeDevice else {
                refreshDeviceInfo()
                throw GlassesError.noDisplayDevice(deviceInfo)
            }
            log("selected device \(chosen)")
            let session = try Wearables.shared.createSession(deviceSelector: selector)
            self.session = session
            session.errorPublisher.listen { [weak self] error in
                Task { @MainActor in self?.lastError = "Session: \(error.localizedDescription)" }
            }.store(in: tokens)

            let states = session.stateStream()
            try session.start()
            for await state in states {
                sessionState = state.description
                log("session \(state.description)")
                if state == .started { break }
                if state == .stopped { throw GlassesError.sessionStopped }
            }

            let display = try session.addDisplay()
            self.display = display
            display.statePublisher.listen { [weak self] state in
                Task { @MainActor in self?.updateDisplayState(state) }
            }.store(in: tokens)
            display.start()
            for _ in 0..<100 where display.state != .started {
                try await Task.sleep(for: .milliseconds(100))
            }
            updateDisplayState(display.state)
            guard display.state == .started else { throw GlassesError.displayTimeout }
            if let image = pendingImage { show(image) }
            inputsAttempts = 0
            startInputs(session)
            onSessionReady?(session)
        } catch {
            lastError = "Connect: \(error.localizedDescription)"
            log("connect failed: \(error)")
            disconnect()
        }
    }

    private func updateDisplayState(_ state: DisplayState) {
        log("display \(state)")
        switch state {
        case .starting: displayState = "starting"
        case .started: displayState = "ready"
        case .stopping: displayState = "stopping"
        case .stopped: displayState = "stopped"
        @unknown default: displayState = "unknown"
        }
        displayReady = state == .started
        if !displayReady { lastSentPNG = nil }  // a restarted display shows nothing yet
    }

    // MARK: Neural Band

    /// Listen for swipes from the Neural Band (and the glasses' touchpad):
    /// left/right = other top moves, down = opponent's threat, up = back.
    /// The band's own "back" gesture is left to the glasses, so you can always exit.
    private func startInputs(_ session: DeviceSession) {
        do {
            let config = InputsConfiguration(sources: [.neuralBand, .captouch], consumeBack: false)
            guard let inputs = try session.addInputs(configuration: config) else {
                inputsState = "not supported by these glasses"
                return
            }
            self.inputs = inputs
            inputsWereStarting = false
            inputs.statePublisher.listen { [weak self] state in
                Task { @MainActor in
                    guard let self else { return }
                    self.inputsState = state.description
                    self.log("inputs \(state)")
                    if state == .active { self.inputsAttempts = 0 }
                    if state == .activating || state == .active { self.inputsWereStarting = true }
                    // The band can fall back to inactive without reporting an error (e.g. after the
                    // glasses reconnect): pinches then go nowhere. Start it again.
                    if state == .inactive, self.inputsWereStarting, self.inputs === inputs {
                        self.inputsWereStarting = false
                        self.restartInputsSoon(session)
                    }
                }
            }.store(in: tokens)
            inputs.errorPublisher.listen { [weak self] error in
                Task { @MainActor in self?.inputsFailed(error, session: session) }
            }.store(in: tokens)
            inputsState = inputs.state.description
            Task { [weak self] in
                for await event in inputs.events {
                    self?.handleInput(event)
                }
            }
        } catch {
            inputsState = "failed"
            lastError = "Neural Band: \(error.localizedDescription)"
            log("inputs failed: \(error)")
        }
    }

    /// The glasses must confirm activation within 10 s; if they don't, try again a few times.
    private func inputsFailed(_ error: InputsError, session: DeviceSession) {
        log("inputs error \(error)")
        inputsAttempts += 1
        inputsState = "error: \(error.description)"
        guard error == .activationTimeout || error == .activationFailed, inputsAttempts < 3,
              self.session === session else { return }
        inputsState = "retrying (\(error.description))"
        Task {
            try? await Task.sleep(for: .seconds(2))
            guard self.session === session else { return }
            try? session.removeInputs()
            self.inputs = nil
            self.startInputs(session)
        }
    }

    /// Start the Neural Band again (a few tries, a little apart), if this session is still the live one.
    private func restartInputsSoon(_ session: DeviceSession) {
        guard inputsAttempts < 5, self.session === session, displayReady else { return }
        inputsAttempts += 1
        inputsState = "restarting"
        log("inputs inactive: restarting (try \(inputsAttempts))")
        Task {
            try? await Task.sleep(for: .seconds(2))
            guard self.session === session else { return }
            try? session.removeInputs()
            self.inputs = nil
            self.startInputs(session)
        }
    }

    /// The "Restart" button on the Neural Band step.
    func restartNeuralBand() {
        guard let session else { return }
        inputsAttempts = 0
        restartInputsSoon(session)
    }

    private func handleInput(_ event: InputEvent) {
        if case let .select(source, _) = event {
            lastGesture = "pinch (\(source == .neuralBand ? "Neural Band" : "touchpad")) → photo"
            log(lastGesture ?? "")
            onPinch?()
            return
        }
        guard case let .nav(direction, source, _) = event else { return }
        let command: PageCommand
        switch direction {
        case .right: command = swapLeftRight ? .previous : .next
        case .left: command = swapLeftRight ? .next : .previous
        case .down: command = .threat
        case .up: command = .back
        @unknown default: return
        }
        lastGesture = "swipe \(direction) (\(source == .neuralBand ? "Neural Band" : "touchpad"))"
        log(lastGesture ?? "")
        onCommand?(command)
    }

    func disconnect() {
        onSessionReady?(nil)
        try? session?.removeInputs()
        inputs = nil
        inputsState = "not started"
        display?.stop()
        session?.stop()
        display = nil
        session = nil
        displayReady = false
        displayState = "not started"
        sessionState = "not started"
        Task { await tokens.cancelAll() }
    }

    /// Show an image on the glasses. If a send is in flight, only the newest
    /// image is kept, so the glasses never lag behind with stale moves.
    func show(_ image: UIImage) {
        lensImage = image
        pendingImage = image
        guard displayReady, !sending, let display else { return }
        sending = true
        Task {
            while let next = pendingImage {
                pendingImage = nil
                let scaled = Self.scaled(next, to: lensSize)
                let png = scaled.pngData()
                if let png, png == lastSentPNG { continue }  // already on the lens
                do {
                    let started = Date()
                    try await display.send(lensView(scaled))
                    lastSentPNG = png
                    let finished = Date()
                    lastSentAt = finished
                    lastSendSeconds = finished.timeIntervalSince(started)
                } catch {
                    lastError = "Display: \(error.localizedDescription)"
                }
            }
            sending = false
        }
    }

    /// The picture at `side` pixels (the lens shows it at the same size either way).
    static func scaled(_ image: UIImage, to side: Int) -> UIImage {
        let current = max(image.size.width * image.scale, image.size.height * image.scale)
        guard CGFloat(side) < current - 1 else { return image }
        let format = UIGraphicsImageRendererFormat()
        format.scale = 1
        format.opaque = true
        let size = CGSize(width: side, height: side)
        return UIGraphicsImageRenderer(size: size, format: format).image { _ in
            image.draw(in: CGRect(origin: .zero, size: size))
        }
    }

    /// The mini-board, filling the display. Page switching is done with Neural Band swipes.
    private func lensView(_ image: UIImage) -> FlexBox {
        FlexBox(alignment: .center, crossAlignment: .center) {
            Image(image: image, sizePreset: .fill)
        }
    }

    func clear() {
        lensImage = nil
        pendingImage = nil
        lastSentPNG = nil
        guard displayReady, let display else { return }
        Task {
            do { try await display.clearDisplay() } catch { lastError = "Clear: \(error.localizedDescription)" }
        }
    }

    // MARK: Simulated glasses (debug builds only)

    #if DEBUG
    /// Pairs simulated Meta Ray-Ban Display glasses, so the whole flow can be
    /// tried in the iOS Simulator without real glasses.
    func useMockGlasses() {
        do {
            let kit = MockDeviceKit.shared
            kit.enable(config: MockDeviceKitConfig(initiallyRegistered: true, initialPermissionsGranted: true))
            let glasses = try kit.pairGlasses(model: .metaRayBanDisplay)
            glasses.powerOn()
            glasses.unfold()
            glasses.don()
            mockPreview = glasses.services.display.createPreviewView()
            usingMock = true
            log("paired simulated Meta Ray-Ban Display glasses \(glasses.deviceIdentifier)")
        } catch {
            lastError = "Mock glasses: \(error.localizedDescription)"
        }
    }
    #endif
}

enum GlassesError: LocalizedError {
    case sessionStopped, displayTimeout
    case noDisplayDevice([String])

    var errorDescription: String? {
        switch self {
        case let .noDisplayDevice(devices):
            let list = devices.isEmpty ? "no glasses known to the toolkit" : devices.joined(separator: "; ")
            return "No connected glasses with a display after 10 seconds (\(list))."
        case .sessionStopped: return "The glasses session stopped. Are the glasses on and connected in Meta AI?"
        case .displayTimeout: return "The glasses display didn't start within 10 seconds."
        }
    }
}
