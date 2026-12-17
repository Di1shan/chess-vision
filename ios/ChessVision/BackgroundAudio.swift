import AVFoundation

/// Keeps Chess Vision awake with the phone locked, so pinches still reach the Mac.
///
/// iOS suspends apps that aren't on screen. An app that is playing audio is
/// allowed to keep running, so this plays silence (mixed with other audio, so it
/// never interrupts music). Fine for personal use; the App Store wouldn't allow it.
@MainActor
final class BackgroundAudio: ObservableObject {
    @Published private(set) var running = false
    @Published var enabled = UserDefaults.standard.object(forKey: "keepRunningInBackground") as? Bool ?? true {
        didSet {
            UserDefaults.standard.set(enabled, forKey: "keepRunningInBackground")
            enabled ? start() : stop()
        }
    }

    private let engine = AVAudioEngine()
    private let player = AVAudioPlayerNode()
    private var observers: [NSObjectProtocol] = []

    init() {
        engine.attach(player)
        let format = engine.mainMixerNode.outputFormat(forBus: 0)
        engine.connect(player, to: engine.mainMixerNode, format: format)
        // Restart after a phone call or another app took the audio session.
        observers.append(NotificationCenter.default.addObserver(
            forName: AVAudioSession.interruptionNotification, object: nil, queue: .main) { [weak self] note in
            let type = (note.userInfo?[AVAudioSessionInterruptionTypeKey] as? UInt).flatMap(AVAudioSession.InterruptionType.init)
            guard type == .ended else { return }
            Task { @MainActor in
                guard let self, self.enabled else { return }
                self.running = false
                self.start()
            }
        })
    }

    func start() {
        guard enabled, !running else { return }
        do {
            let session = AVAudioSession.sharedInstance()
            try session.setCategory(.playback, options: [.mixWithOthers])
            try session.setActive(true)
            let format = engine.mainMixerNode.outputFormat(forBus: 0)
            guard let silence = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(format.sampleRate)) else { return }
            silence.frameLength = silence.frameCapacity  // buffers start zeroed: one second of silence
            try engine.start()
            player.scheduleBuffer(silence, at: nil, options: .loops)
            player.play()
            running = true
            print("[ChessVision] background audio on")
        } catch {
            print("[ChessVision] background audio failed: \(error)")
            running = false
        }
    }

    func stop() {
        player.stop()
        engine.stop()
        try? AVAudioSession.sharedInstance().setActive(false, options: .notifyOthersOnDeactivation)
        running = false
    }
}

/// When the free 7-day install runs out (read from the app's provisioning profile).
enum AppInstall {
    static var expires: Date? {
        guard let url = Bundle.main.url(forResource: "embedded", withExtension: "mobileprovision"),
              let data = try? Data(contentsOf: url),
              let start = data.range(of: Data("<?xml".utf8)),
              let end = data.range(of: Data("</plist>".utf8), in: start.lowerBound..<data.endIndex),
              let plist = try? PropertyListSerialization.propertyList(
                from: data.subdata(in: start.lowerBound..<end.upperBound), format: nil) as? [String: Any]
        else { return nil }
        return plist["ExpirationDate"] as? Date
    }

    static var summary: String {
        guard let date = expires else { return "Reinstall from Xcode every 7 days (free account)" }
        let days = Calendar.current.dateComponents([.day], from: .now, to: date).day ?? 0
        if days < 0 { return "Expired: reinstall from Xcode" }
        return days == 0 ? "Expires today: reinstall from Xcode" : "Free account: reinstall from Xcode in \(days) day\(days == 1 ? "" : "s")"
    }

    static var expiresSoon: Bool { (expires.map { $0.timeIntervalSinceNow < 2 * 86_400 }) ?? false }
}
