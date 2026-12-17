import MWDATCamera
import MWDATCore
import SwiftUI

/// Stage A test: take a still photo with the glasses camera (pinch on the
/// Neural Band, or the button in the app) and time how long it takes to arrive.
/// Uses standalone photo capture, which Meta's docs list without Apple's
/// paid-only Hotspot capability (video streaming needs it).
@MainActor
final class GlassesCamera: ObservableObject {
    @Published private(set) var permission = "unknown"
    @Published private(set) var state = "not started"
    @Published private(set) var busy = false
    @Published private(set) var progress: Double?
    @Published private(set) var lastPhoto: UIImage?
    @Published private(set) var lastInfo: String?
    @Published private(set) var lastError: String?
    /// One line per photo, newest first: where the time went.
    @Published private(set) var timings: [PhotoTiming] = []
    // Small size, Medium quality by default: the glasses take a Small photo in about 6 s;
    // Medium took them 12-30 s (measured 17 Dec). The ".v3" keys reset earlier choices once
    // to these; pick another in Settings and it's kept.
    @Published var resolution: PhotoResolution =
        PhotoResolution(rawValue: UserDefaults.standard.string(forKey: "photoResolution.v3") ?? "") ?? .small {
        didSet { UserDefaults.standard.set(resolution.rawValue, forKey: "photoResolution.v3") }
    }
    @Published var quality: PhotoQuality =
        PhotoQuality(rawValue: UserDefaults.standard.string(forKey: "photoQuality.v3") ?? "") ?? .medium {
        didSet { UserDefaults.standard.set(quality.rawValue, forKey: "photoQuality.v3") }
    }

    /// Called with each photo's bytes (the Mac saves them).
    var onPhoto: ((Data) -> Void)?
    /// Short status for the lens: title and a detail line ("Taking photo…", "Photo in 3.2 s").
    var onLensMessage: ((String, String) -> Void)?
    /// The photo attempt is over (success or failure): the lens can go back to the move.
    var onLensDone: (() -> Void)?

    private var session: DeviceSession?
    private var camera: Camera?
    private let tokens = ListenerTokenBag()
    private var pinchedAt: Date?       // pinch or button
    private var requestedAt: Date?     // camera ready, capture requested
    private var firstByteAt: Date?     // first part of the photo arrived on the phone
    private var timeoutTask: Task<Void, Never>?
    private var photoState: PhotoState = .stopped  // Photo has no state property: track it from its publisher

    func attach(_ session: DeviceSession) {
        self.session = session
        camera = nil
        state = "ready to start"
    }

    func detach() {
        camera?.stop()
        camera = nil
        photoState = .stopped
        session = nil
        busy = false
        state = "not started"
        Task { await tokens.cancelAll() }
    }

    func capture() {
        guard !busy else { return }
        lastError = nil
        busy = true
        pinchedAt = Date()
        requestedAt = nil
        firstByteAt = nil
        onLensMessage?("Taking photo…", "Hold still · keep looking at the board")
        Task {
            do {
                try await ensurePermission()
                let photo = try await startPhoto()
                requestedAt = Date()
                progress = 0
                state = "taking photo"
                print("[ChessVision] photo requested (\(resolution.rawValue), \(quality.rawValue))")
                photo.capturePhoto(resolution: resolution, quality: quality)
                // Meta: 30 s of silence fails a capture. Give up a little after that.
                timeoutTask?.cancel()
                timeoutTask = Task { [weak self] in
                    try? await Task.sleep(for: .seconds(35))
                    guard let self, !Task.isCancelled, self.busy else { return }
                    self.fail("No photo after 35 seconds")
                }
            } catch {
                fail(error.localizedDescription)
            }
        }
    }

    private func ensurePermission() async throws {
        var status = try await Wearables.shared.checkPermissionStatus(.camera)
        if status != .granted {
            permission = "asking in Meta AI…"
            status = try await Wearables.shared.requestPermission(.camera)
        }
        permission = status == .granted ? "allowed" : "denied"
        guard status == .granted else { throw CameraTestError.permissionDenied }
    }

    private func startPhoto() async throws -> Photo {
        guard let session else { throw CameraTestError.noSession }
        if camera == nil {
            guard let cam = try session.addCamera() else { throw CameraTestError.noCamera }
            camera = cam
            let photo = cam.photo
            photo.statePublisher.listen { [weak self] s in
                Task { @MainActor in
                    self?.photoState = s
                    self?.state = "\(s)"
                }
            }.store(in: tokens)
            photo.transferProgressPublisher.listen { [weak self] p in
                Task { @MainActor in
                    guard let self else { return }
                    if self.firstByteAt == nil, p.bytesReceived > 0 {
                        self.firstByteAt = Date()
                        self.onLensMessage?("Receiving photo…", "")
                    }
                    self.progress = p.fraction
                }
            }.store(in: tokens)
            photo.errorPublisher.listen { [weak self] e in
                Task { @MainActor in self?.fail(e.description) }
            }.store(in: tokens)
            photo.photoDataPublisher.listen { [weak self] data in
                Task { @MainActor in self?.received(data) }
            }.store(in: tokens)
        }
        let photo = camera!.photo
        if photoState != .started {
            photo.start()
            for _ in 0..<100 where photoState != .started {
                try await Task.sleep(for: .milliseconds(100))
            }
            guard photoState == .started else { throw CameraTestError.startTimeout }
        }
        return photo
    }

    private func received(_ data: PhotoCaptureData) {
        guard busy else { return }
        timeoutTask?.cancel()
        progress = nil
        state = "photo received"
        let now = Date()
        let timing = PhotoTiming(
            settings: "\(resolution.rawValue)/\(quality.rawValue)",
            kilobytes: data.imageData.count / 1024,
            start: span(pinchedAt, requestedAt),
            camera: span(requestedAt, firstByteAt),
            transfer: span(firstByteAt, now),
            total: span(pinchedAt, now) ?? 0)
        timings.insert(timing, at: 0)
        let image = UIImage(data: data.imageData)
        lastPhoto = image
        let size = image.map { "\(Int($0.size.width * $0.scale))×\(Int($0.size.height * $0.scale))" } ?? "unreadable image"
        lastInfo = "\(size) · \(timing.summary)"
        print("[ChessVision] photo received: \(lastInfo ?? "")")
        onLensMessage?("Reading board…", String(format: "Photo took %.1f s", timing.total))
        busy = false  // after the message: the lens goes straight to it, not to a stale one
        onPhoto?(data.imageData)  // the Mac's answer decides what the lens shows next
    }

    private func fail(_ message: String) {
        timeoutTask?.cancel()
        progress = nil
        lastError = message
        print("[ChessVision] photo failed: \(message)")
        onLensMessage?("Photo failed", message)
        busy = false
        onLensDone?()
    }
}

private func span(_ from: Date?, _ to: Date?) -> Double? {
    guard let from, let to else { return nil }
    return to.timeIntervalSince(from)
}

/// Where the time went for one photo.
struct PhotoTiming: Identifiable {
    let id = UUID()
    let settings: String
    let kilobytes: Int
    let start: Double?     // permission check + camera start
    let camera: Double?    // glasses taking and preparing the photo
    let transfer: Double?  // photo travelling to the phone
    let total: Double

    var summary: String {
        func f(_ v: Double?) -> String { v.map { String(format: "%.1f", $0) } ?? "?" }
        return "\(settings) · \(kilobytes) KB · total \(f(total)) s (start \(f(start)), camera \(f(camera)), transfer \(f(transfer)))"
    }

    /// For the Mac's log: "settings=medium/medium;kb=41;start=0.4;camera=2.1;transfer=3.0;total=5.5".
    var header: String {
        func f(_ v: Double?) -> String { v.map { String(format: "%.2f", $0) } ?? "" }
        return "settings=\(settings);kb=\(kilobytes);start=\(f(start));camera=\(f(camera));transfer=\(f(transfer));total=\(f(total))"
    }
}

enum CameraTestError: LocalizedError {
    case permissionDenied, noSession, noCamera, startTimeout

    var errorDescription: String? {
        switch self {
        case .permissionDenied: return "Camera permission not given in Meta AI."
        case .noSession: return "Connect the glasses display first."
        case .noCamera: return "The glasses session has no camera."
        case .startTimeout: return "The glasses camera didn't start within 10 seconds."
        }
    }
}
