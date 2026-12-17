import Network
import SwiftUI

/// What the Mac server reports at GET /status.
struct ServerStatus: Decodable, Equatable {
    let id: Int
    let status: String
    let message: String
    let san: String
    let score: String
    let description: String
    let fen: String
    let to_move: String
    let has_image: Bool
    let pages: [PageInfo]?
    let page_pick: PagePick?
}

/// The parts of the Mac's /info the phone shows (Setup checklist, pause state).
struct MacInfo: Decodable, Equatable {
    struct Engine: Decodable, Equatable { let state: String }
    struct Settings: Decodable, Equatable { let side: String; let paused: Bool }
    struct Calibration: Decodable, Equatable { let calibrated: Bool; let photos: Int }
    struct Game: Decodable, Equatable { let following: Bool; let moves: [String] }
    let engine: Engine
    let settings: Settings
    let calibration: Calibration
    let game: Game
}

/// A page picked on the Mac, for the glasses to show.
struct PagePick: Decodable, Equatable {
    let key: String
    let id: Int
}

/// The Mac's answer to a glasses photo.
struct PhotoAnswer: Decodable {
    let ok: Bool
    let status: String
    let message: String
    let san: String
    let score: String
}

/// One swipeable picture: a top move ("alt1"...) or the opponent's threat ("threat").
struct PageInfo: Decodable, Equatable {
    let key: String
    let label: String
    let san: String
    let score: String
    let description: String

    var isThreat: Bool { key == "threat" }
}

/// Neural Band / app commands for moving between pages.
enum PageCommand {
    case next, previous, threat, back
}

/// Finds the Chess Vision server on the Mac (Bonjour) and polls it for new suggestions.
@MainActor
final class MacLink: ObservableObject {
    @Published private(set) var serverURL: URL?
    @Published private(set) var connection = "Searching for your Mac..."
    @Published private(set) var status: ServerStatus?
    @Published private(set) var macInfo: MacInfo?
    private var polls = 0
    @Published private(set) var image: UIImage?
    /// Pages for the current position, in server order, and the one being shown.
    @Published private(set) var pages: [PageInfo] = []
    @Published private(set) var currentKey: String?
    private var pageImages: [String: UIImage] = [:]
    private var lastAlternative = "alt1"  // where "back" returns to from the threat page
    @AppStorage("manualHost") var manualHost = ""

    var onNewSuggestion: ((UIImage) -> Void)?
    /// The phone's state for the Mac app (glasses display, Neural Band, camera), sent with each poll.
    var report: (() -> [String: String])?
    private var lastPagePick: Int?
    var onNothingToShow: (() -> Void)?

    private var browser: NWBrowser?
    private var discoveredURL: URL?
    private var lastID: Int?
    private var lastStatus: String?
    private let session: URLSession = {
        let config = URLSessionConfiguration.ephemeral
        config.timeoutIntervalForRequest = 3
        return URLSession(configuration: config)
    }()

    func start() {
        browse()
        Task { await pollForever() }
    }

    /// Typed address such as "192.168.1.20:8765" or "my-mac.local:8765"; empty = use Bonjour.
    func setManualHost(_ host: String) {
        manualHost = host.trimmingCharacters(in: .whitespaces)
        lastID = nil
        updateServerURL()
    }

    private func updateServerURL() {
        if !manualHost.isEmpty {
            let text = manualHost.contains(":") ? manualHost : manualHost + ":8765"
            serverURL = URL(string: "http://\(text)")
        } else {
            serverURL = discoveredURL
        }
    }

    private func browse() {
        let params = NWParameters()
        params.includePeerToPeer = true
        let browser = NWBrowser(for: .bonjourWithTXTRecord(type: "_chessvision._tcp", domain: nil), using: params)
        browser.browseResultsChangedHandler = { [weak self] results, _ in
            var found: URL?
            for result in results {
                if case let .bonjour(txt) = result.metadata, let host = txt["host"], let port = txt["port"] {
                    found = URL(string: "http://\(host):\(port)")
                    break
                }
            }
            Task { @MainActor in
                self?.discoveredURL = found
                self?.updateServerURL()
            }
        }
        browser.stateUpdateHandler = { [weak self] state in
            if case let .failed(error) = state {
                Task { @MainActor in self?.connection = "Search failed: \(error.localizedDescription)" }
            }
        }
        browser.start(queue: .main)
        self.browser = browser
    }

    private func pollForever() async {
        while !Task.isCancelled {
            await pollOnce()
            try? await Task.sleep(for: .seconds(1))
        }
    }

    private func pollOnce() async {
        guard let base = serverURL else {
            connection = manualHost.isEmpty ? "Searching for your Mac..." : "Bad address: \(manualHost)"
            return
        }
        do {
            var url = base.appendingPathComponent("status")
            var items = (report?() ?? [:]).map { URLQueryItem(name: $0.key, value: $0.value) }
            if let key = currentKey, !key.isEmpty { items.append(URLQueryItem(name: "page", value: key)) }
            if !items.isEmpty { url.append(queryItems: items) }
            let (data, _) = try await session.data(from: url)
            let new = try JSONDecoder().decode(ServerStatus.self, from: data)
            followPagePick(new.page_pick)
            polls += 1
            if polls % 3 == 1 || macInfo == nil { await loadInfo(from: base) }
            connection = "Connected to \(base.host() ?? "Mac")"
            status = new
            guard new.id != lastID else { return }
            lastID = new.id
            if new.has_image {
                try await loadPages(new, from: base)
            } else if new.status != lastStatus || !pages.isEmpty {
                pages = []
                pageImages = [:]
                currentKey = nil
                image = nil
                onNothingToShow?()
            }
            lastStatus = new.status
        } catch {
            connection = "Can't reach \(base.host() ?? "Mac"): \(error.localizedDescription)"
        }
    }

    private func loadInfo(from base: URL) async {
        guard let (data, _) = try? await session.data(from: base.appendingPathComponent("info")),
              let info = try? JSONDecoder().decode(MacInfo.self, from: data) else { return }
        if info != macInfo { macInfo = info }
    }

    private func post(_ path: String, _ body: [String: Any] = [:]) {
        guard let base = serverURL else { return }
        var request = URLRequest(url: base.appendingPathComponent(path))
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.httpBody = try? JSONSerialization.data(withJSONObject: body)
        Task {
            _ = try? await session.data(for: request)
            await loadInfo(from: base)
        }
    }

    /// Pause on the Mac: pinches are ignored until resumed.
    func setPaused(_ paused: Bool) { post("settings", ["paused": paused]) }
    func newGame() { post("new-game") }
    func calibrateNextPinch() { post("calibrate/next") }

    /// A page clicked in the Mac app: show it on the glasses (ignore picks from before this app started).
    private func followPagePick(_ pick: PagePick?) {
        guard let pick else { return }
        defer { lastPagePick = pick.id }
        guard let last = lastPagePick, pick.id != last, let img = pageImages[pick.key], pick.key != currentKey else { return }
        select(pick.key, image: img)
    }

    /// Fetch every page for a new position (best move first, so it shows at once),
    /// then start on the best move.
    private func loadPages(_ status: ServerStatus, from base: URL) async throws {
        let infos = status.pages ?? []
        var images: [String: UIImage] = [:]
        // Older servers have no pages: just the single best-move picture.
        let keys = infos.isEmpty ? [""] : infos.map(\.key)
        for key in keys {
            var url = base.appendingPathComponent("board.png")
            if !key.isEmpty { url.append(queryItems: [URLQueryItem(name: "page", value: key)]) }
            let (png, response) = try await session.data(from: url)
            if (response as? HTTPURLResponse)?.statusCode == 200, let img = UIImage(data: png) {
                images[key] = img
            }
            if key == keys.first, let first = images[key] {
                // Show the best move right away; the rest arrive in the background.
                pages = infos
                pageImages = images
                lastAlternative = key
                select(key, image: first)
            }
        }
        pageImages = images
    }

    private func select(_ key: String, image img: UIImage) {
        currentKey = key
        image = img
        if !key.isEmpty, key != "threat" { lastAlternative = key }
        onNewSuggestion?(img)
    }

    /// Move between pages: next/previous cycle through the top moves,
    /// threat shows the opponent's threat, back returns to the last move shown.
    func handle(_ command: PageCommand) {
        let moves = pages.filter { !$0.isThreat }.map(\.key)
        guard let current = currentKey, !moves.isEmpty else { return }
        var target: String?
        switch command {
        case .next, .previous:
            if current == "threat" {
                target = lastAlternative
            } else if let i = moves.firstIndex(of: current) {
                let step = command == .next ? 1 : moves.count - 1
                target = moves[(i + step) % moves.count]
            }
        case .threat:
            target = pages.contains(where: \.isThreat) ? "threat" : nil
        case .back:
            target = current == "threat" ? lastAlternative : moves.first
        }
        guard let key = target, key != current, let img = pageImages[key] else { return }
        select(key, image: img)
    }

    var currentPage: PageInfo? { pages.first { $0.key == currentKey } }

    /// Last result of sending a glasses photo to the Mac.
    @Published private(set) var photoUpload: String?

    /// Send a glasses photo to the Mac, which reads the board from it. `done` gets the Mac's answer
    /// (nil if it couldn't be sent). A new suggestion also arrives through the normal polling.
    func uploadPhoto(_ data: Data, seconds: Double? = nil, timing: String? = nil,
                     done: @escaping (PhotoAnswer?) -> Void = { _ in }) {
        guard let base = serverURL else { photoUpload = "Not sent: no Mac connected"; done(nil); return }
        var request = URLRequest(url: base.appendingPathComponent("photo"))
        request.httpMethod = "POST"
        request.setValue("application/octet-stream", forHTTPHeaderField: "Content-Type")
        if let seconds { request.setValue(String(format: "%.2f", seconds), forHTTPHeaderField: "X-Photo-Seconds") }
        if let timing { request.setValue(timing, forHTTPHeaderField: "X-Photo-Timing") }
        request.timeoutInterval = 30  // reading + Stockfish + drawing the pages
        photoUpload = "Sending to Mac…"
        Task {
            do {
                let (body, response) = try await URLSession.shared.upload(for: request, from: data)
                guard (response as? HTTPURLResponse)?.statusCode == 200,
                      let answer = try? JSONDecoder().decode(PhotoAnswer.self, from: body) else {
                    photoUpload = "Mac refused the photo"
                    done(nil)
                    return
                }
                photoUpload = answer.ok ? "Mac: \(answer.san.isEmpty ? answer.status : answer.san) \(answer.message)"
                                        : "Mac couldn't read it: \(answer.message)"
                if answer.ok, answer.status == "suggestion" {
                    lastID = nil  // show the move even if it's the same position as before
                    await pollOnce()
                }
                done(answer)
            } catch {
                photoUpload = "Not sent: \(error.localizedDescription)"
                done(nil)
            }
        }
    }
}
