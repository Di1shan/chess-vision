import AppKit
import Combine
import SwiftUI

// MARK: What the server sends

struct PageInfo: Decodable, Equatable, Identifiable {
    let key: String
    let label: String
    let san: String
    let score: String
    let description: String
    var id: String { key }
    var isThreat: Bool { key == "threat" }
    var isBook: Bool { key.hasPrefix("book") }
}

struct PagePick: Decodable, Equatable {
    let key: String
    let id: Int
}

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
}

struct EngineInfo: Decodable, Equatable {
    struct Search: Decodable, Equatable { let seconds: Double? }
    let state: String
    let error: String
    let name: String
    let last_search: Search?
}

struct SettingsInfo: Decodable, Equatable {
    let side: String
    /// With Auto: the side decided for this game ("white"/"black"), and whether it's decided yet.
    let playing: String?
    let side_decided: Bool?
    let think_time: Double
    let threat: Bool
    let paused: Bool
}

struct CalibrationInfo: Decodable, Equatable {
    let name: String
    let calibrated: Bool
    let photos: Int
    let next_pinch_calibrates: Bool
    /// Physical-board calibration photos, and what the next pinch calibrates ("screen"/"board").
    let board_photos: Int?
    let next_kind: String?
    let learned: Int?
    let reader: String?
}

struct PhotoInfo: Decodable, Equatable {
    let id: Int?
    let at: Double?
    let kb: Int?
    let width: Int?
    let height: Int?
    let read_seconds: Double?
    let photo_seconds: Double?
    let ok: Bool?
    let status: String?
    let message: String?
    let board_found: Bool?
    let unsure: [String]?
    let filled: [String]?
    let corrected: [String]?
    let calibration: Bool?
}

/// A physical game being picked up halfway: the position read so far, waiting for a
/// second agreeing pinch or a confirmation here.
struct PickupInfo: Decodable, Equatable {
    let active: Bool
    let board_fen: String?
    let white_at_bottom: Bool?
    let unsure: [String]?
    let pinches: Int?
    let turn: String?
}

struct EvalPoint: Decodable, Equatable, Identifiable {
    let ply: Int
    let eval: Double
    let after: String
    let followed: Bool?
    var id: Int { ply }
}

struct GameInfo: Decodable, Equatable {
    let following: Bool
    let moves: [String]
    let evals: [EvalPoint]?
    let to_move: String
    let fen: String
}

struct LogLine: Decodable, Equatable, Identifiable {
    let t: Double
    let message: String
    var id: String { "\(t)-\(message)" }
}

struct PhoneInfo: Decodable, Equatable {
    let display: String?
    let band: String?
    let gesture: String?
    let camera: String?
    let page: String?
    let seconds_ago: Double?
    let connected: Bool
}

struct OpeningsInfo: Decodable, Equatable {
    struct Choice: Decodable, Equatable, Identifiable {
        let name: String
        let on: Bool
        var id: String { name }
    }
    let enabled: Bool
    let white: [Choice]
    let black: [Choice]
    let this_game: [String]
    let in_book: Bool
}

/// Training the physical-board reader (see chess_vision/training.py).
struct TrainingInfo: Decodable, Equatable {
    struct Last: Decodable, Equatable {
        let ok: Bool?
        let n: Int?
        let pieces: Int?
        let right: Int?
        let misreads: [String]?
        let message: String?
    }
    struct Result: Decodable, Equatable {
        let at: Double?
        let photos: Int?
        let tested_on: Int?
        let out_of: Int?
        let old_right: Int?
        let new_right: Int?
        let old_colours: Int?
        let new_colours: Int?
        let game_photos: Int?
        let used: Bool?
        let seconds: Double?
        let error: String?
    }
    let active: Bool
    let side: String
    let n: Int
    let goal: Int
    let train_after: Int
    let fen: String
    let emptied: [String]
    let filled: [String]
    let done: Int
    let white: Int
    let black: Int
    let last: Last?
    let model: Result?
    let running: Bool?
    /// Photos labelled by games followed from the start (or confirmed here).
    let game_photos: Int?
    let per_side: Int?
    /// The last arrangement moved you to Black's side.
    let switched: Bool?
}

struct ServerInfo: Decodable, Equatable {
    let engine: EngineInfo
    let settings: SettingsInfo
    let calibration: CalibrationInfo
    let photo: PhotoInfo
    let game: GameInfo
    let log: [LogLine]
    let phone: PhoneInfo
    let openings: OpeningsInfo?
    let training: TrainingInfo?
    let pickup: PickupInfo?
}

// MARK: The app's state

/// Polls the server every second and sends the app's controls to it.
@MainActor
final class Model: ObservableObject {
    static let shared = Model()
    @Published private(set) var status: ServerStatus?
    @Published private(set) var info: ServerInfo?
    @Published private(set) var pageImages: [String: NSImage] = [:]
    @Published private(set) var photo: NSImage?
    @Published private(set) var reachable = false
    /// The page shown in the lens copy: the one the iPhone reports, else the one picked here.
    @Published var selectedPage = "alt1"
    @AppStorage("side.v2") var savedSide = "auto"

    let server = ServerProcess()
    private var lastStatusID: Int?
    private var lastPhotoID: Int?
    private let session: URLSession = {
        let c = URLSessionConfiguration.ephemeral
        c.timeoutIntervalForRequest = 3
        return URLSession(configuration: c)
    }()
    private var base: URL { URL(string: "http://127.0.0.1:\(server.port)")! }
    private var started = false
    private var cancellables: Set<AnyCancellable> = []

    private init() {
        // Redraw when the server process changes state (starting, failed…).
        server.objectWillChange.sink { [weak self] in self?.objectWillChange.send() }.store(in: &cancellables)
    }

    /// Start the server and keep polling it (called by both the window and the menu bar; runs once).
    func start() {
        guard !started else { return }
        started = true
        Task {
            await server.start(side: savedSide)
            while !Task.isCancelled {
                await poll()
                try? await Task.sleep(for: .seconds(1))
            }
        }
    }

    // MARK: Polling

    private func poll() async {
        do {
            let (s, _) = try await session.data(from: base.appendingPathComponent("status"))
            let newStatus = try JSONDecoder().decode(ServerStatus.self, from: s)
            let (i, _) = try await session.data(from: base.appendingPathComponent("info"))
            let newInfo = try JSONDecoder().decode(ServerInfo.self, from: i)
            reachable = true
            if newStatus.id != lastStatusID {
                lastStatusID = newStatus.id
                await loadPages(newStatus)
                selectedPage = newStatus.pages?.first?.key ?? "alt1"
            }
            if status != newStatus { status = newStatus }
            if info != newInfo { info = newInfo }
            if let page = newInfo.phone.page, newInfo.phone.connected, pageImages[page] != nil, page != selectedPage {
                selectedPage = page  // follow swipes on the Neural Band
            }
            if let id = newInfo.photo.id, id != lastPhotoID {
                lastPhotoID = id
                let (jpg, response) = try await session.data(from: base.appendingPathComponent("photo/last.jpg"))
                photo = (response as? HTTPURLResponse)?.statusCode == 200 ? NSImage(data: jpg) : nil
            }
        } catch {
            reachable = false
        }
    }

    private func loadPages(_ status: ServerStatus) async {
        var images: [String: NSImage] = [:]
        for page in status.pages ?? [] {
            var url = base.appendingPathComponent("board.png")
            url.append(queryItems: [URLQueryItem(name: "page", value: page.key)])
            if let (data, response) = try? await session.data(from: url),
               (response as? HTTPURLResponse)?.statusCode == 200, let image = NSImage(data: data) {
                images[page.key] = image
            }
        }
        pageImages = images
    }

    // MARK: Controls

    private func post(_ path: String, _ body: [String: Any] = [:]) {
        var request = URLRequest(url: base.appendingPathComponent(path))
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.httpBody = try? JSONSerialization.data(withJSONObject: body)
        Task {
            _ = try? await session.data(for: request)
            await poll()
        }
    }

    func setSide(_ side: String) {
        savedSide = side
        post("settings", ["side": side])
    }
    func setPaused(_ paused: Bool) { post("settings", ["paused": paused]) }
    func setThinkTime(_ seconds: Double) { post("settings", ["think_time": seconds]) }
    func setThreat(_ on: Bool) { post("settings", ["threat": on]) }
    func newGame() { post("new-game") }
    func calibrateNextPinch(kind: String = "screen") { post("calibrate/next", ["kind": kind]) }
    func startTraining(side: String) { post("training/start", ["side": side]) }
    func setTrainingSide(_ side: String) { post("training/side", ["side": side]) }
    func skipTraining() { post("training/skip") }
    func trainingFromStart() { post("training/from-start") }
    func resetTraining() { post("training/reset") }
    func stopTraining() { post("training/stop") }
    /// Trains on the Mac (a few seconds to a minute); returns when it's done.
    func trainReader() async {
        var request = URLRequest(url: base.appendingPathComponent("training/train"))
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.httpBody = Data("{}".utf8)
        request.timeoutInterval = 600
        _ = try? await URLSession.shared.data(for: request)  // the polling session gives up after seconds
        await poll()
    }
    func resetCalibration() { post("calibrate/reset") }
    /// Use a picked-up position (as read or corrected here). Returns an error message, or nil.
    func confirmPickup(boardFen: String, turn: String) async -> String? {
        var request = URLRequest(url: base.appendingPathComponent("pickup/confirm"))
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.httpBody = try? JSONSerialization.data(withJSONObject: ["board_fen": boardFen, "turn": turn])
        request.timeoutInterval = 30  // Stockfish thinks before the answer comes back
        defer { Task { await poll() } }
        guard let (data, _) = try? await URLSession.shared.data(for: request),
              let answer = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            return "The server didn't answer."
        }
        return answer["error"] as? String
    }
    func dismissPickup() { post("pickup/dismiss") }
    func restartEngine() { post("engine/restart") }
    func setOpenings(_ on: Bool) { post("openings", ["enabled": on]) }
    func shuffleOpenings() { post("openings/shuffle") }
    /// Tick or untick one opening (the server keeps the list in calibration/openings.json).
    func toggleOpening(_ name: String) {
        guard let o = info?.openings else { return }
        var allowed = Set((o.white + o.black).filter(\.on).map(\.name))
        if allowed.contains(name) { allowed.remove(name) } else { allowed.insert(name) }
        post("openings", ["allowed": Array(allowed)])
    }

    /// Show a page in the lens copy here, and send it to the glasses (the iPhone follows).
    func pick(_ key: String) {
        selectedPage = key
        post("page", ["key": key])
    }

    /// Exit: stop the server and Stockfish, then quit (the next launch starts fresh).
    func exit() {
        NSApp.terminate(nil)  // applicationWillTerminate stops the server
    }

    func restartServer() {
        Task { await server.restart(side: savedSide) }
    }

    // MARK: Derived values for the views

    var pages: [PageInfo] { status?.pages ?? [] }
    var currentPage: PageInfo? { pages.first { $0.key == selectedPage } ?? pages.first }
    var currentImage: NSImage? { pageImages[currentPage?.key ?? ""] }
    var engineState: String {
        guard reachable else { return "unknown" }
        return info?.engine.state ?? "unknown"
    }
    var paused: Bool { info?.settings.paused ?? false }
    var side: String { info?.settings.side ?? savedSide }
    /// "White", "Black", "Both", "White (auto)", or "auto · decided by the next photo".
    var sideLabel: String {
        guard side == "auto" else { return side.capitalized }
        guard let s = info?.settings, s.side_decided == true, let playing = s.playing else {
            return "side: auto, from the next photo"
        }
        return "\(playing.capitalized) (auto)"
    }
}
