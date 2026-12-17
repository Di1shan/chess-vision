import Foundation

/// Starts the Chess Vision Python server (scripts/glasses_server.py) when the app
/// opens and stops it when the app quits. If a server is already running on the
/// port (started from Terminal), the app uses that one and leaves it alone.
@MainActor
final class ServerProcess: ObservableObject {
    enum State: Equatable {
        case stopped, starting, running, attached
        case failed(String)
    }

    @Published private(set) var state: State = .stopped
    /// Recent lines the server printed (for the activity log when the server can't answer).
    @Published private(set) var output: [String] = []

    let port: Int
    private var process: Process?

    /// The project folder: two levels above this source file (…/chess-vision/mac/ChessVisionMac/).
    static var projectRoot: URL {
        if let saved = UserDefaults.standard.string(forKey: "projectRoot"), !saved.isEmpty {
            return URL(fileURLWithPath: saved)
        }
        return URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
            .deletingLastPathComponent()
    }

    init(port: Int = 8765) {
        self.port = port
    }

    func start(side: String) async {
        guard process == nil, state != .attached else { return }
        state = .starting
        if await Self.healthy(port: port) {
            state = .attached
            append("Using the Chess Vision server already running on port \(port)")
            return
        }
        let root = Self.projectRoot
        let python = root.appendingPathComponent(".venv/bin/python")
        let script = root.appendingPathComponent("scripts/glasses_server.py")
        guard FileManager.default.isExecutableFile(atPath: python.path),
              FileManager.default.fileExists(atPath: script.path) else {
            state = .failed("Couldn't find the project at \(root.path) (.venv/bin/python and scripts/glasses_server.py).")
            return
        }
        let p = Process()
        p.executableURL = python
        p.arguments = ["-u", script.path, "--me", side, "--port", String(port)]
        p.currentDirectoryURL = root
        let pipe = Pipe()
        p.standardOutput = pipe
        p.standardError = pipe
        pipe.fileHandleForReading.readabilityHandler = { [weak self] handle in
            let text = String(decoding: handle.availableData, as: UTF8.self)
            guard !text.isEmpty else { return }
            Task { @MainActor in
                for line in text.split(separator: "\n") { self?.append(String(line)) }
            }
        }
        p.terminationHandler = { [weak self] proc in
            Task { @MainActor in
                guard let self else { return }
                self.process = nil
                if self.state != .stopped {
                    self.state = .failed("The server stopped (exit code \(proc.terminationStatus)).")
                }
            }
        }
        do {
            try p.run()
            process = p
        } catch {
            state = .failed("Couldn't start the server: \(error.localizedDescription)")
            return
        }
        // Loading OpenCV and Stockfish takes a few seconds.
        for _ in 0..<60 {
            if await Self.healthy(port: port) {
                state = .running
                return
            }
            if process == nil { return }  // it already exited: terminationHandler set the state
            try? await Task.sleep(for: .milliseconds(500))
        }
        state = .failed("The server didn't answer within 30 seconds.")
    }

    /// Stop the server and Stockfish: ours by signal, one started elsewhere through /shutdown.
    func stop() {
        let wasAttached = state == .attached
        state = .stopped
        if let process {
            process.terminate()  // the server closes Stockfish and withdraws Bonjour on SIGTERM
            process.waitUntilExit()
            self.process = nil
        } else if wasAttached {
            Self.requestShutdown(port: port)
        }
    }

    /// Ask a running server to stop (waits up to 2 s, so it works while the app quits).
    nonisolated static func requestShutdown(port: Int) {
        var request = URLRequest(url: URL(string: "http://127.0.0.1:\(port)/shutdown")!)
        request.httpMethod = "POST"
        request.timeoutInterval = 2
        let done = DispatchSemaphore(value: 0)
        URLSession.shared.dataTask(with: request) { _, _, _ in done.signal() }.resume()
        _ = done.wait(timeout: .now() + 2)
    }

    func restart(side: String) async {
        stop()
        await start(side: side)
    }

    private func append(_ line: String) {
        output.append(line)
        if output.count > 300 { output.removeFirst(output.count - 300) }
    }

    static func healthy(port: Int) async -> Bool {
        var request = URLRequest(url: URL(string: "http://127.0.0.1:\(port)/health")!)
        request.timeoutInterval = 0.8
        guard let (data, _) = try? await URLSession.shared.data(for: request) else { return false }
        return String(decoding: data, as: UTF8.self) == "ok"
    }
}
