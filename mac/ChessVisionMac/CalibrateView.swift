import SwiftUI

/// Calibrate from glasses photos of the starting position (pinch, from a few angles).
struct CalibrateView: View {
    @EnvironmentObject private var model: Model
    @Environment(\.dismiss) private var dismiss
    /// Screens and physical boards are learned separately (standing pieces are read differently).
    @AppStorage("calibrate.kind") private var kind = "screen"
    @State private var openedAt = Date().timeIntervalSince1970

    var body: some View {
        let c = model.info?.calibration
        let count = kind == "board" ? (c?.board_photos ?? 0) : (c?.photos ?? 0)
        let waiting = c?.next_pinch_calibrates == true
        VStack(alignment: .leading, spacing: 20) {
            VStack(alignment: .leading, spacing: 6) {
                Text("Calibrate from the glasses").font(.system(size: 22, weight: .semibold))
                Text("Chess Vision learns your board and pieces from glasses photos of the starting position. Each extra photo, from another angle or in other light, makes reading more reliable. Do this again for a different board or set.")
                    .font(.system(size: 13)).foregroundStyle(Theme.secondary).fixedSize(horizontal: false, vertical: true)
                Picker("What you play on", selection: $kind) {
                    Text("Screen").tag("screen")
                    Text("Physical board").tag("board")
                }
                .pickerStyle(.segmented).labelsHidden().frame(width: 280).padding(.top, 6)
                .disabled(waiting)
            }
            HStack(alignment: .top, spacing: 24) {
                VStack(alignment: .leading, spacing: 14) {
                    step(1, done: true, "Set up the starting position",
                         kind == "board" ? "Your physical board and pieces." : "A chess site or app on a screen.")
                    step(2, done: count >= 1, "Look at the whole board and pinch",
                         kind == "board" ? "Sit where you play and look down so all four corners, including your side, are in view."
                                         : "Sit where you play. The board should fill a good part of your view.")
                    step(3, done: count >= 3, "Pinch again from 2 more angles",
                         "Lean left, then right. More photos make each square easier to read.")
                    if waiting {
                        Label("Waiting for your pinch…", systemImage: "hand.pinch")
                            .font(.system(size: 13, weight: .medium)).foregroundStyle(Theme.cyan)
                    }
                    // Why the last pinch (since this sheet opened) didn't calibrate.
                    if let p = model.info?.photo, p.ok == false, (p.at ?? 0) > openedAt, let m = p.message {
                        Label(m.replacingOccurrences(of: "Not calibrated: ", with: ""), systemImage: "exclamationmark.triangle")
                            .font(.system(size: 12)).foregroundStyle(Theme.redText)
                            .fixedSize(horizontal: false, vertical: true)
                        Text(waiting ? "Still waiting: pinch again when it's fixed." : "")
                            .font(.system(size: 12)).foregroundStyle(Theme.secondary)
                    }
                }
                .frame(maxWidth: .infinity, alignment: .leading)
                VStack(alignment: .leading, spacing: 10) {
                    ZStack {
                        RoundedRectangle(cornerRadius: 6).fill(Theme.window)
                        if let photo = model.photo, model.info?.photo.calibration == true {
                            Image(nsImage: photo).resizable().scaledToFit()
                        } else {
                            Text("The last calibration photo shows here, with the board outlined.")
                                .font(.system(size: 12)).foregroundStyle(Theme.secondary)
                                .multilineTextAlignment(.center).padding()
                        }
                    }
                    .frame(width: 300, height: 225)
                    .overlay(RoundedRectangle(cornerRadius: 6).stroke(Theme.border))
                    Text(count > 0 ? "Learned from \(count) photo\(count == 1 ? "" : "s")." : "Not calibrated yet.")
                        .font(.system(size: 12)).foregroundStyle(count > 0 ? Theme.green : Theme.secondary)
                    HStack(spacing: 6) {
                        ForEach(1...3, id: \.self) { i in
                            Capsule().fill(count >= i ? Theme.green : Color(hex: 0x2E3238)).frame(height: 6)
                        }
                    }
                    .accessibilityElement().accessibilityLabel("\(count) of 3 calibration photos")
                }
                .frame(width: 300)
            }
            Divider().overlay(Theme.border)
            HStack {
                Button("Start over", role: .destructive) { model.resetCalibration() }
                    .buttonStyle(DarkButtonStyle(destructive: true))
                    .disabled(count == 0)
                if kind == "board" {
                    Button("Train the reader…") {
                        dismiss()
                        DispatchQueue.main.asyncAfter(deadline: .now() + 0.4) {
                            NotificationCenter.default.post(name: .showTraining, object: nil)
                        }
                    }
                    .buttonStyle(DarkButtonStyle())
                    .help("Teach it your pieces on every square: copy arrangements and pinch")
                    .disabled(count == 0)
                }
                Spacer()
                Button("Done") { dismiss() }.buttonStyle(DarkButtonStyle())
                Button(waiting ? "Waiting for pinch…" : "Calibrate with next pinch") { model.calibrateNextPinch(kind: kind) }
                    .buttonStyle(DarkButtonStyle(prominent: true))
                    .disabled(waiting)
                    .help("The next photo is learned as a starting position (otherwise only the first photo calibrates)")
            }
        }
        .padding(28)
        .frame(width: 720)
        .background(Theme.card)
        .foregroundStyle(Theme.text)
    }

    private func step(_ n: Int, done: Bool, _ title: String, _ detail: String) -> some View {
        HStack(alignment: .top, spacing: 12) {
            Text(done ? "✓" : "\(n)")
                .font(.system(size: 13, weight: .semibold))
                .frame(width: 28, height: 28)
                .background(done ? Color(hex: 0x1E3A26) : Color(hex: 0x2E3238), in: Circle())
                .foregroundStyle(done ? Theme.green : Theme.text)
            VStack(alignment: .leading, spacing: 2) {
                Text(title).font(.system(size: 14, weight: .medium))
                Text(detail).font(.system(size: 12)).foregroundStyle(Theme.secondary).fixedSize(horizontal: false, vertical: true)
            }
        }
    }
}

// MARK: Training the physical-board reader

/// Copy random arrangements onto the board and pinch: each photo is labelled for training.
struct TrainView: View {
    @EnvironmentObject private var model: Model
    @Environment(\.dismiss) private var dismiss
    @State private var confirmReset = false

    var body: some View {
        let t = model.info?.training
        VStack(alignment: .leading, spacing: 20) {
            VStack(alignment: .leading, spacing: 6) {
                Text("Train the physical-board reader").font(.system(size: 22, weight: .semibold))
                Text("Copy each arrangement onto your board and pinch. Chess Vision knows where every piece is, so each photo teaches it what your pieces look like on squares a game rarely shows it. About 15 arrangements, 2 minutes each.")
                    .font(.system(size: 13)).foregroundStyle(Theme.secondary).fixedSize(horizontal: false, vertical: true)
            }
            if let t {
                HStack(alignment: .top, spacing: 28) {
                    arrangement(t).frame(width: 400)
                    lastPhoto(t).frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
                }
                trainPanel(t)
            } else {
                Text("Waiting for the Chess Vision server…").foregroundStyle(Theme.secondary)
            }
            Divider().overlay(Theme.border)
            HStack {
                Button("Skip this arrangement") { model.skipTraining() }
                    .buttonStyle(DarkButtonStyle())
                    .help("Too fiddly to set up? Get a different one")
                Button("Pieces are at the start") { model.trainingFromStart() }
                    .buttonStyle(DarkButtonStyle())
                    .help("Put the pieces back in the starting position? The next arrangement starts from there")
                Button("Start a new set") { confirmReset = true }
                    .buttonStyle(DarkButtonStyle())
                    .help("Archive these arrangements (kept on disk, no longer trained on) and start 15 from White's side, then 15 from Black's, aimed at what the reader gets wrong")
                    .confirmationDialog("Start a new set of arrangements?", isPresented: $confirmReset) {
                        Button("Start a new set") { model.resetTraining() }
                    } message: {
                        Text("The \(t?.done ?? 0) arrangements so far are moved to an archive folder and no longer trained on.")
                    }
                Spacer()
                Button("Done for now") { dismiss() }
                    .buttonStyle(DarkButtonStyle(prominent: true))
                    .help("Your arrangements are kept: carry on any time")
            }
        }
        .padding(28)
        .frame(width: 960)
        .background(Theme.card)
        .foregroundStyle(Theme.text)
        .onAppear { model.startTraining(side: t?.side ?? "white") }
        .onDisappear { model.stopTraining() }  // closed any way: pinches read the board again
    }

    // The arrangement to set up, as seen from your seat.
    private func arrangement(_ t: TrainingInfo) -> some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack {
                Text("Arrangement \(t.n) of \(t.goal) · from \(t.side == "white" ? "White's" : "Black's") side")
                    .font(.system(size: 14, weight: .semibold))
                Spacer()
                Picker("Your side of the board", selection: Binding(get: { t.side }, set: { model.setTrainingSide($0) })) {
                    Text("I'm on White's side").tag("white")
                    Text("Black's side").tag("black")
                }
                .pickerStyle(.segmented).labelsHidden().frame(width: 230)
            }
            TrainingBoard(fen: t.fen, whiteAtBottom: t.side == "white", emptied: Set(t.emptied), filled: Set(t.filled))
                .frame(width: 400, height: 400)
                .accessibilityLabel("Arrangement \(t.n), seen from \(t.side == "white" ? "White's" : "Black's") side")
            HStack(spacing: 16) {
                legend(Theme.cyan, "Put a piece here")
                legend(Color(hex: 0xFFB45C), "Take it from here")
                Text("Move \(t.filled.count) pieces").foregroundStyle(Theme.secondary)
            }
            .font(.system(size: 12))
        }
    }

    private func legend(_ color: Color, _ text: String) -> some View {
        HStack(spacing: 6) {
            RoundedRectangle(cornerRadius: 3).stroke(color, lineWidth: 2).frame(width: 12, height: 12)
            Text(text).foregroundStyle(Theme.secondary)
        }
    }

    private func lastPhoto(_ t: TrainingInfo) -> some View {
        VStack(alignment: .leading, spacing: 14) {
            HStack(alignment: .top, spacing: 10) {
                Image(systemName: "eyeglasses").foregroundStyle(Theme.cyan).font(.system(size: 16))
                Text("The glasses show the same picture, so you can set it up without looking at the Mac. Pinch when every piece is in place.")
                    .font(.system(size: 13)).foregroundStyle(Color(hex: 0xC9CCD1)).fixedSize(horizontal: false, vertical: true)
            }
            .padding(12).frame(maxWidth: .infinity, alignment: .leading)
            .background(Theme.control, in: RoundedRectangle(cornerRadius: 8))
            .overlay(RoundedRectangle(cornerRadius: 8).stroke(Theme.border))
            Text("LAST PHOTO").font(.system(size: 12, weight: .semibold)).tracking(0.8).foregroundStyle(Theme.secondary)
            if let last = t.last, let ok = last.ok {
                if ok {
                    VStack(alignment: .leading, spacing: 10) {
                        Text(last.message ?? "Saved").foregroundStyle(Theme.green).font(.system(size: 14, weight: .medium))
                        if let right = last.right, let pieces = last.pieces {
                            Text(right == pieces ? "The reader already got all \(pieces) right."
                                 : "Before training, the reader got \(right) of \(pieces) right. It mixed up:")
                                .font(.system(size: 13)).foregroundStyle(Color(hex: 0xC9CCD1))
                            FlowLayout(spacing: 6) {
                                ForEach(last.misreads ?? [], id: \.self) { m in
                                    Text(m).font(.system(size: 12)).padding(.horizontal, 8).padding(.vertical, 4)
                                        .background(Theme.window, in: RoundedRectangle(cornerRadius: 6))
                                        .overlay(RoundedRectangle(cornerRadius: 6).stroke(Theme.border))
                                }
                            }
                        }
                    }
                    .padding(14).frame(maxWidth: .infinity, alignment: .leading)
                    .background(Color(hex: 0x13251A), in: RoundedRectangle(cornerRadius: 8))
                    .overlay(RoundedRectangle(cornerRadius: 8).stroke(Color(hex: 0x24432E)))
                } else {
                    Text(last.message ?? "Not saved: pinch again.")
                        .font(.system(size: 13)).foregroundStyle(Theme.redText).fixedSize(horizontal: false, vertical: true)
                        .padding(14).frame(maxWidth: .infinity, alignment: .leading)
                        .background(Theme.redBox, in: RoundedRectangle(cornerRadius: 8))
                }
            } else {
                Text("Waiting for your pinch. Look down so the whole board, including your own back rank, is in view.")
                    .font(.system(size: 13)).foregroundStyle(Theme.secondary).fixedSize(horizontal: false, vertical: true)
                    .padding(14).frame(maxWidth: .infinity, alignment: .leading)
                    .overlay(RoundedRectangle(cornerRadius: 8).stroke(Color(hex: 0x3A3E44), style: StrokeStyle(lineWidth: 1, dash: [4, 3])))
            }
            Spacer(minLength: 0)
            HStack {
                Text("\(t.done) of \(t.goal) arrangements")
                Spacer()
                Text("\(t.white) from White's side · \(t.black) from Black's").foregroundStyle(Theme.secondary)
            }
            .font(.system(size: 13))
            HStack(spacing: 4) {
                ForEach(0..<t.goal, id: \.self) { i in
                    Capsule().fill(i < t.done ? Theme.cyan : Color(hex: 0x2E3238)).frame(height: 6)
                }
            }
            .accessibilityElement().accessibilityLabel("\(t.done) of \(t.goal) arrangements done")
            Text(t.switched == true
                 ? "White's side done: move to Black's side of the board for the rest."
                 : "\(t.per_side ?? 15) from White's side, then \(t.per_side ?? 15) from Black's. Arrangements aim at the pieces and places the reader gets wrong.")
                .font(.system(size: 12)).foregroundStyle(t.switched == true ? Theme.yellow : Theme.secondary)
        }
    }

    private func trainPanel(_ t: TrainingInfo) -> some View {
        let games = t.game_photos ?? 0
        let canTrain = t.done + games >= t.train_after
        let running = t.running == true
        let result = t.model
        let title: String
        let detail: String
        if running {
            title = "Training…"
            detail = "Learning from \(t.done) arrangements and \(games) game photos on this Mac. Pinches keep working meanwhile."
        } else if let r = result, r.error == nil, let used = r.used {
            title = used ? "Using the new reader" : "Kept the current reader"
            let colours = r.new_colours.map { "\($0) of \(r.out_of ?? 0) squares right as empty, white or black (\(r.new_right ?? 0) with the piece named), against \(r.old_colours ?? 0) (\(r.old_right ?? 0)) with the calibration alone. " }
                ?? "new reader \(r.new_right ?? 0) of \(r.out_of ?? 0) squares right, current one \(r.old_right ?? 0). "
            detail = "Tested on \(r.tested_on ?? 0) photos it never learned from: " + colours
                + (used ? "Every game you follow from the start (\(games) photos so far) keeps adding photos, and it retrains on its own every 40." : "A few more arrangements may tip it: train again later.")
        } else if canTrain {
            title = "Ready to train"
            detail = "Trains on this Mac (about a minute). The new reader is kept only if it reads photos it hasn't seen better than the calibration alone."
        } else {
            title = "Train after \(t.train_after) arrangements"
            detail = "\(t.train_after - t.done) more to go. The current reader keeps working meanwhile."
        }
        return HStack(spacing: 20) {
            VStack(alignment: .leading, spacing: 4) {
                Text(title).font(.system(size: 14, weight: .semibold))
                Text(detail).font(.system(size: 13)).foregroundStyle(Theme.secondary).fixedSize(horizontal: false, vertical: true)
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            Button(result?.used != nil ? "Train again" : "Train now") { Task { await model.trainReader() } }
                .buttonStyle(DarkButtonStyle(prominent: canTrain && !running))
                .disabled(!canTrain || running)
        }
        .padding(16)
        .background(Theme.control, in: RoundedRectangle(cornerRadius: 10))
        .overlay(RoundedRectangle(cornerRadius: 10).stroke(Theme.border))
    }
}

/// The arrangement drawn in the board's own colours, from your seat.
struct TrainingBoard: View {
    let fen: String
    let whiteAtBottom: Bool
    let emptied: Set<String>
    let filled: Set<String>

    private static let glyphs: [Character: String] = ["k": "♚", "q": "♛", "r": "♜", "b": "♝", "n": "♞", "p": "♟"]

    private var pieces: [String: Character] {
        var out: [String: Character] = [:]
        for (i, row) in fen.split(separator: "/").enumerated() {
            var file = 0
            for ch in row {
                if let skip = ch.wholeNumberValue { file += skip; continue }
                let name = "\(Character(UnicodeScalar(97 + file)!))\(8 - i)"
                out[name] = ch
                file += 1
            }
        }
        return out
    }

    var body: some View {
        let map = pieces
        GeometryReader { geo in
            let side = (min(geo.size.width, geo.size.height) - 20) / 8
            VStack(spacing: 0) {
                ForEach(0..<8, id: \.self) { row in
                    HStack(spacing: 0) {
                        ForEach(0..<8, id: \.self) { col in
                            let file = whiteAtBottom ? col : 7 - col
                            let rank = whiteAtBottom ? 7 - row : row
                            let name = "\(Character(UnicodeScalar(97 + file)!))\(rank + 1)"
                            let piece = map[name]
                            ZStack {
                                Rectangle().fill((file + rank) % 2 == 0 ? Color(hex: 0x1BA39C) : Color(hex: 0xEEEDE2))
                                if filled.contains(name) {
                                    Rectangle().strokeBorder(Theme.cyan, lineWidth: 3)
                                } else if emptied.contains(name) {
                                    Rectangle().strokeBorder(Color(hex: 0xFFB45C), lineWidth: 3)
                                }
                                if let p = piece, let g = Self.glyphs[Character(p.lowercased())] {
                                    Text(g + "\u{FE0E}")
                                        .font(.system(size: side * 0.68))
                                        .foregroundStyle(p.isUppercase ? Color.white : Color(hex: 0x1E1E1E))
                                        .shadow(color: p.isUppercase ? .black : .clear, radius: 1)
                                }
                            }
                            .frame(width: side, height: side)
                        }
                    }
                }
            }
            .padding(10)
            .background(Color(hex: 0xF4F2E6), in: RoundedRectangle(cornerRadius: 8))
        }
    }
}
