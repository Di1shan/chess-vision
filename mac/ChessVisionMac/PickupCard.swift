import SwiftUI

/// A physical game picked up halfway: the position as read from the glasses photos, seen
/// from your seat. Squares in doubt are outlined in yellow. Click any square to change
/// what stands there, pick whose move it is, then use the position.
struct PickupCard: View {
    @EnvironmentObject private var model: Model
    @State private var edits: [String: String] = [:]   // square name -> piece symbol, "" = empty
    @State private var turn: String?
    @State private var error: String?
    @State private var sending = false
    @State private var basedOn = ""                     // the read the edits apply to

    private static let symbols = ["", "K", "Q", "R", "B", "N", "P", "k", "q", "r", "b", "n", "p"]
    private static let glyphs: [String: String] = [
        "K": "♔", "Q": "♕", "R": "♖", "B": "♗", "N": "♘", "P": "♙",
        "k": "♚", "q": "♛", "r": "♜", "b": "♝", "n": "♞", "p": "♟"]
    private static let names: [String: String] = [
        "": "Empty", "K": "White king", "Q": "White queen", "R": "White rook", "B": "White bishop",
        "N": "White knight", "P": "White pawn", "k": "Black king", "q": "Black queen", "r": "Black rook",
        "b": "Black bishop", "n": "Black knight", "p": "Black pawn"]

    var body: some View {
        if let p = model.info?.pickup, p.active, let fen = p.board_fen {
            let pieces = Self.parse(fen).merging(edits) { _, edit in edit }
            let doubt = Set(p.unsure ?? [])
            Card(title: "Picking up the game", trailing: "\(p.pinches ?? 0) photo\(p.pinches == 1 ? "" : "s")",
                 trailingColor: Theme.yellow) {
                Text(doubt.isEmpty
                     ? "Check the position, then use it. Or pinch again: two photos that agree are used on their own."
                     : "Squares in doubt are outlined in yellow. Click a square to change it.")
                    .font(.system(size: 12)).foregroundStyle(Theme.secondary)
                    .fixedSize(horizontal: false, vertical: true)
                board(pieces: pieces, doubt: doubt, whiteAtBottom: p.white_at_bottom ?? true)
                Picker("To move", selection: Binding(get: { turn ?? p.turn ?? "white" }, set: { turn = $0 })) {
                    Text("White to move").tag("white")
                    Text("Black to move").tag("black")
                }
                .pickerStyle(.segmented).labelsHidden()
                if let error {
                    Text(error).font(.system(size: 12)).foregroundStyle(Theme.redText)
                        .fixedSize(horizontal: false, vertical: true)
                }
                HStack {
                    Button(sending ? "Using…" : "Use this position") {
                        Task { await use(pieces, turn: turn ?? p.turn ?? "white") }
                    }
                    .buttonStyle(DarkButtonStyle(prominent: true)).disabled(sending)
                    Button("Dismiss") { model.dismissPickup() }.buttonStyle(DarkButtonStyle())
                    if !edits.isEmpty {
                        Button("Undo changes") { edits = [:] }.buttonStyle(.link).font(.system(size: 12))
                    }
                }
            }
            .onAppear { reset(fen) }
            .onChange(of: fen) { _, new in reset(new) }
        }
    }

    private func reset(_ fen: String) {
        guard fen != basedOn else { return }
        basedOn = fen
        edits = [:]
        error = nil
    }

    private func board(pieces: [String: String], doubt: Set<String>, whiteAtBottom: Bool) -> some View {
        Grid(horizontalSpacing: 0, verticalSpacing: 0) {
            ForEach(0..<8, id: \.self) { row in
                GridRow {
                    ForEach(0..<8, id: \.self) { col in
                        let file = whiteAtBottom ? col : 7 - col
                        let rank = whiteAtBottom ? 7 - row : row
                        let name = "\("abcdefgh"[file])\(rank + 1)"
                        square(name, piece: pieces[name] ?? "", light: (file + rank) % 2 == 1,
                               doubt: doubt.contains(name), edited: edits[name] != nil)
                    }
                }
            }
        }
        .clipShape(RoundedRectangle(cornerRadius: 4))
        .frame(maxWidth: 320)
    }

    private func square(_ name: String, piece: String, light: Bool, doubt: Bool, edited: Bool) -> some View {
        Menu {
            ForEach(Self.symbols, id: \.self) { s in
                Button((Self.glyphs[s].map { "\($0)  " } ?? "") + Self.names[s]!) { edits[name] = s }
            }
        } label: {
            ZStack {
                Rectangle().fill(light ? Color(hex: 0xEEEDE2) : Color(hex: 0x1BA39C))
                Text(Self.glyphs[piece] ?? "").font(.system(size: 26)).foregroundStyle(.black)
            }
            .frame(width: 40, height: 40)
            .overlay(Rectangle().stroke(doubt ? Theme.yellow : (edited ? Theme.cyan : .clear), lineWidth: 3))
        }
        .menuStyle(.button).buttonStyle(.plain).menuIndicator(.hidden)
        .help("\(name): \(Self.names[piece] ?? piece)")
    }

    private func use(_ pieces: [String: String], turn: String) async {
        sending = true
        error = await model.confirmPickup(boardFen: Self.fen(pieces), turn: turn)
        sending = false
        if error == nil { edits = [:] }
    }

    /// "rnbqkbnr/pppppppp/8/..." -> ["a8": "r", ...]
    static func parse(_ fen: String) -> [String: String] {
        var out: [String: String] = [:]
        for (i, row) in fen.split(separator: "/").enumerated() {
            var file = 0
            for ch in row {
                if let n = ch.wholeNumberValue { file += n; continue }
                guard file < 8 else { break }
                out["\("abcdefgh"[file])\(8 - i)"] = String(ch)
                file += 1
            }
        }
        return out
    }

    static func fen(_ pieces: [String: String]) -> String {
        (0..<8).map { i -> String in
            var row = "", gap = 0
            for file in 0..<8 {
                let s = pieces["\("abcdefgh"[file])\(8 - i)"] ?? ""
                if s.isEmpty { gap += 1; continue }
                if gap > 0 { row += String(gap); gap = 0 }
                row += s
            }
            return gap > 0 ? row + String(gap) : row
        }.joined(separator: "/")
    }
}

private extension String {
    subscript(i: Int) -> Character { self[index(startIndex, offsetBy: i)] }
}
