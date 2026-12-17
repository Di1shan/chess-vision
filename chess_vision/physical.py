"""Reading a physical board: following a game, and picking one up halfway.

Following a game needs only to know, for each square, whether it's empty or holds a white
or a black piece. Seen from the last known position, that pins the move down (the piece
that left a square is known from the game), and it is read far more reliably than which
piece stands there. Every candidate position a few moves on is scored by how likely the
photo makes its empty / white / black pattern; the piece names only break near-ties.

Picking up a game halfway does need the piece names. They're decoded with chess's rules
(one king a side, no pawn on the first or last rank, at most eight pawns), the evidence of
several pinches is added up, and the position is only used once two pinches in a row agree
with nothing in doubt, or once it's confirmed on the Mac.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import chess
import numpy as np

from .screen.board_model import CLASSES
from .screen.reader import image_to_square

STATES = "WB."              # column order of colour likelihoods: white, black, empty
FLOOR = 1e-4                # no square is ever treated as impossible
PLY_COST = 1.5              # each extra move needs this much more evidence (log-likelihood)
MARGIN = 3.0                # the best explanation must beat the next by this (about 20 to 1)
PIECE_WEIGHT = 0.2          # how much the piece names count beside the colours
MAX_MISSES = 3              # confident squares the chosen position may disagree with
SURE = 0.9                  # a colour read this likely counts as confident
SEARCH_LIMIT = 20000


def state_of(piece: Optional[chess.Piece]) -> int:
    if piece is None:
        return 2
    return 0 if piece.color == chess.WHITE else 1


def by_square(probs: np.ndarray, white_at_bottom: bool) -> np.ndarray:
    """Rows in image order (row 0 = top of the photo) to rows indexed by chess square."""
    out = np.zeros_like(probs)
    for i in range(64):
        out[image_to_square(i // 8, i % 8, white_at_bottom)] = probs[i]
    return out


@dataclass
class ColourMatch:
    board: chess.Board                     # move_stack: the moves played since `previous`
    corrected: List[chess.Square]          # confidently read squares the game overrules
    margin: float                          # how much better than the next explanation
    clean: bool                            # the photo agreed with it on every confident square


def match_by_colours(previous: chess.Board, colour_probs: np.ndarray, piece_probs: Optional[np.ndarray],
                     white_at_bottom: bool, max_plies: int = 4) -> Optional[ColourMatch]:
    """The position reachable from `previous` in 0..max_plies moves that best explains the
    photo's empty / white / black squares. None if nothing fits or two explanations fit
    about equally well. colour_probs / piece_probs: image order, as the reader gives them."""
    logc = np.log(np.clip(by_square(colour_probs, white_at_bottom), FLOOR, 1))
    logp = None
    if piece_probs is not None:
        p = by_square(piece_probs, white_at_bottom)
        idx = {s: CLASSES.index(s) for s in CLASSES if s != "."}
        logp = {s: np.log(np.clip(p[:, j], FLOOR, 1)) for s, j in idx.items()}
        # Piece names given their colour: the colour itself is already counted in logc.
        white_sum = np.clip(sum(p[:, idx[s]] for s in "PNBRQK"), FLOOR, 1)
        black_sum = np.clip(sum(p[:, idx[s]] for s in "pnbrqk"), FLOOR, 1)
        for s in idx:
            logp[s] = logp[s] - np.log(white_sum if s.isupper() else black_sum)
    seen = np.argmax(logc, axis=1)
    sure = np.exp(logc.max(axis=1)) >= SURE
    before = np.array([state_of(previous.piece_at(sq)) for sq in chess.SQUARES])
    changed = {sq for sq in chess.SQUARES if seen[sq] != before[sq] or not sure[sq]}

    def score(b: chess.Board) -> float:
        states = np.full(64, 2)
        total = 0.0
        for sq, piece in b.piece_map().items():
            states[sq] = 0 if piece.color == chess.WHITE else 1
            if logp is not None:
                total += PIECE_WEIGHT * float(logp[piece.symbol()][sq])
        return float(logc[np.arange(64), states].sum()) + total - PLY_COST * len(b.move_stack)

    best: Dict[str, Tuple[float, chess.Board]] = {}
    frontier = [(previous.copy(stack=False), frozenset())]
    for depth in range(max_plies + 1):
        nxt = []
        for b, touched in frontier:
            # The same pieces reached in more moves (e3 e5 e4 for e4 e5) are the same answer
            # for the photo: kept once, the shortest way (it scores best).
            key = b.board_fen()
            s = score(b)
            if key not in best or best[key][0] < s:
                best[key] = (s, b)
            if depth == max_plies:
                continue
            for move in b.legal_moves:
                if not ({move.from_square, move.to_square} & (changed | touched)):
                    continue  # a move the photo shows no sign of
                if move.promotion and move.promotion != chess.QUEEN:
                    continue  # looks the same as queening; underpromotion is rare
                after = b.copy()
                after.push(move)
                nxt.append((after, touched | {move.from_square, move.to_square}))
                if len(nxt) >= SEARCH_LIMIT:
                    break
        frontier = nxt
        if not frontier:
            break
    ranked = sorted(best.values(), key=lambda t: -t[0])
    top_score, board = ranked[0]
    margin = top_score - ranked[1][0] if len(ranked) > 1 else 99.0
    if margin < MARGIN:
        return None
    misses = [sq for sq in chess.SQUARES if sure[sq] and seen[sq] != state_of(board.piece_at(sq))]
    if len(misses) > MAX_MISSES:
        return None
    return ColourMatch(board, misses, margin, not misses)


# ----- picking up a game halfway ------------------------------------------------

TYPE_SURE = 0.75            # best piece name's share of the best two, to count as sure
COLOUR_SURE = 0.85


def decode_position(log_colours: np.ndarray, log_pieces: np.ndarray) -> Tuple[chess.Board, List[chess.Square]]:
    """The most likely position (pieces only) from summed log-likelihoods indexed by chess
    square, obeying: one king a side, no pawns on the first or last rank, at most eight
    pawns and sixteen pieces a side. Pieces beyond the starting set (a second queen...) need
    a missing pawn each (promotions): if not, those pieces are put in doubt. Returns (board,
    squares in doubt)."""
    states = np.argmax(log_colours, axis=1)
    board = chess.Board(None)
    unsure: List[chess.Square] = []
    colour_share = _share(log_colours)
    for colour, symbols in ((0, "PNBRQK"), (1, "pnbrqk")):
        squares = [sq for sq in chess.SQUARES if states[sq] == colour]
        if not squares:
            continue
        if len(squares) > 16:  # the least certain extras are taken as empty
            squares.sort(key=lambda sq: -colour_share[sq])
            unsure += squares[16:]
            squares = squares[:16]
        lp = {s: log_pieces[:, CLASSES.index(s)] for s in symbols}

        def choices(sq, pawns=True):
            out = [s for s in symbols[:5] if pawns or s not in "Pp"]
            if chess.square_rank(sq) in (0, 7):
                out = [s for s in out if s not in "Pp"]
            return out

        pick = {sq: max(choices(sq), key=lambda s: lp[s][sq]) for sq in squares}
        king = max(squares, key=lambda sq: lp[symbols[5]][sq] - lp[pick[sq]][sq])
        pick[king] = symbols[5]
        pawns = sorted((sq for sq in squares if pick[sq] in "Pp"),
                       key=lambda sq: lp[symbols[0]][sq] - max(lp[s][sq] for s in choices(sq, False)))
        for sq in pawns[:max(0, len(pawns) - 8)]:
            pick[sq] = max(choices(sq, False), key=lambda s: lp[s][sq])
        counts = {s: sum(1 for t in pick.values() if t == s) for s in symbols}
        extra = sum(max(0, counts[s] - start) for s, start in zip(symbols[1:5], (2, 2, 2, 1)))
        if extra > 8 - counts[symbols[0]]:
            unsure += [sq for sq, s in pick.items()
                       if s in symbols[1:5] and counts[s] > dict(zip(symbols[1:5], (2, 2, 2, 1)))[s]]
        for sq, s in pick.items():
            board.set_piece_at(sq, chess.Piece.from_symbol(s))
            others = sorted((lp[t][sq] for t in symbols if t != s), reverse=True)
            type_share = 1 / (1 + np.exp(others[0] - lp[s][sq]))
            if type_share < TYPE_SURE or colour_share[sq] < COLOUR_SURE:
                unsure.append(sq)
    for sq in chess.SQUARES:  # empty squares read without much conviction
        if states[sq] == 2 and colour_share[sq] < COLOUR_SURE:
            unsure.append(sq)
    return board, sorted(set(unsure))


def _share(logs: np.ndarray) -> np.ndarray:
    """Each square's best option's probability (normalising summed log-likelihoods)."""
    z = logs - logs.max(axis=1, keepdims=True)
    p = np.exp(z)
    return p.max(axis=1) / p.sum(axis=1)


@dataclass
class Pickup:
    """Evidence for the position of a game being picked up, added up over pinches."""
    white_at_bottom: bool
    log_colours: np.ndarray = field(default_factory=lambda: np.zeros((64, 3)))
    log_pieces: np.ndarray = field(default_factory=lambda: np.zeros((64, len(CLASSES))))
    pinches: int = 0
    board_fen: str = ""
    previous_fen: str = ""
    unsure: List[chess.Square] = field(default_factory=list)
    photos: List[Tuple[bytes, list]] = field(default_factory=list)  # (photo, quad): labelled once confirmed

    def add(self, colour_probs: np.ndarray, piece_probs: np.ndarray, photo: bytes = b"", quad=None) -> None:
        """One more pinch (image order). If it shows a different set of occupied squares (a
        move was made in between), the earlier pinches are dropped."""
        lc = np.log(np.clip(by_square(colour_probs, self.white_at_bottom), FLOOR, 1))
        lp = np.log(np.clip(by_square(piece_probs, self.white_at_bottom), FLOOR, 1))
        if self.pinches and int((np.argmax(lc, 1) != np.argmax(self.log_colours, 1)).sum()) > 2:
            self.log_colours[:], self.log_pieces[:], self.pinches = 0, 0, 0
            self.board_fen, self.photos = "", []
        self.log_colours += lc
        self.log_pieces += lp
        self.pinches += 1
        if photo:
            self.photos = (self.photos + [(photo, quad)])[-3:]
        board, self.unsure = decode_position(self.log_colours, self.log_pieces)
        self.previous_fen, self.board_fen = self.board_fen, board.board_fen()

    @property
    def settled(self) -> bool:
        """Two pinches in a row read the same position, with nothing in doubt."""
        return self.pinches >= 2 and self.board_fen == self.previous_fen and not self.unsure

    def public(self, turn: str) -> dict:
        return {"active": True, "board_fen": self.board_fen, "white_at_bottom": self.white_at_bottom,
                "unsure": [chess.square_name(sq) for sq in self.unsure], "pinches": self.pinches,
                "turn": turn}


def castling_rights(board: chess.Board) -> str:
    """Castling assumed while a king and rook stand on their home squares."""
    rights = ""
    for colour, rank, symbols in ((chess.WHITE, 0, "KQ"), (chess.BLACK, 7, "kq")):
        if board.piece_at(chess.square(4, rank)) != chess.Piece(chess.KING, colour):
            continue
        if board.piece_at(chess.square(7, rank)) == chess.Piece(chess.ROOK, colour):
            rights += symbols[0]
        if board.piece_at(chess.square(0, rank)) == chess.Piece(chess.ROOK, colour):
            rights += symbols[1]
    return rights or "-"


def position_from(board_fen: str, turn: chess.Color) -> Optional[chess.Board]:
    """A full position from the pieces and whose move it is; None if it isn't legal."""
    board = chess.Board(None)
    try:
        board.set_board_fen(board_fen)
    except ValueError:
        return None
    board.turn = turn
    board.set_castling_fen(castling_rights(board))
    return board if board.status() == chess.STATUS_VALID else None
