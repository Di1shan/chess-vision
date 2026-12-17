"""Turn an image of an on-screen board into a full chess position.

Besides the pieces, a FEN needs things a single picture doesn't show
directly. They're filled in like this:
  * board orientation: from where the pawns and kings are, and which choice
    keeps pawns off the first and last ranks;
  * side to move: from the site's last-move highlight (the piece standing on
    a highlighted square just moved), else from who is in check, else the
    caller's choice, else White with a warning;
  * castling rights: assumed while king and rook are on their home squares;
  * en passant: set when the highlighted last move was a two-square pawn push.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import chess
import cv2
import numpy as np

from .classifier import EMPTY, PieceClassifier, SquareGuess, board_colours
from .locator import WARP_SIZE, BoardDetection, find_board, warp

LOW_CONFIDENCE = 0.08  # correct reads on the test set never went below 0.095
MAX_SEARCH_SIDE = 1600  # longest image side used while searching for the board


@dataclass
class ReadResult:
    board: chess.Board
    white_at_bottom: bool
    turn_source: str                      # 'given', 'last-move highlight', 'check', 'default'
    detection: BoardDetection
    guesses: List[List[SquareGuess]]      # image order, row 0 = top
    highlighted: List[chess.Square] = field(default_factory=list)
    last_move: Optional[Tuple[chess.Square, chess.Square]] = None
    low_confidence: List[chess.Square] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    @property
    def fen(self) -> str:
        return self.board.fen()

    @property
    def is_valid(self) -> bool:
        return self.board.is_valid()


class BoardNotFound(Exception):
    pass


def image_to_square(r: int, c: int, white_at_bottom: bool) -> chess.Square:
    return chess.square(c, 7 - r) if white_at_bottom else chess.square(7 - c, r)


def _placement(guesses, white_at_bottom: bool) -> chess.Board:
    board = chess.Board(None)
    for r in range(8):
        for c in range(8):
            label = guesses[r][c].label
            if label != EMPTY:
                board.set_piece_at(image_to_square(r, c, white_at_bottom), chess.Piece.from_symbol(label))
    return board


def _orientation(guesses) -> bool:
    """True if White is at the bottom of the image."""
    def rows(symbols: str) -> List[int]:
        return [r for r in range(8) for c in range(8) if guesses[r][c].label in symbols]

    # White's pawns (and usually its king) sit lower than Black's when White
    # is at the bottom. Pawns are the best clue; fall back to pawns + kings.
    for white, black in (("P", "p"), ("PK", "pk")):
        w, b = rows(white), rows(black)
        if w and b and np.mean(w) != np.mean(b):
            return bool(np.mean(w) > np.mean(b))
    return True


def _highlighted_squares(warped: np.ndarray, white_at_bottom: bool) -> List[chess.Square]:
    """Squares whose background differs from the normal light/dark colour."""
    colours, bgs = board_colours(warped)
    contrast = float(np.linalg.norm(colours.light - colours.dark))
    limit = max(22.0, 0.3 * contrast)
    devs = []
    for r in range(8):
        for c in range(8):
            # Compare with nearby squares of the same colour, so glare or
            # uneven lighting across the board doesn't look like a highlight.
            same = [bgs[rr, cc] for rr in range(max(0, r - 2), min(8, r + 3))
                    for cc in range(max(0, c - 2), min(8, c + 3))
                    if (rr, cc) != (r, c) and (rr + cc) % 2 == (r + c) % 2]
            expected = np.median(same, axis=0)
            devs.append((float(np.linalg.norm(bgs[r, c] - expected)), r, c))
    devs.sort(reverse=True)
    found = [(d, r, c) for d, r, c in devs if d > limit]
    if len(found) > 2 and found[1][0] > 2 * found[2][0]:
        found = found[:2]  # two clear highlights plus weaker noise
    return [image_to_square(r, c, white_at_bottom) for _, r, c in found]


def _castling_fen(board: chess.Board) -> str:
    rights = ""
    for color, rank, symbols in ((chess.WHITE, 0, "KQ"), (chess.BLACK, 7, "kq")):
        king = board.piece_at(chess.square(4, rank))
        if king != chess.Piece(chess.KING, color):
            continue
        rook = chess.Piece(chess.ROOK, color)
        if board.piece_at(chess.square(7, rank)) == rook:
            rights += symbols[0]
        if board.piece_at(chess.square(0, rank)) == rook:
            rights += symbols[1]
    return rights or "-"


def read_board(warped: np.ndarray, classifier: PieceClassifier, detection: BoardDetection,
               turn: Optional[chess.Color] = None, white_at_bottom: Optional[bool] = None,
               view: Optional[np.ndarray] = None) -> ReadResult:
    """view: for a physical-board classifier, the board_view it reads the pieces from."""
    guesses = classifier.classify_board(view if view is not None else warped)
    if white_at_bottom is None:
        white_at_bottom = _orientation(guesses)
    board = _placement(guesses, white_at_bottom)
    warnings: List[str] = []

    highlighted = _highlighted_squares(warped, white_at_bottom)
    last_move = None
    if len(highlighted) == 2:
        a, b = highlighted
        if board.piece_at(a) and not board.piece_at(b):
            last_move = (b, a)
        elif board.piece_at(b) and not board.piece_at(a):
            last_move = (a, b)

    turn_source = "given"
    if turn is None:
        if last_move:
            turn = not board.piece_at(last_move[1]).color
            turn_source = "last-move highlight"
        else:
            turn, turn_source = chess.WHITE, "default"
    board.turn = turn
    board.set_castling_fen(_castling_fen(board))

    # The side that just moved can't still be in check: if so, the turn is the other way round.
    if turn_source in ("default", "last-move highlight"):
        board.turn = not board.turn
        if board.is_check():
            turn_source = "check"
        else:
            board.turn = not board.turn
            if turn_source == "default":
                warnings.append("Couldn't tell whose turn it is; assumed White. Pass the turn to be sure.")

    if last_move:
        src, dst = last_move
        piece = board.piece_at(dst)
        if piece and piece.piece_type == chess.PAWN and abs(chess.square_rank(dst) - chess.square_rank(src)) == 2 \
                and chess.square_file(src) == chess.square_file(dst):
            board.ep_square = (src + dst) // 2

    low = [image_to_square(r, c, white_at_bottom) for r in range(8) for c in range(8)
           if guesses[r][c].label != EMPTY and guesses[r][c].confidence < LOW_CONFIDENCE]
    if low:
        warnings.append("Unsure about: " + ", ".join(chess.square_name(s) for s in low))
    status = board.status()
    if status != chess.STATUS_VALID:
        problems = [name.replace("STATUS_", "").replace("_", " ").lower()
                    for name in dir(chess) if name.startswith("STATUS_") and name != "STATUS_VALID"
                    and getattr(chess, name) & status]
        warnings.append("Position isn't legal: " + ", ".join(sorted(problems)))

    return ReadResult(board=board, white_at_bottom=white_at_bottom, turn_source=turn_source,
                      detection=detection, guesses=guesses, highlighted=highlighted,
                      last_move=last_move, low_confidence=low, warnings=warnings)


def locate(img: np.ndarray) -> BoardDetection:
    """Find the board, searching a downscaled copy of large images for speed."""
    # Retina screenshots are huge; the board only needs ~64 px per square.
    # Some photos only work at one size (e.g. a big, close physical board), so a few are tried.
    detection, scale = None, 1.0
    for side in (MAX_SEARCH_SIDE, 960, 640):
        scale = min(1.0, side / max(img.shape[:2]))
        if scale == 1.0 and side != MAX_SEARCH_SIDE:
            break  # the photo is already this small: nothing new to try
        small = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else img
        detection = find_board(small)
        if detection is not None:
            break
    if detection is None:
        raise BoardNotFound("No chessboard found. Make sure the whole board is visible.")
    if scale < 1:  # re-flatten from the full-resolution image for sharper squares
        quad = detection.quad / scale
        detection = BoardDetection(quad=quad, warped=warp(img, quad, WARP_SIZE), score=detection.score)
    return detection


def read_image(img: np.ndarray, classifier: PieceClassifier, turn: Optional[chess.Color] = None,
               white_at_bottom: Optional[bool] = None) -> ReadResult:
    detection = locate(img)
    return read_board(detection.warped, classifier, detection, turn=turn, white_at_bottom=white_at_bottom)


def draw_debug(img: np.ndarray, result: ReadResult) -> np.ndarray:
    """Side-by-side picture: the found board outline, and what was read on each square."""
    left = img.copy()
    cv2.polylines(left, [np.int32(result.detection.quad)], True, (0, 0, 255), 3)
    scale = 512 / left.shape[0]
    left = cv2.resize(left, (int(left.shape[1] * scale), 512))
    right = result.detection.warped.copy()
    for r in range(8):
        for c in range(8):
            g = result.guesses[r][c]
            sq = image_to_square(r, c, result.white_at_bottom)
            if sq in result.highlighted:
                cv2.rectangle(right, (c * 64 + 2, r * 64 + 2), (c * 64 + 61, r * 64 + 61), (0, 200, 255), 2)
            if g.label == EMPTY:
                continue
            color = (0, 0, 255) if g.confidence < LOW_CONFIDENCE else (255, 80, 0)
            cv2.putText(right, g.label, (c * 64 + 4, r * 64 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)
    return np.hstack([left, right])


class PositionStabilizer:
    """For video: only report a position once it has been read the same way
    several frames in a row, so one blurry frame can't trigger a move."""

    def __init__(self, frames: int = 3):
        self.frames = frames
        self._last: Optional[str] = None
        self._count = 0
        self._reported: Optional[str] = None

    def update(self, fen: Optional[str]) -> Optional[str]:
        """Feed one frame's FEN (or None if unreadable). Returns a FEN when a new stable position appears."""
        if fen is None:
            self._count = 0
            self._last = None
            return None
        if fen == self._last:
            self._count += 1
        else:
            self._last, self._count = fen, 1
        if self._count >= self.frames and fen != self._reported:
            self._reported = fen
            return fen
        return None

    def forget(self) -> None:
        """Report the current position again on the next stable frame (e.g. to retry
        once more information, like a last-move highlight, has appeared)."""
        self._reported = None
