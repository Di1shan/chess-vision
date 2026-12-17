"""Choose which part of the board the mini-board shows for a move.

Two steps:
1. ``analyse_move`` works out what matters about the move: the piece, any
   captured piece, castling rook, check, and nearby pieces that support,
   defend against, or are threatened by the move.
2. ``select_window`` turns those squares into the files and ranks to draw,
   adding a one-square margin and folding away the empty middle of long moves.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import chess

MAX_SPAN = 6      # widest contiguous window before we fold the middle away
MIN_SPAN = 3      # narrowest window, so a move never looks cramped
MAX_CONTEXT = 4   # most extra pieces kept in view

# Roles a context piece can play, in priority order (first = most important).
IN_CHECK = "in check"
GIVES_CHECK = "gives check"
THREATENED = "threatened"
DEFENDS = "defends"
SUPPORTS = "supports"
_PRIORITY = [IN_CHECK, GIVES_CHECK, THREATENED, DEFENDS, SUPPORTS]


@dataclass
class MoveContext:
    board: chess.Board
    move: chess.Move
    san: str
    piece: chess.Piece
    captured_square: Optional[chess.Square] = None
    captured_piece: Optional[chess.Piece] = None
    castle_rook: Optional[Tuple[chess.Square, chess.Square]] = None
    is_check: bool = False
    is_mate: bool = False
    context: Dict[chess.Square, str] = field(default_factory=dict)

    @property
    def key_squares(self) -> List[chess.Square]:
        squares = [self.move.from_square, self.move.to_square]
        if self.captured_square is not None:
            squares.append(self.captured_square)
        if self.castle_rook:
            squares.extend(self.castle_rook)
        return squares


@dataclass
class Window:
    files: List[int]  # left to right as the player sees it
    ranks: List[int]  # top to bottom as the player sees it
    perspective: chess.Color

    def contains(self, square: chess.Square) -> bool:
        return chess.square_file(square) in self.files and chess.square_rank(square) in self.ranks

    @staticmethod
    def _folded(values: List[int]) -> bool:
        return any(abs(b - a) > 1 for a, b in zip(values, values[1:]))

    @property
    def folded(self) -> bool:
        return self._folded(self.files) or self._folded(self.ranks)

    def describe(self) -> str:
        f = sorted(self.files)
        r = sorted(self.ranks)
        text = f"files {chess.FILE_NAMES[f[0]]}-{chess.FILE_NAMES[f[-1]]}, ranks {r[0] + 1}-{r[-1] + 1}"
        return text + (" (middle folded)" if self.folded else "")


def _distance(a: chess.Square, b: chess.Square) -> int:
    return chess.square_distance(a, b)


def analyse_move(board: chess.Board, move: chess.Move) -> MoveContext:
    if not board.is_legal(move):
        raise ValueError(f"{move.uci()} is not legal in {board.fen()}")

    piece = board.piece_at(move.from_square)
    mover = piece.color
    ctx = MoveContext(board=board.copy(stack=False), move=move, san=board.san(move), piece=piece)

    if board.is_en_passant(move):
        ctx.captured_square = move.to_square + (-8 if mover == chess.WHITE else 8)
    elif board.piece_at(move.to_square) is not None:
        ctx.captured_square = move.to_square
    if ctx.captured_square is not None:
        ctx.captured_piece = board.piece_at(ctx.captured_square)

    if board.is_castling(move):
        rank = chess.square_rank(move.from_square)
        kingside = board.is_kingside_castling(move)
        ctx.castle_rook = (chess.square(7 if kingside else 0, rank), chess.square(5 if kingside else 3, rank))

    after = board.copy(stack=False)
    after.push(move)
    ctx.is_check = after.is_check()
    ctx.is_mate = after.is_checkmate()

    found: Dict[chess.Square, str] = {}

    def add(square: chess.Square, role: str) -> None:
        current = found.get(square)
        if current is None or _PRIORITY.index(role) < _PRIORITY.index(current):
            found[square] = role

    for sq in after.attackers(mover, move.to_square):
        add(sq, SUPPORTS)
    for sq in after.attackers(not mover, move.to_square):
        add(sq, DEFENDS)
    if not ctx.is_mate:
        for sq in after.attacks(move.to_square):
            target = after.piece_at(sq)
            if target and target.color != mover and target.piece_type not in (chess.PAWN, chess.KING):
                add(sq, THREATENED)
    if ctx.is_check:
        add(after.king(not mover), IN_CHECK)
        for sq in after.checkers():
            if sq != move.to_square:
                add(sq, GIVES_CHECK)  # discovered check

    for sq in ctx.key_squares:
        found.pop(sq, None)

    ranked = sorted(found.items(), key=lambda kv: (_PRIORITY.index(kv[1]), _distance(kv[0], move.to_square)))
    ctx.context = dict(ranked[:MAX_CONTEXT])
    return ctx


def _axis(keys: List[int], extras: List[int]) -> List[int]:
    """Pick the visible coordinates along one axis (files or ranks), ascending."""
    every = set(keys) | set(extras)
    lo, hi = min(every), max(every)

    if hi - lo + 1 <= MAX_SPAN:
        lo, hi = max(0, lo - 1), min(7, hi + 1)
        while hi - lo + 1 > MAX_SPAN:  # trim margin, never a needed square
            if hi not in every:
                hi -= 1
            else:
                lo += 1
        while hi - lo + 1 < MIN_SPAN:
            if lo > 0:
                lo -= 1
            else:
                hi += 1
        return list(range(lo, hi + 1))

    # Too long: keep a margin around each key square, the context squares
    # themselves, and fold away the rest.
    values = set(extras)
    for v in keys:
        values.update(x for x in (v - 1, v, v + 1) if 0 <= x <= 7)
    out: List[int] = []
    for v in sorted(values):
        if out and v - out[-1] == 2:  # a one-square gap isn't worth folding
            out.append(v - 1)
        out.append(v)
    return out


def select_window(ctx: MoveContext, perspective: Optional[chess.Color] = None) -> Window:
    if perspective is None:
        perspective = ctx.piece.color
    keys = ctx.key_squares
    extras = list(ctx.context)
    files = _axis([chess.square_file(s) for s in keys], [chess.square_file(s) for s in extras])
    ranks = _axis([chess.square_rank(s) for s in keys], [chess.square_rank(s) for s in extras])
    if perspective == chess.WHITE:
        return Window(files=files, ranks=list(reversed(ranks)), perspective=perspective)
    return Window(files=list(reversed(files)), ranks=ranks, perspective=perspective)
