"""Draw the mini-board as a 600x600 SVG for the glasses display.

The Ray-Ban Display is see-through: black pixels are invisible and only light
is added on top of the real world. So the design uses bright outlines and
pieces, no dark fills, and draws Black's pieces in orange instead of black.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple
from xml.sax.saxutils import escape

import chess

from .window import (
    DEFENDS, GIVES_CHECK, IN_CHECK, SUPPORTS, THREATENED,
    MoveContext, Window, analyse_move, select_window,
)

Point = Tuple[float, float]


@dataclass(frozen=True)
class Theme:
    background: str = "#000000"
    light_square: str = "rgba(255,255,255,0.14)"
    dark_square: str = "rgba(255,255,255,0.035)"
    grid_line: str = "rgba(255,255,255,0.22)"
    fold_line: str = "rgba(255,255,255,0.45)"
    from_square: str = "#4FD1FF"
    to_square: str = "#7CFC8A"
    arrow: str = "#FFD34D"
    white_piece: str = "#FFFFFF"
    black_piece: str = "#FF9E5E"
    danger: str = "#FF5A5A"
    coords: str = "#B8C4D6"
    title: str = "#FFFFFF"
    subtitle: str = "#9FE8FF"
    dim_alpha: float = 0.4


DEFAULT_THEME = Theme()
# Opponent threats: same layout, red arrow and evaluation so they're never mistaken for your move.
THREAT_THEME = Theme(arrow="#FF6B6B")
BOOK_THEME = Theme(arrow="#C3A6FF", subtitle="#D9CCFF")  # opening moves: purple, never Stockfish's yellow
GAP = 0.45  # width of a folded gap, in squares
GLYPHS = {chess.KING: "♚", chess.QUEEN: "♛", chess.ROOK: "♜",
          chess.BISHOP: "♝", chess.KNIGHT: "♞", chess.PAWN: "♟"}
FONT = "system-ui, -apple-system, Helvetica, sans-serif"
PIECE_FONT = "'Apple Symbols', 'Segoe UI Symbol', 'DejaVu Sans', serif"
ROLE_DOT = {SUPPORTS: "from_square", DEFENDS: "black_piece", THREATENED: "danger"}


def describe_move(ctx: MoveContext) -> str:
    move = ctx.move
    name = chess.piece_name(ctx.piece.piece_type).capitalize()
    src, dst = chess.square_name(move.from_square), chess.square_name(move.to_square)
    if ctx.castle_rook:
        side = "kingside" if ctx.board.is_kingside_castling(move) else "queenside"
        text = f"Castle {side}: king {src} → {dst}"
    else:
        text = f"{name} {src} → {dst}"
    if ctx.captured_piece:
        text += f"  ·  takes {chess.piece_name(ctx.captured_piece.piece_type)}"
    if move.promotion:
        text += f"  ·  becomes {chess.piece_name(move.promotion)}"
    if ctx.is_mate:
        text += "  ·  mate"
    elif ctx.is_check:
        text += "  ·  check"
    return text


def _layout(values: Sequence[int]) -> Tuple[List[float], float]:
    pos, x = [], 0.0
    for i, v in enumerate(values):
        if i and abs(v - values[i - 1]) > 1:
            x += GAP
        pos.append(x)
        x += 1
    return pos, x


def _shorten(p: Point, q: Point, by: float) -> Point:
    """Move p towards q by `by` pixels."""
    dx, dy = q[0] - p[0], q[1] - p[1]
    length = math.hypot(dx, dy) or 1.0
    return p[0] + dx / length * by, p[1] + dy / length * by


def _arrow(points: List[Point], color: str, width: float, opacity: float = 1.0) -> str:
    a, b = points[-2], points[-1]
    ang = math.atan2(b[1] - a[1], b[0] - a[0])
    c, s, head = math.cos(ang), math.sin(ang), width * 2.4
    shaft_end = (b[0] - c * head * 0.7, b[1] - s * head * 0.7)
    shaft = " ".join(f"{x:.1f},{y:.1f}" for x, y in points[:-1] + [shaft_end])
    tip = [b, (b[0] - c * head - s * head * 0.6, b[1] - s * head + c * head * 0.6),
           (b[0] - c * head + s * head * 0.6, b[1] - s * head - c * head * 0.6)]
    tri = " ".join(f"{x:.1f},{y:.1f}" for x, y in tip)
    return (f'<g opacity="{opacity}"><polyline points="{shaft}" fill="none" stroke="{color}" '
            f'stroke-width="{width:.1f}" stroke-linecap="round" stroke-linejoin="round"/>'
            f'<polygon points="{tri}" fill="{color}"/></g>')


class _Grid:
    def __init__(self, window: Window, area: Tuple[float, float, float, float], max_cell: float = 105):
        self.window = window
        self.fpos, ftotal = _layout(window.files)
        self.rpos, rtotal = _layout(window.ranks)
        x, y, w, h = area
        self.cell = min(w / ftotal, h / rtotal, max_cell)
        self.width, self.height = self.cell * ftotal, self.cell * rtotal
        self.ox = x + (w - self.width) / 2
        self.oy = y + (h - self.height) / 2

    def origin(self, square: chess.Square) -> Optional[Point]:
        f, r = chess.square_file(square), chess.square_rank(square)
        if f not in self.window.files or r not in self.window.ranks:
            return None
        i, j = self.window.files.index(f), self.window.ranks.index(r)
        return self.ox + self.fpos[i] * self.cell, self.oy + self.rpos[j] * self.cell

    def centre(self, square: chess.Square) -> Point:
        x, y = self.origin(square)
        return x + self.cell / 2, y + self.cell / 2


def render_move(board: chess.Board, move: chess.Move, perspective: Optional[chess.Color] = None,
                eval_text: Optional[str] = None, size: int = 600, theme: Theme = DEFAULT_THEME,
                badge: Optional[str] = None, subtitle: Optional[str] = None) -> str:
    ctx = analyse_move(board, move)
    window = select_window(ctx, perspective)
    return render(ctx, window, eval_text=eval_text, size=size, theme=theme, badge=badge, subtitle=subtitle)


def render(ctx: MoveContext, window: Window, eval_text: Optional[str] = None,
           size: int = 600, theme: Theme = DEFAULT_THEME, badge: Optional[str] = None,
           subtitle: Optional[str] = None) -> str:
    """subtitle replaces the move description under the move (e.g. an opening's name)."""
    t = theme
    k = size / 600  # everything is laid out on a 600 grid, then scaled
    grid = _Grid(window, (58 * k, 118 * k, 520 * k, 430 * k), max_cell=105 * k)
    cell = grid.cell
    move = ctx.move
    out: List[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 {size} {size}">',
        f'<rect width="{size}" height="{size}" fill="{t.background}"/>',
        f'<text x="{36 * k:.1f}" y="{70 * k:.1f}" font-family="{FONT}" font-size="{54 * k:.1f}" '
        f'font-weight="500" fill="{t.title}">{escape(ctx.san)}</text>',
        f'<text x="{38 * k:.1f}" y="{104 * k:.1f}" font-family="{FONT}" font-size="{24 * k:.1f}" '
        f'fill="{t.subtitle}">{escape(subtitle or describe_move(ctx))}</text>',
    ]
    if eval_text or badge:
        # Top right: optional grey page label (e.g. "2/3", "Threat"), then the evaluation.
        spans = ""
        if badge:
            spans += f'<tspan fill="{t.coords}" font-size="{22 * k:.1f}">{escape(badge)}</tspan>'
        if eval_text:
            spans += f'<tspan fill="{t.arrow}">{"  " if badge else ""}{escape(eval_text)}</tspan>'
        out.append(f'<text x="{565 * k:.1f}" y="{66 * k:.1f}" text-anchor="end" font-family="{FONT}" '
                   f'font-size="{30 * k:.1f}" font-weight="500" xml:space="preserve">{spans}</text>')

    # Squares
    for f in window.files:
        for r in window.ranks:
            x, y = grid.origin(chess.square(f, r))
            fill = t.light_square if (f + r) % 2 else t.dark_square
            out.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{cell:.1f}" height="{cell:.1f}" fill="{fill}" '
                       f'stroke="{t.grid_line}" stroke-width="1.5"/>')

    # Folded gaps
    dash = f'stroke="{t.fold_line}" stroke-width="2" stroke-dasharray="4 8"'
    for i in range(1, len(window.files)):
        if abs(window.files[i] - window.files[i - 1]) > 1:
            x = grid.ox + (grid.fpos[i] - GAP / 2) * cell
            out.append(f'<line x1="{x:.1f}" y1="{grid.oy:.1f}" x2="{x:.1f}" y2="{grid.oy + grid.height:.1f}" {dash}/>')
    for j in range(1, len(window.ranks)):
        if abs(window.ranks[j] - window.ranks[j - 1]) > 1:
            y = grid.oy + (grid.rpos[j] - GAP / 2) * cell
            out.append(f'<line x1="{grid.ox:.1f}" y1="{y:.1f}" x2="{grid.ox + grid.width:.1f}" y2="{y:.1f}" {dash}/>')

    def highlight(square: chess.Square, color: str, opacity: float, width: float) -> None:
        x, y = grid.origin(square)
        out.append(f'<rect x="{x + width / 2:.1f}" y="{y + width / 2:.1f}" width="{cell - width:.1f}" '
                   f'height="{cell - width:.1f}" fill="{color}" fill-opacity="{opacity * 0.22:.3f}" '
                   f'stroke="{color}" stroke-opacity="{opacity}" stroke-width="{width:.1f}"/>')

    highlight(move.from_square, t.from_square, 1.0, 5 * k)
    highlight(move.to_square, t.to_square, 1.0, 5 * k)
    if ctx.castle_rook:
        highlight(ctx.castle_rook[0], t.from_square, 0.6, 3 * k)
        highlight(ctx.castle_rook[1], t.to_square, 0.6, 3 * k)

    def glyph(square: chess.Square, piece: chess.Piece, opacity: float) -> None:
        cx, cy = grid.centre(square)
        color = t.white_piece if piece.color == chess.WHITE else t.black_piece
        out.append(f'<text x="{cx:.1f}" y="{cy + cell * 0.04:.1f}" text-anchor="middle" dominant-baseline="central" '
                   f'font-family="{PIECE_FONT}" font-size="{cell * 0.74:.1f}" fill="{color}" '
                   f'opacity="{opacity}">{GLYPHS[piece.piece_type]}︎</text>')

    def ring(square: chess.Square, color: str) -> None:
        cx, cy = grid.centre(square)
        out.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{cell * 0.43:.1f}" fill="none" '
                   f'stroke="{color}" stroke-width="{4 * k:.1f}"/>')

    important = set(ctx.key_squares) | set(ctx.context)
    for square, piece in ctx.board.piece_map().items():
        if grid.origin(square) is not None:
            glyph(square, piece, 1.0 if square in important else t.dim_alpha)

    if ctx.captured_square is not None:
        ring(ctx.captured_square, t.danger)
    for square, role in ctx.context.items():
        if role == IN_CHECK:
            ring(square, t.danger)
    if ctx.captured_square != move.to_square:  # ghost of the piece on its new square
        ghost = chess.Piece(move.promotion, ctx.piece.color) if move.promotion else ctx.piece
        glyph(move.to_square, ghost, 0.35)
    for square, role in ctx.context.items():
        colour_name = ROLE_DOT.get(role) or ("danger" if role == GIVES_CHECK else None)
        if colour_name:
            cx, cy = grid.centre(square)
            out.append(f'<circle cx="{cx + cell * 0.34:.1f}" cy="{cy - cell * 0.34:.1f}" r="{cell * 0.08:.1f}" '
                       f'fill="{getattr(t, colour_name)}"/>')

    # Arrows
    a, b = grid.centre(move.from_square), grid.centre(move.to_square)
    width = max(7 * k, cell * 0.11)
    if ctx.piece.piece_type == chess.KNIGHT:
        df = abs(chess.square_file(move.to_square) - chess.square_file(move.from_square))
        dr = abs(chess.square_rank(move.to_square) - chess.square_rank(move.from_square))
        corner = (b[0], a[1]) if df > dr else (a[0], b[1])
        points = [_shorten(a, corner, cell * 0.3), corner, b]
    elif ctx.castle_rook:
        points = [(a[0] + cell * 0.3, a[1] + cell * 0.22), (b[0], b[1] + cell * 0.22)]
    else:
        points = [_shorten(a, b, cell * 0.32), _shorten(b, a, cell * 0.12)]
    points[-1] = _shorten(points[-1], points[-2], cell * 0.12)
    out.append(_arrow(points, t.arrow, width))
    if ctx.castle_rook:
        r1, r2 = grid.centre(ctx.castle_rook[0]), grid.centre(ctx.castle_rook[1])
        rook_pts = [(r1[0], r1[1] - cell * 0.3), (r2[0], r2[1] - cell * 0.3)]
        rook_pts = [_shorten(rook_pts[0], rook_pts[1], cell * 0.3), _shorten(rook_pts[1], rook_pts[0], cell * 0.1)]
        out.append(_arrow(rook_pts, t.arrow, width * 0.6, opacity=0.65))

    # Coordinates
    label = f'font-family="{FONT}" font-size="{22 * k:.1f}" font-weight="500" fill="{t.coords}" text-anchor="middle" dominant-baseline="central"'
    for i, f in enumerate(window.files):
        out.append(f'<text x="{grid.ox + (grid.fpos[i] + 0.5) * cell:.1f}" y="{grid.oy + grid.height + 22 * k:.1f}" '
                   f'{label}>{chess.FILE_NAMES[f]}</text>')
    for j, r in enumerate(window.ranks):
        out.append(f'<text x="{grid.ox - 22 * k:.1f}" y="{grid.oy + (grid.rpos[j] + 0.5) * cell:.1f}" {label}>{r + 1}</text>')

    out.append("</svg>")
    return "\n".join(out)
