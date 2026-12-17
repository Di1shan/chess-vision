"""Glue: position -> Stockfish -> mini-board SVG."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import chess

from .engine import Engine, Recommendation, format_score
from .minboard import MoveContext, Window, analyse_move, describe_move, render, select_window
from .minboard.render_svg import BOOK_THEME, THREAT_THEME


@dataclass
class Suggestion:
    recommendation: Recommendation
    context: MoveContext
    window: Window
    svg: str

    def summary(self) -> str:
        rec = self.recommendation
        return (f"Best move:  {rec.san}   ({describe_move(self.context)})\n"
                f"Evaluation: {rec.score}   depth {rec.depth}\n"
                f"Main line:  {rec.pv_san}\n"
                f"Window:     {self.window.describe()}")


def suggest(board: chess.Board, engine: Engine, think_time: float = 0.5, depth: Optional[int] = None,
            perspective: Optional[chess.Color] = None, out: Optional[Path] = None) -> Optional[Suggestion]:
    """Best move as a mini-board, or None if the game is over."""
    rec = engine.best_move(board, think_time=think_time, depth=depth)
    if rec is None:
        return None
    ctx = analyse_move(board, rec.move)
    window = select_window(ctx, perspective)
    svg = render(ctx, window, eval_text=rec.score)
    if out:
        out = Path(out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(svg, encoding="utf-8")
    return Suggestion(rec, ctx, window, svg)


@dataclass
class Page:
    """One picture the glasses can show; the wearer swipes between pages."""
    key: str           # "alt1", "alt2", "alt3" or "threat"
    label: str         # "1/3", "Threat"
    san: str
    score: str         # always from the wearer's point of view
    description: str
    svg: str
    white_eval: Optional[float] = None  # pawns, + = White ahead (mate counts as ±10)
    colours: int = 0  # lens palette size (0: the default); fewer colours reach the glasses sooner
    move: str = ""      # the move in UCI (e2e4), for the glasses web app to draw itself
    board_fen: str = "" # the pieces the move is played from (for the threat: the opponent to move)

    def public(self) -> dict:
        return {"key": self.key, "label": self.label, "san": self.san,
                "score": self.score, "description": self.description,
                "move": self.move, "board_fen": self.board_fen}


def white_pawns(score) -> Optional[float]:
    """An engine score as pawns from White's side, mates capped at ±10 (for the graph)."""
    if score is None:
        return None
    white = score.white()
    if white.is_mate():
        return 10.0 if white.mate() > 0 else -10.0
    return round(max(-10.0, min(10.0, white.score() / 100)), 2)


def book_pages(board: chess.Board, book: Sequence[Tuple[str, str]], engine: Engine,
               perspective: Optional[chess.Color] = None) -> List[Page]:
    """Pages for opening moves: (opening name, SAN) pairs, scored by a quick engine look."""
    view = board.turn if perspective is None else perspective
    pages: List[Page] = []
    for i, (name, san) in enumerate(book, 1):
        move = board.parse_san(san)
        pov = engine.score_move(board, move)
        score = format_score(pov, board.turn) if pov is not None else ""
        label = f"Book {i}/{len(book)}" if len(book) > 1 else "Book"
        ctx = analyse_move(board, move)
        svg = render(ctx, select_window(ctx, view), eval_text=score, theme=BOOK_THEME, badge=label, subtitle=name)
        pages.append(Page(f"book{i}", label, board.san(move), score, name, svg, white_eval=white_pawns(pov),
                          move=move.uci(), board_fen=board.board_fen()))
    return pages


def suggest_pages(board: chess.Board, engine: Engine, think_time: float = 0.5,
                  perspective: Optional[chess.Color] = None, alternatives: int = 3,
                  threat: bool = True, book: Sequence[Tuple[str, str]] = (),
                  out_of_book: bool = False) -> List[Page]:
    """In an opening, only its book moves. Otherwise Stockfish's best moves (best first), then the opponent's threat.
    Empty if the game is over. out_of_book: say so on Stockfish's first page."""
    if board.is_game_over():
        return []
    view = board.turn if perspective is None else perspective
    if book:
        # In an opening: just its moves. Stockfish's picks and the threat page come back
        # once you're out of book.
        return book_pages(board, book, engine, perspective)
    pages: List[Page] = []
    recs = engine.top_moves(board, count=alternatives, think_time=think_time)
    for i, rec in enumerate(recs, 1):
        label = f"{i}/{len(recs)}"
        ctx = analyse_move(board, rec.move)
        note = "Out of book · " + describe_move(ctx) if out_of_book and i == 1 else None
        svg = render(ctx, select_window(ctx, view), eval_text=rec.score,
                     badge=label if len(recs) > 1 else None, subtitle=note)
        pages.append(Page(f"alt{i}", label, rec.san, rec.score, note or describe_move(ctx), svg,
                          white_eval=white_pawns(rec.pov_score), move=rec.move.uci(),
                          board_fen=board.board_fen()))
    if threat:
        page = threat_page(board, engine, think_time, view)
        if page:
            pages.append(page)
    return pages


def threat_page(board: chess.Board, engine: Engine, think_time: float,
                perspective: chess.Color) -> Optional[Page]:
    """What the opponent would play if it were their move right now.

    Found by letting the side to move "pass" (a null move) and asking
    Stockfish for the opponent's best reply. Not possible while in check.
    """
    if board.is_check():
        return None
    # Same pieces, other side to move (no move history, so the engine isn't sent a null move).
    passed = board.copy(stack=False)
    passed.turn = not board.turn
    passed.ep_square = None
    if not passed.is_valid() or passed.is_game_over() or passed.is_check():
        return None
    recs = engine.top_moves(passed, count=1, think_time=think_time)
    if not recs:
        return None
    rec = recs[0]
    score = format_score(rec.pov_score, board.turn) if rec.pov_score is not None else ""
    ctx = analyse_move(passed, rec.move)
    svg = render(ctx, select_window(ctx, perspective), eval_text=score, theme=THREAT_THEME, badge="Threat")
    return Page("threat", "Threat", rec.san, score, "Threat: " + describe_move(ctx), svg,
                move=rec.move.uci(), board_fen=passed.board_fen())
