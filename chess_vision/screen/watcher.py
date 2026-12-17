"""Background loop: watch the Mac screen, and keep the latest suggestion ready.

Used by the glasses server (and the terminal watcher). The state is a small
dict plus the latest mini-board PNG, read safely from other threads.
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, Dict, List, Optional, Tuple

import chess

from ..engine import Engine
from ..minboard.examples import EXAMPLES
from ..minboard.raster import svg_to_png
from ..pipeline import Page, suggest_pages


@dataclass
class WatchState:
    id: int = 0                 # bumps whenever anything shown changes
    status: str = "starting"    # starting | no-board | unreadable | waiting | suggestion | game-over | error
    message: str = ""
    san: str = ""
    uci: str = ""
    score: str = ""
    description: str = ""
    fen: str = ""
    to_move: str = ""
    updated: float = field(default_factory=time.time)
    png: Optional[bytes] = None                           # first page (the best move)
    pages: List[dict] = field(default_factory=list)       # key, label, san, score, description
    pngs: Dict[str, bytes] = field(default_factory=dict)  # page key -> PNG

    def public(self) -> dict:
        d = {k: v for k, v in self.__dict__.items() if k not in ("png", "pngs")}
        d["has_image"] = self.png is not None
        return d


# Fields that clear whatever the glasses are showing.
NOTHING_SHOWN = dict(png=None, pages=[], pngs={}, san="", uci="", score="", description="")


def render_pages(pages: List[Page]) -> dict:
    """State fields for a set of pages, rendering their PNGs in parallel."""
    with ThreadPoolExecutor(max_workers=4) as pool:
        pngs = dict(zip([p.key for p in pages], pool.map(lambda p: svg_to_png(p.svg, colours=p.colours), pages)))
    best = pages[0]
    return dict(png=pngs[best.key], pngs=pngs, pages=[p.public() for p in pages],
                san=best.san, score=best.score, description=best.description)


class StateBox:
    """Thread-safe holder; every change gets a new id so clients can poll cheaply."""

    def __init__(self):
        self._lock = threading.Lock()
        self._state = WatchState()

    def get(self) -> WatchState:
        with self._lock:
            return self._state

    def set(self, **changes) -> None:
        with self._lock:
            current = {k: v for k, v in self._state.__dict__.items() if k not in ("id", "updated")}
            if all(current.get(k) == v for k, v in changes.items()):
                return  # nothing new: keep the id so clients don't redraw
            new = WatchState(**{**current, **changes}, id=self._state.id + 1, updated=time.time())
            self._state = new


TRUSTED_TURN_SOURCES = ("last-move highlight", "check", "given")


def resolve_position(previous: Optional[chess.Board], read: chess.Board,
                     turn_source: str) -> Tuple[Optional[chess.Board], str]:
    """Decide the full position (including whose turn it is) for a newly read board.

    In order of trust:
    1. Follow the game: if the pieces are exactly one legal move on from the
       last position we were sure about, that move was played. This also keeps
       castling and en passant rights correct.
    2. Direct evidence on screen: the last-move highlight, or a king in check.
    3. The starting position is always White to move.
    Otherwise return None: better to show nothing than a move for the wrong side.
    """
    if previous is not None:
        if previous.board_fen() == read.board_fen():
            return previous, "unchanged"
        for move in previous.legal_moves:
            after = previous.copy(stack=False)
            after.push(move)
            if after.board_fen() == read.board_fen():
                return after, f"followed {previous.san(move)}"
    if turn_source in TRUSTED_TURN_SOURCES:
        return read, turn_source
    if read.board_fen() == chess.STARTING_BOARD_FEN:
        return chess.Board(), "starting position"
    return None, "unsure"


class DemoCycler(threading.Thread):
    """Shows the example moves in turn: tests the glasses without a game on screen."""

    def __init__(self, box: StateBox, every: float = 15.0, think_time: float = 0.3,
                 log: Callable[[str], None] = print):
        super().__init__(daemon=True)
        self.box, self.every, self.think_time, self.log = box, every, think_time, log
        self._stop = threading.Event()

    def stop(self) -> None:
        self._stop.set()

    def run(self) -> None:
        # Analyse every example position up front, so each demo step has all its pages.
        prepared = []
        with Engine() as engine:
            for ex in EXAMPLES:
                board = chess.Board(ex.fen)
                pages = suggest_pages(board, engine, think_time=self.think_time)
                prepared.append((ex, board, render_pages(pages)))
        i = 0
        while not self._stop.is_set():
            ex, board, fields = prepared[i % len(prepared)]
            self.box.set(status="suggestion", message=f"Demo: {ex.title}", fen=board.fen(),
                         to_move="white" if board.turn else "black", **fields)
            self.log("demo: " + "  ".join(f"{p['label']} {p['san']}" for p in fields["pages"]))
            i += 1
            self._stop.wait(self.every)
