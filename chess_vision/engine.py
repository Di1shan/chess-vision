"""Ask Stockfish for the best move in a position.

Uses python-chess's UCI support, so the only requirement is a Stockfish
binary. It is found via the STOCKFISH_PATH environment variable, then PATH,
then the Homebrew location.
"""
from __future__ import annotations

import os
import shutil
from dataclasses import dataclass
from typing import List, Optional

import chess
import chess.engine

HOMEBREW_PATHS = ["/opt/homebrew/bin/stockfish", "/usr/local/bin/stockfish"]


def find_stockfish() -> Optional[str]:
    candidates = [os.environ.get("STOCKFISH_PATH"), shutil.which("stockfish")] + HOMEBREW_PATHS
    for path in candidates:
        if path and os.path.isfile(path) and os.access(path, os.X_OK):
            return path
    return None


def format_score(score: chess.engine.PovScore, turn: chess.Color) -> str:
    """Score from the point of view of the side to move: '+0.4', '-1.2', 'M3', '-M2'."""
    pov = score.pov(turn)
    if pov.is_mate():
        mate = pov.mate()
        return f"M{mate}" if mate > 0 else f"-M{-mate}"
    cp = pov.score()
    return f"{cp / 100:+.1f}" if cp else "0.0"


@dataclass
class Recommendation:
    move: chess.Move
    san: str
    score: str
    depth: int
    pv: List[chess.Move]
    pv_san: str
    pov_score: Optional[chess.engine.PovScore] = None  # raw score, to show from any side


class Engine:
    """Use as a context manager so the Stockfish process is always closed."""

    def __init__(self, path: Optional[str] = None, threads: int = 2, hash_mb: int = 128):
        self.path = path or find_stockfish()
        if not self.path:
            raise FileNotFoundError("Stockfish not found. Install it with: brew install stockfish")
        self._engine = chess.engine.SimpleEngine.popen_uci(self.path)
        self._engine.configure({"Threads": threads, "Hash": hash_mb})
        self.name = self._engine.id.get("name", "Stockfish")

    def __enter__(self) -> "Engine":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def close(self) -> None:
        self._engine.quit()

    def best_move(self, board: chess.Board, think_time: float = 0.5,
                  depth: Optional[int] = None) -> Optional[Recommendation]:
        """Return the recommended move, or None if the game is over."""
        moves = self.top_moves(board, count=1, think_time=think_time, depth=depth)
        return moves[0] if moves else None

    def score_move(self, board: chess.Board, move: chess.Move, think_time: float = 0.15):
        """The engine's score for one given move (a PovScore), searching only that move."""
        info = self._engine.analyse(board, chess.engine.Limit(time=think_time), root_moves=[move])
        if isinstance(info, list):
            info = info[0]
        return info.get("score")

    def top_moves(self, board: chess.Board, count: int = 3, think_time: float = 0.5,
                  depth: Optional[int] = None) -> List[Recommendation]:
        """The `count` best moves, best first (fewer if there aren't that many legal moves)."""
        if board.is_game_over():
            return []
        limit = chess.engine.Limit(depth=depth) if depth else chess.engine.Limit(time=think_time)
        infos = self._engine.analyse(board, limit, multipv=count)
        if isinstance(infos, dict):  # one line only
            infos = [infos]
        out: List[Recommendation] = []
        for info in infos:
            pv = info.get("pv") or []
            if not pv:
                continue
            out.append(Recommendation(
                move=pv[0],
                san=board.san(pv[0]),
                score=format_score(info["score"], board.turn) if "score" in info else "",
                depth=info.get("depth", 0),
                pv=pv,
                pv_san=board.variation_san(pv[:6]),
                pov_score=info.get("score"),
            ))
        if not out:  # engine gave no line (rare): fall back to a plain move
            move = self._engine.play(board, limit).move
            out.append(Recommendation(move, board.san(move), "", 0, [move], board.san(move)))
        return out
