"""Position in, best move out, mini-board saved.

Examples (from the project folder):
  .venv/bin/python scripts/recommend.py "r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4"
  .venv/bin/python scripts/recommend.py start --time 1 --out out/move.svg --open
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import chess  # noqa: E402

from chess_vision.engine import Engine  # noqa: E402
from chess_vision.pipeline import suggest  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser(description="Recommend a move and draw the mini-board.")
    p.add_argument("fen", help='FEN string, or "start" for the starting position')
    p.add_argument("--time", type=float, default=0.5, help="seconds Stockfish thinks (default 0.5)")
    p.add_argument("--depth", type=int, help="search depth instead of time")
    p.add_argument("--side", choices=["auto", "white", "black"], default="auto",
                   help="which side the board is drawn from (default: side to move)")
    p.add_argument("--out", default=str(ROOT / "out" / "recommendation.svg"), help="where to save the SVG")
    p.add_argument("--open", action="store_true", help="open the SVG when done (macOS)")
    args = p.parse_args()

    try:
        board = chess.Board() if args.fen == "start" else chess.Board(args.fen)
    except ValueError as e:
        print(f"That FEN isn't valid: {e}", file=sys.stderr)
        return 2
    if not board.is_valid():
        print(f"That position isn't legal: {board.status()!r}", file=sys.stderr)
        return 2

    perspective = {"auto": None, "white": chess.WHITE, "black": chess.BLACK}[args.side]
    out = Path(args.out)
    with Engine() as engine:
        result = suggest(board, engine, think_time=args.time, depth=args.depth, perspective=perspective, out=out)
    if result is None:
        print(f"Game over: {board.result(claim_draw=True)}")
        return 0
    print(result.summary())
    print(f"Saved:      {out}")
    if args.open:
        subprocess.run(["open", str(out)], check=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
