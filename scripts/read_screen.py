"""Read the position from a screenshot or photo and suggest a move.

  .venv/bin/python scripts/read_screen.py --calib lichess game.png --recommend --open
  .venv/bin/python scripts/read_screen.py --calib glasses captures/glasses-20261213-040407.heic
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import chess  # noqa: E402
import cv2  # noqa: E402

from chess_vision.engine import Engine  # noqa: E402
from chess_vision.pipeline import suggest  # noqa: E402
from chess_vision.screen import (  # noqa: E402
    BoardNotFound, PieceClassifier, calibration_path, draw_debug, load_image, read_image,
)


def main() -> int:
    p = argparse.ArgumentParser(description="Read a chess position from the screen.")
    p.add_argument("image", help="screenshot or photo of the board")
    p.add_argument("--calib", required=True, help="calibration name from calibrate_screen.py")
    p.add_argument("--turn", choices=["w", "b"], help="whose move it is, if the site shows no last-move highlight")
    p.add_argument("--bottom", choices=["white", "black"], help="which side is at the bottom (default: detect)")
    p.add_argument("--recommend", action="store_true", help="ask Stockfish and draw the mini-board")
    p.add_argument("--time", type=float, default=0.5, help="Stockfish thinking time in seconds")
    p.add_argument("--out", default=str(ROOT / "out" / "screen.svg"), help="where to save the mini-board")
    p.add_argument("--debug", help="save a picture of what was read to this path")
    p.add_argument("--open", action="store_true", help="open the mini-board when done (macOS)")
    args = p.parse_args()

    path = calibration_path(args.calib)
    if not path.exists():
        print(f"No calibration called '{args.calib}'. Run calibrate_screen.py first.", file=sys.stderr)
        return 1
    clf = PieceClassifier.load(path)
    try:
        img = load_image(args.image)
    except FileNotFoundError as e:
        print(e, file=sys.stderr)
        return 1
    turn = {"w": chess.WHITE, "b": chess.BLACK, None: None}[args.turn]
    bottom = {"white": True, "black": False, None: None}[args.bottom]
    try:
        result = read_image(img, clf, turn=turn, white_at_bottom=bottom)
    except BoardNotFound as e:
        print(e, file=sys.stderr)
        return 1

    print(result.board)  # uppercase = White, lowercase = Black, White at the bottom
    print(f"FEN:        {result.fen}")
    print(f"To move:    {'White' if result.board.turn else 'Black'} (from {result.turn_source})")
    for w in result.warnings:
        print(f"Warning:    {w}")
    if args.debug:
        cv2.imwrite(args.debug, draw_debug(img, result))
        print(f"Debug:      {args.debug}")

    if args.recommend:
        if not result.is_valid:
            print("Not asking Stockfish: the position read isn't legal.", file=sys.stderr)
            return 1
        perspective = chess.WHITE if result.white_at_bottom else chess.BLACK
        with Engine() as engine:
            s = suggest(result.board, engine, think_time=args.time, perspective=perspective, out=Path(args.out))
        if s is None:
            print(f"Game over: {result.board.result(claim_draw=True)}")
            return 0
        print(s.summary())
        print(f"Saved:      {args.out}")
        if args.open:
            subprocess.run(["open", args.out], check=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
