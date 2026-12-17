"""Teach Chess Vision your site's pieces and board colours (once per theme).

Pass a screenshot or photo of the starting position (either side at the
bottom). The glasses server also calibrates itself from the first pinch photo.

  .venv/bin/python scripts/calibrate_screen.py --name lichess start.png
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402

from chess_vision.screen import (  # noqa: E402
    BoardNotFound, PieceClassifier, calibration_path, draw_debug, load_image, locate, read_board,
)

START = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR"


def main() -> int:
    p = argparse.ArgumentParser(description="Calibrate the piece recogniser from a starting-position screenshot.")
    p.add_argument("image", help="screenshot or photo of the starting position")
    p.add_argument("--name", required=True, help="name for this theme, e.g. lichess or chesscom")
    p.add_argument("--debug", help="save a picture of what was found to this path")
    args = p.parse_args()

    try:
        img = load_image(args.image)
    except FileNotFoundError as e:
        print(e, file=sys.stderr)
        return 1
    try:
        detection = locate(img)
        clf = PieceClassifier.calibrate(detection.warped, name=args.name)
    except (BoardNotFound, ValueError) as e:
        print(e, file=sys.stderr)
        return 1

    # Check: reading the same board back must give the starting position.
    result = read_board(detection.warped, clf, detection)
    if args.debug:
        cv2.imwrite(args.debug, draw_debug(img, result))
        print(f"Debug picture: {args.debug}")
    if result.board.board_fen() != START:
        print(f"Calibration check failed: read back {result.board.board_fen()}. "
              "Is the starting position on screen?", file=sys.stderr)
        return 1

    path = calibration_path(args.name)
    clf.save(path)
    side = "White" if result.white_at_bottom else "Black"
    print(f"Calibrated '{args.name}' ({side} at the bottom). Saved {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
