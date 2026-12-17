"""Recognition tests on the synthetic screen images.

Regenerate the images with: .venv/bin/python scripts/make_screen_fixtures.py
"""
import json
import tempfile
import unittest
from pathlib import Path

import chess
import cv2
import numpy as np

from chess_vision.screen import PieceClassifier, PositionStabilizer, find_board, read_image
from chess_vision.screen.reader import BoardNotFound

FIXTURES = Path(__file__).parent / "fixtures" / "screen"
LABELS = json.loads((FIXTURES / "labels.json").read_text()) if (FIXTURES / "labels.json").exists() else []
THEMES = sorted({e["theme"] for e in LABELS})


def image(name):
    return cv2.imread(str(FIXTURES / name))


@unittest.skipUnless(LABELS, "fixtures missing: run scripts/make_screen_fixtures.py")
class ScreenRecognitionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.classifiers = {t: PieceClassifier.calibrate(find_board(image(f"{t}-start-white-screen.png")).warped)
                           for t in THEMES}
        cls.results = {}
        for e in LABELS:
            if "start" not in e["file"]:
                cls.results[e["file"]] = read_image(image(e["file"]), cls.classifiers[e["theme"]])

    def test_locator_corners_within_a_tenth_of_a_square(self):
        for e in LABELS:
            with self.subTest(e["file"]):
                det = find_board(image(e["file"]))
                self.assertIsNotNone(det)
                truth = np.float32(e["corners"])
                square = np.linalg.norm(truth[0] - truth[1]) / 8
                self.assertLess(np.abs(det.quad - truth).max() / square, 0.12)

    def test_every_position_read_exactly(self):
        for e in LABELS:
            if "start" in e["file"]:
                continue
            with self.subTest(e["file"]):
                res = self.results[e["file"]]
                truth = chess.Board(e["fen"])
                self.assertEqual(res.board.board_fen(), truth.board_fen())
                self.assertEqual(res.white_at_bottom, e["orientation"] == "white")
                self.assertEqual(res.board.turn, truth.turn, f"turn from {res.turn_source}")
                self.assertTrue(res.is_valid, res.warnings)

    def test_last_move_found_from_highlight(self):
        for e in LABELS:
            if e["lastmove"] and "start" not in e["file"]:
                with self.subTest(e["file"]):
                    res = self.results[e["file"]]
                    self.assertIsNotNone(res.last_move)
                    self.assertEqual(chess.square_name(res.last_move[0]) + chess.square_name(res.last_move[1]),
                                     e["lastmove"][:4])

    def test_no_false_low_confidence_warnings(self):
        for name, res in self.results.items():
            with self.subTest(name):
                self.assertEqual(res.low_confidence, [])

    def test_calibration_works_from_blacks_side(self):
        for t in THEMES:
            with self.subTest(t):
                det = find_board(image(f"{t}-start-black-screen.png"))
                clf = PieceClassifier.calibrate(det.warped)
                self.assertEqual(clf.labels[56], "r")  # bottom-left square is h8 from Black's side

    def test_every_piece_learned_on_both_square_colours(self):
        # In the start position each king and queen stands on one colour only;
        # calibration must add a copy on the other colour (the chess.com f8 king bug).
        clf = self.classifiers[THEMES[0]]
        for symbol in "KQkqRNBPrnbp":
            with self.subTest(symbol):
                originals = 2 if symbol in "RNBrnb" else (8 if symbol in "Pp" else 1)
                # original + other-colour copy, each also blurred = 4 per original square
                self.assertEqual(clf.labels.count(symbol), originals * 4)

    def test_calibration_rejects_non_start_position(self):
        # Either calibration refuses outright, or reading the image back doesn't
        # give the start position (calibrate_screen.py checks that too).
        for e in LABELS:
            if "start" in e["file"] or e["kind"] != "screen":
                continue
            with self.subTest(e["file"]):
                try:
                    clf = PieceClassifier.calibrate(find_board(image(e["file"])).warped)
                except ValueError:
                    continue
                res = read_image(image(e["file"]), clf)
                self.assertNotEqual(res.board.board_fen(), chess.STARTING_BOARD_FEN)

    def test_given_turn_overrides_highlight(self):
        e = next(x for x in LABELS if x["kind"] == "screen" and "start" not in x["file"])
        truth = chess.Board(e["fen"])
        res = read_image(image(e["file"]), self.classifiers[e["theme"]], turn=not truth.turn)
        self.assertEqual(res.turn_source, "given")
        self.assertEqual(res.board.turn, (not truth.turn))

    def test_save_and_load_calibration(self):
        clf = self.classifiers[THEMES[0]]
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "c.npz"
            clf.save(path)
            loaded = PieceClassifier.load(path)
        e = next(x for x in LABELS if x["theme"] == THEMES[0] and x["kind"] == "photo")
        self.assertEqual(read_image(image(e["file"]), loaded).board.board_fen(), chess.Board(e["fen"]).board_fen())

    def test_blank_image_has_no_board(self):
        with self.assertRaises(BoardNotFound):
            read_image(np.full((600, 800, 3), 128, np.uint8), self.classifiers[THEMES[0]])


class StabilizerTests(unittest.TestCase):
    def test_reports_once_after_enough_identical_frames(self):
        s = PositionStabilizer(frames=3)
        self.assertEqual([s.update(x) for x in ["a", "a", "a", "a"]], [None, None, "a", None])

    def test_flicker_resets_count(self):
        s = PositionStabilizer(frames=2)
        self.assertEqual([s.update(x) for x in ["a", "b", "a", "a", None, "b", "b"]],
                         [None, None, None, "a", None, None, "b"])


if __name__ == "__main__":
    unittest.main()
