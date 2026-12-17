"""Apple Vision piece recognition (skipped where the Vision helper can't be built)."""
import json
import tempfile
import unittest
from pathlib import Path

import chess
import cv2

from chess_vision.screen.reader import locate, read_board
from chess_vision.screen.vision_classifier import VisionClassifier, tone_split, vision_path
from chess_vision.vision.featureprint import available

FIXTURES = Path(__file__).parent / "fixtures" / "screen"
LABELS = json.loads((FIXTURES / "labels.json").read_text())
LABELS = {e["file"]: e for e in LABELS} if isinstance(LABELS, list) else LABELS


class ToneSplitTests(unittest.TestCase):
    def test_finds_light_and_dark_pieces(self):
        cut, gap = tone_split([200, 210, 190, 205, 80, 90, 85, 95])
        self.assertTrue(95 < cut < 190)
        self.assertGreater(gap, 0)

    def test_no_split_when_all_alike(self):
        self.assertIsNone(tone_split([120, 125, 122, 128, 124]))


@unittest.skipUnless(available(), "Apple Vision helper not available")
class VisionClassifierTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.clf = VisionClassifier.calibrate(locate(cv2.imread(str(FIXTURES / "blue-start-white-screen.png"))).warped)

    def test_reads_every_screenshot_exactly(self):
        for name, e in LABELS.items():
            if e.get("theme") != "blue" or e["kind"] != "screen":
                continue
            det = locate(cv2.imread(str(FIXTURES / name)))
            read = read_board(det.warped, self.clf, det)
            self.assertEqual(read.board.board_fen(), e["board_fen"], name)

    def test_reads_camera_photos_almost_exactly(self):
        wrong = total = 0
        for name, e in LABELS.items():
            if e.get("theme") != "blue" or e["kind"] != "photo":
                continue
            det = locate(cv2.imread(str(FIXTURES / name)))
            read = read_board(det.warped, self.clf, det)
            truth = chess.Board(None)
            truth.set_board_fen(e["board_fen"])
            wrong += sum(1 for sq in chess.SQUARES if read.board.piece_at(sq) != truth.piece_at(sq))
            total += 64
        self.assertLessEqual(wrong, 8, f"{wrong} of {total} squares wrong")

    def test_save_load_and_learn(self):
        det = locate(cv2.imread(str(FIXTURES / "blue-start-white-screen.png")))
        clf = VisionClassifier.calibrate(det.warped)
        self.assertEqual(clf.photo_count, 1)
        clf.learn(det.warped, [(0, 4, "k")])
        with tempfile.TemporaryDirectory() as d:
            path = vision_path(Path(d) / "glasses.npz")
            self.assertEqual(path.name, "glasses-vision.npz")
            clf.save(path)
            again = VisionClassifier.load(path)
        self.assertEqual(again.learned_count, 1)
        self.assertEqual(again.photo_count, 1)
        self.assertEqual(len(again.labels), len(clf.labels))


if __name__ == "__main__":
    unittest.main()
