import random
import tempfile
import unittest
from pathlib import Path

import chess

from chess_vision import training as tr
from chess_vision.engine import Engine
from chess_vision.photo import PhotoAnalyzer
from chess_vision.screen.board_model import PIECES, SquareModel
from chess_vision.screen.watcher import StateBox
from tests.test_photo import photo_bytes


class ArrangementTests(unittest.TestCase):
    def test_moves_ten_pieces_and_keeps_kings_and_pawn_rules(self):
        fen, emptied, filled = tr.next_arrangement(chess.STARTING_BOARD_FEN, random.Random(1))
        board = chess.Board(None)
        board.set_board_fen(fen)
        self.assertEqual(len(filled), tr.MOVES_EACH)
        self.assertEqual(len(board.piece_map()), 32)
        self.assertEqual(board.piece_at(chess.E1), chess.Piece(chess.KING, chess.WHITE))
        self.assertEqual(board.piece_at(chess.E8), chess.Piece(chess.KING, chess.BLACK))
        for sq, p in board.piece_map().items():
            if p.piece_type == chess.PAWN:
                self.assertNotIn(chess.square_rank(sq), (0, 7))
        for name in emptied:
            self.assertIsNone(board.piece_at(chess.parse_square(name)))

    def test_square_labels_follow_the_side(self):
        white = tr.square_labels(chess.STARTING_BOARD_FEN, True)
        black = tr.square_labels(chess.STARTING_BOARD_FEN, False)
        self.assertEqual(white[56:], list("RNBQKBNR"))  # bottom row from White's seat
        self.assertEqual(black[56:], list("rnbkqbnr"))  # from Black's seat, h-file on the left

    def test_misread_notes(self):
        truth = tr.square_labels(chess.STARTING_BOARD_FEN, True)
        read = list(truth)
        read[58] = "P"   # c1 bishop read as a pawn
        read[0] = "."    # a8 rook missed
        right, notes = tr.describe_misreads(truth, read, True)
        self.assertEqual(right, 30)
        self.assertIn("bishop on c1 read as a pawn", notes)
        self.assertIn("a8 read as empty", notes)

    def test_lens_picture(self):
        svg = tr.lens_svg(chess.STARTING_BOARD_FEN, False, ["e2"], ["e4"])
        self.assertIn("<svg", svg)


class SquareModelTests(unittest.TestCase):
    def test_learns_separable_pieces(self):
        rng = __import__("numpy").random.default_rng(0)
        centres = rng.normal(size=(len(PIECES), 16)) * 4
        x = __import__("numpy").vstack([c + rng.normal(size=(20, 16)) for c in centres])
        y = [p for p in PIECES for _ in range(20)]
        model = SquareModel.fit(x, y)
        guess = model.probabilities(centres).argmax(1)
        self.assertEqual([PIECES[i] for i in guess], PIECES)


class TrainingModeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = Engine()

    @classmethod
    def tearDownClass(cls):
        cls.engine.close()

    def test_a_training_pinch_is_saved_and_moves_on(self):
        with tempfile.TemporaryDirectory() as tmp:
            a = PhotoAnalyzer(StateBox(), self.engine, [chess.WHITE], Path(tmp) / "glasses.npz",
                              think_time=0.1, log=lambda _: None, use_vision=False)
            a.start_training("white")
            first = a.info()["training"]
            self.assertTrue(first["active"])
            self.assertEqual(a.box.get().status, "training")
            result = a.handle(photo_bytes("blue-start-white-screen.png"))
            self.assertTrue(result.ok, result.message)
            after = a.info()["training"]
            self.assertEqual((after["done"], after["n"], after["white"]), (1, 2, 1))
            self.assertTrue(after["last"]["ok"])
            self.assertEqual(len(a.training.examples()), 1)
            # Not enough arrangements yet (and no physical calibration): training says why.
            self.assertIn("error", a.train())
            a.stop_training()
            self.assertFalse(a.info()["training"]["active"])

    def test_a_training_photo_that_doesnt_match_is_refused_once(self):
        """Many squares differing from the plan: not saved; the same squares again: saved."""
        class EmptyReader:  # reads every square as empty: about 30 squares differ
            model = colour_model = None

            def classify_board(self, view):
                return [[type("G", (), {"label": "."})() for _ in range(8)] for _ in range(8)]

        with tempfile.TemporaryDirectory() as tmp:
            a = PhotoAnalyzer(StateBox(), self.engine, [chess.WHITE], Path(tmp) / "glasses.npz",
                              think_time=0.1, log=lambda _: None, use_vision=False)
            a.start_training("white")
            a.board_vision = EmptyReader()
            first = a.handle(photo_bytes("blue-start-white-screen.png"))
            self.assertFalse(first.ok)
            self.assertIn("don't match arrangement 1", first.message)
            self.assertEqual(len(a.training.examples()), 0)
            again = a.handle(photo_bytes("blue-start-white-screen.png"))
            self.assertTrue(again.ok, again.message)
            self.assertEqual(len(a.training.examples()), 1)


if __name__ == "__main__":
    unittest.main()


class FromStartTests(unittest.TestCase):
    def test_after_a_reset_the_next_arrangement_starts_from_the_start(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = tr.TrainingSession(Path(tmp))
            t.start("white")
            t.advance()
            t.from_start()
            board = chess.Board(None)
            board.set_board_fen(t.fen)
            start = chess.Board().piece_map()
            moved = [sq for sq in start if board.piece_at(sq) != start[sq]]
            self.assertEqual(len(moved), tr.MOVES_EACH)  # only the 10 moved pieces differ from the start


class OccupancyMatchTests(unittest.TestCase):
    def test_follows_moves_despite_misnamed_pieces(self):
        from chess_vision.photo import match_by_occupancy
        game = chess.Board()
        truth = chess.Board()
        for m in ["c4", "e5", "Nf3"]:
            truth.push_san(m)
        photo = chess.Board(truth.fen())
        # The reader names several back-rank pieces wrongly, but every occupied square is right.
        for sq, wrong in [(chess.B1, "P"), (chess.F1, "Q"), (chess.H8, "n"), (chess.C1, "K")]:
            photo.set_piece_at(sq, chess.Piece.from_symbol(wrong))
        found = match_by_occupancy(game, photo, set())
        self.assertIsNotNone(found)
        self.assertEqual(found.board.board_fen(), truth.board_fen())
        self.assertEqual(len(found.board.move_stack), 3)

    def test_doubtful_squares_are_not_compared(self):
        from chess_vision.photo import match_by_occupancy
        photo = chess.Board()
        photo.remove_piece_at(chess.B1)  # far knight hidden behind the pawns
        found = match_by_occupancy(chess.Board(), photo, set(), doubtful={chess.B1: True})
        self.assertEqual(found.board.board_fen(), chess.STARTING_BOARD_FEN)
