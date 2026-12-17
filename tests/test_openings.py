import random
import tempfile
import unittest
from pathlib import Path

import chess

from chess_vision.openings import BY_NAME, OPENINGS, Book, names_for

W, B = chess.WHITE, chess.BLACK


class BookTests(unittest.TestCase):
    def test_every_line_is_legal(self):
        for o in OPENINGS:
            board = chess.Board()
            for san in o.moves:
                board.push_san(san)

    def test_white_gets_three_different_first_moves_when_possible(self):
        book = Book(allowed=["Italian Game", "Scotch Game", "Queen's Gambit", "English Opening"], rng=random.Random(1))
        moves = book.moves([], [W])
        self.assertEqual(len(moves), 3)
        # Italian and Scotch share 1.e4: three different moves exist, so no repeat is shown.
        self.assertEqual(len({m.san for m in moves}), 3)

    def test_repeats_fill_spare_places(self):
        book = Book(allowed=["Italian Game", "Scotch Game", "Ruy Lopez"], rng=random.Random(2))
        self.assertEqual([m.san for m in book.moves([], [W])], ["e4", "e4", "e4"])

    def test_black_follows_whites_first_move(self):
        book = Book(rng=random.Random(3))
        names = {m.opening.name for m in book.moves(["e4"], [B])}
        self.assertTrue(names <= {"Sicilian Defence", "French Defence", "Caro-Kann Defence", "Scandinavian Defence"})
        self.assertTrue(names)
        d4 = {m.opening.name for m in book.moves(["d4"], [B])}
        self.assertTrue(d4 <= {"King's Indian Defence", "Queen's Gambit Declined", "Slav Defence", "Nimzo-Indian Defence"})

    def test_nothing_on_the_opponents_turn_or_out_of_book(self):
        book = Book()
        self.assertEqual(book.moves(["e4"], [W]), [])
        self.assertEqual(book.moves(["a3"], [B]), [])

    def test_inside_an_opening(self):
        book = Book(allowed=["Italian Game"])
        self.assertEqual([m.san for m in book.moves("e4 e5 Nf3 Nc6".split(), [W])], ["Bc4"])
        self.assertEqual(book.moves("e4 e5 Nf3 Nd4".split(), [W]) if False else book.moves("e4 e5 Nf3 d6".split(), [W]), [])

    def test_shuffle_changes_the_order(self):
        book = Book(rng=random.Random(4))
        orders = set()
        for _ in range(10):
            book.shuffle()
            orders.add(tuple(book.order))
        self.assertGreater(len(orders), 1)

    def test_disabled(self):
        self.assertEqual(Book(enabled=False).moves([], [W]), [])

    def test_names_for_each_side(self):
        self.assertIn("Queen's Gambit", names_for(W))
        self.assertIn("Sicilian Defence", names_for(B))
        self.assertEqual(BY_NAME["Sicilian Defence"].side, B)


class FakeEngine:
    """Enough of Engine for the pipeline: fixed top moves and scores."""
    name = "Fake"

    def top_moves(self, board, count=3, think_time=0.5):
        from chess_vision.engine import Recommendation
        out = []
        for move in list(board.legal_moves)[:count]:
            score = chess.engine.PovScore(chess.engine.Cp(20), board.turn)
            out.append(Recommendation(move, board.san(move), "+0.2", 10, [move], board.san(move), score))
        return out

    def score_move(self, board, move, think_time=0.15):
        return chess.engine.PovScore(chess.engine.Cp(30), board.turn)

    def close(self):
        pass


class AnalyzerOpeningTests(unittest.TestCase):
    def setUp(self):
        from chess_vision.photo import PhotoAnalyzer
        from chess_vision.screen.watcher import StateBox
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.box = StateBox()
        self.a = PhotoAnalyzer(self.box, FakeEngine(), [W], Path(self.tmp.name) / "g.npz", log=lambda _: None)

    def test_only_book_pages_in_an_opening(self):
        self.a._start_game(from_start=True)
        self.a._suggest(chess.Board())
        keys = [p["key"] for p in self.box.get().pages]
        self.assertEqual(keys, ["book1", "book2", "book3"])  # only the openings while in book
        self.assertTrue(self.a.in_book)
        self.assertTrue(self.box.get().pages[0]["label"].startswith("Book"))

    def test_out_of_book_is_said_once(self):
        self.a.update_openings(allowed=["Italian Game"])
        self.a._start_game(from_start=True)
        self.a._suggest(chess.Board())
        self.a.moves = "e4 d5".split()  # the opponent left the Italian
        board = chess.Board()
        for m in self.a.moves:
            board.push_san(m)
        self.a._suggest(board)
        first = self.box.get().pages[0]
        self.assertEqual(first["key"], "alt1")
        self.assertTrue(first["description"].startswith("Out of book"))
        self.a._suggest(board)
        self.assertFalse(self.box.get().pages[0]["description"].startswith("Out of book"))

    def test_no_book_when_the_game_was_picked_up_midway(self):
        self.a._start_game(from_start=False)
        self.a._suggest(chess.Board())
        self.assertEqual(self.box.get().pages[0]["key"], "alt1")

    def test_choices_are_saved(self):
        from chess_vision.photo import PhotoAnalyzer
        from chess_vision.screen.watcher import StateBox
        self.a.update_openings(enabled=False, allowed=["London System"])
        again = PhotoAnalyzer(StateBox(), FakeEngine(), [W], Path(self.tmp.name) / "g.npz", log=lambda _: None)
        self.assertFalse(again.book.enabled)
        self.assertEqual(again.book.allowed, {"London System"})
        info = again.info()["openings"]
        self.assertTrue(any(o["name"] == "London System" and o["on"] for o in info["white"]))


if __name__ == "__main__":
    unittest.main()
