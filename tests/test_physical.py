"""Physical boards: following a game by empty / white / black, and picking one up halfway."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import chess
import numpy as np

from chess_vision import physical as ph
from chess_vision import training as tr
from chess_vision.screen.board_model import CLASSES, COLOURS, SquareModel, colour_of
from chess_vision.screen.reader import image_to_square


def probs_for(board: chess.Board, white_at_bottom: bool = True, sure: float = 0.95,
              colour_wrong=(), piece_wrong=None, doubtful=()):
    """What a reader would give for `board`: image-order colour and piece likelihoods.
    colour_wrong: squares read as the wrong one of empty/white/black (confidently);
    piece_wrong: {square: symbol} named wrongly (same colour); doubtful: squares read 50/50."""
    piece_wrong = piece_wrong or {}
    colours = np.zeros((64, 3))
    pieces = np.full((64, len(CLASSES)), 0.01)
    for i in range(64):
        sq = image_to_square(i // 8, i % 8, white_at_bottom)
        piece = board.piece_at(sq)
        label = piece.symbol() if piece else "."
        state = "WB.".index(colour_of(label))
        if sq in colour_wrong:
            state = (state + 1) % 3
            label = {0: "P", 1: "p", 2: "."}[state]
        colours[i] = (1 - sure) / 2
        colours[i][state] = sure
        if sq in doubtful:
            colours[i] = [0.4, 0.2, 0.4] if state != 1 else [0.2, 0.4, 0.4]
        pieces[i][CLASSES.index(piece_wrong.get(sq, label))] = 0.6
        pieces[i] /= pieces[i].sum()
    return colours, pieces


def after(*sans: str) -> chess.Board:
    b = chess.Board()
    for s in sans:
        b.push_san(s)
    return b


class ColourMatchTests(unittest.TestCase):
    def test_follows_a_move(self):
        c, p = probs_for(after("e4"))
        found = ph.match_by_colours(chess.Board(), c, p, True)
        self.assertEqual([m.uci() for m in found.board.move_stack], ["e2e4"])
        self.assertTrue(found.clean)

    def test_a_longer_way_to_the_same_pieces_is_not_a_rival(self):
        """e4 e5 could also be e3 e5 e4: the same answer, so it mustn't make the photo ambiguous."""
        c, p = probs_for(after("e4", "e5"))
        found = ph.match_by_colours(chess.Board(), c, p, True)
        self.assertEqual([m.uci() for m in found.board.move_stack], ["e2e4", "e7e5"])

    def test_capture_is_seen_by_colour(self):
        """Bxa5 leaves the same squares occupied; only the colour on a5 changes."""
        start = after("e4", "e5", "Nf3", "c6", "d4", "Qa5+", "Bd2", "Nf6")
        c, p = probs_for(after("e4", "e5", "Nf3", "c6", "d4", "Qa5+", "Bd2", "Nf6", "Bxa5"))
        found = ph.match_by_colours(start, c, p, True)
        self.assertEqual(found.board.move_stack[-1].uci(), "d2a5")

    def test_black_at_the_bottom(self):
        c, p = probs_for(after("d4", "Nf6"), white_at_bottom=False)
        found = ph.match_by_colours(chess.Board(), c, p, False)
        self.assertEqual(found.board.board_fen(), after("d4", "Nf6").board_fen())

    def test_one_confident_misread_is_corrected(self):
        c, p = probs_for(after("e4", "e5", "Nf3"), colour_wrong={chess.H8})
        found = ph.match_by_colours(after("e4", "e5"), c, p, True)
        self.assertEqual(found.board.board_fen(), after("e4", "e5", "Nf3").board_fen())
        self.assertEqual(found.corrected, [chess.H8])
        self.assertFalse(found.clean)

    def test_misnamed_pieces_dont_matter(self):
        c, p = probs_for(after("Nf3"), piece_wrong={chess.F3: "Q", chess.B1: "P", chess.E1: "Q"})
        found = ph.match_by_colours(chess.Board(), c, p, True)
        self.assertEqual(found.board.board_fen(), after("Nf3").board_fen())

    def test_a_photo_that_fits_nothing_is_refused(self):
        wrong = after("e4")
        c, p = probs_for(wrong, colour_wrong={chess.A2, chess.B2, chess.C2, chess.D2, chess.F2, chess.G2})
        self.assertIsNone(ph.match_by_colours(chess.Board(), c, p, True))

    def test_catches_up_several_moves(self):
        c, p = probs_for(after("e4", "e5", "Nf3", "Nc6"))
        found = ph.match_by_colours(chess.Board(), c, p, True)
        self.assertEqual(len(found.board.move_stack), 4)

    def test_queening_is_assumed(self):
        start = chess.Board("8/4P3/8/8/8/8/k7/4K3 w - - 0 1")
        target = chess.Board("4Q3/8/8/8/8/8/k7/4K3 b - - 0 1")
        c, p = probs_for(target)
        found = ph.match_by_colours(start, c, p, True)
        self.assertEqual(found.board.move_stack[0].promotion, chess.QUEEN)


class DecodeTests(unittest.TestCase):
    def logs(self, board, **kw):
        c, p = probs_for(board, **kw)
        return np.log(ph.by_square(c, True)), np.log(ph.by_square(p, True))

    def test_reads_a_position_as_read(self):
        board = after("e4", "c5", "Nf3", "d6")
        decoded, unsure = ph.decode_position(*self.logs(board))
        self.assertEqual(decoded.board_fen(), board.board_fen())
        self.assertEqual(unsure, [])

    def test_one_king_a_side(self):
        board = after("e4")
        lc, lp = self.logs(board, piece_wrong={chess.D1: "K"})  # the queen looks like a king
        decoded, _ = ph.decode_position(lc, lp)
        self.assertEqual(len(decoded.pieces(chess.KING, chess.WHITE)), 1)

    def test_no_pawns_on_the_back_ranks(self):
        board = after("e4")
        lc, lp = self.logs(board, piece_wrong={chess.B1: "P"})
        decoded, _ = ph.decode_position(lc, lp)
        self.assertNotEqual(decoded.piece_at(chess.B1).piece_type, chess.PAWN)

    def test_seventeen_pieces_drops_the_least_certain(self):
        board = chess.Board()
        lc, lp = self.logs(board, colour_wrong={chess.E4})  # an empty square read as a white piece
        lc[chess.E4] = np.log([0.6, 0.1, 0.3])  # ...but not confidently
        decoded, unsure = ph.decode_position(lc, lp)
        self.assertIsNone(decoded.piece_at(chess.E4))
        self.assertIn(chess.E4, unsure)

    def test_unclear_piece_is_in_doubt(self):
        board = after("e4")
        lc, lp = self.logs(board)
        lp[chess.G1] = np.log(np.full(len(CLASSES), 1 / len(CLASSES)))
        _, unsure = ph.decode_position(lc, lp)
        self.assertIn(chess.G1, unsure)


class PickupTests(unittest.TestCase):
    def test_two_agreeing_photos_settle_it(self):
        board = after("e4", "c5", "Nf3")
        c, p = probs_for(board)
        pick = ph.Pickup(True)
        pick.add(c, p)
        self.assertFalse(pick.settled)  # one photo isn't enough
        pick.add(c, p)
        self.assertTrue(pick.settled)
        self.assertEqual(pick.board_fen, board.board_fen())

    def test_a_move_in_between_starts_over(self):
        pick = ph.Pickup(True)
        pick.add(*probs_for(after("e4", "c5")))
        pick.add(*probs_for(after("e4", "c5", "Nf3", "d6")))
        self.assertEqual(pick.pinches, 1)
        self.assertFalse(pick.settled)

    def test_position_needs_to_be_legal(self):
        self.assertIsNotNone(ph.position_from(chess.STARTING_BOARD_FEN, chess.WHITE))
        self.assertIsNone(ph.position_from("8/8/8/8/8/8/8/K7", chess.WHITE))  # no black king
        castling = ph.position_from(chess.STARTING_BOARD_FEN, chess.WHITE)
        self.assertEqual(castling.castling_xfen(), "KQkq")


class ColourModelTests(unittest.TestCase):
    def test_colour_model_round_trip(self):
        rng = np.random.default_rng(0)
        x = np.vstack([rng.normal(m, 0.1, (30, 4)) for m in (0, 3, 6)])
        y = ["W"] * 30 + ["B"] * 30 + ["."] * 30
        model = SquareModel.fit(x, y, classes=COLOURS)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "c.npz"
            model.save(path)
            again = SquareModel.load(path)
        self.assertEqual(again.classes, COLOURS)
        self.assertEqual([COLOURS[i] for i in again.probabilities(x[[0, 30, 60]]).argmax(1)], ["W", "B", "."])


class GameLabelTests(unittest.TestCase):
    def test_game_photos_are_kept_and_capped(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = tr.TrainingSession(Path(tmp))
            quad = [[0, 0], [1, 0], [1, 1], [0, 1]]
            old_limit = tr.GAME_LIMIT
            tr.GAME_LIMIT = 3
            try:
                for i in range(5):
                    t.add_game_example(b"photo%d" % i, quad, chess.STARTING_BOARD_FEN, True)
            finally:
                tr.GAME_LIMIT = old_limit
            kept = t.game_examples()
            self.assertEqual(len(kept), 3)
            self.assertEqual(len(list((Path(tmp) / "games").iterdir())), 3)  # the oldest photos removed
            self.assertEqual(t.public()["game_photos"], 3)


class AnalyzerPickupTests(unittest.TestCase):
    """The pick-up flow in PhotoAnalyzer, with a stand-in reader and engine."""

    def make(self, tmp):
        from chess_vision.photo import PhotoAnalyzer
        from chess_vision.screen.watcher import StateBox

        class Engine:
            name = "stub"

            def top_moves(self, board, count=3, think_time=0.1):
                return []

            def close(self):
                pass

        a = PhotoAnalyzer(StateBox(), Engine(), [chess.WHITE], Path(tmp) / "glasses.npz", log=lambda _: None,
                          use_vision=False)
        a.threat = False
        return a

    def photo(self, a, board):
        c, p = probs_for(board)
        reader = SimpleNamespace(last_colour_probs=c, last_piece_probs=p)
        read = SimpleNamespace(white_at_bottom=True)
        return a._pickup_photo(read, reader, [[0, 0], [1, 0], [1, 1], [0, 1]])

    def test_two_pinches_pick_up_the_game(self):
        with tempfile.TemporaryDirectory() as tmp:
            a = self.make(tmp)
            board = after("e4", "c5", "Nf3", "d6")
            first = self.photo(a, board)
            self.assertEqual(first.status, "pickup")
            self.assertTrue(a.info()["pickup"]["active"])
            self.photo(a, board)
            self.assertIsNone(a.pickup)
            self.assertEqual(a.last_board.board_fen(), board.board_fen())
            self.assertEqual(a.last_board.turn, chess.WHITE)  # you pinch on your move
            self.assertFalse(a.trusted)  # not confirmed: its photos don't label training

    def test_confirmed_on_the_mac_labels_its_photos(self):
        with tempfile.TemporaryDirectory() as tmp:
            a = self.make(tmp)
            a._photo_bytes = b"heic"
            board = after("e4", "c5", "Nf3", "d6")
            self.photo(a, after("e4", "c5", "Nf3", "e6"))  # misread: e6 instead of d6
            corrected = a.confirm_pickup(board.board_fen(), "white")
            self.assertNotIn("error", corrected)
            self.assertEqual(a.last_board.board_fen(), board.board_fen())
            self.assertTrue(a.trusted)
            labelled = a.training.game_examples()
            self.assertEqual([e["fen"] for e in labelled], [board.board_fen()])

    def test_illegal_confirmation_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            a = self.make(tmp)
            self.assertIn("error", a.confirm_pickup("8/8/8/8/8/8/8/K7", "white"))

    def test_game_survives_a_restart_with_its_trust(self):
        with tempfile.TemporaryDirectory() as tmp:
            a = self.make(tmp)
            a.confirm_pickup(after("e4").board_fen(), "black")
            again = self.make(tmp)
            self.assertTrue(again.trusted)
            self.assertEqual(json.loads((Path(tmp) / "game.json").read_text())["orient"], True)


if __name__ == "__main__":
    unittest.main()


class TrainingCycleTests(unittest.TestCase):
    def add(self, t, white):
        t.add_example(b"photo", [[0, 0], [1, 0], [1, 1], [0, 1]], white)
        t.advance()

    def test_fifteen_from_white_then_fifteen_from_black(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = tr.TrainingSession(Path(tmp))
            t.reset()
            self.assertEqual((t.side, t.n), ("white", 1))
            for i in range(tr.PER_SIDE):
                self.assertEqual(t.side, "white")
                self.add(t, True)
            self.assertEqual(t.side, "black")
            self.assertTrue(t.switched)
            self.add(t, False)
            self.assertFalse(t.switched)  # said once
            self.assertEqual(t.public()["goal"], 2 * tr.PER_SIDE)

    def test_reset_archives_the_old_arrangements(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = tr.TrainingSession(Path(tmp))
            t.reset()
            self.add(t, True)
            (Path(tmp) / "features").mkdir()
            stem = Path(t.examples()[0]["photo"]).stem
            (Path(tmp) / "features" / (stem + "-v2.npz")).write_bytes(b"x")
            archive = t.reset()
            self.assertEqual(t.examples(), [])
            self.assertEqual(len(list((archive / "photos").iterdir())), 1)
            self.assertTrue((archive / "labels.jsonl").exists())
            self.assertEqual(len(list((archive / "features").iterdir())), 1)
            self.assertEqual((t.n, t.side), (1, "white"))

    def test_arrangements_aim_at_weak_pieces_and_places(self):
        import random
        focus = tr.empty_focus()
        focus["pieces"]["R"] = 1.0           # white rooks misread a lot
        focus["cells"] = [0.0] * 64
        for i in range(16, 24):
            focus["cells"][i] = 1.0          # ...and the third row from the top of the photo (rank 6)
        moved_rooks = far = total = 0
        for seed in range(40):
            fen, emptied, filled = tr.next_arrangement(chess.STARTING_BOARD_FEN, random.Random(seed),
                                                       moves=4, focus=focus, white_at_bottom=True)
            board = chess.Board(None)
            board.set_board_fen(fen)
            moved_rooks += sum(1 for s in filled if board.piece_at(chess.parse_square(s)).symbol() == "R")
            far += sum(1 for s in filled if chess.parse_square(s) in chess.SquareSet(chess.BB_RANK_6))
            total += len(filled)
        self.assertGreater(moved_rooks, 40)      # both rooks nearly every time (4 of 30 pieces otherwise)
        self.assertGreater(far / total, 0.4)     # that row: about 1 in 4 of the free squares otherwise

    def test_focus_follows_new_misreads(self):
        focus = tr.empty_focus()
        truth = ["."] * 64
        truth[0] = "n"
        read = list(truth)
        read[0] = "b"  # a black knight read as a bishop
        after = tr.update_focus(focus, truth, read)
        self.assertGreater(after["pieces"]["n"], 0)
        self.assertGreater(after["cells"][0], 0)
        self.assertEqual(after["cells"][1], 0)
