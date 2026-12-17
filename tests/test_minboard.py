import unittest

import chess

from chess_vision.minboard import analyse_move, render_move, select_window
from chess_vision.minboard.examples import EXAMPLES
from chess_vision.minboard.window import IN_CHECK, SUPPORTS, THREATENED, DEFENDS

S = chess.parse_square
F = chess.FILE_NAMES


def window_for(fen, uci, perspective=None):
    board = chess.Board(fen)
    ctx = analyse_move(board, chess.Move.from_uci(uci))
    return ctx, select_window(ctx, perspective)


def files(win):
    return "".join(F[f] for f in win.files)


def ranks(win):
    return "".join(str(r + 1) for r in win.ranks)


class WindowTests(unittest.TestCase):
    def test_knight_capture_small_window(self):
        ctx, win = window_for("rnbqkb1r/pppp1ppp/5n2/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3", "f3e5")
        self.assertEqual(files(win), "defg")
        self.assertEqual(ranks(win), "65432")
        self.assertEqual(ctx.captured_square, S("e5"))
        self.assertFalse(win.folded)

    def test_mate_keeps_supporter_and_king(self):
        ctx, win = window_for("r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4", "h5f7")
        self.assertTrue(ctx.is_mate)
        self.assertEqual(ctx.context[S("c4")], SUPPORTS)
        self.assertEqual(ctx.context[S("e8")], IN_CHECK)
        self.assertTrue(win.contains(S("c4")) and win.contains(S("e8")))
        self.assertLessEqual(len(win.files), 6)

    def test_castling_includes_rook(self):
        ctx, win = window_for("r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4", "e1g1")
        self.assertEqual(ctx.castle_rook, (S("h1"), S("f1")))
        for sq in ("e1", "f1", "g1", "h1"):
            self.assertTrue(win.contains(S(sq)), sq)

    def test_queenside_castling_includes_a_rook(self):
        ctx, win = window_for("r3kbnr/pppqpppp/2n5/3p1b2/3P1B2/2N5/PPPQPPPP/R3KBNR w KQkq - 6 5", "e1c1")
        self.assertEqual(ctx.castle_rook, (S("a1"), S("d1")))
        self.assertTrue(win.contains(S("a1")))

    def test_long_move_folds_middle(self):
        ctx, win = window_for("r6r/pp3k2/8/8/8/8/PB4PP/6K1 w - - 0 1", "b2h8")
        self.assertTrue(win.folded)
        self.assertTrue(win.contains(S("b2")) and win.contains(S("h8")))
        self.assertTrue(win.contains(S("a8")), "rook defending h8 must stay in view")
        self.assertEqual(ctx.context[S("a8")], DEFENDS)

    def test_en_passant_shows_captured_pawn(self):
        ctx, win = window_for("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 2", "e5d6")
        self.assertEqual(ctx.captured_square, S("d5"))
        self.assertTrue(win.contains(S("d5")))

    def test_fork_shows_both_targets(self):
        ctx, win = window_for("r3k3/8/8/3N4/8/8/8/4K3 w - - 0 1", "d5c7")
        self.assertEqual(ctx.context[S("e8")], IN_CHECK)
        self.assertEqual(ctx.context[S("a8")], THREATENED)
        self.assertTrue(win.contains(S("a8")) and win.contains(S("e8")))

    def test_black_perspective_flips_board(self):
        _, win = window_for("rnbqkbnr/ppp1pppp/8/3P4/8/8/PPPP1PPP/RNBQKBNR b KQkq - 0 2", "d8d5")
        self.assertEqual(win.files, sorted(win.files, reverse=True))
        self.assertEqual(win.ranks, sorted(win.ranks))

    def test_window_never_too_small_at_edge(self):
        _, win = window_for("7k/8/8/8/8/8/8/K7 w - - 0 1", "a1a2")
        self.assertGreaterEqual(len(win.files), 3)
        self.assertGreaterEqual(len(win.ranks), 3)

    def test_illegal_move_rejected(self):
        with self.assertRaises(ValueError):
            window_for(chess.STARTING_FEN, "e2e5")


class RenderTests(unittest.TestCase):
    def test_every_example_renders(self):
        for ex in EXAMPLES:
            with self.subTest(ex.slug):
                svg = render_move(chess.Board(ex.fen), chess.Move.from_uci(ex.uci), eval_text=ex.eval_text)
                self.assertTrue(svg.startswith("<svg") and svg.endswith("</svg>"))
                self.assertIn("polyline", svg)  # the move arrow


if __name__ == "__main__":
    unittest.main()
