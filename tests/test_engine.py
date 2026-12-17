import unittest

import chess
import chess.engine

from chess_vision.engine import Engine, find_stockfish, format_score

HAS_STOCKFISH = find_stockfish() is not None


class FormatScoreTests(unittest.TestCase):
    def test_centipawns_from_side_to_move(self):
        score = chess.engine.PovScore(chess.engine.Cp(40), chess.WHITE)
        self.assertEqual(format_score(score, chess.WHITE), "+0.4")
        self.assertEqual(format_score(score, chess.BLACK), "-0.4")

    def test_mate(self):
        score = chess.engine.PovScore(chess.engine.Mate(2), chess.BLACK)
        self.assertEqual(format_score(score, chess.BLACK), "M2")
        self.assertEqual(format_score(score, chess.WHITE), "-M2")

    def test_zero(self):
        score = chess.engine.PovScore(chess.engine.Cp(0), chess.WHITE)
        self.assertEqual(format_score(score, chess.WHITE), "0.0")


@unittest.skipUnless(HAS_STOCKFISH, "Stockfish not installed")
class EngineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = Engine()

    @classmethod
    def tearDownClass(cls):
        cls.engine.close()

    def test_finds_mate_in_one_for_white(self):
        board = chess.Board("r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4")
        rec = self.engine.best_move(board, think_time=0.3)
        self.assertEqual(rec.move, chess.Move.from_uci("h5f7"))
        self.assertEqual(rec.score, "M1")

    def test_finds_back_rank_mate_for_black(self):
        board = chess.Board("3r2k1/5ppp/8/8/8/8/5PPP/6K1 b - - 0 1")
        rec = self.engine.best_move(board, think_time=0.3)
        self.assertEqual(rec.san, "Rd1#")

    def test_game_over_returns_none(self):
        board = chess.Board("rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3")  # fool's mate
        self.assertIsNone(self.engine.best_move(board, think_time=0.1))

    def test_recommendation_is_legal(self):
        board = chess.Board()
        rec = self.engine.best_move(board, think_time=0.2)
        self.assertIn(rec.move, board.legal_moves)
        self.assertTrue(rec.pv_san)


if __name__ == "__main__":
    unittest.main()
