"""Tests for deciding whose turn it is while following a live game."""
import unittest

import chess

from chess_vision.screen.reader import PositionStabilizer
from chess_vision.screen.watcher import resolve_position


def after(moves, start=None):
    board = chess.Board(start) if start else chess.Board()
    for san in moves.split():
        board.push_san(san)
    return board


def read_as(board, turn=chess.WHITE):
    """What the screen reader returns: right pieces, but the turn is only a guess."""
    read = chess.Board(None)
    read.set_board_fen(board.board_fen())
    read.turn = turn
    return read


class ResolvePositionTests(unittest.TestCase):
    def test_follows_one_move_from_last_position(self):
        previous = after("e4")
        board, source = resolve_position(previous, read_as(after("e4 e5")), "default")
        self.assertEqual(board.turn, chess.WHITE)
        self.assertEqual(source, "followed e5")

    def test_follow_beats_a_wrong_highlight_guess(self):
        # The d4 bug: after 1.e4 the screen reader guessed White to move.
        board, _ = resolve_position(chess.Board(), read_as(after("e4"), chess.WHITE), "last-move highlight")
        self.assertEqual(board.turn, chess.BLACK)

    def test_unknown_turn_without_history_shows_nothing(self):
        board, source = resolve_position(None, read_as(after("e4")), "default")
        self.assertIsNone(board)
        self.assertEqual(source, "unsure")

    def test_starting_position_is_white_to_move(self):
        board, _ = resolve_position(None, read_as(chess.Board(), chess.BLACK), "default")
        self.assertEqual(board, chess.Board())

    def test_trusts_highlight_when_game_cannot_be_followed(self):
        # Two moves happened between readings, so continuity can't explain it.
        read = read_as(after("e4 e5"), chess.WHITE)
        board, source = resolve_position(chess.Board(), read, "last-move highlight")
        self.assertIs(board, read)
        self.assertEqual(source, "last-move highlight")

    def test_new_game_after_a_finished_one(self):
        previous = after("f3 e5 g4 Qh4")  # fool's mate
        board, source = resolve_position(previous, read_as(chess.Board(), chess.BLACK), "default")
        self.assertEqual(board, chess.Board())
        self.assertEqual(source, "starting position")

    def test_castling_rights_kept_by_following(self):
        previous = after("e4 e5 Nf3 Nc6 Bc4 Bc5")
        board, _ = resolve_position(previous, read_as(after("e4 e5 Nf3 Nc6 Bc4 Bc5 O-O")), "default")
        self.assertFalse(board.has_kingside_castling_rights(chess.WHITE))
        self.assertTrue(board.has_kingside_castling_rights(chess.BLACK))

    def test_unchanged_board_keeps_known_turn(self):
        previous = after("e4")
        board, source = resolve_position(previous, read_as(after("e4"), chess.WHITE), "default")
        self.assertIs(board, previous)
        self.assertEqual(source, "unchanged")


class StabilizerForgetTests(unittest.TestCase):
    def test_forget_reports_same_position_again(self):
        s = PositionStabilizer(frames=2)
        self.assertEqual([s.update(x) for x in ["a", "a", "a"]], [None, "a", None])
        s.forget()
        self.assertEqual(s.update("a"), "a")


if __name__ == "__main__":
    unittest.main()
