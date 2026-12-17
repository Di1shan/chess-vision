"""Swipeable pages: top moves plus the opponent's threat, and serving them."""
import json
import sys
import threading
import unittest
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import chess

from chess_vision.engine import Engine, find_stockfish
from chess_vision.pipeline import suggest_pages, threat_page
from chess_vision.screen.watcher import StateBox

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from glasses_server import make_handler  # noqa: E402

SCHOLAR = "r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4"


@unittest.skipUnless(find_stockfish(), "Stockfish not installed")
class PageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = Engine()

    @classmethod
    def tearDownClass(cls):
        cls.engine.close()

    def test_three_alternatives_then_threat(self):
        pages = suggest_pages(chess.Board(SCHOLAR), self.engine, think_time=0.2)
        self.assertEqual([p.key for p in pages], ["alt1", "alt2", "alt3", "threat"])
        self.assertEqual(pages[0].san, "Qxf7#")
        self.assertEqual(len({p.san for p in pages[:3]}), 3, "alternatives must be different moves")
        self.assertIn("1/3", pages[0].svg)

    def test_threat_is_opponents_best_reply_drawn_in_red(self):
        # If White passes here, Black's knight on f6 takes the queen on h5.
        page = threat_page(chess.Board(SCHOLAR), self.engine, 0.2, chess.WHITE)
        self.assertEqual(page.san, "Nxh5")
        self.assertTrue(page.score.startswith("-"), "a threat is bad for the wearer")
        self.assertIn("#FF6B6B", page.svg)
        self.assertIn("Threat", page.svg)

    def test_no_threat_page_when_in_check(self):
        board = chess.Board("4k3/8/8/8/8/8/4q3/4K3 w - - 0 1")  # white king in check
        self.assertIsNone(threat_page(board, self.engine, 0.1, chess.WHITE))
        self.assertNotIn("threat", [p.key for p in suggest_pages(board, self.engine, think_time=0.1)])

    def test_fewer_alternatives_when_few_legal_moves(self):
        board = chess.Board("7k/8/8/8/8/8/5q2/7K w - - 0 1")  # White's king has only 1 legal move
        pages = [p for p in suggest_pages(board, self.engine, think_time=0.1) if p.key.startswith("alt")]
        self.assertEqual(len(pages), board.legal_moves.count())

    def test_game_over_has_no_pages(self):
        board = chess.Board("rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3")
        self.assertEqual(suggest_pages(board, self.engine, think_time=0.1), [])


class ServerPageTests(unittest.TestCase):
    def test_board_png_returns_requested_page(self):
        box = StateBox()
        box.set(status="suggestion", png=b"best", pngs={"alt1": b"best", "threat": b"red"},
                pages=[{"key": "alt1"}, {"key": "threat"}])
        server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(box))
        threading.Thread(target=server.serve_forever, daemon=True).start()
        base = f"http://127.0.0.1:{server.server_address[1]}"
        try:
            self.assertEqual(urllib.request.urlopen(base + "/board.png").read(), b"best")
            self.assertEqual(urllib.request.urlopen(base + "/board.png?page=threat").read(), b"red")
            with self.assertRaises(urllib.error.HTTPError):
                urllib.request.urlopen(base + "/board.png?page=alt3")
            status = json.loads(urllib.request.urlopen(base + "/status").read())
            self.assertEqual([p["key"] for p in status["pages"]], ["alt1", "threat"])
            self.assertNotIn("pngs", status)
        finally:
            server.shutdown()
            server.server_close()


class PhotoUploadTests(unittest.TestCase):
    def test_photo_saved_with_right_extension(self):
        import tempfile
        import glasses_server
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            jpg = glasses_server.save_photo(b"\xff\xd8\xff\xe0rest", folder)
            heic = glasses_server.save_photo(b"\x00\x00\x00\x18ftypheicrest", folder)
            again = glasses_server.save_photo(b"\xff\xd8\xff\xe0more", folder)
            self.assertEqual((jpg.suffix, heic.suffix), (".jpg", ".heic"))
            self.assertNotEqual(jpg, again, "two photos in one second must not overwrite each other")
            self.assertEqual(jpg.read_bytes(), b"\xff\xd8\xff\xe0rest")

    def test_post_photo_endpoint(self):
        import tempfile
        import glasses_server
        with tempfile.TemporaryDirectory() as tmp:
            old, glasses_server.CAPTURES = glasses_server.CAPTURES, Path(tmp)
            server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(StateBox()))
            threading.Thread(target=server.serve_forever, daemon=True).start()
            try:
                url = f"http://127.0.0.1:{server.server_address[1]}/photo"
                req = urllib.request.Request(url, data=b"\xff\xd8\xffjpegdata", method="POST")
                answer = json.loads(urllib.request.urlopen(req).read())
                self.assertEqual(answer["status"], "saved")  # no analyser (demo mode): just kept
                self.assertTrue((Path(tmp) / answer["message"]).exists())
            finally:
                glasses_server.CAPTURES = old
                server.shutdown()
                server.server_close()


if __name__ == "__main__":
    unittest.main()
