"""Glasses photos: calibrate from the first pinch, then read, follow the game and suggest."""
import json
import tempfile
import unittest
from pathlib import Path

import chess
import cv2
import numpy as np

from chess_vision.engine import Engine, find_stockfish
from chess_vision.photo import PhotoAnalyzer, decode_photo
from chess_vision.screen.watcher import StateBox

FIXTURES = Path(__file__).parent / "fixtures" / "screen"
LABELS = {e["file"]: e for e in json.loads((FIXTURES / "labels.json").read_text())}


def photo_bytes(name: str) -> bytes:
    return (FIXTURES / name).read_bytes()


@unittest.skipUnless(find_stockfish(), "Stockfish not installed")
class PhotoAnalyzerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = Engine()

    @classmethod
    def tearDownClass(cls):
        cls.engine.close()

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.box = StateBox()
        # The classic reader: these tests calibrate from a sharp screenshot and read camera photos.
        self.analyzer = PhotoAnalyzer(self.box, self.engine, [chess.WHITE, chess.BLACK],
                                      Path(self.tmp.name) / "glasses.npz", think_time=0.1, log=lambda _: None,
                                      use_vision=False)

    def tearDown(self):
        self.tmp.cleanup()

    def test_auto_side_follows_the_board(self):
        """Auto: you play the colour at the bottom of the board, decided per game."""
        self.analyzer.handle(photo_bytes("blue-start-white-screen.png"))  # calibrates
        self.analyzer.update_settings(side="auto")
        self.assertEqual(self.analyzer.info()["settings"]["side"], "auto")
        self.assertFalse(self.analyzer.info()["settings"]["side_decided"])
        self.analyzer.new_game()
        self.analyzer.handle(photo_bytes("blue-start-white-screen.png"))
        self.assertEqual(self.analyzer.info()["settings"]["playing"], "white")
        self.analyzer.new_game()
        self.analyzer.handle(photo_bytes("blue-start-black-screen.png"))
        settings = self.analyzer.info()["settings"]
        self.assertEqual((settings["side"], settings["playing"], settings["side_decided"]), ("auto", "black", True))
        # Choosing a side yourself turns Auto off.
        self.analyzer.update_settings(side="white")
        self.assertEqual(self.analyzer.info()["settings"]["side"], "white")

    def test_cut_off_board_says_which_way_to_look(self):
        from chess_vision.photo import cut_off_edge
        shape = (720, 1280, 3)
        self.assertIsNone(cut_off_edge([[400, 100], [900, 100], [1000, 700], [300, 700]], shape))
        self.assertIn("Look down", cut_off_edge([[400, 170], [990, 140], [1210, 770], [350, 830]], shape))
        self.assertIn("Look up", cut_off_edge([[400, -60], [900, -60], [1000, 600], [300, 600]], shape))

    def test_physical_board_has_its_own_calibration(self):
        from chess_vision.screen.vision_classifier import board_path
        from chess_vision.vision.featureprint import available as vision_available
        if not vision_available():
            self.skipTest("Apple Vision isn't available")
        analyzer = PhotoAnalyzer(self.box, self.engine, [chess.WHITE], Path(self.tmp.name) / "glasses.npz",
                                 think_time=0.1, log=lambda _: None)
        analyzer.request_calibration("board")
        result = analyzer.handle(photo_bytes("blue-start-white-screen.png"))
        self.assertTrue(result.ok, result.message)
        info = analyzer.info()["calibration"]
        self.assertEqual((info["photos"], info["board_photos"], info["calibrated"]), (0, 1, True))
        self.assertTrue(board_path(Path(self.tmp.name) / "glasses.npz").exists())
        # The next photo is read with it (no screen calibration exists).
        result = analyzer.handle(photo_bytes("blue-start-white-screen.png"))
        self.assertTrue(result.ok, result.message)
        self.assertEqual(analyzer.photo_info["profile"], "board")

    def test_drops_a_lost_game_after_three_photos(self):
        """Photos that keep not fitting the game mean the game is wrong: after three, drop it."""
        self.analyzer.handle(photo_bytes("blue-start-white-screen.png"))  # calibrates, follows the start
        logs = []
        self.analyzer._print = logs.append
        for name in ("blue-pos03-screen.png", "blue-pos07-screen.png"):
            self.assertIn("doesn't fit", self.analyzer.handle(photo_bytes(name)).message)
        self.analyzer.handle(photo_bytes("blue-pos11-screen.png"))
        self.assertTrue(any("Lost track of the game" in line for line in logs))
        self.assertEqual(self.analyzer._unfit_count if self.analyzer.last_board is not None else 0, 0)

    def test_asks_for_calibration_first(self):
        self.assertIsNone(self.analyzer.classifier)
        self.assertEqual(self.box.get().status, "needs-calibration")

    def test_first_photo_calibrates_and_suggests(self):
        result = self.analyzer.handle(photo_bytes("blue-start-white-screen.png"))
        self.assertTrue(result.ok, result.message)
        self.assertEqual(result.status, "suggestion")
        self.assertTrue(Path(self.tmp.name, "glasses.npz").exists(), "calibration must be saved")
        state = self.box.get()
        # At the starting position the opening pages come first, then Stockfish.
        self.assertEqual([p["key"] for p in state.pages][:1], ["book1"])
        self.assertIsNotNone(state.png)

    def test_reads_a_photo_of_a_game(self):
        self.analyzer.handle(photo_bytes("blue-start-white-screen.png"))
        name = next(f for f, e in LABELS.items()
                    if e["theme"] == "blue" and e["kind"] == "photo" and e["lastmove"])
        first = self.analyzer.handle(photo_bytes(name))
        # It doesn't fit the game just started, so one photo isn't enough to switch to it...
        self.assertFalse(first.ok)
        self.assertIn("Pinch again", first.message)
        # ...but the same position again is.
        result = self.analyzer.handle(photo_bytes(name))
        self.assertTrue(result.ok, result.message)
        self.assertEqual(chess.Board(result.fen).board_fen(), LABELS[name]["board_fen"])

    def test_follows_the_game_move_by_move(self):
        self.analyzer.handle(photo_bytes("blue-start-white-screen.png"))
        # Pretend White played e4: the next photo's pieces are one move on, so Black is to move.
        read = self.analyzer.last_board.copy()
        read.push_san("e4")
        from chess_vision.screen.watcher import resolve_position
        board, source = resolve_position(self.analyzer.last_board, read, "default")
        self.assertEqual(board.turn, chess.BLACK)
        self.assertEqual(source, "followed e4")

    def test_more_calibration_photos_add_up(self):
        self.analyzer.handle(photo_bytes("blue-start-white-screen.png"))
        first = len(self.analyzer.classifier.labels)
        result = self.analyzer.handle(photo_bytes("blue-start-black-screen.png"), calibrate=True)
        self.assertTrue(result.ok, result.message)
        self.assertEqual(len(self.analyzer.classifier.labels), 2 * first)
        self.assertIn("2 photos", result.message)

    def test_calibration_needs_the_starting_position(self):
        name = next(f for f, e in LABELS.items() if e["theme"] == "blue" and e["kind"] == "photo")
        result = self.analyzer.handle(photo_bytes(name), calibrate=True)
        self.assertFalse(result.ok)
        self.assertIn("Not calibrated", result.message)
        self.assertIsNone(self.analyzer.classifier)

    def test_no_board_in_photo(self):
        self.analyzer.handle(photo_bytes("blue-start-white-screen.png"))
        ok, buf = cv2.imencode(".jpg", np.full((480, 640, 3), 120, np.uint8))
        result = self.analyzer.handle(buf.tobytes())
        self.assertFalse(result.ok)
        self.assertIn("No board found", result.message)
        self.assertEqual(self.box.get().status, "suggestion", "a failed photo keeps the last suggestion")


class MatchGameTests(unittest.TestCase):
    def read_of(self, board, wrong=None):
        read = chess.Board(None)
        read.set_board_fen(board.board_fen())
        for sq, piece in (wrong or {}).items():
            read.set_piece_at(sq, piece)
        return read

    def test_your_move_and_reply_are_found(self):
        from chess_vision.photo import match_game
        now = chess.Board()
        now.push_san("e4"); now.push_san("e5")
        found = match_game(chess.Board(), self.read_of(now), set())
        self.assertEqual(found.fen(), now.fen())  # castling rights, turn, all from the game

    def test_unsure_square_filled_in_from_the_game(self):
        from chess_vision.photo import match_game
        now = chess.Board()
        now.push_san("Nf3")
        read = self.read_of(now, {chess.H8: chess.Piece(chess.QUEEN, chess.BLACK)})  # rook misread as queen
        self.assertEqual(match_game(chess.Board(), read, {chess.H8}).board_fen(), now.board_fen())

    def test_one_confident_misread_is_corrected(self):
        from chess_vision.photo import match_game_detail
        now = chess.Board()
        now.push_san("Nf3")
        read = self.read_of(now, {chess.H8: chess.Piece(chess.QUEEN, chess.BLACK)})
        found = match_game_detail(chess.Board(), read, set())
        self.assertEqual([m.uci() for m in found.board.move_stack], ["g1f3"])
        self.assertEqual(found.corrected, [chess.H8])

    def test_king_read_as_queen_is_followed(self):
        """Your real game: after 6.Qf7+ Kd6 the king on d6 was read as a queen."""
        from chess_vision.photo import match_game_detail
        before = chess.Board("rnbq1b1r/ppppk1pp/5p2/4N2Q/4n3/8/PPPP1PPP/RNB1KB1R w KQ - 2 6")
        read = chess.Board(None)
        read.set_board_fen("rnbq1b1r/pppp1Qpp/3q1p2/4N3/4n3/8/PPPP1PPP/RNB1KB1R")
        found = match_game_detail(before, read, {chess.H1, chess.H8})
        self.assertEqual(before.variation_san(found.board.move_stack), "6. Qf7+ Kd6")
        self.assertEqual(found.corrected, [chess.D6])

    def test_three_misreads_are_refused(self):
        from chess_vision.photo import match_game
        now = chess.Board()
        now.push_san("Nf3")
        wrong = {sq: chess.Piece(chess.QUEEN, chess.BLACK) for sq in (chess.A3, chess.D4, chess.H5)}
        self.assertIsNone(match_game(chess.Board(), self.read_of(now, wrong), set()))

    def test_catches_up_four_moves(self):
        from chess_vision.photo import match_game
        now = chess.Board()
        for san in ("e4", "e5", "Nf3", "Nc6"):
            now.push_san(san)
        found = match_game(chess.Board(), self.read_of(now), set())
        # A photo can't show the order the moves were played in, only where everything is now.
        self.assertEqual(found.board_fen(), now.board_fen())
        self.assertEqual(len(found.move_stack), 4)

    def test_six_moves_later_is_refused(self):
        from chess_vision.photo import match_game
        now = chess.Board()
        for san in ("e4", "e5", "Nf3", "Nc6", "Bc4", "Bc5"):
            now.push_san(san)
        self.assertIsNone(match_game(chess.Board(), self.read_of(now), set()))


class LearningTests(unittest.TestCase):
    def test_learned_templates_are_kept_and_dont_count_as_photos(self):
        from chess_vision.screen.classifier import PieceClassifier
        from chess_vision.screen.reader import locate
        img = cv2.imread(str(FIXTURES / "blue-start-white-screen.png"))
        det = locate(img)
        clf = PieceClassifier.calibrate(det.warped, name="t")
        photos = clf.photo_count
        added = clf.learn(det.warped, [(0, 4, "q"), (4, 4, ".")])
        self.assertEqual(added, 3)  # the queen with a softer copy, and the empty square
        self.assertEqual(clf.learned_count, 3)
        self.assertEqual(clf.photo_count, photos)
        with tempfile.TemporaryDirectory() as d:
            clf.save(Path(d) / "c.npz")
            again = PieceClassifier.load(Path(d) / "c.npz")
        self.assertEqual(again.learned_count, 3)


@unittest.skipUnless(find_stockfish(), "Stockfish not installed")
class MacAppServerTests(unittest.TestCase):
    """The endpoints the Mac app uses."""

    @classmethod
    def setUpClass(cls):
        import sys
        import threading
        from http.server import ThreadingHTTPServer
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
        import glasses_server
        cls.tmp = tempfile.TemporaryDirectory()
        cls.box = StateBox()
        cls.analyzer = PhotoAnalyzer(cls.box, None, [chess.WHITE], Path(cls.tmp.name) / "g.npz",
                                     think_time=0.1, log=lambda _: None)
        cls.old_captures, glasses_server.CAPTURES = glasses_server.CAPTURES, Path(cls.tmp.name) / "captures"
        cls.glasses_server = glasses_server
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), glasses_server.make_handler(cls.box, cls.analyzer))
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()
        cls.base = f"http://127.0.0.1:{cls.server.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.glasses_server.CAPTURES = cls.old_captures
        if cls.analyzer.engine:
            cls.analyzer.engine.close()
        cls.tmp.cleanup()

    def get(self, path):
        import urllib.request
        with urllib.request.urlopen(self.base + path) as r:
            return json.loads(r.read())

    def post(self, path, payload=None, data=None, headers=None):
        import urllib.request
        body = data if data is not None else json.dumps(payload or {}).encode()
        req = urllib.request.Request(self.base + path, data=body, method="POST", headers=headers or {})
        with urllib.request.urlopen(req) as r:
            return json.loads(r.read())

    def test_info_and_phone_report(self):
        self.get("/status?display=ready&band=active&gesture=swipe%20right")
        info = self.get("/info")
        self.assertEqual(info["engine"]["state"], "running")
        self.assertIn("Stockfish", info["engine"]["name"])
        self.assertTrue(info["phone"]["connected"])
        self.assertEqual(info["phone"]["band"], "active")
        self.assertEqual(info["settings"]["side"], "white")

    def test_settings_change(self):
        self.post("/settings", {"side": "black", "think_time": 1, "threat": False})
        settings = self.get("/info")["settings"]
        self.assertEqual((settings["side"], settings["think_time"], settings["threat"]), ("black", 1.0, False))
        self.post("/settings", {"side": "white", "think_time": 0.1, "threat": True})

    def test_calibrate_photo_page_pick_and_last_photo(self):
        import urllib.error
        import urllib.request
        self.post("/calibrate/next")
        self.assertTrue(self.get("/info")["calibration"]["next_pinch_calibrates"])
        answer = self.post("/photo", data=photo_bytes("blue-start-white-screen.png"),
                           headers={"X-Photo-Seconds": "4.8"})
        self.assertTrue(answer["ok"], answer["message"])
        info = self.get("/info")
        self.assertEqual(info["calibration"]["photos"], 1)
        self.assertEqual(info["photo"]["photo_seconds"], 4.8)
        self.assertTrue(info["photo"]["board_found"])
        with urllib.request.urlopen(self.base + "/photo/last.jpg") as r:
            self.assertEqual(r.read()[:3], b"\xff\xd8\xff")
        before = self.get("/status")["page_pick"]["id"]
        self.post("/page", {"key": "book2"})  # the start position offers opening pages
        self.assertEqual(self.get("/status")["page_pick"], {"key": "book2", "id": before + 1})
        with self.assertRaises(urllib.error.HTTPError):
            self.post("/page", {"key": "nonsense"})

    def test_paused_ignores_photos(self):
        self.post("/settings", {"paused": True})
        try:
            answer = self.post("/photo", data=photo_bytes("blue-start-white-screen.png"))
            self.assertEqual(answer["status"], "paused")
        finally:
            self.post("/settings", {"paused": False})


class EngineFailureTests(unittest.TestCase):
    def test_missing_stockfish_is_reported_not_fatal(self):
        def broken():
            raise FileNotFoundError("Stockfish not found")
        with tempfile.TemporaryDirectory() as tmp:
            a = PhotoAnalyzer(StateBox(), None, [chess.WHITE], Path(tmp) / "g.npz", log=lambda _: None,
                              engine_factory=broken)
            self.assertEqual(a.info()["engine"]["state"], "failed")
            self.assertIn("not found", a.info()["engine"]["error"])


class GameRecordTests(unittest.TestCase):
    def test_match_game_returns_the_moves_played(self):
        from chess_vision.photo import match_game
        now = chess.Board()
        now.push_san("e4"); now.push_san("e5")
        read = chess.Board(None)
        read.set_board_fen(now.board_fen())
        found = match_game(chess.Board(), read, set())
        self.assertEqual([m.uci() for m in found.move_stack], ["e2e4", "e7e5"])


class SkippedPinchTests(unittest.TestCase):
    """The game can't be followed (pinches skipped): take a confident read as your move."""

    def analyzer(self, sides):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        return PhotoAnalyzer(StateBox(), object(), sides, Path(tmp.name) / "g.npz", log=lambda _: None)

    def read_of(self, fen):
        read = chess.Board(None)
        read.set_board_fen(fen)
        return read

    def test_your_side_to_move(self):
        a = self.analyzer([chess.BLACK])
        board = a._assume_your_move(self.read_of("r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R"))
        self.assertEqual(board.turn, chess.BLACK)
        self.assertTrue(a.photo_info["assumed_turn"])

    def test_not_when_you_play_both_sides(self):
        a = self.analyzer([chess.WHITE, chess.BLACK])
        self.assertIsNone(a._assume_your_move(self.read_of("r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R")))

    def test_not_when_that_would_be_illegal(self):
        # Black king in check: it can't be White's move.
        a = self.analyzer([chess.WHITE])
        self.assertIsNone(a._assume_your_move(self.read_of("4k3/8/8/8/8/8/4R3/4K3")))


class EvalGraphTests(unittest.TestCase):
    """Points for the Mac app's evaluation graph."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.a = PhotoAnalyzer(StateBox(), object(), [chess.WHITE], Path(tmp.name) / "g.npz", log=lambda _: None)

    def page(self, san, ev):
        from chess_vision.pipeline import Page
        return Page("alt1", "1/3", san, "", "", "<svg/>", white_eval=ev)

    def test_points_are_labelled_by_the_last_move(self):
        self.a._followed = None
        self.a._record_eval(self.page("e4", 0.3))
        self.a.moves = ["e4", "e5"]
        self.a._followed = True
        self.a._record_eval(self.page("Nf3", 0.4))
        self.a.moves = ["e4", "e5", "Nf3"]
        self.a._record_eval(self.page("Nc6", -0.2))
        self.assertEqual([p["after"] for p in self.a.evals], ["Start", "1…e5", "2.Nf3"])
        self.assertEqual(self.a.evals[1]["followed"], True)
        self.assertEqual(self.a.last_suggested, "Nc6")

    def test_same_position_twice_keeps_one_point(self):
        self.a._followed = None
        self.a._record_eval(self.page("e4", 0.3))
        self.a._record_eval(self.page("e4", 0.35))
        self.assertEqual(len(self.a.evals), 1)
        self.assertEqual(self.a.evals[0]["eval"], 0.35)

    def test_new_game_clears_the_graph(self):
        self.a._followed = None
        self.a._record_eval(self.page("e4", 0.3))
        self.a.new_game()
        self.assertEqual(self.a.evals, [])

    def test_white_pawns_caps_mates(self):
        from chess_vision.pipeline import white_pawns
        black_mates = chess.engine.PovScore(chess.engine.Mate(2), chess.BLACK)
        self.assertEqual(white_pawns(black_mates), -10.0)
        self.assertEqual(white_pawns(chess.engine.PovScore(chess.engine.Cp(-40), chess.BLACK)), 0.4)


class ShutdownTests(unittest.TestCase):
    def test_shutdown_stops_the_server(self):
        import sys
        import threading
        import urllib.request
        from http.server import ThreadingHTTPServer
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
        import glasses_server
        server = ThreadingHTTPServer(("127.0.0.1", 0), glasses_server.make_handler(StateBox(), None))
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
        req = urllib.request.Request(f"http://127.0.0.1:{server.server_address[1]}/shutdown", data=b"{}", method="POST")
        with urllib.request.urlopen(req, timeout=5) as r:
            self.assertEqual(r.status, 200)
        t.join(timeout=5)
        self.assertFalse(t.is_alive())
        server.server_close()


class RunLogTests(unittest.TestCase):
    def setUp(self):
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
        import glasses_server
        self.gs = glasses_server
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def test_lines_get_a_time_and_reach_the_file(self):
        import io
        out, f = io.StringIO(), io.StringIO()
        log = self.gs.RunLog(out, f)
        log.write("one\ntw")
        log.write("o\n")
        self.assertEqual(out.getvalue(), "one\ntwo\n")
        lines = f.getvalue().splitlines()
        self.assertEqual(len(lines), 2)
        self.assertTrue(lines[0].endswith("  one") and lines[1].endswith("  two"))

    def test_record_saved_next_to_the_photo(self):
        import json
        a = PhotoAnalyzer(StateBox(), object(), [chess.WHITE], Path(self.tmp.name) / "g.npz", log=lambda _: None)
        photo = Path(self.tmp.name) / "glasses-1.jpg"
        photo.write_bytes(b"x")
        path = self.gs.save_record(photo, {"ok": False, "status": "error"}, a)
        record = json.loads(path.read_text())
        self.assertEqual(path.name, "glasses-1.json")
        self.assertEqual(record["file"], "glasses-1.jpg")
        self.assertIn("settings", record)
        self.assertIn("photo", record)

    def test_phone_changes_are_printed(self):
        import contextlib
        import io
        phone = self.gs.Phone()
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            phone.report({"band": ["active"], "gesture": ["pinch"]})
            phone.report({"band": ["active"], "gesture": ["swipe right"]})
        text = out.getvalue()
        self.assertIn("iPhone connected", text)
        self.assertEqual(text.count("band = active"), 1)
        self.assertIn("gesture = swipe right", text)


class RealGameReplayTests(unittest.TestCase):
    """Small checks of the rules that fixed the 08:08 run."""

    def test_square_size(self):
        from chess_vision.photo import MIN_SQUARE_PIXELS, board_square_pixels
        self.assertAlmostEqual(board_square_pixels([[0, 0], [160, 0], [160, 160], [0, 160]]), 20)
        self.assertLess(MIN_SQUARE_PIXELS, 19)  # Small 640x480 photos (about 19 px squares) are read

    def test_a_correction_is_not_learned(self):
        """A square 'corrected' to fit the game may mean the game is wrong: never learn it."""
        import inspect
        from chess_vision.photo import PhotoAnalyzer
        src = inspect.getsource(PhotoAnalyzer._handle)
        self.assertIn("if not corrected:", src)


class GameResumeTests(unittest.TestCase):
    def test_game_carries_on_after_a_restart(self):
        with tempfile.TemporaryDirectory() as d:
            cal = Path(d) / "g.npz"
            a = PhotoAnalyzer(StateBox(), object(), [chess.WHITE], cal, log=lambda _: None, use_vision=False)
            board = chess.Board()
            for san in ("e4", "e5"):
                board.push_san(san)
            a.last_board, a.moves, a.from_start = board, ["e4", "e5"], True
            a._save_game()
            b = PhotoAnalyzer(StateBox(), object(), [chess.WHITE], cal, log=lambda _: None, use_vision=False)
            self.assertEqual(b.moves, ["e4", "e5"])
            self.assertEqual(b.last_board.board_fen(), board.board_fen())
            self.assertTrue(b.from_start)
            b.new_game()
            c = PhotoAnalyzer(StateBox(), object(), [chess.WHITE], cal, log=lambda _: None, use_vision=False)
            self.assertIsNone(c.last_board)


class DecodeTests(unittest.TestCase):
    def test_decodes_jpeg_and_png(self):
        for name in ("blue-pos00-photo.jpg", "blue-start-white-screen.png"):
            self.assertEqual(decode_photo(photo_bytes(name)).ndim, 3)

    def test_rejects_garbage(self):
        with self.assertRaises(ValueError):
            decode_photo(b"not an image at all")


if __name__ == "__main__":
    unittest.main()
