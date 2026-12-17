"""Serve move suggestions to the Chess Vision iPhone app.

You pinch on the Neural Band, the glasses take a photo, the iPhone sends it
here, and the Mac reads the board from it and asks Stockfish. The iPhone app
polls this server over Wi-Fi and shows each mini-board on the glasses.

  # you play White; the first pinch at a starting position calibrates:
  .venv/bin/python scripts/glasses_server.py --me white
  # no board needed, cycles example moves (to test the glasses display):
  .venv/bin/python scripts/glasses_server.py --demo

Endpoints (port 8765 by default):
  GET /status     JSON: id, status, san, score, description, fen, has_image ...
  GET /board.png  the best-move mini-board (404 if none)
  GET /board.png?page=KEY  one page: alt1, alt2, alt3 (top moves) or threat
  GET /health     "ok"
  POST /photo     a glasses photo: read the board, answer JSON {ok, status, message, san, score}
                  ?calibrate=1 learns the pieces from a starting-position photo
  POST /new-game  forget the game being followed
  For the Mac app:
  GET  /info              engine, settings, calibration, last photo, game, iPhone, log (JSON)
  GET  /photo/last.jpg    the last photo with the found board outlined
  POST /settings          JSON {side, think_time, threat, paused} (any of them)
  POST /calibrate/next    the next pinch calibrates;  POST /calibrate/reset  forget the calibration
  POST /engine/restart    restart Stockfish
  POST /openings          {enabled, allowed: [names]}: which openings can be suggested
  POST /openings/shuffle  a new random order for this game
  POST /training/start {side} · /training/side {side} · /training/skip · /training/stop · /training/train
                          training the physical-board reader from arrangements you set up
  POST /pickup/confirm {board_fen, turn} · /pickup/dismiss
                          a physical game picked up halfway: use the position (as corrected on the Mac)
  POST /shutdown          stop the server and Stockfish (the Mac app's Exit)
  POST /page              JSON {key}: show that page on the glasses (the iPhone follows)
  The iPhone reports its state as query parameters on /status (display, band, gesture, camera).
  Every photo is also saved under captures/ (training material for physical boards).

The server announces itself on the local network as "_chessvision._tcp"
(Bonjour), so the app can find it without typing an address. macOS may ask
once whether Python may accept incoming connections: allow it.
"""
from __future__ import annotations

import argparse
import json
import threading
import time
from urllib.parse import parse_qs
import signal
import socket
import subprocess
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import chess  # noqa: E402

from chess_vision.photo import PhotoAnalyzer  # noqa: E402
from chess_vision.screen import calibration_path  # noqa: E402
from chess_vision.screen.watcher import DemoCycler, StateBox  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import webapp_server  # noqa: E402  (the glasses web app's door, started with this server)

SERVICE_TYPE = "_chessvision._tcp"
CAPTURES = ROOT / "captures"
LOGS = ROOT / "logs"
MAX_PHOTO_BYTES = 25 * 1024 * 1024


class RunLog:
    """Everything the server prints, with the time, also goes to logs/run-<start>.log."""

    def __init__(self, stream, file):
        self.stream, self.file, self.at_line_start = stream, file, True

    def write(self, text: str) -> int:
        self.stream.write(text)
        for part in text.splitlines(keepends=True):
            if self.at_line_start and part.strip():
                self.file.write(time.strftime("%H:%M:%S  "))
            self.file.write(part)
            self.at_line_start = part.endswith("\n")
        self.file.flush()
        return len(text)

    def flush(self) -> None:
        self.stream.flush()
        self.file.flush()

    @classmethod
    def start(cls, folder: Optional[Path] = None) -> Path:
        folder = folder or LOGS
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"run-{time.strftime('%Y%m%d-%H%M%S')}.log"
        f = path.open("a", encoding="utf-8")
        sys.stdout = cls(sys.stdout, f)
        sys.stderr = cls(sys.stderr, f)
        return path


def save_record(photo: Path, answer: dict, analyzer: Optional[PhotoAnalyzer]) -> Path:
    """Write what happened to a photo next to it (glasses-….json), for checking reads and training."""
    record = {"file": photo.name, "answer": answer}
    if analyzer is not None:
        info = analyzer.info()
        record.update(photo=info["photo"], settings=info["settings"], calibration=info["calibration"],
                      game={k: v for k, v in info["game"].items() if k != "evals"})
    path = photo.with_suffix(".json")
    path.write_text(json.dumps(record, indent=1))
    return path


def save_photo(data: bytes, folder: Optional[Path] = None) -> Path:
    """Save a glasses photo with a timestamped name and the right extension."""
    folder = folder or CAPTURES
    if data[:3] == b"\xff\xd8\xff":
        ext = "jpg"
    elif data[4:12] in (b"ftypheic", b"ftypheix", b"ftypmif1", b"ftyphevc"):
        ext = "heic"
    else:
        ext = "bin"
    folder.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    path = folder / f"glasses-{stamp}.{ext}"
    n = 1
    while path.exists():
        n += 1
        path = folder / f"glasses-{stamp}-{n}.{ext}"
    path.write_bytes(data)
    return path


class Phone:
    """What the iPhone app last reported (on its /status polls), and page picks for it."""

    FIELDS = ("display", "band", "gesture", "camera", "page", "lens", "app")

    def __init__(self):
        self.state: dict = {}
        self.seen = 0.0
        self.page_key, self.page_id = "", 0

    def report(self, params: dict) -> None:
        now = time.time()
        if params and (not self.seen or now - self.seen > 5):
            print("iPhone connected", flush=True)
        self.seen = now
        for key in self.FIELDS:
            if key in params:
                value = params[key][0][:120]
                if self.state.get(key) != value and key != "app":
                    print(f"iPhone: {key} = {value}", flush=True)  # gestures, pages, band and display changes
                self.state[key] = value

    def pick_page(self, key: str) -> None:
        self.page_key, self.page_id = key, self.page_id + 1

    def public(self) -> dict:
        ago = time.time() - self.seen if self.seen else None
        return {**self.state, "seconds_ago": round(ago, 1) if ago is not None else None,
                "connected": ago is not None and ago < 5}


def make_handler(box: StateBox, analyzer: Optional[PhotoAnalyzer] = None, phone: Optional[Phone] = None):
    phone = phone or Phone()

    class Handler(BaseHTTPRequestHandler):
        def _json(self, payload) -> None:
            self._send(200, json.dumps(payload).encode(), "application/json")

        def _body_json(self) -> dict:
            length = int(self.headers.get("Content-Length") or 0)
            if not 0 < length <= 10_000:
                return {}
            try:
                data = json.loads(self.rfile.read(length))
            except ValueError:
                return {}
            return data if isinstance(data, dict) else {}

        def _send(self, code: int, body: bytes, content_type: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):  # noqa: N802 (http.server naming)
            path, _, query = self.path.partition("?")
            params = parse_qs(query)
            state = box.get()
            if path == "/status":
                if params:
                    phone.report(params)
                payload = state.public()
                payload["page_pick"] = {"key": phone.page_key, "id": phone.page_id}
                self._json(payload)
            elif path == "/info":
                info = analyzer.info() if analyzer else {"demo": True}
                info["phone"] = phone.public()
                info["webapp"] = webapp_server.webapp_info()
                info["page_pick"] = {"key": phone.page_key, "id": phone.page_id}
                self._json(info)
            elif path == "/photo/last.jpg":
                if analyzer and analyzer.photo_jpeg:
                    self._send(200, analyzer.photo_jpeg, "image/jpeg")
                else:
                    self._send(404, b"no photo yet", "text/plain")
            elif path == "/board.png":
                page = params.get("page", [None])[0]
                png = state.pngs.get(page) if page else state.png
                if png:
                    self._send(200, png, "image/png")
                else:
                    self._send(404, b"no such page", "text/plain")
            elif path == "/health":
                self._send(200, b"ok", "text/plain")
            else:
                self._send(404, b"not found", "text/plain")

        def do_POST(self):  # noqa: N802
            path, _, query = self.path.partition("?")
            if path == "/shutdown":  # the Mac app's Exit: stop everything, Stockfish included
                self._json({"ok": True})
                threading.Thread(target=self.server.shutdown, daemon=True).start()
                return
            if path == "/page":
                key = str(self._body_json().get("key", ""))
                if key not in box.get().pngs:
                    self._send(404, b"no such page", "text/plain")
                    return
                phone.pick_page(key)
                print(f"Mac app: show page {key}", flush=True)
                self._json({"ok": True})
                return
            controls = {
                "/new-game": lambda body: analyzer.new_game(),
                "/settings": lambda body: analyzer.update_settings(
                    side=body.get("side"), think_time=body.get("think_time"),
                    threat=body.get("threat"), paused=body.get("paused")),
                "/calibrate/next": lambda body: analyzer.request_calibration(str(body.get("kind", "screen"))),
                "/calibrate/reset": lambda body: analyzer.reset_calibration(),
                "/engine/restart": lambda body: analyzer.restart_engine(),
                "/openings": lambda body: analyzer.update_openings(
                    enabled=body.get("enabled"), allowed=body.get("allowed")),
                "/openings/shuffle": lambda body: analyzer.shuffle_openings(),
                "/training/start": lambda body: analyzer.start_training(body.get("side")),
                "/training/side": lambda body: analyzer.set_training_side(str(body.get("side", ""))),
                "/training/skip": lambda body: analyzer.skip_training(),
                "/training/from-start": lambda body: analyzer.training_from_start(),
                "/training/stop": lambda body: analyzer.stop_training(),
                "/training/train": lambda body: analyzer.train(),
                "/training/reset": lambda body: analyzer.reset_training(),
                "/pickup/dismiss": lambda body: analyzer.dismiss_pickup(),
            }
            if path == "/pickup/confirm":
                if analyzer is None:
                    self._send(409, b"not available in demo mode", "text/plain")
                    return
                body = self._body_json()
                self._json(analyzer.confirm_pickup(str(body.get("board_fen", "")), str(body.get("turn", ""))))
                return
            if path in controls:
                if analyzer is None:
                    self._send(409, b"not available in demo mode", "text/plain")
                    return
                controls[path](self._body_json())
                self._json({"ok": True})
                return
            if path != "/photo":
                self._send(404, b"not found", "text/plain")
                return
            length = int(self.headers.get("Content-Length") or 0)
            if not 0 < length <= MAX_PHOTO_BYTES:
                self._send(400, b"photo missing or too large", "text/plain")
                return
            data = self.rfile.read(length)
            saved = save_photo(data)
            print(f"photo from glasses: {saved.name} ({len(data) // 1024} KB)", flush=True)
            if analyzer is None:  # demo mode: just keep the photo
                answer = {"ok": True, "status": "saved", "message": saved.name, "san": "", "score": "", "fen": ""}
            else:
                calibrate = parse_qs(query).get("calibrate", ["0"])[0] == "1"
                try:  # how long the glasses took, as measured on the iPhone
                    photo_seconds = float(self.headers.get("X-Photo-Seconds", ""))
                except ValueError:
                    photo_seconds = None
                answer = analyzer.handle(data, calibrate=calibrate, photo_seconds=photo_seconds,
                                         timing=self.headers.get("X-Photo-Timing", "")).public()
            try:
                save_record(saved, answer, analyzer)
            except OSError as e:
                print(f"Couldn't save the photo record: {e}", flush=True)
            self._send(200, json.dumps(answer).encode(), "application/json")

        def log_message(self, *args):  # keep the terminal quiet; moves are logged instead
            pass

    return Handler


def advertise(port: int, name: str) -> subprocess.Popen:
    """Register a Bonjour service with macOS's built-in dns-sd tool."""
    host = socket.gethostname()
    if not host.endswith(".local"):
        host += ".local"
    return subprocess.Popen(["dns-sd", "-R", name, SERVICE_TYPE, "local", str(port), f"host={host}", f"port={port}"],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def main() -> int:
    p = argparse.ArgumentParser(description="Serve Chess Vision suggestions to the iPhone app.")
    p.add_argument("--calib", default="glasses",
                   help="calibration name (made by the first pinch at a starting position)")
    p.add_argument("--demo", action="store_true", help="cycle example moves instead of reading photos")
    p.add_argument("--me", choices=["auto", "white", "black", "both"], default="auto",
                   help="which side you play (auto: the colour at the bottom of the board)")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--time", type=float, default=0.5, help="Stockfish thinking time in seconds")
    p.add_argument("--every", type=float, default=15.0, help="seconds per demo position")
    p.add_argument("--name", default="Chess Vision", help="name shown to the iPhone app")
    p.add_argument("--no-log", action="store_true", help="don't write logs/run-….log")
    p.add_argument("--no-webapp", action="store_true", help="don't start the glasses web app or Tailscale")
    args = p.parse_args()
    if not args.no_log:
        log_path = RunLog.start()
        print(f"Logging this run to {log_path.relative_to(ROOT)}; photos and their records go to captures/",
              flush=True)

    box = StateBox()
    worker, analyzer = None, None
    if args.demo:
        worker = DemoCycler(box, every=args.every)
    else:
        sides = {"white": [chess.WHITE], "black": [chess.BLACK], "both": [chess.WHITE, chess.BLACK],
                 "auto": [chess.WHITE]}[args.me]
        analyzer = PhotoAnalyzer(box, None, sides, calibration_path(args.calib), think_time=args.time,
                                 auto_side=args.me == "auto")

    server = ThreadingHTTPServer(("0.0.0.0", args.port), make_handler(box, analyzer))
    # The glasses web app (on the Meta Ray-Ban Display) reaches the Mac through Tailscale Funnel.
    webapp, tailscaled = (None, None) if args.demo or args.no_webapp else \
        webapp_server.start_webapp(args.port, log=lambda m: print(m, flush=True))
    bonjour = advertise(args.port, args.name)
    # Treat `kill` like Ctrl+C so the Bonjour announcement is always withdrawn.
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    if worker:
        worker.start()
    if analyzer:
        ready = "calibrated, pinch to read the board" if analyzer.classifier else \
            "not calibrated yet: first pinch at a starting position"
        mode = f"reading glasses photos ({args.calib}: {ready})"
    else:
        mode = "demo moves"
    print(f"Chess Vision server on http://{socket.gethostname()}:{args.port}  ({mode}). Ctrl+C to stop.", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        if worker:
            worker.stop()
        if analyzer and analyzer.engine:
            analyzer.engine.close()
            print("Stockfish stopped.", flush=True)
        bonjour.terminate()
        if webapp is not None:
            webapp.shutdown()
        webapp_server.stop_tailscale(tailscaled)
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
