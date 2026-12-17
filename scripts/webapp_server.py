"""Serve the Chess Vision glasses web app, for Tailscale Funnel to make public.

The web app runs on the Meta Ray-Ban Display glasses: it takes camera frames and draws the
board itself. This server is its door to the Mac, and the only part exposed to the internet,
only under a secret path:
  https://<mac>.<tailnet>.ts.net/<secret>/        the web app
  .../<secret>/api/state                          what to draw now (a little JSON)
  .../<secret>/api/frame   (POST a JPEG)         a camera frame: read by the main server
  .../<secret>/api/log     (POST JSON)           what the app reports (camera checks, timings)
Everything else is 404. The main Chess Vision server (port 8765, started by the Mac app)
stays private: this one talks to it on 127.0.0.1, as the iPhone app would.

The main server (glasses_server.py, started by the Mac app) runs this in a thread and starts
Tailscale with it; on its own, for testing:
  .venv/bin/python scripts/webapp_server.py            # port 8766; prints the secret path
"""
from __future__ import annotations

import argparse
import json
import secrets
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

WEBAPP = ROOT / "webapp"
TS_DIR = Path.home() / ".chess-vision-tailscale"   # Tailscale's state, socket and log
SECRET_FILE = TS_DIR / "webapp-secret"
TS_SOCKET = TS_DIR / "tailscaled.sock"
WEBAPP_PORT = 8766
MAIN_SERVER = "http://127.0.0.1:8765"
seen = {"glasses": 0.0}  # when the glasses app last asked for anything
MAX_FRAME = 5 * 1024 * 1024
CROP_EDGE = 4  # px: a board this close to an edge the crop made may be cut off by the crop
TYPES = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8",
         ".css": "text/css; charset=utf-8", ".png": "image/png", ".svg": "image/svg+xml"}


def secret() -> str:
    """A random path part, made once and kept outside the repository."""
    if SECRET_FILE.exists():
        return SECRET_FILE.read_text().strip()
    SECRET_FILE.parent.mkdir(parents=True, exist_ok=True)
    value = secrets.token_urlsafe(18)
    SECRET_FILE.write_text(value)
    SECRET_FILE.chmod(0o600)
    return value


# -- Tailscale: the public HTTPS address ------------------------------------------------------

def _tool(name: str) -> Optional[str]:
    """Homebrew's tailscale tools (the Mac app's PATH may not include Homebrew)."""
    for candidate in (shutil.which(name), f"/opt/homebrew/bin/{name}", f"/opt/homebrew/opt/tailscale/bin/{name}",
                      f"/usr/local/bin/{name}"):
        if candidate and Path(candidate).exists():
            return candidate
    return None


def tailscale(*args: str, timeout: float = 15) -> subprocess.CompletedProcess:
    return subprocess.run([_tool("tailscale") or "tailscale", f"--socket={TS_SOCKET}", *args],
                          capture_output=True, text=True, timeout=timeout)


def tailscale_state() -> str:
    """Running | NeedsLogin | Stopped… or "" when Tailscale's service isn't running."""
    try:
        done = tailscale("status", "--json", timeout=5)
        return json.loads(done.stdout).get("BackendState", "") if done.stdout.strip() else ""
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return ""


def start_tailscale(log=print) -> Optional[subprocess.Popen]:
    """Start Tailscale (no admin password: it runs as you, in userspace) and its Funnel to the
    web app. Returns the service if this started it, to stop it again on exit; None if it was
    already running or can't start."""
    daemon = _tool("tailscaled")
    if daemon is None or _tool("tailscale") is None:
        log("Web app: Tailscale isn't installed (brew install tailscale): glasses web app offline")
        return None
    proc = None
    if not tailscale_state():
        TS_DIR.mkdir(parents=True, exist_ok=True)
        out = open(TS_DIR / "tailscaled.log", "ab")
        proc = subprocess.Popen([daemon, "--tun=userspace-networking", f"--statedir={TS_DIR}",
                                 f"--socket={TS_SOCKET}", "--port=0"], stdout=out, stderr=subprocess.STDOUT,
                                start_new_session=True)
        for _ in range(80):  # up to 20 s to reconnect to Tailscale
            if tailscale_state() not in ("", "NoState", "Starting"):
                break
            time.sleep(0.25)
    state = tailscale_state()
    if state != "Running":
        log(f"Web app: Tailscale is {state or 'not responding'}: sign in with "
            f"`tailscale --socket={TS_SOCKET} up` (glasses web app offline)")
        return proc
    try:
        if str(WEBAPP_PORT) not in tailscale("funnel", "status").stdout:
            tailscale("funnel", "--bg", str(WEBAPP_PORT), timeout=40)
        log(f"Web app: online at {public_url()}")
    except (OSError, subprocess.TimeoutExpired) as e:
        log(f"Web app: couldn't open the Funnel: {e}")
    return proc


def public_url() -> str:
    try:
        name = json.loads(tailscale("status", "--json", timeout=5).stdout)["Self"]["DNSName"].rstrip(".")
        return f"https://{name}/"
    except (OSError, ValueError, KeyError, subprocess.TimeoutExpired):
        return ""


def stop_tailscale(proc: Optional[subprocess.Popen]) -> None:
    """Stop the service this started: the public address goes away with the Mac app."""
    if proc is not None and proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


def start_webapp(main_port: int, log=print):
    """The web app server, in a thread of the main server; returns (http server, tailscale)."""
    global MAIN_SERVER
    MAIN_SERVER = f"http://127.0.0.1:{main_port}"
    try:
        server = ThreadingHTTPServer(("127.0.0.1", WEBAPP_PORT), make_handler(secret()))
    except OSError as e:
        log(f"Web app: port {WEBAPP_PORT} is busy ({e}): glasses web app offline")
        return None, None
    threading.Thread(target=server.serve_forever, daemon=True).start()
    proc = start_tailscale(log)
    return server, proc


def webapp_info() -> dict:
    """For the Mac app: is the glasses web app connected?"""
    ago = time.time() - seen["glasses"] if seen["glasses"] else None
    return {"glasses_connected": ago is not None and ago < 6,
            "seconds_ago": round(ago, 1) if ago is not None else None}


# -- talking to the main server -------------------------------------------------------------

def main_get(path: str, timeout: float = 3) -> Optional[dict]:
    try:
        with urllib.request.urlopen(MAIN_SERVER + path, timeout=timeout) as r:
            return json.load(r)
    except (OSError, ValueError):
        return None


def main_post(path: str, data: bytes, headers: dict, timeout: float = 60) -> Optional[dict]:
    req = urllib.request.Request(MAIN_SERVER + path, data=data, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.load(r)
    except (OSError, ValueError):
        return None


def app_state() -> dict:
    """Everything the glasses draw, from the main server's /status and /info."""
    status, info = main_get("/status"), main_get("/info")
    if status is None or info is None:
        return {"server": False, "mode": "offline",
                "message": "Chess Vision isn't running on the Mac. Open the Mac app."}
    settings = info.get("settings") or {}
    photo = info.get("photo") or {}
    training = info.get("training") or {}
    pickup = info.get("pickup") or {}
    game = info.get("game") or {}
    playing = settings.get("playing", "white")
    # Draw the board the way round the wearer sees it: as in the last photo, else from their side.
    seen = photo.get("white_at_bottom")
    white_at_bottom = seen if isinstance(seen, bool) else playing != "black"
    out = {
        "server": True,
        "id": status.get("id"),
        "status": status.get("status", ""),
        "message": status.get("message", ""),
        "to_move": status.get("to_move", ""),
        "playing": playing,
        "paused": bool(settings.get("paused")),
        "white_at_bottom": white_at_bottom,
        "board_fen": (status.get("fen") or game.get("fen") or "").split(" ")[0],
        "moves": len(game.get("moves") or []),
        "pages": [p for p in status.get("pages", []) if p.get("move")],
        "thinking": (info.get("engine") or {}).get("state") == "thinking",
    }
    if training.get("active"):
        last = training.get("last") or {}
        out.update(mode="training", training={
            "n": training.get("n"), "goal": training.get("goal"), "side": training.get("side"),
            "board_fen": training.get("fen", ""), "put": training.get("filled", []),
            "take": training.get("emptied", []), "last": last.get("message", "")})
        out["white_at_bottom"] = training.get("side") == "white"
    elif pickup.get("active"):
        out.update(mode="pickup", pickup={
            "board_fen": pickup.get("board_fen", ""), "unsure": pickup.get("unsure", []),
            "pinches": pickup.get("pinches", 0), "turn": pickup.get("turn", "")})
        out["white_at_bottom"] = bool(pickup.get("white_at_bottom", white_at_bottom))
    else:
        out["mode"] = "game"
    return out


# -- frames -----------------------------------------------------------------------------------

def parse_crop(header: str) -> Optional[Tuple[int, int, int, int, int, int]]:
    """'x,y,w,h,W,H' from the X-Crop header: where the glasses cut this frame from their
    W×H view."""
    try:
        x, y, w, h, fw, fh = (int(v) for v in header.split(","))
        return (x, y, w, h, fw, fh) if w > 0 and h > 0 else None
    except ValueError:
        return None


def crop_cuts_board(data: bytes, crop) -> bool:
    """Whether the board runs over a side of the crop that the crop made (not the view's own
    edge). Checked before the main server sees the frame, so a cut board never reaches the game."""
    from chess_vision.photo import decode_photo
    from chess_vision.screen.reader import BoardNotFound, locate
    x, y, w, h, fw, fh = crop
    try:
        quad = locate(decode_photo(data)).quad
    except BoardNotFound:
        return True  # nothing in the crop: let the whole view have a go
    xs, ys = quad[:, 0], quad[:, 1]
    return bool((x > 0 and xs.min() < CROP_EDGE) or (y > 0 and ys.min() < CROP_EDGE) or
                (x + w < fw and xs.max() > w - CROP_EDGE) or (y + h < fh and ys.max() > h - CROP_EDGE))


def handle_frame(data: bytes, crop) -> dict:
    started = time.time()
    if crop and crop_cuts_board(data, crop):
        return {"retry_whole": True}
    answer = main_post("/photo", data, {"Content-Type": "image/jpeg"})
    if answer is None:
        return {"ok": False, "message": "Chess Vision isn't running on the Mac. Open the Mac app.",
                "state": app_state()}
    info = main_get("/info") or {}
    quad = (info.get("photo") or {}).get("quad")
    if quad and crop:  # back to the glasses' whole view, for cropping the next frame
        quad = [[x + crop[0], y + crop[1]] for x, y in quad]
    return {"ok": answer.get("ok", False), "status": answer.get("status", ""),
            "message": answer.get("message", ""), "quad": quad,
            "mac_ms": round((time.time() - started) * 1000), "state": app_state()}


# -- the server -------------------------------------------------------------------------------

def make_handler(key: str):
    prefix = f"/{key}/"

    class Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, body: bytes, kind: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, payload: dict) -> None:
            self._send(200, json.dumps(payload).encode(), "application/json")

        def _path(self) -> str:
            path = self.path.split("?", 1)[0]
            if path == f"/{key}":
                return "/"
            return "/" + path[len(prefix):] if path.startswith(prefix) else ""

        def do_GET(self):  # noqa: N802
            path = self._path()
            if not path:
                self._send(404, b"not found", "text/plain")
            elif path == "/api/state":
                seen["glasses"] = time.time()
                self._json(app_state())
            else:
                name = "index.html" if path == "/" else path.lstrip("/")
                file = (WEBAPP / name).resolve()
                if WEBAPP.resolve() not in file.parents or not file.is_file():
                    self._send(404, b"not found", "text/plain")
                    return
                self._send(200, file.read_bytes(), TYPES.get(file.suffix, "application/octet-stream"))

        def do_POST(self):  # noqa: N802
            path = self._path()
            length = int(self.headers.get("Content-Length") or 0)
            if path == "/api/log":  # what the glasses app reports (camera checks, timings)
                body = self.rfile.read(min(length, 20000)).decode("utf-8", "replace")
                print("glasses say: " + body, flush=True)
                self._json({})
            elif path == "/api/frame":
                seen["glasses"] = time.time()
                if not 0 < length <= MAX_FRAME:
                    self._send(400, b"frame missing or too large", "text/plain")
                    return
                answer = handle_frame(self.rfile.read(length), parse_crop(self.headers.get("X-Crop", "")))
                print("frame: " + json.dumps({k: v for k, v in answer.items() if k != "state"}), flush=True)
                self._json(answer)
            else:
                self._send(404, b"not found", "text/plain")

        def log_message(self, fmt, *args):
            pass  # quiet: frames and reports are printed above; strangers aren't logged

    return Handler


def main() -> int:
    p = argparse.ArgumentParser(description="Serve the Chess Vision glasses web app.")
    p.add_argument("--port", type=int, default=WEBAPP_PORT)
    args = p.parse_args()
    key = secret()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(key))
    print(f"Web app on http://127.0.0.1:{args.port}/{key}/  (Funnel makes it public over HTTPS)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
