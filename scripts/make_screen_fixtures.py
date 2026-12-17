"""Generate synthetic test images of chess boards shown on a screen.

For each colour theme it makes:
  * a start-position screenshot (used to calibrate the piece classifier),
  * screenshots of random positions inside a fake app window, and
  * "photos" of those screens: perspective, blur, noise, glare, JPEG.

Boards are drawn with python-chess's SVG renderer and rasterised by macOS
Quick Look (qlmanage), so no extra software is needed. Output goes to
tests/fixtures/screen/ with a labels.json describing every image.

Run:  .venv/bin/python scripts/make_screen_fixtures.py
"""
from __future__ import annotations

import json
import random
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import chess  # noqa: E402
import chess.svg  # noqa: E402
import cv2  # noqa: E402
import numpy as np  # noqa: E402

OUT = ROOT / "tests" / "fixtures" / "screen"
THEMES = {
    "brown": {"square light": "#f0d9b5", "square dark": "#b58863",
              "square light lastmove": "#cdd26a", "square dark lastmove": "#aaa23a"},
    "green": {"square light": "#eeeed2", "square dark": "#769656",
              "square light lastmove": "#f6f669", "square dark lastmove": "#baca2b"},
    "blue": {"square light": "#dee3e6", "square dark": "#8ca2ad",
             "square light lastmove": "#c3d887", "square dark lastmove": "#92b166"},
}
POSITIONS_PER_THEME = 12
CANVAS = (800, 1280)  # height, width


def random_game(rng: random.Random) -> chess.Board:
    board = chess.Board()
    for _ in range(rng.randint(8, 70)):
        moves = list(board.legal_moves)
        if not moves:
            break
        captures = [m for m in moves if board.is_capture(m)]
        board.push(rng.choice(captures) if captures and rng.random() < 0.5 else rng.choice(moves))
        if board.is_game_over():
            board.pop()
            break
    return board


def rasterise(svgs: dict, size: int) -> dict:
    """Render {name: svg_text} to {name: BGR image} with one qlmanage call."""
    tmp = Path(tempfile.mkdtemp())
    try:
        paths = []
        for name, svg in svgs.items():
            p = tmp / f"{name}.svg"
            p.write_text(svg, encoding="utf-8")
            paths.append(str(p))
        subprocess.run(["qlmanage", "-t", "-s", str(size), "-o", str(tmp)] + paths,
                       check=True, capture_output=True)
        images = {}
        for name in svgs:
            img = cv2.imread(str(tmp / f"{name}.svg.png"), cv2.IMREAD_UNCHANGED)
            if img is None:
                raise RuntimeError(f"Quick Look did not render {name}")
            if img.shape[2] == 4:  # flatten transparency onto white
                alpha = img[:, :, 3:4] / 255.0
                img = (img[:, :, :3] * alpha + 255 * (1 - alpha)).astype(np.uint8)
            images[name] = img
        return images
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def fake_window(rng: random.Random, dark: bool) -> np.ndarray:
    h, w = CANVAS
    base = rng.randint(25, 50) if dark else rng.randint(225, 245)
    img = np.full((h, w, 3), base, np.uint8)
    panel = tuple(int(c) for c in np.clip(np.array([base] * 3) + (20 if dark else -20), 0, 255))
    cv2.rectangle(img, (0, 0), (w, 48), panel, -1)                  # top bar
    cv2.rectangle(img, (w - 330, 70), (w - 20, h - 40), panel, -1)  # move list panel
    ink = (200, 200, 200) if dark else (60, 60, 60)
    for i in range(14):
        y = 110 + i * 34
        cv2.putText(img, f"{i + 1}. e4 e5  Nf3 Nc6", (w - 310, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, ink, 1, cv2.LINE_AA)
    cv2.putText(img, "Opponent (1500)", (40, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, ink, 1, cv2.LINE_AA)
    cv2.putText(img, "You (1480)", (40, h - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, ink, 1, cv2.LINE_AA)
    return img


def place(canvas: np.ndarray, board_img: np.ndarray, rng: random.Random):
    h, w = CANVAS
    size = board_img.shape[0]
    x = rng.randint(30, w - 350 - size) if w - 350 - size > 30 else 30
    y = rng.randint(100, max(101, h - 60 - size))
    canvas[y:y + size, x:x + size] = board_img
    return [[x, y], [x + size, y], [x + size, y + size], [x, y + size]]


def photograph(img: np.ndarray, corners, rng: random.Random):
    """Simulate a phone/glasses photo of a monitor."""
    h, w = img.shape[:2]
    j = 0.08
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = np.float32([[rng.uniform(0, j) * w, rng.uniform(0, j) * h],
                      [w - rng.uniform(0, j) * w, rng.uniform(0, j) * h],
                      [w - rng.uniform(0, j) * w, h - rng.uniform(0, j) * h],
                      [rng.uniform(0, j) * w, h - rng.uniform(0, j) * h]])
    m = cv2.getPerspectiveTransform(src, dst)
    out = cv2.warpPerspective(img, m, (w, h), borderValue=(20, 20, 20))
    new_corners = cv2.perspectiveTransform(np.float32([corners]), m)[0].tolist()

    out = out.astype(np.float32)
    out = out * rng.uniform(0.75, 1.1) + rng.uniform(-20, 20)                 # exposure
    out += np.array([rng.uniform(-12, 12) for _ in range(3)], np.float32)   # colour cast
    gx, gy = rng.uniform(0, w), rng.uniform(0, h)                            # soft glare
    yy, xx = np.mgrid[0:h, 0:w]
    glare = np.exp(-(((xx - gx) ** 2 + (yy - gy) ** 2) / (2 * (w * 0.25) ** 2))) * rng.uniform(10, 45)
    out += glare[:, :, None]
    out = cv2.GaussianBlur(out, (0, 0), rng.uniform(0.6, 1.6))
    out += np.random.default_rng(rng.randint(0, 10 ** 6)).normal(0, rng.uniform(2, 6), out.shape)
    out = np.clip(out, 0, 255).astype(np.uint8)
    ok, jpg = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, rng.randint(70, 90)])
    return cv2.imdecode(jpg, cv2.IMREAD_COLOR), new_corners


def main() -> None:
    rng = random.Random(7)
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    labels = []

    for theme, colors in THEMES.items():
        boards, svgs = {}, {}
        for orientation in (chess.WHITE, chess.BLACK):
            name = f"{theme}-start-{'white' if orientation else 'black'}"
            boards[name] = (chess.Board(), orientation, None)
        for i in range(POSITIONS_PER_THEME):
            b = random_game(rng)
            orientation = chess.WHITE if i % 3 else chess.BLACK
            boards[f"{theme}-pos{i:02d}"] = (b, orientation, b.peek() if b.move_stack else None)
        size = 480
        for name, (b, orientation, last) in boards.items():
            svgs[name] = chess.svg.board(b, orientation=orientation, lastmove=last, size=size,
                                         coordinates=False, colors=colors)
        rendered = rasterise(svgs, size)

        for name, (b, orientation, last) in boards.items():
            board_px = rng.choice([400, 480, 560, 620])
            board_img = cv2.resize(rendered[name], (board_px, board_px), interpolation=cv2.INTER_AREA)
            canvas = fake_window(rng, dark=rng.random() < 0.6)
            corners = place(canvas, board_img, rng)
            entry = dict(theme=theme, fen=b.fen(), board_fen=b.board_fen(),
                         turn="w" if b.turn else "b", orientation="white" if orientation else "black",
                         lastmove=last.uci() if last else None)
            cv2.imwrite(str(OUT / f"{name}-screen.png"), canvas)
            labels.append(dict(entry, file=f"{name}-screen.png", kind="screen", corners=corners))
            if "start" not in name:
                photo, pc = photograph(canvas, corners, rng)
                cv2.imwrite(str(OUT / f"{name}-photo.jpg"), photo, [cv2.IMWRITE_JPEG_QUALITY, 95])
                labels.append(dict(entry, file=f"{name}-photo.jpg", kind="photo", corners=pc))
        print(f"{theme}: {len(boards)} boards")

    (OUT / "labels.json").write_text(json.dumps(labels, indent=1), encoding="utf-8")
    print(f"{len(labels)} images in {OUT}")


if __name__ == "__main__":
    main()
