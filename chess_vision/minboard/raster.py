"""Turn a mini-board SVG into a PNG using macOS Quick Look (no extra software)."""
from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path


def svg_to_png(svg: str, size: int = 600, colours: int = 0) -> bytes:
    """colours: palette size for the lens (0: LENS_COLOURS)."""
    tmp = Path(tempfile.mkdtemp())
    try:
        src = tmp / "board.svg"
        src.write_text(svg, encoding="utf-8")
        subprocess.run(["qlmanage", "-t", "-s", str(size), "-o", str(tmp), str(src)],
                       check=True, capture_output=True, timeout=20)
        out = tmp / "board.svg.png"
        if not out.exists():
            raise RuntimeError("Quick Look did not produce a PNG")
        return fewer_colours(out.read_bytes(), colours or LENS_COLOURS)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


LENS_COLOURS = 32  # the lens picture is a few flat colours; 32 keeps edges smooth


def fewer_colours(png: bytes, colours: int = LENS_COLOURS) -> bytes:
    """Reduce a lens picture to a small palette: it looks the same but is about 60% smaller,
    so each swipe reaches the glasses (over Bluetooth) sooner."""
    import cv2
    import numpy as np

    img = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return png
    pixels = img.reshape(-1, 3).astype(np.float64)
    rng = np.random.default_rng(0)
    sample = pixels[rng.choice(len(pixels), size=min(20000, len(pixels)), replace=False)]
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 15, 1.0)
    _, _, centres = cv2.kmeans(sample.astype(np.float32), colours, None, criteria, 1, cv2.KMEANS_PP_CENTERS)
    centres = centres.astype(np.float64)
    # nearest palette colour for every pixel (numpy's macOS matrix code can warn spuriously here)
    with np.errstate(all="ignore"):
        d = (pixels ** 2).sum(1)[:, None] - 2 * pixels @ centres.T + (centres ** 2).sum(1)[None, :]
    out = np.clip(centres, 0, 255).astype(np.uint8)[np.argmin(d, axis=1)].reshape(img.shape)
    ok, buf = cv2.imencode(".png", out, [cv2.IMWRITE_PNG_COMPRESSION, 9])
    return buf.tobytes() if ok and len(buf) < len(png) else png
