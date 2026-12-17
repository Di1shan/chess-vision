"""Apple Vision image descriptors for square crops, through a small Swift helper.

The helper (featureprint.swift) is compiled on this Mac the first time it's needed,
with Xcode's Swift compiler, into build/featureprint. Nothing is downloaded. It
then stays running, so describing a board's 64 squares takes well under a second.
"""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
import threading
from pathlib import Path
from typing import List, Optional, Sequence

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
SOURCE = Path(__file__).with_name("featureprint.swift")
BINARY = ROOT / "build" / "featureprint"
DEVELOPER_DIR = "/Applications/Xcode.app/Contents/Developer"
CROP = 96  # squares are scaled to this size before Vision looks at them


class FeaturePrintError(RuntimeError):
    pass


def build(force: bool = False) -> Path:
    """Compile the helper if it's missing or older than its source."""
    if not force and BINARY.exists() and BINARY.stat().st_mtime >= SOURCE.stat().st_mtime:
        return BINARY
    BINARY.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    if Path(DEVELOPER_DIR).exists():
        env.setdefault("DEVELOPER_DIR", DEVELOPER_DIR)
    done = subprocess.run(["xcrun", "swiftc", "-O", str(SOURCE), "-o", str(BINARY)],
                          capture_output=True, text=True, env=env)
    if done.returncode != 0:
        raise FeaturePrintError("Couldn't build the Vision helper: " + (done.stderr.strip()[-400:] or "swiftc failed"))
    return BINARY


class FeaturePrinter:
    """One running helper process; thread-safe."""

    def __init__(self):
        self._proc: Optional[subprocess.Popen] = None
        self._lock = threading.Lock()

    def _start(self) -> subprocess.Popen:
        if self._proc is None or self._proc.poll() is not None:
            self._proc = subprocess.Popen([str(build())], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                          stderr=subprocess.DEVNULL, text=True, bufsize=1)
        return self._proc

    def describe(self, crops: Sequence[np.ndarray]) -> np.ndarray:
        """One vector per crop (BGR images), shape (len(crops), 768)."""
        with self._lock, tempfile.TemporaryDirectory(prefix="cv-squares-") as folder:
            for i, crop in enumerate(crops):
                cv2.imwrite(os.path.join(folder, f"{i:03d}.png"),
                            cv2.resize(crop, (CROP, CROP), interpolation=cv2.INTER_CUBIC))
            proc = self._start()
            try:
                proc.stdin.write(folder + "\n")
                proc.stdin.flush()
                line = proc.stdout.readline()
            except (BrokenPipeError, OSError) as e:
                self._proc = None
                raise FeaturePrintError(f"Vision helper stopped: {e}")
            vectors = json.loads(line or "[]")
        if len(vectors) != len(crops) or any(not v for v in vectors):
            raise FeaturePrintError("Vision couldn't describe every square")
        return np.array(vectors, np.float32)

    def close(self) -> None:
        if self._proc and self._proc.poll() is None:
            self._proc.stdin.close()
            self._proc.wait(timeout=5)
        self._proc = None


_shared: Optional[FeaturePrinter] = None


def shared() -> FeaturePrinter:
    global _shared
    if _shared is None:
        _shared = FeaturePrinter()
    return _shared


def available() -> bool:
    """True if the helper can be built and run on this Mac."""
    try:
        build()
        return True
    except (FeaturePrintError, FileNotFoundError, OSError):
        return False
