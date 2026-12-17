"""Image loading and where calibrations are kept."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

CALIBRATION_DIR = Path(__file__).resolve().parents[2] / "calibration"


def load_image(path: str) -> np.ndarray:
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(f"Couldn't open image: {path}")
    return img


def calibration_path(name: str) -> Path:
    return CALIBRATION_DIR / f"{name}.npz"
