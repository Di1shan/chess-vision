"""Trained recognisers for physical boards.

A softmax (logistic regression) classifier over Apple Vision's descriptions of each
square, the same recipe Create ML's image classifier uses. Each square is described
twice: its tall crop (base and the space above, where a standing piece rises) and a
close-up of the square itself (the base).

Two are trained from the same labelled squares:
  * the piece model names the piece (or says empty): 13 classes;
  * the colour model only says empty, white piece or black piece: 3 classes. It is far
    more reliable (on 20 labelled photos, 98.8% of squares and 11 of 20 photos wholly
    right, against 1 of 20 for the piece model), so games are followed with it and the
    piece model is only needed to pick up a game halfway.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np

PIECES = ["P", "N", "B", "R", "Q", "K", "p", "n", "b", "r", "q", "k"]
CLASSES = PIECES + ["."]  # "." = empty
COLOURS = ["W", "B", "."]  # white piece, black piece, empty
VERSION = 2               # models from before (one view, pieces only) are not used


def colour_of(label: str) -> str:
    """A square's label (a piece symbol or ".") as W, B or "."."""
    return "." if label == "." else ("W" if label.isupper() else "B")


class SquareModel:
    def __init__(self, mean: np.ndarray, std: np.ndarray, w: np.ndarray, b: np.ndarray,
                 classes: Sequence[str] = CLASSES):
        self.mean, self.std, self.w, self.b = mean, std, w, b
        self.classes = list(classes)

    @classmethod
    def fit(cls, features: np.ndarray, labels: List[str], l2: float = 3e-3, steps: int = 500,
            rate: float = 0.5, classes: Sequence[str] = CLASSES) -> "SquareModel":
        """Train on squares labelled from `classes`."""
        classes = list(classes)
        x = np.asarray(features, np.float64)
        y = np.array([classes.index(l) for l in labels])
        mean, std = x.mean(0), x.std(0) + 1e-6
        x = (x - mean) / std
        n, k = len(x), len(classes)
        onehot = np.zeros((n, k))
        onehot[np.arange(n), y] = 1
        # Rare classes (kings, queens) count as much as common ones overall.
        counts = np.maximum(onehot.sum(0), 1)
        weight = (n / (k * counts))[y][:, None]
        w, b = np.zeros((x.shape[1], k)), np.zeros(k)
        with np.errstate(all="ignore"):
            for _ in range(steps):
                p = _softmax(x @ w + b)
                g = (p - onehot) * weight / n
                w -= rate * (x.T @ g + l2 * w)
                b -= rate * g.sum(0)
        return cls(mean, std, w, b, classes)

    def probabilities(self, features: np.ndarray) -> np.ndarray:
        x = (np.asarray(features, np.float64) - self.mean) / self.std
        with np.errstate(all="ignore"):
            return np.nan_to_num(_softmax(x @ self.w + self.b))

    def save(self, path: Path) -> None:
        np.savez_compressed(Path(path), mean=self.mean, std=self.std, w=self.w, b=self.b, version=VERSION,
                            classes=np.array(self.classes))

    @classmethod
    def load(cls, path: Path) -> Optional["SquareModel"]:
        """The model, or None if it's from an older version of the app (train again)."""
        d = np.load(Path(path), allow_pickle=False)
        if "version" not in d.files or int(d["version"]) != VERSION:
            return None
        classes = [str(c) for c in d["classes"]] if "classes" in d.files else CLASSES
        return cls(d["mean"], d["std"], d["w"], d["b"], classes)


def _softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def model_path(calibration: Path) -> Path:
    """glasses.npz -> glasses-board-model.npz"""
    return Path(calibration).with_name(Path(calibration).stem + "-board-model.npz")


def colour_model_path(calibration: Path) -> Path:
    """glasses.npz -> glasses-board-colours.npz"""
    return Path(calibration).with_name(Path(calibration).stem + "-board-colours.npz")
