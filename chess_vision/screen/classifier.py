"""Recognise what is on each square of a flattened on-screen board.

Calibration is one-shot: show it a screenshot of the starting position in
your site's piece set and colours, and it learns every piece from that.
Because the starting position is known, no labelled dataset is needed.

Each square becomes a small feature image:
  * the square's own background colour is found from its corners,
  * pixels that differ from it are the piece ("foreground"),
  * foreground brightness is measured against the board's light and dark
    square colours, and background pixels are set to a neutral value.
This removes the square colour (light, dark or last-move highlight), so a
knight learned on a light square still matches on a dark one.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import chess
import cv2
import numpy as np

CELL = 64          # pixels per square in the flattened board (512 / 8)
FEATURE = 24       # feature image side
NEUTRAL = 0.5      # value given to background pixels
EMPTY = "."
FG_THRESHOLD = 28  # colour distance from the square background that counts as piece


@dataclass
class BoardColours:
    light: np.ndarray   # BGR of light squares
    dark: np.ndarray    # BGR of dark squares

    @property
    def light_gray(self) -> float:
        return float(_gray(self.light))

    @property
    def dark_gray(self) -> float:
        return float(_gray(self.dark))


def _gray(bgr) -> float:
    b, g, r = np.asarray(bgr, np.float32)[..., 0], np.asarray(bgr, np.float32)[..., 1], np.asarray(bgr, np.float32)[..., 2]
    return 0.114 * b + 0.587 * g + 0.299 * r


def cells(warped: np.ndarray) -> List[List[np.ndarray]]:
    """Split a 512x512 board into 8 rows of 8 squares (image order, top-left first)."""
    n = warped.shape[0] // 8
    return [[warped[r * n:(r + 1) * n, c * n:(c + 1) * n] for c in range(8)] for r in range(8)]


def cell_background(cell: np.ndarray) -> np.ndarray:
    """Median colour of the four corners of a square (BGR)."""
    n = cell.shape[0]
    p, i = max(2, int(n * 0.14)), max(1, int(n * 0.05))
    patches = [cell[i:i + p, i:i + p], cell[i:i + p, n - i - p:n - i],
               cell[n - i - p:n - i, i:i + p], cell[n - i - p:n - i, n - i - p:n - i]]
    meds = np.array([np.median(x.reshape(-1, 3), axis=0) for x in patches])
    # Median per channel across corners, so one corner with a coordinate label is ignored.
    return np.median(meds, axis=0)


def board_colours(warped: np.ndarray) -> Tuple[BoardColours, np.ndarray]:
    """Estimate light and dark square colours. Also returns the 8x8x3 per-square backgrounds."""
    bgs = np.array([[cell_background(c) for c in row] for row in cells(warped)], np.float32)
    light_mask = (np.add.outer(np.arange(8), np.arange(8)) % 2) == 0
    return BoardColours(light=np.median(bgs[light_mask], axis=0), dark=np.median(bgs[~light_mask], axis=0)), bgs


def square_feature(cell: np.ndarray, bg: np.ndarray, colours: BoardColours) -> Tuple[np.ndarray, float]:
    """Return (feature vector, fraction of the square covered by piece pixels)."""
    n = cell.shape[0]
    m = int(n * 0.06)
    inner = cell[m:n - m, m:n - m].astype(np.float32)
    dist = np.linalg.norm(inner - bg[None, None, :], axis=2)
    fg = dist > FG_THRESHOLD
    # Remove isolated specks (noise, coordinate-letter fragments).
    fg = cv2.morphologyEx(fg.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)).astype(bool)
    span = max(colours.light_gray - colours.dark_gray, 20.0)
    gray = _gray(inner)
    # Channel 1: brightness on a board-relative scale (dark square = 0, light = 1),
    # faded softly into the neutral value where the pixel looks like background.
    weight = np.clip((dist - FG_THRESHOLD * 0.4) / FG_THRESHOLD, 0, 1)
    level = np.clip((gray - colours.dark_gray) / span, -2.5, 3.0)
    shape = weight * level + (1 - weight) * NEUTRAL
    # Channel 2: how much darker than its own square each pixel is. Piece
    # outlines and black pieces are dark on every square colour, so this
    # survives blur, glare and low contrast.
    darker = np.clip((_gray(bg) - gray) / span, 0, 3.0)
    feat = np.concatenate([
        cv2.resize(shape.astype(np.float32), (FEATURE, FEATURE), interpolation=cv2.INTER_AREA).ravel(),
        cv2.resize(darker.astype(np.float32), (FEATURE, FEATURE), interpolation=cv2.INTER_AREA).ravel(),
    ])
    return feat, float(fg.mean())


def _other_colour_copies(grid, bgs, colours: BoardColours, labels: List[str]):
    """Each piece in the start position stands on one square colour only (the
    black king on a light square, for example). Cut every piece out and paste
    it onto an empty square of the other colour, so each piece is learned on
    both light and dark squares.

    `labels` is in image order (row by row, 64 entries)."""
    empties = {0: [], 1: []}  # square colour parity -> empty cells
    for r in range(8):
        for c in range(8):
            if labels[r * 8 + c] == EMPTY:
                empties[(r + c) % 2].append((r, c))
    features, out_labels = [], []
    for r in range(8):
        for c in range(8):
            label = labels[r * 8 + c]
            target = empties[1 - (r + c) % 2]
            if label == EMPTY or not target:
                continue
            er, ec = target[(r * 8 + c) % len(target)]
            piece = grid[r][c].astype(np.float32)
            # Piece pixels, including the anti-aliased edge, grown by a pixel.
            mask = np.linalg.norm(piece - bgs[r, c][None, None, :], axis=2) > FG_THRESHOLD * 0.5
            mask = cv2.dilate(mask.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
            composite = np.where(mask[..., None], grid[r][c], grid[er][ec])
            feat, _ = square_feature(composite, bgs[er, ec], colours)
            features.append(feat)
            out_labels.append(label)
    return features, out_labels


@dataclass
class SquareGuess:
    label: str          # 'P', 'n', ... or '.' for empty
    confidence: float   # 0..1, how clearly the best match beat the runner-up


class PieceClassifier:
    """Nearest-neighbour matching against templates learned from one start position."""

    LEARNED_LIMIT = 800  # templates learned from games (oldest dropped first)

    def __init__(self, features: np.ndarray, labels: List[str], empty_fill: float, name: str = "",
                 origins: Optional[List[str]] = None):
        self.features = np.asarray(features, np.float32)
        self.labels = list(labels)
        self.empty_fill = float(empty_fill)
        self.name = name
        # "c": from a calibration photo, "g": learned from a followed game
        self.origins = list(origins) if origins is not None else ["c"] * len(self.labels)

    # ----- calibration -------------------------------------------------
    @classmethod
    def calibrate(cls, warped: np.ndarray, white_at_bottom: Optional[bool] = None, name: str = "") -> "PieceClassifier":
        """Learn from a flattened board showing the standard starting position."""
        colours, bgs = board_colours(warped)
        grid = cells(warped)
        feats, fills = {}, {}
        for r in range(8):
            for c in range(8):
                feats[r, c], fills[r, c] = square_feature(grid[r][c], bgs[r, c], colours)

        if white_at_bottom is None:
            # White pieces are lighter than black ones: compare the bottom and top two rows.
            def brightness(rows):
                """Average brightness of the piece pixels in these rows."""
                shape = np.concatenate([feats[r, c][:FEATURE * FEATURE] for r in rows for c in range(8)])
                return shape[np.abs(shape - NEUTRAL) > 0.05].mean()
            white_at_bottom = brightness([6, 7]) > brightness([0, 1])

        start = chess.Board()
        features, labels = [], []
        for r in range(8):
            for c in range(8):
                sq = chess.square(c, 7 - r) if white_at_bottom else chess.square(7 - c, r)
                piece = start.piece_at(sq)
                features.append(feats[r, c])
                labels.append(piece.symbol() if piece else EMPTY)

        empty = [fills[r, c] for r in range(2, 6) for c in range(8)]
        pieces = [fills[r, c] for r in (0, 1, 6, 7) for c in range(8)]
        if np.mean(pieces) < 4 * max(np.mean(empty), 0.005):
            raise ValueError("This doesn't look like the starting position: pieces are hard to tell from empty squares.")
        # Empty squares are those with clearly less piece area than the smallest piece (a pawn).
        empty_fill = float((max(empty) + min(pieces)) / 2)
        extra_features, extra_labels = _other_colour_copies(grid, bgs, colours, labels)
        features += extra_features
        labels += extra_labels
        clf = cls(np.array(features), labels, empty_fill, name)
        clf._add_blurred_copies()
        return clf

    def _add_blurred_copies(self) -> None:
        """Add a slightly blurred copy of every piece template, so matching is
        more tolerant of photos and soft screenshots."""
        extra_f, extra_l = [], []
        for f, l in zip(self.features, self.labels):
            if l == EMPTY:
                continue
            chans = f.reshape(2, FEATURE, FEATURE)
            extra_f.append(np.concatenate([cv2.GaussianBlur(ch, (0, 0), 0.8).ravel() for ch in chans]))
            extra_l.append(l)
        self.features = np.vstack([self.features, np.array(extra_f, np.float32)])
        self.labels += extra_l
        self.origins += ["c"] * len(extra_l)

    # ----- prediction --------------------------------------------------
    def classify(self, cell: np.ndarray, bg: np.ndarray, colours: BoardColours) -> SquareGuess:
        feat, fill = square_feature(cell, bg, colours)
        if fill < self.empty_fill * 0.25:  # clearly nothing there
            return SquareGuess(EMPTY, 1.0)
        # Otherwise let the nearest template decide, empty squares included:
        # in blurry photos a light piece on a light square shows little area.
        d = np.linalg.norm(self.features - feat[None], axis=1)
        order = np.argsort(d)
        best_label = self.labels[order[0]]
        runner = next((d[i] for i in order[1:] if self.labels[i] != best_label), d[order[0]] * 2)
        conf = float(np.clip(1 - d[order[0]] / max(runner, 1e-6), 0, 1))
        return SquareGuess(best_label, conf)

    def classify_board(self, warped: np.ndarray) -> List[List[SquareGuess]]:
        colours, bgs = board_colours(warped)
        grid = cells(warped)
        return [[self.classify(grid[r][c], bgs[r, c], colours) for c in range(8)] for r in range(8)]

    # ----- learning from games ------------------------------------------
    def learn(self, warped: np.ndarray, examples: List[Tuple[int, int, str]]) -> int:
        """Add templates for squares whose real content is known (from the game being
        followed): (image row, image column, label). Returns how many were added."""
        if not examples:
            return 0
        colours, bgs = board_colours(warped)
        grid = cells(warped)
        feats, labels = [], []
        for r, c, label in examples:
            feat, _ = square_feature(grid[r][c], bgs[r, c], colours)
            feats.append(feat)
            labels.append(label)
            if label != EMPTY:  # and a softer copy, as for calibration
                chans = feat.reshape(2, FEATURE, FEATURE)
                feats.append(np.concatenate([cv2.GaussianBlur(ch, (0, 0), 0.8).ravel() for ch in chans]))
                labels.append(label)
        self.features = np.vstack([self.features, np.array(feats, np.float32)])
        self.labels += labels
        self.origins += ["g"] * len(labels)
        learned = [i for i, o in enumerate(self.origins) if o == "g"]
        if len(learned) > self.LEARNED_LIMIT:
            drop = set(learned[:len(learned) - self.LEARNED_LIMIT])
            keep = [i for i in range(len(self.labels)) if i not in drop]
            self.features = self.features[keep]
            self.labels = [self.labels[i] for i in keep]
            self.origins = [self.origins[i] for i in keep]
        return len(labels)

    @property
    def learned_count(self) -> int:
        return self.origins.count("g")

    # ----- storage -----------------------------------------------------
    def merge(self, other: "PieceClassifier") -> "PieceClassifier":
        """Combine two calibrations of the same board (e.g. glasses photos from
        different angles or light): every template is kept."""
        return PieceClassifier(np.vstack([self.features, other.features]), self.labels + other.labels,
                               min(self.empty_fill, other.empty_fill), self.name, self.origins + other.origins)

    @property
    def photo_count(self) -> int:
        """How many starting positions this has learned from (one white king each, blurred copy included)."""
        kings = sum(1 for l, o in zip(self.labels, self.origins) if l == "K" and o == "c")
        return max(1, kings // 4)

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, features=self.features, labels=np.array(self.labels),
                            empty_fill=self.empty_fill, name=self.name, origins=np.array(self.origins))

    @classmethod
    def load(cls, path: Path) -> "PieceClassifier":
        data = np.load(Path(path), allow_pickle=False)
        origins = [str(x) for x in data["origins"]] if "origins" in data.files else None
        return cls(data["features"], [str(x) for x in data["labels"]], float(data["empty_fill"]), str(data["name"]),
                   origins)
