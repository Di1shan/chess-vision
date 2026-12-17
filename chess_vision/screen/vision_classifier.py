"""Piece recognition with Apple Vision feature prints.

Each square is described by Vision's image feature print (a network trained on a
huge range of images), then matched to the nearest square learned from a
starting-position photo. Unlike comparing brightness, this recognises a piece's
shape on either square colour: a black king learned on e8 (light) is still a king
on d6 (dark).

Vision sometimes gets the *colour* wrong for a piece it has only seen on the other
square colour, so the colour is checked against how light the piece's own pixels
are, and overruled when that's clear.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple

import chess
import cv2
import numpy as np

from ..vision.featureprint import FeaturePrinter, shared
from .classifier import EMPTY, FG_THRESHOLD, SquareGuess, _gray, board_colours, cells
from .locator import WARP_SIZE

MIN_TONE_SPLIT = 30.0  # light and dark pieces must differ at least this much to trust the split


def tone_split(tones: List[float]) -> Optional[Tuple[float, float]]:
    """Split this photo's piece brightnesses into light and dark pieces (photos are exposed
    differently, so the cut is found per photo). Returns (cut, gap needed to overrule Vision)."""
    vals = np.sort(np.array([t for t in tones if t is not None], np.float64))
    if len(vals) < 4:
        return None
    best, cut = -1.0, None
    for i in range(2, len(vals) - 1):  # the split with the biggest gap between group means (Otsu)
        lo, hi = vals[:i], vals[i:]
        score = len(lo) * len(hi) * (hi.mean() - lo.mean()) ** 2
        if score > best:
            best, cut = score, ((lo.mean() + hi.mean()) / 2, hi.mean() - lo.mean())
    if cut is None or cut[1] < MIN_TONE_SPLIT:
        return None
    middle, spread = cut
    return float(middle), float(max(12.0, spread * 0.2))


def piece_tone(cell: np.ndarray, bg: np.ndarray) -> Optional[float]:
    """Brightness of the piece itself: the middle third of the pixels that differ from the square
    (its body, not the dark outline or a bright highlight). None if there's hardly anything there."""
    n = cell.shape[0]
    m = int(n * 0.12)
    inner = cell[m:n - m, m:n - m].astype(np.float32)
    dist = np.linalg.norm(inner - bg[None, None, :], axis=2)
    g = np.sort(_gray(inner)[dist > FG_THRESHOLD])
    if len(g) < 10:
        return None
    return float(np.mean(g[len(g) // 3: 2 * len(g) // 3]))


def camera_like(crop: np.ndarray, blur: float, contrast: float) -> np.ndarray:
    """A softer, flatter copy of a square, as a camera photo of a screen would show it."""
    out = cv2.GaussianBlur(crop, (0, 0), blur * crop.shape[0] / 60.0) if blur else crop
    mean = out.reshape(-1, 3).mean(0)
    return np.clip((out.astype(np.float32) - mean) * contrast + mean, 0, 255).astype(np.uint8)


# Extra copies learned from each calibration photo: (blur, contrast).
AUGMENT = [(1.2, 1.0), (2.0, 0.8)]
# ...and as the board looks in smaller photos: pixels per square (Small photos give about 20).
SMALL_SQUARES = [30, 22, 17]


def as_if_small(image: np.ndarray, square_px: int) -> np.ndarray:
    """The flattened board as it comes out of a photo where each square was only
    `square_px` pixels: shrunk to that, then enlarged back (as flattening does)."""
    h, w = image.shape[:2]
    f = square_px / (WARP_SIZE / 8)
    small = cv2.resize(image, (max(8, round(w * f)), max(8, round(h * f))), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


# ----- physical boards ---------------------------------------------------------
# Real pieces stand up: seen at an angle, a piece rises above its square into the one
# behind it (towards the top of the photo). So a physical board is flattened with room
# above it, and each square is read from its base plus the space above it.
SQ = WARP_SIZE // 8
PAD_TOP = SQ * 3 // 2   # 1.5 squares: room for the far row's pieces
PAD_SIDE = SQ // 4


def board_view(img: np.ndarray, quad: np.ndarray) -> np.ndarray:
    """The board flattened like `warp`, but with PAD_TOP above it and PAD_SIDE either side."""
    dst = np.float32([[PAD_SIDE, PAD_TOP], [PAD_SIDE + WARP_SIZE, PAD_TOP],
                      [PAD_SIDE + WARP_SIZE, PAD_TOP + WARP_SIZE], [PAD_SIDE, PAD_TOP + WARP_SIZE]])
    m = cv2.getPerspectiveTransform(np.float32(quad), dst)
    return cv2.warpPerspective(img, m, (WARP_SIZE + 2 * PAD_SIDE, WARP_SIZE + PAD_TOP), flags=cv2.INTER_AREA)


def view_board(view: np.ndarray) -> np.ndarray:
    """The plain flattened board inside a board view."""
    return view[PAD_TOP:PAD_TOP + WARP_SIZE, PAD_SIDE:PAD_SIDE + WARP_SIZE]


def tall_crops(view: np.ndarray) -> List[np.ndarray]:
    """Each square's base and the 1.5 squares above it (a little wider than the square)."""
    out = []
    for r in range(8):
        for c in range(8):
            x0, x1 = PAD_SIDE + c * SQ - SQ // 4, PAD_SIDE + (c + 1) * SQ + SQ // 4
            y1 = PAD_TOP + (r + 1) * SQ
            out.append(view[y1 - SQ - PAD_TOP:y1, max(0, x0):x1])
    return out


# How much of a square's centre a piece covers: occupied squares are about 0.4 and up,
# empty ones about 0 (up to ~0.28 where the top of the piece in front reaches in).
OCCUPIED, EMPTY_BELOW = 0.35, 0.12


def centre_cover(warped: np.ndarray, band: Tuple[float, float] = (.3, .8)) -> np.ndarray:
    """8x8: share of each square's centre that differs from the square's own colour. A
    standing piece's base is there. (band: which part of the square's height, top to bottom.)"""
    _, bgs = board_colours(warped)
    grid = cells(warped)
    out = np.zeros((8, 8))
    for r in range(8):
        for c in range(8):
            cell = grid[r][c].astype(np.float32)
            n = cell.shape[0]
            core = cell[int(n * band[0]):int(n * band[1]), int(n * .25):int(n * .75)]
            out[r, c] = float((np.linalg.norm(core - bgs[r, c][None, None], axis=2) > FG_THRESHOLD).mean())
    return out


def overlapped(warped: np.ndarray, cover: np.ndarray) -> np.ndarray:
    """8x8: True where the piece on the square in front (nearer the camera) rises into this
    square, crossing its front edge, so this square's centre can't tell if it's occupied.
    A piece's own base sits mid-square and doesn't reach the front edge."""
    edge = centre_cover(warped, (.88, 1.0))
    out = np.zeros((8, 8), bool)
    out[:7] = (edge[:7] > 0.3) & (cover[1:] >= OCCUPIED)
    return out


def _crops(image: np.ndarray, kind: str = "screen") -> List[np.ndarray]:
    if kind == "board":
        return tall_crops(image)
    grid = cells(image)
    return [grid[r][c] for r in range(8) for c in range(8)]


def _tones(image: np.ndarray, kind: str = "screen") -> List[Optional[float]]:
    warped = view_board(image) if kind == "board" else image
    _, bgs = board_colours(warped)
    grid = cells(warped)
    return [piece_tone(grid[r][c], bgs[r, c]) for r in range(8) for c in range(8)]


NOT_START = "The board isn't at the starting position. Set it up and pinch again."


def looks_like_start(tones: List[Optional[float]]) -> bool:
    """The middle ranks are (nearly) empty. Only image rows 2-4 are checked: a standing piece
    rises into the row behind it, which at the start is a home rank or the 6th rank."""
    return sum(1 for r in (2, 3, 4) for c in range(8) if tones[r * 8 + c] is not None) <= 4


class VisionClassifier:
    """Nearest neighbour over Vision feature prints, with a light/dark check for colour."""

    LEARNED_LIMIT = 800

    def __init__(self, features: np.ndarray, labels: List[str], white_tone: float, black_tone: float,
                 name: str = "", origins: Optional[List[str]] = None,
                 printer: Optional[FeaturePrinter] = None, kind: str = "screen"):
        self.features = np.asarray(features, np.float32)
        self.labels = list(labels)
        self.white_tone, self.black_tone = float(white_tone), float(black_tone)
        self.name = name
        self.origins = list(origins) if origins is not None else ["c"] * len(self.labels)
        self.printer = printer or shared()
        # "screen": reads a flattened board (warp). "board": a physical board, read from a
        # board_view (taller crops, for standing pieces).
        self.kind = kind
        self.last_cover: Optional[np.ndarray] = None
        self.model = None  # a trained SquareModel (physical boards): decides which piece it is
        self.colour_model = None  # a trained SquareModel over COLOURS: empty, white or black
        # Physical boards, after each read (image order, 64 rows): how likely each square is
        # empty / white / black (COLOURS), and each piece or empty (CLASSES).
        self.last_colour_probs: Optional[np.ndarray] = None
        self.last_piece_probs: Optional[np.ndarray] = None
        self.last_overlap: Optional[np.ndarray] = None
        self.last_fit = 0.0  # how well the last board read matched what was learned (lower is better)

    # ----- calibration ---------------------------------------------------------
    @classmethod
    def calibrate(cls, warped: np.ndarray, white_at_bottom: Optional[bool] = None, name: str = "",
                  printer: Optional[FeaturePrinter] = None, kind: str = "screen") -> "VisionClassifier":
        """Learn from a flattened board showing the starting position (for kind "board",
        `warped` is a board_view of a physical board)."""
        printer = printer or shared()
        tones = _tones(warped, kind)
        if white_at_bottom is None:
            # White pieces are lighter: compare the bottom two rows with the top two.
            def mean_tone(rows):
                vals = [tones[r * 8 + c] for r in rows for c in range(8) if tones[r * 8 + c] is not None]
                return float(np.mean(vals)) if vals else 0.0
            white_at_bottom = mean_tone([6, 7]) > mean_tone([0, 1])
        start = chess.Board()
        labels = []
        for r in range(8):
            for c in range(8):
                sq = chess.square(c, 7 - r) if white_at_bottom else chess.square(7 - c, r)
                piece = start.piece_at(sq)
                labels.append(piece.symbol() if piece else EMPTY)
        crops = _crops(warped, kind)
        features = printer.describe(crops)
        # Also learn camera-like copies, so a sharp calibration still reads blurry photos.
        extra = [camera_like(c, b, k) for b, k in AUGMENT for c in crops]
        # Small-photo copies: lets Small (faster) glasses photos be read too.
        for px in SMALL_SQUARES:
            extra += _crops(as_if_small(warped, px), kind)
        features = np.vstack([features, printer.describe(extra)])
        base_labels = list(labels)
        copies = len(AUGMENT) + len(SMALL_SQUARES)
        labels = base_labels + base_labels * copies
        origins = ["c"] * len(base_labels) + ["a"] * len(base_labels) * copies
        if not looks_like_start(tones):
            raise ValueError(NOT_START)
        white = [t for t, l in zip(tones, base_labels) if t is not None and l != EMPTY and l.isupper()]
        black = [t for t, l in zip(tones, base_labels) if t is not None and l != EMPTY and l.islower()]
        if len(white) < 8 or len(black) < 8:
            raise ValueError("This doesn't look like the starting position: pieces are hard to see.")
        return cls(features, labels, float(np.median(white)), float(np.median(black)), name, origins, printer, kind)

    def merge(self, other: "VisionClassifier") -> "VisionClassifier":
        """Add another calibration photo (another angle or light)."""
        n_self, n_other = self.photo_count, other.photo_count
        w = n_self / (n_self + n_other)
        return VisionClassifier(np.vstack([self.features, other.features]), self.labels + other.labels,
                                w * self.white_tone + (1 - w) * other.white_tone,
                                w * self.black_tone + (1 - w) * other.black_tone,
                                self.name, self.origins + other.origins, self.printer, self.kind)

    def learn(self, warped: np.ndarray, examples: List[Tuple[int, int, str]]) -> int:
        """Add squares whose real content is known from the game: (image row, column, label)."""
        if not examples:
            return 0
        crops = _crops(warped, self.kind)
        features = self.printer.describe([crops[r * 8 + c] for r, c, _ in examples])
        self.features = np.vstack([self.features, features])
        self.labels += [label for _, _, label in examples]
        self.origins += ["g"] * len(examples)
        learned = [i for i, o in enumerate(self.origins) if o == "g"]
        if len(learned) > self.LEARNED_LIMIT:
            drop = set(learned[:len(learned) - self.LEARNED_LIMIT])
            keep = [i for i in range(len(self.labels)) if i not in drop]
            self.features = self.features[keep]
            self.labels = [self.labels[i] for i in keep]
            self.origins = [self.origins[i] for i in keep]
        return len(examples)

    @property
    def photo_count(self) -> int:
        return max(1, sum(1 for l, o in zip(self.labels, self.origins) if l == "K" and o == "c"))

    @property
    def learned_count(self) -> int:
        return self.origins.count("g")

    # ----- reading -------------------------------------------------------------
    def classify_board(self, warped: np.ndarray) -> List[List[SquareGuess]]:
        features = self.printer.describe(_crops(warped, self.kind)).astype(np.float64)
        known = self.features.astype(np.float64)
        tones = _tones(warped, self.kind)
        # Distances from every square to every learned square. (numpy's macOS matrix code can
        # raise harmless floating-point warnings here; the results are checked finite below.)
        with np.errstate(all="ignore"):
            d = np.sqrt(np.maximum(
                (features ** 2).sum(1)[:, None] + (known ** 2).sum(1)[None, :] - 2 * features @ known.T, 0))
        d = np.nan_to_num(d, nan=1e9, posinf=1e9)
        labels = np.array(self.labels)
        self.last_fit = float(np.mean(d.min(axis=1)))
        nearest = [str(labels[int(np.argmin(d[i]))]) for i in range(64)]
        cover = centre_cover(view_board(warped)) if self.kind == "board" else None
        self.last_cover = cover  # kept: following the game uses it for squares with an unsure piece
        self.last_overlap = overlapped(view_board(warped), cover) if cover is not None else None
        split = tone_split([t for t, l in zip(tones, nearest) if l != EMPTY])
        out: List[List[SquareGuess]] = [[None] * 8 for _ in range(8)]  # type: ignore[list-item]
        if self.model is not None and cover is not None:
            return self._classify_with_model(warped, features, cover)
        self.last_colour_probs = self.last_piece_probs = None
        probs = None
        for i in range(64):
            order = np.argsort(d[i])
            best = labels[order[0]]
            # Confidence: how clearly the best beat the nearest square of another kind of piece
            # (colour aside: colour is settled by brightness below).
            other = next((d[i][j] for j in order[1:] if labels[j].lower() != best.lower()), d[i][order[0]] * 2)
            conf = float(np.clip(1 - d[i][order[0]] / max(other, 1e-6), 0, 1))
            label = str(best)
            if cover is not None:
                # Physical board: whether a square is occupied comes from its centre; the
                # learned squares (all from starting positions) only say which piece it is.
                r, c = divmod(i, 8)
                if cover[r, c] < EMPTY_BELOW:
                    label, conf = EMPTY, max(conf, 0.9)
                elif cover[r, c] >= OCCUPIED and label == EMPTY:
                    label = str(next(labels[j] for j in order if labels[j] != EMPTY))
                    conf = 0.0  # a piece, but which one is a guess: the game settles it
                elif cover[r, c] < OCCUPIED and label != EMPTY:
                    conf = min(conf, 0.0)

            tone = tones[i]
            if label != EMPTY and tone is not None and split is not None:
                cut, gap = split
                if tone < cut - gap:
                    label = label.lower()
                elif tone > cut + gap:
                    label = label.upper()
            r, c = divmod(i, 8)
            out[r][c] = SquareGuess(label, conf)
        if cover is not None:
            self.last_colour_probs, self.last_piece_probs = _probs_from_guesses(out, cover)
        return out

    def square_features(self, view: np.ndarray, flip: bool = False) -> np.ndarray:
        """What the trained recogniser sees of each square: the tall crop's description and
        the close-up's, side by side (64 x 1536). flip: mirrored, for training."""
        tall = tall_crops(view)
        close = _crops(view_board(view))
        if flip:
            tall, close = [cv2.flip(c, 1) for c in tall], [cv2.flip(c, 1) for c in close]
        return np.hstack([self.printer.describe(tall), self.printer.describe(close)])

    def _classify_with_model(self, view: np.ndarray, tall_features: np.ndarray,
                             cover: np.ndarray) -> List[List[SquareGuess]]:
        """Physical board with a trained recogniser: a clearly bare square is empty;
        otherwise the recogniser names the piece (or says empty)."""
        from .board_model import CLASSES
        from .board_model import COLOURS
        close = self.printer.describe(_crops(view_board(view)))
        both = np.hstack([tall_features, close])
        probs = self.model.probabilities(both)
        self.last_piece_probs = probs
        if self.colour_model is not None:
            self.last_colour_probs = self.colour_model.probabilities(both)
        else:  # the piece model's answer summed by colour
            upper = [j for j, k in enumerate(CLASSES) if k.isupper()]
            lower = [j for j, k in enumerate(CLASSES) if k.islower()]
            self.last_colour_probs = np.stack([probs[:, upper].sum(1), probs[:, lower].sum(1),
                                               probs[:, CLASSES.index(EMPTY)]], axis=1)
        assert COLOURS == ["W", "B", "."]
        out: List[List[SquareGuess]] = [[None] * 8 for _ in range(8)]  # type: ignore[list-item]
        for i in range(64):
            r, c = divmod(i, 8)
            if self.colour_model is not None:
                # The colour model decides empty / white / black; the piece model which piece.
                col = int(np.argmax(self.last_colour_probs[i]))
                if col == 2:
                    out[r][c] = SquareGuess(EMPTY, float(self.last_colour_probs[i][2]))
                    continue
                same = [j for j, k in enumerate(CLASSES) if k != EMPTY and k.isupper() == (col == 0)]
                k = max(same, key=lambda j: probs[i][j])
                rest = [probs[i][j] for j in same if j != k]
                out[r][c] = SquareGuess(CLASSES[k], float(np.clip(probs[i][k] - max(rest), 0, 1)))
                continue
            if cover[r, c] < EMPTY_BELOW:
                out[r][c] = SquareGuess(EMPTY, 0.9)
                continue
            k = int(np.argmax(probs[i]))
            other = max(probs[i][j] for j in range(len(CLASSES)) if CLASSES[j].lower() != CLASSES[k].lower())
            out[r][c] = SquareGuess(CLASSES[k], float(np.clip(probs[i][k] - other, 0, 1)))
        return out

    # ----- storage -------------------------------------------------------------
    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, features=self.features, labels=np.array(self.labels),
                            origins=np.array(self.origins), tones=np.array([self.white_tone, self.black_tone]),
                            name=self.name, kind="vision", board_kind=self.kind)

    @classmethod
    def load(cls, path: Path) -> "VisionClassifier":
        data = np.load(Path(path), allow_pickle=False)
        white, black = (float(x) for x in data["tones"])
        kind = str(data["board_kind"]) if "board_kind" in data.files else "screen"
        return cls(data["features"], [str(x) for x in data["labels"]], white, black, str(data["name"]),
                   [str(x) for x in data["origins"]], kind=kind)


def _probs_from_guesses(guesses, cover: np.ndarray):
    """Physical board without a trained model: likelihoods made from the nearest-neighbour
    guesses and how much of each square's centre is covered."""
    from .board_model import CLASSES
    colours, pieces = np.zeros((64, 3)), np.full((64, len(CLASSES)), 0.02)
    for i in range(64):
        r, c = divmod(i, 8)
        label = guesses[r][c].label
        if label == EMPTY:
            empty = 0.97 if cover[r, c] < EMPTY_BELOW else 0.8
            colours[i] = [(1 - empty) / 2, (1 - empty) / 2, empty]
        else:
            full = 0.9 if cover[r, c] >= OCCUPIED else 0.6
            colours[i] = [full * 0.9, full * 0.1, 1 - full] if label.isupper() else [full * 0.1, full * 0.9, 1 - full]
        pieces[i][CLASSES.index(label)] = 0.6 + 0.4 * guesses[r][c].confidence
        pieces[i] /= pieces[i].sum()
    return colours, pieces


def board_path(calibration: Path) -> Path:
    """Where the physical-board calibration lives: glasses.npz -> glasses-board-vision.npz."""
    return calibration.with_name(calibration.stem + "-board-vision.npz")


def vision_path(calibration: Path) -> Path:
    """Where the Vision calibration lives, beside the classic one: glasses.npz -> glasses-vision.npz."""
    return calibration.with_name(calibration.stem + "-vision.npz")

