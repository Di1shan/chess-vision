"""Training the physical-board reader.

You copy random arrangements onto your board and pinch. Because Chess Vision chose the
arrangement, it knows what stands on every square of that photo: each one is a labelled
example of your pieces on squares (and next to neighbours) a game rarely shows it.

Photos from games followed from the start (or confirmed on the Mac) are labelled too:
the game says what stands on every square. They're kept under games/ and learned from
with the arrangements, so the reader gets better with every game played.

From those photos (plus the starting-position calibration) two classifiers are trained
on Apple Vision's description of each square (which piece; and just empty / white /
black), and kept only if they read photos they never saw better than the current reader.
"""

from __future__ import annotations

import json
import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import chess
import chess.svg
import numpy as np

from .screen.classifier import EMPTY
from .screen.reader import image_to_square

PER_SIDE = 15      # arrangements from White's side, then as many from Black's
GOAL = 2 * PER_SIDE  # arrangements in a full session
TRAIN_AFTER = 10   # arrangements before training is offered
MOVES_EACH = 10    # pieces that move between arrangements (quick to set up)
HELD_OUT = 3       # arrangements kept back to test a new reader on
GAME_LIMIT = 600   # game photos kept for training (the oldest are dropped)
RETRAIN_EVERY = 40  # game photos between automatic retrainings

NAMES = {"p": "pawn", "n": "knight", "b": "bishop", "r": "rook", "q": "queen", "k": "king"}


def _weighted_pick(rng: random.Random, items: list, weights: List[float]):
    return rng.choices(items, weights=weights, k=1)[0]


def next_arrangement(board_fen: str, rng: random.Random, moves: int = MOVES_EACH,
                     focus: Optional[dict] = None, white_at_bottom: bool = True
                     ) -> Tuple[str, List[str], List[str]]:
    """Move `moves` pieces (never the kings) to empty squares; pawns stay off the first and
    last ranks. With `focus` (error rates, see measure_focus), the pieces the reader misreads
    most are moved more often, to the places in the photo where it errs most. Returns (new
    board FEN, squares emptied, squares filled)."""
    board = chess.Board(None)
    board.set_board_fen(board_fen)
    movable = [sq for sq, p in board.piece_map().items() if p.piece_type != chess.KING]
    rng.shuffle(movable)
    pieces = (focus or {}).get("pieces", {})
    cells = (focus or {}).get("cells", [0.0] * 64)
    cell_of = {image_to_square(i // 8, i % 8, white_at_bottom): i for i in range(64)}
    chosen = []
    for _ in range(min(moves, len(movable))):
        src = _weighted_pick(rng, movable, [pieces.get(board.piece_at(sq).symbol(), 0.0) + FOCUS_FLOOR
                                            for sq in movable])
        movable.remove(src)
        chosen.append(src)
    emptied, filled = [], []
    for src in chosen:
        piece = board.piece_at(src)
        free = [sq for sq in chess.SQUARES if board.piece_at(sq) is None and
                not (piece.piece_type == chess.PAWN and chess.square_rank(sq) in (0, 7))]
        dst = _weighted_pick(rng, free, [cells[cell_of[sq]] + FOCUS_FLOOR for sq in free])
        board.remove_piece_at(src)
        board.set_piece_at(dst, piece)
        emptied.append(src)
        filled.append(dst)
    final = board.piece_map()
    return (board.board_fen(), [chess.square_name(s) for s in emptied if s not in final],
            [chess.square_name(s) for s in filled])


def lens_svg(board_fen: str, white_at_bottom: bool, emptied: List[str], filled: List[str],
             doubt: Sequence[str] = ()) -> str:
    """The arrangement as seen from your seat, in the lens style of the move pictures: black
    (see-through) background, faint squares, White's pieces white and Black's orange. Cyan
    square = put a piece here; dashed orange square = take the piece away. Mostly black, so it
    reaches the glasses about as fast as a move picture (the old fully lit board took 12-15 s)."""
    from .minboard.render_svg import DEFAULT_THEME as t, FONT, GLYPHS, PIECE_FONT
    board = chess.Board(None)
    board.set_board_fen(board_fen)
    size, margin = 600, 34
    cell = (size - 2 * margin) / 8
    put = {chess.parse_square(x) for x in filled}
    take = {chess.parse_square(x) for x in emptied}
    unsure = {chess.parse_square(x) for x in doubt}  # picking up a game: squares in doubt (yellow)

    def origin(sq):
        f, r = chess.square_file(sq), chess.square_rank(sq)
        col, row = (f, 7 - r) if white_at_bottom else (7 - f, r)
        return margin + col * cell, margin + row * cell

    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 {size} {size}">',
           f'<rect width="{size}" height="{size}" fill="{t.background}"/>']
    for sq in chess.SQUARES:
        x, y = origin(sq)
        light = (chess.square_file(sq) + chess.square_rank(sq)) % 2 == 1
        out.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{cell:.1f}" height="{cell:.1f}" '
                   f'fill="{t.light_square if light else t.dark_square}"/>')
    for sq in sorted(put | take | unsure):
        x, y = origin(sq)
        colour, dash = ((t.from_square, "") if sq in put else (t.arrow, "") if sq in unsure
                        else ("#FFB45C", ' stroke-dasharray="9 6"'))
        out.append(f'<rect x="{x + 3:.1f}" y="{y + 3:.1f}" width="{cell - 6:.1f}" height="{cell - 6:.1f}" '
                   f'fill="none" stroke="{colour}" stroke-width="5"{dash}/>')
    for sq, piece in board.piece_map().items():
        x, y = origin(sq)
        colour = t.white_piece if piece.color == chess.WHITE else t.black_piece
        out.append(f'<text x="{x + cell / 2:.1f}" y="{y + cell * 0.54:.1f}" text-anchor="middle" '
                   f'dominant-baseline="central" font-family="{PIECE_FONT}" font-size="{cell * 0.74:.1f}" '
                   f'fill="{colour}">{GLYPHS[piece.piece_type]}\ufe0e</text>')
    files = "abcdefgh" if white_at_bottom else "hgfedcba"
    for i in range(8):
        out.append(f'<text x="{margin + (i + 0.5) * cell:.1f}" y="{size - 10}" text-anchor="middle" '
                   f'font-family="{FONT}" font-size="16" fill="{t.coords}">{files[i]}</text>')
        rank = 8 - i if white_at_bottom else i + 1
        out.append(f'<text x="{margin / 2:.1f}" y="{margin + (i + 0.5) * cell + 6:.1f}" text-anchor="middle" '
                   f'font-family="{FONT}" font-size="16" fill="{t.coords}">{rank}</text>')
    out.append("</svg>")
    return "\n".join(out)


def square_labels(board_fen: str, white_at_bottom: bool) -> List[str]:
    """Labels for the 64 squares in image order (row by row from the top of the photo)."""
    board = chess.Board(None)
    board.set_board_fen(board_fen)
    out = []
    for r in range(8):
        for c in range(8):
            piece = board.piece_at(image_to_square(r, c, white_at_bottom))
            out.append(piece.symbol() if piece else EMPTY)
    return out


def describe_misreads(truth: List[str], read: List[str], white_at_bottom: bool) -> Tuple[int, List[str]]:
    """How many of the pieces were read right, and short notes on what was mixed up."""
    right, notes = 0, []
    for i, (t, g) in enumerate(zip(truth, read)):
        sq = chess.square_name(image_to_square(i // 8, i % 8, white_at_bottom))
        if t != EMPTY and g == t:
            right += 1
        elif t != EMPTY and g == EMPTY:
            notes.append(f"{sq} read as empty")
        elif t != EMPTY:
            notes.append(f"{NAMES[t.lower()]} on {sq} read as a {NAMES[g.lower()]}"
                         + (" of the other colour" if t.lower() == g.lower() else ""))
        elif g != EMPTY:
            notes.append(f"empty {sq} read as a {NAMES[g.lower()]}")
    return right, notes


@dataclass
class TrainingSession:
    """The arrangement to set up next and the labelled photos so far (kept on disk)."""

    folder: Path
    active: bool = False
    side: str = "white"                 # the side of the board you sit on
    n: int = 1                          # arrangement number being set up
    fen: str = chess.STARTING_BOARD_FEN
    emptied: List[str] = field(default_factory=list)
    filled: List[str] = field(default_factory=list)
    seed: int = 0
    last: dict = field(default_factory=dict)       # result of the last training pinch
    model: dict = field(default_factory=dict)      # result of the last training run
    focus: dict = field(default_factory=dict)      # where the reader errs (steers arrangements)
    switched: bool = False                          # the last arrangement moved you to Black's side

    @classmethod
    def load(cls, folder: Path) -> "TrainingSession":
        s = cls(folder)
        try:
            data = json.loads((folder / "session.json").read_text())
            for k in ("side", "n", "fen", "emptied", "filled", "seed", "model", "focus"):
                if k in data:
                    setattr(s, k, data[k])
        except (OSError, ValueError):
            pass
        return s

    def save(self) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        (self.folder / "session.json").write_text(json.dumps({
            "side": self.side, "n": self.n, "fen": self.fen, "emptied": self.emptied,
            "filled": self.filled, "seed": self.seed, "model": self.model, "focus": self.focus}, indent=1))

    # -- labelled photos -----------------------------------------------------
    @property
    def labels_file(self) -> Path:
        return self.folder / "labels.jsonl"

    def examples(self) -> List[dict]:
        try:
            lines = self.labels_file.read_text().splitlines()
        except OSError:
            return []
        return [json.loads(l) for l in lines if l.strip()]

    def add_example(self, photo: bytes, quad, white_at_bottom: bool) -> dict:
        photos = self.folder / "photos"
        photos.mkdir(parents=True, exist_ok=True)
        name = time.strftime("train-%Y%m%d-%H%M%S") + f"-{self.n:02d}.heic"
        (photos / name).write_bytes(photo)
        record = {"photo": f"photos/{name}", "fen": self.fen, "white_at_bottom": white_at_bottom,
                  "quad": [[float(x), float(y)] for x, y in quad], "at": time.time()}
        with self.labels_file.open("a") as f:
            f.write(json.dumps(record) + "\n")
        return record

    def archived_examples(self) -> List[dict]:
        """Arrangements from earlier sets (archive-*/), still labelled photos of your pieces:
        training learns from them too. Photo paths are made relative to this folder."""
        out = []
        for labels in sorted(self.folder.glob("archive-*/labels.jsonl")):
            for line in labels.read_text().splitlines():
                if line.strip():
                    e = json.loads(line)
                    e["photo"] = f"{labels.parent.name}/{e['photo']}"
                    out.append(e)
        return out

    # -- photos labelled by games ---------------------------------------------
    @property
    def games_file(self) -> Path:
        return self.folder / "games.jsonl"

    def game_examples(self) -> List[dict]:
        try:
            lines = self.games_file.read_text().splitlines()
        except OSError:
            return []
        return [json.loads(l) for l in lines if l.strip()]

    def add_game_example(self, photo: bytes, quad, board_fen: str, white_at_bottom: bool) -> dict:
        """A game photo whose every square the game vouches for."""
        photos = self.folder / "games"
        photos.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("game-%Y%m%d-%H%M%S")
        name, n = f"{stamp}.heic", 1
        while (photos / name).exists():
            n += 1
            name = f"{stamp}-{n}.heic"
        (photos / name).write_bytes(photo)
        record = {"photo": f"games/{name}", "fen": board_fen, "white_at_bottom": bool(white_at_bottom),
                  "quad": [[float(x), float(y)] for x, y in quad], "at": time.time()}
        kept = self.game_examples() + [record]
        if len(kept) > GAME_LIMIT:
            for old in kept[:len(kept) - GAME_LIMIT]:
                (self.folder / old["photo"]).unlink(missing_ok=True)
                (self.folder / "features" / (Path(old["photo"]).stem + "-v2.npz")).unlink(missing_ok=True)
            kept = kept[len(kept) - GAME_LIMIT:]
        self.games_file.write_text("".join(json.dumps(r) + "\n" for r in kept))
        return record

    def counts(self) -> Dict[str, int]:
        ex = self.examples()
        white = sum(1 for e in ex if e["white_at_bottom"])
        return {"done": len(ex), "white": white, "black": len(ex) - white, "games": len(self.game_examples())}

    # -- arrangements --------------------------------------------------------
    def start(self, side: Optional[str] = None) -> None:
        self.active = True
        if side in ("white", "black"):
            self.side = side
        if not self.filled and self.n == 1:  # a fresh session: the first arrangement
            self.advance()
        self.save()

    def planned_side(self) -> str:
        """15 arrangements from White's side, then 15 from Black's."""
        return "white" if self.counts()["white"] < PER_SIDE else "black"

    def advance(self) -> None:
        """The next arrangement (from the current one, so only a few pieces move)."""
        rng = random.Random(self.seed * 1000 + self.n)
        if self.filled:
            self.n += 1
        side = self.planned_side()
        self.switched = side != self.side and side == "black"
        self.side = side
        self.fen, self.emptied, self.filled = next_arrangement(self.fen, rng, focus=self.focus,
                                                              white_at_bottom=self.side == "white")
        self.save()

    def reset(self, focus: Optional[dict] = None) -> Optional[Path]:
        """Start a new set: the arrangements so far (photos, labels, their cached features) are
        moved to archive-<time>/ (photos from games stay). Returns the archive folder."""
        archive = None
        old = self.examples()
        if old:
            archive = self.folder / time.strftime("archive-%Y%m%d-%H%M%S")
            (archive / "photos").mkdir(parents=True, exist_ok=True)
            (archive / "features").mkdir(exist_ok=True)
            for e in old:
                photo = self.folder / e["photo"]
                if photo.exists():
                    photo.rename(archive / e["photo"])
                for cached in (self.folder / "features").glob(Path(e["photo"]).stem + "*"):
                    cached.rename(archive / "features" / cached.name)
            self.labels_file.rename(archive / "labels.jsonl")
        self.active, self.n, self.fen, self.emptied, self.filled = False, 1, chess.STARTING_BOARD_FEN, [], []
        self.side, self.seed, self.model, self.last = "white", random.randrange(1, 10 ** 6), {}, {}
        self.focus = focus or self.focus
        self.advance()
        return archive

    def from_start(self) -> None:
        """The pieces were put back at the start: the next arrangement starts from there."""
        self.fen, self.filled = chess.STARTING_BOARD_FEN, []
        self.seed += 1  # a different arrangement from the one before
        self.advance()

    def public(self) -> dict:
        c = self.counts()
        return {"active": self.active, "side": self.side, "n": self.n, "goal": GOAL,
                "train_after": TRAIN_AFTER, "per_side": PER_SIDE, "switched": self.switched, "fen": self.fen, "emptied": self.emptied,
                "filled": self.filled, "done": c["done"], "white": c["white"], "black": c["black"],
                "game_photos": c["games"],
                "last": self.last, "model": self.model}


# -- training a reader ---------------------------------------------------------

def _square_features(session: TrainingSession, example: dict, decode, reader):
    """What the recogniser sees of an example's 64 squares, as photographed and mirrored
    (cached beside the photo), and the board view."""
    from .screen.vision_classifier import board_view
    img = decode((session.folder / example["photo"]).read_bytes())
    view = board_view(img, np.float32(example["quad"]))
    cache = session.folder / "features" / (Path(example["photo"]).stem + "-v2.npz")
    if cache.exists():
        d = np.load(cache)
        return d["plain"], d["mirrored"], view
    plain, mirrored = reader.square_features(view), reader.square_features(view, flip=True)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, plain=plain, mirrored=mirrored)
    return plain, mirrored, view


def _score(reader, views, truths) -> Tuple[int, int]:
    """Squares read right (out of 64 per photo): exactly, and as empty / white / black."""
    from .screen.board_model import colour_of
    right = colours = 0
    for view, truth in zip(views, truths):
        guesses = reader.classify_board(view)
        labels = [guesses[i // 8][i % 8].label for i in range(64)]
        right += sum(1 for i in range(64) if labels[i] == truth[i])
        colours += sum(1 for i in range(64) if colour_of(labels[i]) == colour_of(truth[i]))
    return right, colours


def train_reader(session: TrainingSession, base, decode, model_file: Path,
                 colour_file: Optional[Path] = None) -> Tuple[Optional[object], dict]:
    """Train the recognisers on the labelled arrangements and game photos, plus `base` (the
    physical-board calibration); test them against the current reader on photos held back.
    Returns (the piece model to use or None, a summary for the app); when used, the colour
    model is saved to colour_file and set on `base` too."""
    from .screen.board_model import COLOURS, SquareModel, colour_of
    arrangements, games = session.archived_examples() + session.examples(), session.game_examples()
    examples = arrangements + games
    if len(examples) < TRAIN_AFTER:
        return None, {"error": f"Needs {TRAIN_AFTER} labelled photos first ({len(examples)} so far)."}
    started = time.time()
    feats, views, truths = [], [], []
    for ex in examples:
        plain, mirrored, v = _square_features(session, ex, decode, base)
        feats.append((plain, mirrored))
        views.append(v)
        truths.append(square_labels(ex["fen"], ex["white_at_bottom"]))

    def fit(indices):
        # Every square, empty ones too, as photographed and mirrored (a piece looks much
        # the same mirrored, and it doubles what there is to learn from).
        x = np.array([f[j] for i in indices for f in feats[i] for j in range(64)])
        y = [truths[i][j] for i in indices for _ in feats[i] for j in range(64)]
        return SquareModel.fit(x, y), SquareModel.fit(x, [colour_of(l) for l in y], classes=COLOURS)

    # Test on the newest arrangements and the newest fifth of the game photos.
    n_arr = len(arrangements)
    held = list(range(max(0, n_arr - HELD_OUT), n_arr)) if n_arr >= TRAIN_AFTER else []
    held += list(range(n_arr + len(games) - len(games) // 5, len(examples)))
    if len(held) < HELD_OUT:
        held = list(range(len(examples) - HELD_OUT, len(examples)))
    learn = [i for i in range(len(examples)) if i not in held]
    previous = (base.model, base.colour_model)  # what reads now
    # Compared with the calibration alone: a model trained before has already seen these
    # photos, so it can't be tested on them fairly. Every retraining learns from all the
    # labelled photos so far (a superset of what the previous model learned from).
    base.model = base.colour_model = None
    old_right, old_colours = _score(base, [views[i] for i in held], [truths[i] for i in held])
    base.model, base.colour_model = fit(learn)
    new_right, new_colours = _score(base, [views[i] for i in held], [truths[i] for i in held])
    # Following games depends on the colours; naming pieces only matters when picking one up.
    use = (new_colours, new_right) > (old_colours, old_right)
    model, colours = fit(range(len(examples))) if use else (None, None)  # the kept one learns from everything
    base.model, base.colour_model = (model, colours) if use else previous
    if use:
        model.save(model_file)
        if colour_file is not None:
            colours.save(colour_file)
    summary = {"at": time.time(), "photos": len(examples), "arrangements": n_arr, "game_photos": len(games),
               "pieces": sum(1 for t in truths for l in t if l != EMPTY), "tested_on": len(held),
               "out_of": len(held) * 64, "old_right": old_right, "new_right": new_right,
               "old_colours": old_colours, "new_colours": new_colours, "used": use,
               "seconds": round(time.time() - started, 1)}
    session.model = summary
    session.save()
    return model, summary


# -- where the reader goes wrong -------------------------------------------------
# Arrangements are steered towards what the reader misreads: the kinds of piece it names
# wrongly most, and the places in the photo (far rows, edges) where it errs most. Measured
# once from earlier labelled photos (each tested by a reader that never learned from it),
# then kept up to date from each new training photo.

FOCUS_FLOOR = 0.05  # every piece and square keeps some chance of being picked
FOCUS_KEEP = 0.85   # how much of the old error rate survives each new photo (moving average)


def empty_focus() -> dict:
    return {"pieces": {s: 0.0 for s in "PNBRQKpnbrqk."}, "cells": [0.0] * 64, "photos": 0}


def measure_focus(feats, truths, folds: int = 4) -> dict:
    """Error rates per piece (symbol, "." = empty) and per place in the photo (64, image
    order), each photo read by a model trained without it. feats: (plain, mirrored) per photo."""
    from .screen.board_model import SquareModel
    focus, seen = empty_focus(), {s: 0 for s in "PNBRQKpnbrqk."}
    wrong_cells = np.zeros(64)
    n = len(feats)
    for k in range(min(folds, n)):
        held = list(range(k, n, folds))
        learn = [i for i in range(n) if i not in held]
        if not learn:
            continue
        x = np.array([f[j] for i in learn for f in feats[i] for j in range(64)])
        y = [truths[i][j] for i in learn for _ in feats[i] for j in range(64)]
        model = SquareModel.fit(x, y)
        for i in held:
            guess = [model.classes[g] for g in model.probabilities(feats[i][0]).argmax(1)]
            for j in range(64):
                t = truths[i][j]
                seen[t] += 1
                if guess[j] != t:
                    focus["pieces"][t] += 1
                    wrong_cells[j] += 1
    focus["pieces"] = {s: round(focus["pieces"][s] / seen[s], 3) if seen[s] else 0.0 for s in seen}
    focus["cells"] = [round(float(v) / max(1, n), 3) for v in wrong_cells]
    focus["photos"] = n
    return focus


def update_focus(focus: dict, truth: List[str], read: List[str]) -> dict:
    """Fold one new photo's misreads (image order) into the error rates."""
    focus = json.loads(json.dumps(focus or empty_focus()))
    for s in focus["pieces"]:
        cells = [j for j in range(64) if truth[j] == s]
        if cells:
            rate = sum(1 for j in cells if read[j] != s) / len(cells)
            focus["pieces"][s] = round(FOCUS_KEEP * focus["pieces"][s] + (1 - FOCUS_KEEP) * rate, 3)
    focus["cells"] = [round(FOCUS_KEEP * c + (1 - FOCUS_KEEP) * (1.0 if truth[j] != read[j] else 0.0), 3)
                      for j, c in enumerate(focus["cells"])]
    focus["photos"] = focus.get("photos", 0) + 1
    return focus
