"""Read the board from a photo taken with the glasses (pinch), and suggest moves.

Each photo is one reading: find the board, read the pieces, work out the
position (by following the game from the last photo when possible), then ask
Stockfish and publish the pages for the glasses.

PhotoAnalyzer also keeps everything the Mac app shows: the engine's state,
settings, the game so far, the last photo and an activity log.
"""
from __future__ import annotations

import collections
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Deque, Dict, List, Optional, Set, Tuple

import chess
import cv2
import numpy as np

import json

from .engine import Engine
from .openings import Book, names_for
from .pipeline import Page, suggest_pages
from .screen.classifier import EMPTY, PieceClassifier
from .screen.reader import BoardNotFound, _placement, image_to_square, locate, read_board
from . import training as tr
from .physical import Pickup, match_by_colours, position_from
from .screen.board_model import SquareModel, colour_model_path, colour_of, model_path
from .screen.vision_classifier import (NOT_START, VisionClassifier, _tones, board_path, board_view,
                                       looks_like_start, vision_path)
from .vision.featureprint import FeaturePrintError, available as vision_available
from .screen.watcher import NOTHING_SHOWN, StateBox, render_pages, resolve_position

SIDES = {"white": [chess.WHITE], "black": [chess.BLACK], "both": [chess.WHITE, chess.BLACK]}


class PhotoError(ValueError):
    """A photo that couldn't be turned into a move; the message is shown in the lens."""


@dataclass
class PhotoResult:
    ok: bool
    status: str      # suggestion | waiting | game-over | error | paused
    message: str
    san: str = ""
    score: str = ""
    fen: str = ""

    def public(self) -> dict:
        return dict(self.__dict__)


def decode_photo(data: bytes) -> np.ndarray:
    """JPEG/PNG bytes (or HEIC, converted with macOS's sips) to a BGR image, upright."""
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is not None:
        return img
    # OpenCV can't read HEIC: let macOS convert it.
    with tempfile.TemporaryDirectory() as tmp:
        src, dst = Path(tmp) / "photo.heic", Path(tmp) / "photo.jpg"
        src.write_bytes(data)
        done = subprocess.run(["sips", "-s", "format", "jpeg", str(src), "--out", str(dst)],
                              capture_output=True)
        img = cv2.imread(str(dst)) if done.returncode == 0 and dst.exists() else None
    if img is None:
        raise PhotoError("Couldn't open the photo")
    return img


def mismatches(candidate: chess.Board, read: chess.Board, unsure: Set[chess.Square]) -> List[chess.Square]:
    """Squares read with confidence where `candidate` disagrees with the photo."""
    a, b = candidate.piece_map(), read.piece_map()
    return sorted(sq for sq in a.keys() | b.keys() if sq not in unsure and a.get(sq) != b.get(sq))


def matches(candidate: chess.Board, read: chess.Board, unsure: Set[chess.Square]) -> bool:
    """Does `candidate` agree with the photo on every square read with confidence?"""
    return all(candidate.piece_at(sq) == read.piece_at(sq) for sq in chess.SQUARES if sq not in unsure)


@dataclass
class GameMatch:
    board: chess.Board                 # move_stack: the moves played since the previous photo
    corrected: List[chess.Square]      # confident squares the photo got wrong (fixed from the game)


FULL_SEARCH_PLIES = 2      # every legal move this deep (about 1,000 positions)
FRONTIER_LIMIT = 20000     # deeper plies only follow moves touching squares that changed


def match_by_occupancy(previous: chess.Board, read: chess.Board, unsure: Set[chess.Square],
                       max_plies: int = 4, doubtful: Optional[Dict[chess.Square, bool]] = None) -> Optional[GameMatch]:
    """Physical boards: which squares are occupied is read reliably, which piece stands
    there much less so. The position reachable from `previous` in 0..max_plies moves
    whose occupied squares are exactly the photo's; when several are, the one whose pieces
    agree best with the photo's confident squares (it must beat the others outright).
    Only moves from or to squares whose occupancy changed (or that an earlier move in the
    same line touched) are tried. `doubtful`: squares only partly covered (a shadow, a
    piece leaning over): their occupancy isn't required to match; it only breaks ties
    (square -> does it lean towards occupied)."""
    leaning = dict(doubtful or {})
    doubtful = set(leaning)
    photo_occ = set(read.piece_map()) - set(doubtful)
    changed = (photo_occ ^ set(previous.piece_map())) - set(doubtful)
    confident = {sq: p for sq, p in read.piece_map().items() if sq not in unsure and sq not in doubtful}

    def misses_of(b: chess.Board) -> Tuple[int, int]:
        return (sum(1 for sq, p in confident.items() if b.piece_at(sq) != p),
                sum(1 for sq, full in leaning.items() if (b.piece_at(sq) is not None) != full))

    fits: Dict[str, Tuple[Tuple[int, int], chess.Board]] = {}  # position -> (misses, board)
    frontier = [(previous.copy(stack=False), frozenset())]
    for depth in range(max_plies + 1):
        nxt = []
        for b, touched in frontier:
            key = b.board_fen()
            if set(b.piece_map()) - set(doubtful) == photo_occ and key not in fits:
                fits[key] = (misses_of(b), b)
            if depth == max_plies:
                continue
            for move in b.legal_moves:
                if not ({move.from_square, move.to_square} & (changed | doubtful | touched)):
                    continue
                after = b.copy()
                after.push(move)
                nxt.append((after, touched | {move.from_square, move.to_square}))
        if fits and depth >= 1 and not changed:
            break
        frontier = nxt[:FRONTIER_LIMIT]
    if not fits:
        return None
    ranked = sorted(fits.values(), key=lambda f: (f[0], len(f[1].move_stack)))
    if len(ranked) > 1 and ranked[1][0] == ranked[0][0] and \
            len(ranked[1][1].move_stack) == len(ranked[0][1].move_stack):
        return None  # two different positions fit equally well: can't tell
    best = ranked[0][1]
    return GameMatch(best, [sq for sq, p in confident.items() if best.piece_at(sq) != p])


def match_game_detail(previous: chess.Board, read: chess.Board, unsure: Set[chess.Square],
                      max_plies: int = 4, tolerance: int = 2,
                      occupied: Optional[Dict[chess.Square, bool]] = None) -> Optional[GameMatch]:
    """The position reachable from `previous` in 0..max_plies moves that fits the photo.

    An exact fit (every confident square agrees) wins, the fewest moves first; several
    exact fits at the same depth mean "can't tell". Without one, the closest position
    is taken if it misses at most `tolerance` squares and every other position misses
    more (two more when it misses two) (so a single misread piece, like a king read as a queen, doesn't
    stop the game being followed). Beyond two moves, only moves touching squares that
    differ from the photo are tried, so catching up after missed pinches stays fast."""
    changed = {sq for sq in chess.SQUARES if previous.piece_at(sq) != read.piece_at(sq)} | set(unsure)
    photo = {sq: p for sq, p in read.piece_map().items() if sq not in unsure}

    occupied = occupied or {}  # unsure squares whose piece is unclear but whose occupancy isn't

    def misses_of(b: chess.Board) -> int:
        pieces = b.piece_map()
        mine = {sq: p for sq, p in pieces.items() if sq not in unsure}
        return sum(1 for sq in mine.keys() | photo.keys() if mine.get(sq) != photo.get(sq)) + \
            sum(1 for sq, full in occupied.items() if (sq in pieces) != full)
    best: Dict[str, Tuple[int, int, chess.Board]] = {}  # position -> (misses, depth, board)
    frontier = [(previous.copy(stack=False), frozenset())]
    for depth in range(max_plies + 1):
        exact: Dict[str, chess.Board] = {}
        for b, _ in frontier:
            # The same pieces reached in different numbers of moves count once (fewest moves).
            key = b.board_fen()
            misses = misses_of(b)
            if misses == 0:
                exact.setdefault(key + (" w" if b.turn else " b"), b)
            if misses <= tolerance + 2 and key not in best:
                best[key] = (misses, depth, b)
            elif misses <= tolerance + 2 and best[key][0] > misses:
                best[key] = (misses, depth, b)
        if exact:
            return GameMatch(next(iter(exact.values())), []) if len(exact) == 1 else None
        if depth == max_plies:
            break
        nxt = []
        for b, touched in frontier:
            for move in b.legal_moves:
                if depth >= FULL_SEARCH_PLIES and move.to_square not in changed and move.to_square not in touched:
                    continue  # this move lands somewhere the photo shows unchanged
                after = b.copy()
                after.push(move)
                nxt.append((after, touched | {move.from_square, move.to_square}))
                if len(nxt) > FRONTIER_LIMIT:
                    break
        frontier = nxt
    if not best:
        return None
    ranked = sorted(best.values(), key=lambda t: (t[0], t[1]))
    misses, _, board = ranked[0]
    if misses > tolerance:
        return None
    margin = 1 if misses <= 1 else 2  # two misreads need a clearer winner than one
    if len(ranked) > 1 and ranked[1][0] < misses + margin:
        return None  # another position fits as well: don't guess
    return GameMatch(board, mismatches(board, read, unsure))


def match_game(previous: chess.Board, read: chess.Board, unsure: Set[chess.Square],
               max_plies: int = 4, tolerance: int = 2) -> Optional[chess.Board]:
    """Like match_game_detail, returning just the board (None if nothing fits)."""
    found = match_game_detail(previous, read, unsure, max_plies, tolerance)
    return found.board if found else None


MIN_SQUARE_PIXELS = 14  # below this the pieces are too small to read (Small photos give about 19-22)


MIN_TRAIN_SQUARE_PIXELS = 18  # training photos: enough detail to learn from
TRAIN_MISMATCH_LIMIT = 4       # squares a training photo may differ (empty/white/black) from its plan
PHYSICAL_EDGE = 0.005  # a physical board's near pieces must be wholly in the photo


def cut_off_edge(quad, shape, m: float = 0.03) -> Optional[str]:
    """If part of the board is outside the photo (by more than m of its size), what to do
    about it (else None). Screens tolerate a little; standing pieces don't."""
    h, w = shape[:2]
    q = np.asarray(quad, np.float64)
    if q[:, 1].max() > h * (1 + m):
        return "Look down a little: your side of the board is cut off at the bottom of the photo."
    if q[:, 1].min() < -h * m:
        return "Look up a little: the far side of the board is cut off at the top of the photo."
    if q[:, 0].min() < -w * m or q[:, 0].max() > w * (1 + m):
        return "Turn your head a little: the board is cut off at the side of the photo."
    return None


def board_square_pixels(quad) -> float:
    """Average size of one square in the photo, in pixels."""
    q = np.asarray(quad, np.float64)
    return float(np.mean([np.linalg.norm(q[i] - q[(i + 1) % 4]) for i in range(4)]) / 8)


def _outlined_jpeg(img: np.ndarray, quad: Optional[np.ndarray], ok: bool, max_side: int = 900,
                   margin: float = 0.05) -> bytes:
    """What the Mac shows for a photo: when the board was found, the board straightened
    out to a square (as if seen from straight above), with a little of its surroundings
    and a green outline if read, red if refused; otherwise the whole photo, so you can
    see what the glasses were looking at."""
    colour = (123, 224, 123) if ok else (107, 107, 255)
    if quad is not None:
        size = 760
        pad = int(size * margin)
        dst = np.float32([[pad, pad], [size - pad, pad], [size - pad, size - pad], [pad, size - pad]])
        m = cv2.getPerspectiveTransform(np.float32(quad), dst)
        out = cv2.warpPerspective(img, m, (size, size), flags=cv2.INTER_CUBIC, borderValue=(20, 20, 20))
        cv2.rectangle(out, (pad, pad), (size - pad, size - pad), colour, 4, cv2.LINE_AA)
    else:
        out = img.copy()
    scale = min(1.0, max_side / max(out.shape[:2]))
    if scale < 1:
        out = cv2.resize(out, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    ok_enc, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return buf.tobytes() if ok_enc else b""


class PhotoAnalyzer:
    """Turns glasses photos into suggestions on a StateBox (thread-safe)."""

    def __init__(self, box: StateBox, engine: Optional[Engine], sides: List[chess.Color],
                 calibration: Path, think_time: float = 0.5, log: Callable[[str], None] = print,
                 engine_factory: Callable[[], Engine] = Engine, use_vision: bool = True,
                 auto_side: bool = False):
        self.box, self.sides = box, sides
        # Auto: you play the colour at the bottom of the board, decided once per game.
        self.auto_side, self._side_decided = auto_side, False
        self.calibration, self.think_time, self._print = calibration, think_time, log
        self.threat, self.paused = True, False
        self.classifier: Optional[PieceClassifier] = (
            PieceClassifier.load(calibration) if calibration.exists() else None)
        # Apple Vision recognition (used when this Mac can run it; the classic one is the fallback).
        self.use_vision = use_vision and vision_available()
        self.vision: Optional[VisionClassifier] = None
        if self.use_vision and vision_path(calibration).exists():
            self.vision = VisionClassifier.load(vision_path(calibration))
        # Physical boards have their own calibration (standing pieces are read differently).
        self.board_vision: Optional[VisionClassifier] = None
        if self.use_vision and board_path(calibration).exists():
            self.board_vision = VisionClassifier.load(board_path(calibration))
            if model_path(calibration).exists():  # a recogniser trained on your arrangements
                self.board_vision.model = SquareModel.load(model_path(calibration))
            if colour_model_path(calibration).exists() and self.board_vision.model is not None:
                self.board_vision.colour_model = SquareModel.load(colour_model_path(calibration))
        self.training = tr.TrainingSession.load(calibration.parent / "training")
        self.training_running = False
        self._games_since_train = 0          # game photos labelled since the reader was last trained
        self._train_refused: Dict[int, List[str]] = {}  # arrangement -> squares that differed at its last pinch
        # Physical boards: a game being picked up halfway (evidence over pinches), whether the
        # game's history can be trusted to label photos, and which way round the board is.
        self.pickup: Optional[Pickup] = None
        self.trusted = False
        self._orient: Optional[bool] = None  # White at the bottom of the photo (physical boards)
        self._photo_bytes = b""
        if self.vision is not None or self.board_vision is not None:
            # Start the Vision helper now, so the first pinch isn't slower than the rest.
            threading.Thread(target=self._warm_up_vision, daemon=True).start()
        self.last_board: Optional[chess.Board] = None
        self.moves: List[str] = []           # SAN moves seen in this game
        self.evals: List[dict] = []          # evaluation after each of your pinches (graph)
        self.last_suggested = ""             # best move last shown, to see if you played it
        self.calibrate_next: Optional[str] = None  # "screen" or "board": the next pinch calibrates
        # Openings: which you allow (kept in openings.json beside the calibration), shuffled per game.
        self.prefs = calibration.parent / "openings.json"
        saved = self._load_prefs()
        self.book = Book(enabled=saved.get("enabled", True), allowed=saved.get("allowed"))
        self.from_start = False              # the game was followed from the starting position
        self._followed: Optional[bool] = None
        self._unfit_read: Optional[str] = None  # a read that didn't fit the game (one more like it wins)
        self._unfit_count = 0  # photos in a row that didn't fit the game being followed
        self._quad = None
        self.in_book = False                 # the last suggestion offered opening moves
        self._lock = threading.RLock()
        self._log: Deque[Tuple[float, str]] = collections.deque(maxlen=200)
        self.photo_id = 0
        self.photo_info: dict = {}
        self.photo_jpeg = b""
        # Engine: given (tests), or started here; its state is shown in the app.
        self._engine_factory = engine_factory
        self.engine, self.engine_state, self.engine_error = engine, "running", ""
        self.last_search: dict = {}
        if engine is None:
            self.restart_engine()
        self.game_file = calibration.parent / "game.json"
        self._resume_game()
        self._show_idle()

    # -- small helpers -------------------------------------------------------

    def log(self, message: str) -> None:
        self._log.append((time.time(), message))
        self._print(message)

    def _show_idle(self, message: str = "") -> None:
        if self.classifier is None:
            self.box.set(status="needs-calibration", **NOTHING_SHOWN,
                         message=message or "Pinch while looking at a board in the starting position")
        else:
            self.box.set(status="ready", message=message or "Pinch to read the board", **NOTHING_SHOWN)

    @property
    def side(self) -> str:
        return "auto" if self.auto_side else self.playing

    @property
    def playing(self) -> str:
        """The side suggestions are for right now (with Auto, the one decided for this game)."""
        return {(chess.WHITE,): "white", (chess.BLACK,): "black"}.get(tuple(self.sides), "both")

    def _decide_side(self, white_at_bottom: bool) -> None:
        """Auto: your pieces are at the bottom of the board (screen apps and a board in front of you)."""
        sides = [chess.WHITE] if white_at_bottom else [chess.BLACK]
        if sides != self.sides or not self._side_decided:
            self.log(f"Auto: you play {'White' if white_at_bottom else 'Black'} "
                     f"({'white' if white_at_bottom else 'black'} pieces at the bottom of the board)")
        self.sides, self._side_decided = sides, True

    # -- controls from the Mac app --------------------------------------------

    def restart_engine(self) -> None:
        with self._lock:
            if self.engine is not None:
                try:
                    self.engine.close()
                except Exception:
                    pass
            self.engine, self.engine_state = None, "starting"
            try:
                self.engine = self._engine_factory()
                self.engine_state, self.engine_error = "running", ""
                self.log("Stockfish started")
            except Exception as e:  # missing or broken Stockfish
                self.engine_state, self.engine_error = "failed", str(e)
                self.log(f"Stockfish failed to start: {e}")

    def update_settings(self, side: Optional[str] = None, think_time: Optional[float] = None,
                        threat: Optional[bool] = None, paused: Optional[bool] = None) -> None:
        with self._lock:
            if side == "auto":
                if not self.auto_side:
                    self.auto_side, self._side_decided = True, False
            elif side in SIDES:
                self.auto_side, self.sides = False, SIDES[side]
            if think_time is not None:
                self.think_time = max(0.1, min(10.0, float(think_time)))
            if threat is not None:
                self.threat = bool(threat)
            if paused is not None:
                self.paused = bool(paused)
            self.log(f"Settings: you play {self.side}, think {self.think_time:g} s, "
                     f"threat page {'on' if self.threat else 'off'}{', paused' if self.paused else ''}")

    def new_game(self) -> None:
        """Forget the game being followed (the next photo is read on its own)."""
        with self._lock:
            self.last_board, self.moves = None, []
            self.evals = []
            self._side_decided = False
            self._unfit_read, self._unfit_count = None, 0
            self.pickup, self._orient = None, None
            self._start_game(from_start=False)
            self._save_game()
            self._show_idle("New game: pinch to read the board")
            self.log("New game")

    def reset_calibration(self) -> None:
        with self._lock:
            self.classifier, self.vision, self.board_vision = None, None, None
            self.calibration.unlink(missing_ok=True)
            vision_path(self.calibration).unlink(missing_ok=True)
            board_path(self.calibration).unlink(missing_ok=True)
            self.last_board, self.moves = None, []
            self._save_game()
            self.last_board, self.moves = None, []
            self.evals = []
            self._show_idle()
            self.log("Calibration cleared")

    def request_calibration(self, kind: str = "screen") -> None:
        with self._lock:
            self.calibrate_next = "board" if kind == "board" else "screen"
            what = "a physical board" if self.calibrate_next == "board" else "a screen"
            self.log(f"Next pinch will calibrate ({what} at the starting position)")

    # -- photos --------------------------------------------------------------

    def handle(self, data: bytes, calibrate=False, photo_seconds: Optional[float] = None,
               timing: str = "") -> PhotoResult:
        """calibrate: False, True / "screen", or "board" (a physical board). timing: where the
        photo's time went, as the iPhone measured it ("settings=…;kb=…;start=…;camera=…;…")."""
        with self._lock:
            started = time.time()
            img, quad = None, None
            if self.paused:
                result = PhotoResult(False, "paused", "Paused on the Mac. Resume to read pinches.")
            else:
                try:
                    self._quad = None
                    self._photo_bytes = data
                    img = decode_photo(data)
                    asked = self.calibrate_next
                    calibrate = calibrate or asked or False
                    self.calibrate_next = None
                    try:
                        if self.training.active:
                            result, quad = self._training_photo(img, data)
                        else:
                            result, quad = self._handle(img, calibrate)
                    except (BoardNotFound, PhotoError):
                        if asked:
                            self.calibrate_next = asked  # still waiting: the next pinch tries again
                        raise
                except BoardNotFound:
                    result = PhotoResult(False, "error", "No board found. Get the whole board in view, "
                                                       "with a little space around it.")
                except PhotoError as e:
                    result = PhotoResult(False, "error", str(e))
                    quad = self._quad
                if not result.ok:
                    self.box.set(message=result.message)  # keep the last good suggestion
                    if self.training.active:
                        self.training.last = {"ok": False, "n": self.training.n, "message": result.message}
            self._record_photo(data, img, quad, result, time.time() - started, photo_seconds)
            parts = dict(p.split("=", 1) for p in timing.split(";") if "=" in p)
            self.photo_info["timing"] = parts
            if parts:
                self.log("Photo timing: {settings}, {kb} KB: start {start} s, camera {camera} s, "
                         "transfer {transfer} s, total {total} s".format(**{k: parts.get(k, "?") for k in
                                                                            ("settings", "kb", "start", "camera",
                                                                             "transfer", "total")}))
            self._save_game()
            self.log(f"Photo: {result.san + ' ' if result.san else ''}{result.message or result.status}")
            return result

    def _record_photo(self, data: bytes, img: Optional[np.ndarray], quad, result: PhotoResult,
                      read_seconds: float, photo_seconds: Optional[float]) -> None:
        self.photo_id += 1
        self.photo_info.update(
            id=self.photo_id, at=time.time(), kb=len(data) // 1024,
            width=int(img.shape[1]) if img is not None else 0, height=int(img.shape[0]) if img is not None else 0,
            read_seconds=round(read_seconds, 2), photo_seconds=photo_seconds,
            ok=result.ok, status=result.status, message=result.message, board_found=quad is not None,
            fen=result.fen, san=result.san, score=result.score,
            quad=[[round(float(x), 1), round(float(y), 1)] for x, y in quad] if quad is not None else None)
        if img is not None:
            self.photo_jpeg = _outlined_jpeg(img, quad, result.ok)

    def _handle(self, img: np.ndarray, calibrate):
        self._followed = None
        self.photo_info.update(unsure=[], filled=[], corrected=[], learned=0, calibration=False, assumed_turn=False,
                               read_fen="", white_at_bottom=None)
        detection = locate(img)
        quad = detection.quad
        self._quad = quad  # kept if a later step refuses the photo (outline it in red)
        square_px = board_square_pixels(quad)
        self.photo_info["square_px"] = round(square_px)
        if square_px < MIN_SQUARE_PIXELS:
            raise PhotoError(f"The board is too small in the photo ({round(square_px)} px per square). "
                             "Use Medium photo size, or get closer.")
        cut = cut_off_edge(quad, img.shape)
        if cut:
            raise PhotoError(cut)
        if calibrate == "board":
            return self._calibrate_board(img, quad), quad
        if calibrate or (self.classifier is None and self.board_vision is None):
            if not looks_like_start(_tones(detection.warped)):
                raise PhotoError(f"Not calibrated: {NOT_START}")
            try:
                learned = PieceClassifier.calibrate(detection.warped, name=self.calibration.stem)
            except ValueError as e:
                raise PhotoError(f"Not calibrated: {e}")
            # Each calibration photo adds to what was learned (other angles, other light).
            self.classifier = self.classifier.merge(learned) if self.classifier else learned
            self.classifier.save(self.calibration)
            if self.use_vision:
                try:
                    seen = VisionClassifier.calibrate(detection.warped, name=self.calibration.stem)
                    self.vision = self.vision.merge(seen) if self.vision else seen
                    self.vision.save(vision_path(self.calibration))
                except (ValueError, FeaturePrintError) as e:
                    self.log(f"Apple Vision calibration skipped: {e}")
            self._side_decided = False  # Auto: the next photo decides
            self.last_board, self.moves = chess.Board(), []
            self.evals = []
            self._start_game(from_start=True)
            self.photo_info["calibration"] = True
            self.log(f"Calibrated from {self.classifier.photo_count} photo(s)")
            return self._suggest(chess.Board(), calibrated=self.classifier.photo_count), quad

        read, source, reader = self._read(img, detection)
        physical = self.photo_info.get("profile") == "board"
        colour_probs = getattr(reader, "last_colour_probs", None) if physical else None
        if physical:
            if self._orient is not None and self._orient != read.white_at_bottom:
                # Following a game: the board is the way round it was (a misread pawn or two
                # can make it look the other way).
                read.white_at_bottom = self._orient
                read.board = _placement(read.guesses, self._orient)
        unsure = set(read.low_confidence)
        self.photo_info["read_fen"] = read.board.board_fen()  # what was read, before the game fixed it
        self.photo_info["white_at_bottom"] = bool(read.white_at_bottom)
        self.photo_info["unsure"] = sorted(chess.square_name(s) for s in unsure)
        if self.auto_side and (not self._side_decided or self.last_board is None
                               or matches(chess.Board(), read.board, unsure)):
            self._decide_side(read.white_at_bottom)  # a new game: decide (again) from this photo
        board, corrected, by_colours = None, [], None
        if self.last_board is not None:
            # Follow the game: fills in unsure squares and catches misreads (even after missed pinches).
            if colour_probs is not None:
                # Physical board: empty / white / black is all the game needs to follow the moves.
                by_colours = match_by_colours(self.last_board, colour_probs, reader.last_piece_probs,
                                              read.white_at_bottom)
                found = GameMatch(by_colours.board, by_colours.corrected) if by_colours else None
            elif physical:
                found = match_by_occupancy(self.last_board, read.board, unsure,
                                           doubtful=self._doubtful_squares(reader, read))
            else:
                found = match_game_detail(self.last_board, read.board, unsure,
                                          occupied=self._known_occupancy(reader, read, unsure))
            board, corrected = (found.board, found.corrected) if found else (None, [])
            if corrected:
                self.log("Misread " + ", ".join(chess.square_name(sq) for sq in corrected) + ": corrected from the game")
            if board is not None and len(board.move_stack) > 2:
                self.log(f"Caught up {len(board.move_stack)} moves since the last pinch")
            if board is not None:
                replay = self.last_board.copy(stack=False)
                followed = None
                for move in board.move_stack:
                    san = replay.san(move)
                    if followed is None and replay.turn in self.sides and self.last_suggested:
                        followed = san == self.last_suggested
                    self.moves.append(san)
                    replay.push(move)
                self._followed = followed
        start_squares = set(chess.Board().piece_map())
        if (board is None and self.photo_info.get("profile") == "board"
                and set(read.board.piece_map()) == start_squares):
            # Physical board: pieces on exactly the 32 starting squares (occupancy is read
            # reliably; which piece is where less so) means the starting position.
            if not matches(chess.Board(), read.board, unsure):
                self.log("Pieces on the 32 starting squares: taken as the starting position")
            read.board = chess.Board()
            unsure = set()
        if board is None and matches(chess.Board(), read.board, unsure):
            board, self.moves = chess.Board(), []  # a (new) game from the starting position
            self.evals = []
            self._start_game(from_start=True)
        if board is None and colour_probs is not None and reader.last_piece_probs is not None:
            # Physical board, not the start, and not a move of the game being followed.
            if self.last_board is not None:
                self._unfit_count += 1
                if self._unfit_count < 3:
                    raise PhotoError("That doesn't fit the game. Pinch again: after three photos that don't "
                                     "fit, Chess Vision reads the board on its own.")
                self.log("Lost track of the game (3 photos in a row didn't fit it): picking it up from the photos")
                self.last_board, self.moves, self.evals = None, [], []
            return self._pickup_photo(read, reader, detection.quad), quad
        if board is None:
            # The photo doesn't fit the game being followed. One photo isn't enough to
            # overrule the game (it may be misread), but the same position twice in a row
            # is: then the game is picked up from the photo.
            # On a physical board the exact pieces vary from read to read; which squares are
            # occupied doesn't, so that's what "the same position" compares there.
            key = (",".join(chess.square_name(sq) for sq in sorted(read.board.piece_map()))
                   if physical else read.board.board_fen())
            following = self.last_board is not None
            same_again = following and self._unfit_read == key
            valid = read.board.status() == chess.STATUS_VALID
            if following and not same_again:
                self._unfit_read = key
                self._unfit_count += 1
                if self._unfit_count < 3:
                    raise PhotoError("That doesn't fit the game. Pinch again: if the next photo shows the same "
                                     "position, Chess Vision goes with the photo.")
                # Three photos in a row that don't fit: the game being followed is wrong
                # (an old game, or one that ran away while pinches failed). Drop it.
                self.log("Lost track of the game (3 photos in a row didn't fit it): reading the board on its own")
                self.last_board, self.moves, self.evals = None, [], []
                following = False
            if not valid or (unsure and not (same_again and len(unsure) <= 2)):
                if physical and not following:
                    raise PhotoError("Can't pick up a physical game halfway yet. Set up the starting position, "
                                     "press New game and pinch.")
                raise PhotoError("Couldn't read every piece. Pinch again with the whole board in view.")
            if same_again:
                self.log("The same position in two photos: going with the photo instead of the game")
                if self.auto_side:
                    self._decide_side(read.white_at_bottom)
                unsure = set()  # the photo's own reading of those squares is used
            board, _ = resolve_position(None, read.board, read.turn_source)
            if board is None:
                board = self._assume_your_move(read.board)
            if board is None:
                raise PhotoError("Can't tell whose turn it is. Pinch at the starting position to follow the game.")
            self.moves = []  # position read on its own: earlier moves unknown
            self.evals = []
            self._start_game(from_start=False)
            self.log("Picked up the game from this photo" +
                     (" (assumed it's your move)" if self.photo_info.get("assumed_turn") else ""))
        self._unfit_read, self._unfit_count = None, 0
        self.photo_info["filled"] = sorted(chess.square_name(s) for s in unsure)
        self.photo_info["corrected"] = sorted(chess.square_name(s) for s in corrected)
        # Learn only from safe evidence: unsure squares filled in by an exact fit with the
        # game. A "corrected" square might mean the game is wrong rather than the photo.
        if not corrected:
            self._learn_from_game(source, reader, read, board, set(unsure))
        self.last_board = board.copy(stack=False)
        if physical:
            self.pickup = None
            if self._orient is None:
                self._orient = read.white_at_bottom
            if self.trusted and (by_colours is not None or not board.move_stack and self.from_start):
                self._label_from_game(board, detection.quad, read.white_at_bottom)
        return self._suggest(self.last_board, perspective=chess.WHITE if read.white_at_bottom else chess.BLACK), quad

    # -- physical boards: photo size, labels from games, picking up a game -----

    def _label_from_game(self, board: chess.Board, quad, white_at_bottom: bool) -> None:
        """This photo's every square is known from the game: keep it for training, and retrain
        every so often (in the background; the new reader is used only if it reads better)."""
        if not self._photo_bytes or self.board_vision is None:
            return
        try:
            self.training.add_game_example(self._photo_bytes, quad, board.board_fen(), white_at_bottom)
        except OSError as e:
            self.log(f"Couldn't keep the photo for training: {e}")
            return
        self._games_since_train += 1
        if self._games_since_train >= tr.RETRAIN_EVERY and not self.training_running:
            self._games_since_train = 0
            self.log(f"{tr.RETRAIN_EVERY} new game photos: retraining the physical-board reader in the background")
            threading.Thread(target=self.train, daemon=True).start()

    def _pickup_side(self) -> Optional[bool]:
        """Which way round the board is when picking up a game: known from the game before, or
        from the side you play (you sit behind your pieces), else from the photo."""
        if self._orient is not None:
            return self._orient
        if not self.auto_side and len(self.sides) == 1:
            return self.sides[0] == chess.WHITE
        return None

    def _pickup_turn(self) -> chess.Color:
        """You pinch on your own move."""
        return self.sides[0] if len(self.sides) == 1 else chess.WHITE

    def _pickup_photo(self, read, reader, quad) -> PhotoResult:
        """Mid-game photo of a physical board with no game to follow: add it to the evidence
        for the position; use the position once two pinches agree with nothing in doubt."""
        orient = self._pickup_side()
        if orient is None:
            orient = read.white_at_bottom
        if self.auto_side:
            self._decide_side(orient)
        if self.pickup is None or self.pickup.white_at_bottom != orient:
            self.pickup = Pickup(orient)
        self.pickup.add(reader.last_colour_probs, reader.last_piece_probs, self._photo_bytes,
                        [[float(x), float(y)] for x, y in quad])
        turn = self._pickup_turn()
        board = position_from(self.pickup.board_fen, turn)
        if self.pickup.settled and board is not None:
            self.log(f"Picked up the game: {self.pickup.pinches} photos agree ({self.pickup.board_fen})")
            return self._accept_pickup(board, confirmed=False)
        doubt = len(self.pickup.unsure)
        if board is None:
            message = "Picking up the game: that position isn't legal as read. Pinch again, or fix it on the Mac."
        elif doubt:
            message = (f"Picking up the game: {doubt} square{'s' if doubt > 1 else ''} in doubt (marked). "
                       "Pinch again, or fix it on the Mac.")
        else:
            message = "Picking up the game: pinch once more to confirm, or confirm it on the Mac."
        self.log(f"Pickup photo {self.pickup.pinches}: {self.pickup.board_fen}"
                 + (f", in doubt: {', '.join(chess.square_name(s) for s in self.pickup.unsure)}" if doubt else ""))
        self._show_pickup(message)
        return PhotoResult(True, "pickup", message)

    def _show_pickup(self, message: str) -> None:
        p = self.pickup
        svg = tr.lens_svg(p.board_fen, p.white_at_bottom, [], [], doubt=[chess.square_name(s) for s in p.unsure])
        page = Page(key="pickup", label="Check", san="", score="", description="Picking up the game", svg=svg,
                    colours=12)
        self.box.set(status="pickup", message=message, fen="", to_move="", **render_pages([page]))

    def _accept_pickup(self, board: chess.Board, confirmed: bool) -> PhotoResult:
        p = self.pickup
        orient = p.white_at_bottom if p else (self._orient if self._orient is not None else True)
        if confirmed and p is not None:
            # You checked it: its photos are labelled examples of your pieces mid-game.
            for photo, quad in p.photos:
                try:
                    self.training.add_game_example(photo, quad, board.board_fen(), orient)
                except OSError:
                    pass
        self.pickup = None
        self.last_board, self.moves, self.evals = board.copy(stack=False), [], []
        self._unfit_read, self._unfit_count = None, 0
        self._orient = orient
        self._start_game(from_start=False)
        self.trusted = confirmed  # a position you confirmed labels the photos that follow
        if self.auto_side:
            self._decide_side(orient)
        return self._suggest(self.last_board, perspective=chess.WHITE if orient else chess.BLACK)

    def confirm_pickup(self, board_fen: str, turn: str = "") -> dict:
        """From the Mac: use this position (as read, or as you corrected it)."""
        with self._lock:
            colour = {"white": chess.WHITE, "black": chess.BLACK}.get(turn, self._pickup_turn())
            board = position_from(board_fen, colour)
            if board is None:
                return {"error": "That position isn't legal (check the kings, and that the side not to move "
                                 "isn't in check)."}
            if self.pickup is None:
                side = self._pickup_side()
                self.pickup = Pickup(True if side is None else side)
            self.log(f"Position confirmed on the Mac: {board.fen()}")
            result = self._accept_pickup(board, confirmed=True)
            self._save_game()
            return {"ok": result.ok, "message": result.message, "fen": board.fen()}

    def dismiss_pickup(self) -> None:
        with self._lock:
            self.pickup = None
            self._show_idle("Pinch to read the board")

    def _warm_up_vision(self) -> None:
        try:
            (self.vision or self.board_vision).printer.describe([np.zeros((60, 60, 3), np.uint8)])
        except Exception:  # it's only a head start; a real failure shows on the first photo
            pass

    @staticmethod
    def _known_occupancy(reader, read, unsure) -> Dict[chess.Square, bool]:
        """Physical boards: for squares with an unsure piece, whether a piece is there at all
        is still clear from the square's centre (when it's clearly full or clearly empty)."""
        cover = getattr(reader, "last_cover", None)
        if cover is None:
            return {}
        overlap = reader.last_overlap
        known = {}
        for r in range(8):
            for c in range(8):
                sq = image_to_square(r, c, read.white_at_bottom)
                if sq in unsure and not overlap[r, c] and (cover[r, c] >= 0.45 or cover[r, c] <= 0.12):
                    known[sq] = bool(cover[r, c] >= 0.45)
        return known

    @staticmethod
    def _doubtful_squares(reader, read) -> Dict[chess.Square, bool]:
        """Physical boards: squares whose occupancy is in doubt: partly covered (a shadow, a
        piece leaning over), covered but the recogniser sees no piece there (far squares
        behind a row of pieces fool both measures), or only half covered where a tall piece in
        front reaches into the square (a king's head over the empty square behind it)."""
        cover = getattr(reader, "last_cover", None)
        if cover is None:
            return {}
        overlap = getattr(reader, "last_overlap", None)
        out = {}
        for r in range(8):
            for c in range(8):
                sq = image_to_square(r, c, read.white_at_bottom)
                if cover[r, c] > 0.12 and (cover[r, c] < 0.35 or read.board.piece_at(sq) is None
                                           or (overlap is not None and overlap[r, c] and cover[r, c] < 0.6)):
                    out[sq] = bool(cover[r, c] >= 0.35)  # which way it leans
        return out

    # -- training the physical-board reader ----------------------------------------

    def _training_photo(self, img: np.ndarray, data: bytes):
        """A photo of the arrangement being set up: save it, labelled, and move on."""
        detection = locate(img)
        quad = detection.quad
        self._quad = quad
        cut = cut_off_edge(quad, img.shape, PHYSICAL_EDGE)
        if cut:
            raise PhotoError(cut + " Not saved.")
        t = self.training
        white_at_bottom = t.side == "white"
        square_px = board_square_pixels(quad)
        if square_px < MIN_TRAIN_SQUARE_PIXELS:
            raise PhotoError(f"Too far away to learn from ({round(square_px)} px per square): "
                             "come a little closer and pinch again. Not saved.")
        truth = tr.square_labels(t.fen, white_at_bottom)
        pieces = sum(1 for l in truth if l != EMPTY)
        right, notes = None, []
        if self.board_vision is not None:  # how the current reader does on it, before training
            guesses = self.board_vision.classify_board(board_view(img, quad))
            read = [g.label for row in guesses for g in row]
            # Only good photos are kept: one where many squares don't even match as empty /
            # white / black is usually an arrangement set up differently, or a poor photo. Pinching
            # again with the same squares differing means the board is right and the reader
            # wrong: that photo is worth learning from, so it's kept.
            differ = sorted(chess.square_name(image_to_square(i // 8, i % 8, white_at_bottom))
                            for i in range(64) if colour_of(truth[i]) != colour_of(read[i]))
            if len(differ) > TRAIN_MISMATCH_LIMIT and differ != self._train_refused.get(t.n):
                self._train_refused = {t.n: differ}
                raise PhotoError(f"Not saved: {len(differ)} squares don't match arrangement {t.n} "
                                 f"({' '.join(differ[:8])}{' …' if len(differ) > 8 else ''}). Check them "
                                 "and pinch again (if they're right, pinching again saves it).")
            right, notes = tr.describe_misreads(truth, read, white_at_bottom)
            t.focus = tr.update_focus(t.focus, truth, read)  # the next arrangements aim at these
        self._train_refused = {}
        t.add_example(data, quad, white_at_bottom)
        done = t.n
        t.last = {"ok": True, "n": done, "pieces": pieces, "right": right, "misreads": notes[:6],
                  "message": f"Saved: {pieces} pieces labelled for training"}
        self.log(f"Training: arrangement {done} saved" +
                 (f" (the reader got {right} of {pieces} pieces right)" if right is not None else ""))
        t.advance()
        if t.switched:
            self.log(f"Training: {tr.PER_SIDE} arrangements from White's side done: now from Black's side")
            message = (f"Saved arrangement {done}. Now sit on Black's side of the board for the next "
                       f"{tr.PER_SIDE}, set up the arrangement and pinch.")
        elif t.n > tr.GOAL:
            message = f"Saved arrangement {done}: all {tr.GOAL} done. Train the reader on the Mac."
        else:
            message = f"Saved arrangement {done}. Set up the next one and pinch."
        self._show_training(message)
        return PhotoResult(True, "training", message), quad

    def _show_training(self, message: str = "") -> None:
        t = self.training
        svg = tr.lens_svg(t.fen, t.side == "white", t.emptied, t.filled)
        page = Page(key="train", label=f"{t.n}/{tr.GOAL}", san="", score="",
                    description=f"Training: arrangement {t.n}", svg=svg, colours=12)
        self.box.set(status="training", message=message or f"Set up arrangement {t.n}, then pinch",
                     fen="", to_move="", **render_pages([page]))

    def reset_training(self) -> dict:
        """Start a new set of arrangements (the old ones are archived, not deleted), aimed at
        what the reader got wrong on them."""
        with self._lock:
            focus = None
            old = self.training.examples()
            if old and self.board_vision is not None:
                try:
                    feats, truths = [], []
                    for ex in old:
                        plain, mirrored, _ = tr._square_features(self.training, ex, decode_photo, self.board_vision)
                        feats.append((plain, mirrored))
                        truths.append(tr.square_labels(ex["fen"], ex["white_at_bottom"]))
                    focus = tr.measure_focus(feats, truths)
                except (OSError, FeaturePrintError, ValueError) as e:
                    self.log(f"Couldn't measure where the reader errs: {e}")
            archive = self.training.reset(focus)
            self.training_running = False
            if self.training.active:
                self._show_training()
            worst = sorted((focus or {}).get("pieces", {}).items(), key=lambda kv: -kv[1])[:4]
            self.log("Training: new set of arrangements" +
                     (f" (old ones kept in {archive.name})" if archive else "") +
                     (": aiming at " + ", ".join(f"{tr.NAMES[s.lower()] if s != '.' else 'empty squares'}"
                                                 f"{' (white)' if s.isupper() else ' (black)' if s.islower() else ''}"
                                                 for s, _ in worst) if worst else ""))
            return {"ok": True, "archive": archive.name if archive else ""}

    def start_training(self, side: Optional[str] = None) -> None:
        with self._lock:
            self.training.start(side)
            self._show_training()
            self.log(f"Training started: arrangement {self.training.n}, you sit on {self.training.side.capitalize()}'s side")

    def set_training_side(self, side: str) -> None:
        with self._lock:
            if side in ("white", "black"):
                self.training.side = side
                self.training.save()
                if self.training.active:
                    self._show_training()

    def skip_training(self) -> None:
        with self._lock:
            self.training.advance()
            self.training.last = {}
            if self.training.active:
                self._show_training()

    def training_from_start(self) -> None:
        with self._lock:
            self.training.from_start()
            self.training.last = {}
            if self.training.active:
                self._show_training()

    def stop_training(self) -> None:
        with self._lock:
            self.training.active = False
            self._show_idle("Training paused: pinch to read the board")
            self.log("Training paused")

    def train(self) -> dict:
        import copy
        with self._lock:
            if self.board_vision is None:
                return {"error": "Calibrate the physical board first."}
            if self.training_running:
                return {"error": "Already training."}
            self.training_running = True
            reader = copy.copy(self.board_vision)  # trained and tested apart from the live reader
            self.log("Training the physical-board reader…")
        try:  # outside the lock: pinches and the Mac app keep working meanwhile
            model, summary = tr.train_reader(self.training, reader, decode_photo, model_path(self.calibration),
                                             colour_model_path(self.calibration))
        finally:
            self.training_running = False
        with self._lock:
            if model is not None:
                self.board_vision.model = model
                self.board_vision.colour_model = reader.colour_model
            if "error" in summary:
                self.log(summary["error"])
            else:
                self.log(f"Trained on {summary['photos']} photos ({summary['game_photos']} from games) in "
                         f"{summary['seconds']} s: on {summary['tested_on']} it hadn't seen, new reader "
                         f"{summary['new_colours']} of {summary['out_of']} squares right as empty/white/black "
                         f"({summary['new_right']} with the piece named) vs {summary['old_colours']} "
                         f"({summary['old_right']}) with the calibration alone"
                         + (": using the new reader" if summary["used"] else ": keeping the current reader"))
            return summary

    def _calibrate_board(self, img: np.ndarray, quad) -> PhotoResult:
        """Learn a physical board's pieces from a starting-position photo."""
        if not self.use_vision:
            raise PhotoError("Not calibrated: physical boards need Apple Vision, which isn't available on this Mac.")
        cut = cut_off_edge(quad, img.shape, PHYSICAL_EDGE)
        if cut:
            raise PhotoError(cut)
        try:
            seen = VisionClassifier.calibrate(board_view(img, quad), name=self.calibration.stem, kind="board")
        except (ValueError, FeaturePrintError) as e:
            raise PhotoError(f"Not calibrated: {e}")
        self.board_vision = self.board_vision.merge(seen) if self.board_vision else seen
        self.board_vision.save(board_path(self.calibration))
        self._side_decided = False
        self.last_board, self.moves = chess.Board(), []
        self.evals = []
        self._start_game(from_start=True)
        self.photo_info["calibration"] = True
        self.photo_info["profile"] = "board"
        self.log(f"Physical board calibrated from {self.board_vision.photo_count} photo(s)")
        return self._suggest(chess.Board(), calibrated=self.board_vision.photo_count)

    def _read(self, img: np.ndarray, detection):
        """Read with the screen calibration and the physical-board one (whichever exist), and
        keep the read that fits what was learned better. Returns (read, image read, reader)."""
        tries = []
        if self.classifier is not None:
            tries.append((detection.warped, self._reader(), "screen"))
        if self.board_vision is not None:
            tries.append((board_view(img, detection.quad), self.board_vision, "board"))
        best = None
        for source, reader, profile in tries:
            read = read_board(detection.warped, reader, detection,
                              view=source if profile == "board" else None)
            # Lower fit = closer to what that calibration learned. (Unsure squares can't be
            # compared: a read that misses whole pieces has fewer of them.)
            fit = getattr(reader, "last_fit", None)
            if fit is None:  # the classic reader has no fit: judge it by its unsure squares
                fit = 1.0 + len(read.low_confidence) / 64
            if best is None or fit < best[3]:
                best = (read, source, reader, fit, profile)
        read, source, reader, _, profile = best
        if profile == "board":
            cut = cut_off_edge(detection.quad, img.shape, PHYSICAL_EDGE)
            if cut:
                raise PhotoError(cut)
        if len(tries) > 1:
            self.photo_info["profile"] = profile
            if profile != getattr(self, "_last_profile", profile):
                self.log("Reading as a " + ("physical board" if profile == "board" else "screen"))
        else:
            self.photo_info["profile"] = profile
        self._last_profile = profile
        return read, source, reader

    def _reader(self):
        """Apple Vision when it's calibrated (much better on photos), else the classic matcher."""
        if self.vision is not None:
            return self.vision
        if self.use_vision and self.classifier is not None and not getattr(self, "_told_vision", False):
            self._told_vision = True
            self.log("Using the classic piece reader: calibrate again (pinch at a starting position) for Apple Vision")
        return self.classifier

    def _learn_from_game(self, warped, reader, read, board: chess.Board, squares: Set[chess.Square]) -> None:
        """The game shows what really stood on squares the photo got wrong or was unsure
        about: learn them, so the same piece is read right next time (e.g. a king on a
        square calibration never saw it on)."""
        examples = []
        for r in range(8):
            for c in range(8):
                sq = image_to_square(r, c, read.white_at_bottom)
                if sq not in squares:
                    continue
                piece = board.piece_at(sq)
                truth = piece.symbol() if piece else EMPTY
                if read.guesses[r][c].label != truth:
                    examples.append((r, c, truth))
        if not examples or reader is None:
            return
        try:
            if reader is self.board_vision:
                self.board_vision.learn(warped, examples)
                self.board_vision.save(board_path(self.calibration))
            elif self.vision is not None:
                self.vision.learn(warped, examples)
                self.vision.save(vision_path(self.calibration))
            else:
                self.classifier.learn(warped, examples)
                self.classifier.save(self.calibration)
        except (OSError, FeaturePrintError) as e:
            self.log(f"Couldn't save what was learned: {e}")
            return
        names = ", ".join(f"{chess.square_name(image_to_square(r, c, read.white_at_bottom))}={t}" for r, c, t in examples)
        self.photo_info["learned"] = len(examples)
        self.log(f"Learned {len(examples)} square(s) from the game: {names}")

    def _assume_your_move(self, read: chess.Board) -> Optional[chess.Board]:
        """The game can't be followed (e.g. a pinch was skipped), but every piece was read
        with confidence. You pinch on your own turn, so take it as your move, if you play
        one side and the position is legal that way."""
        if len(self.sides) != 1:
            return None
        board = read.copy(stack=False)
        board.turn = self.sides[0]
        board.ep_square = None
        if board.status() != chess.STATUS_VALID:
            return None
        self.photo_info["assumed_turn"] = True
        return board

    def _suggest(self, board: chess.Board, perspective: Optional[chess.Color] = None,
                 calibrated: int = 0) -> PhotoResult:
        fen = board.fen()
        to_move = "white" if board.turn else "black"
        prefix = f"Calibrated ({calibrated} photo{'s' if calibrated > 1 else ''}). " if calibrated else ""
        if board.turn not in self.sides:
            self.box.set(status="waiting", message=prefix + "Opponent to move", fen=fen, to_move=to_move,
                         **NOTHING_SHOWN)
            return PhotoResult(True, "waiting", prefix + "Opponent to move", fen=fen)
        if self.engine is None:
            raise PhotoError("Stockfish isn't running. Restart the engine on the Mac.")
        self.engine_state = "thinking"
        started = time.time()
        book = self.book.moves(self.moves, self.sides) if self.from_start else []
        out_of_book = self.in_book and not book
        try:
            pages = suggest_pages(board, self.engine, think_time=self.think_time, perspective=perspective,
                                  threat=self.threat, book=[(m.opening.name, m.san) for m in book],
                                  out_of_book=out_of_book)
        except Exception as e:  # engine crashed mid-search
            self.engine_state, self.engine_error = "failed", str(e) or "Stockfish stopped"
            self.log(f"Stockfish stopped: {self.engine_error}")
            raise PhotoError("Stockfish stopped. Restart the engine on the Mac.")
        self.engine_state = "running"
        self.in_book = bool(book)
        if out_of_book:
            self.log("Out of book: Stockfish takes over")
        self.last_search = {"seconds": round(time.time() - started, 2)}
        if not pages:
            msg = "Game over: " + board.result(claim_draw=True)
            self.box.set(status="game-over", message=msg, fen=fen, **NOTHING_SHOWN)
            return PhotoResult(True, "game-over", msg, fen=fen)
        self.box.set(status="suggestion", message=prefix.strip(), fen=fen, to_move=to_move, **render_pages(pages))
        best = pages[0]
        self._record_eval(best)
        self.log("Stockfish: " + " · ".join(f"{p.label} {p.san} {p.score}" for p in pages))
        return PhotoResult(True, "suggestion", prefix.strip(), san=best.san, score=best.score, fen=fen)

    def _record_eval(self, best) -> None:
        """One point on the evaluation graph: the position after the last move seen."""
        self.last_suggested = best.san
        if best.white_eval is None:
            return
        n = len(self.moves)
        if n == 0:
            after = "Start" if not self.photo_info.get("assumed_turn") else "Picked up"
        else:
            after = f"{(n + 1) // 2}{'.' if n % 2 else '…'}{self.moves[-1]}"
        point = {"ply": n, "eval": best.white_eval, "after": after, "followed": self._followed}
        if self.evals and self.evals[-1]["ply"] == n:
            self.evals[-1] = point  # pinched twice at the same position
        else:
            self.evals.append(point)

    # -- the game survives restarts ------------------------------------------

    GAME_KEPT_HOURS = 12

    def _save_game(self) -> None:
        """Keep the game being followed in game.json, so quitting and reopening carries on."""
        try:
            if self.last_board is None:
                self.game_file.unlink(missing_ok=True)
                return
            self.game_file.write_text(json.dumps({
                "saved_at": time.time(), "fen": self.last_board.fen(), "moves": self.moves, "evals": self.evals,
                "from_start": self.from_start, "in_book": self.in_book, "book_order": self.book.order,
                "last_suggested": self.last_suggested, "trusted": self.trusted, "orient": self._orient,
                "sides": [int(c) for c in self.sides], "side_decided": self._side_decided}, indent=1))
        except OSError as e:
            self.log(f"Couldn't save the game: {e}")

    def _resume_game(self) -> None:
        try:
            data = json.loads(self.game_file.read_text())
            if time.time() - float(data["saved_at"]) > self.GAME_KEPT_HOURS * 3600:
                return
            board = chess.Board(data["fen"])
        except (OSError, ValueError, KeyError, TypeError):
            return
        self.last_board, self.moves = board, list(data.get("moves", []))
        self.evals = list(data.get("evals", []))
        self.from_start, self.in_book = bool(data.get("from_start")), bool(data.get("in_book"))
        self.last_suggested = str(data.get("last_suggested", ""))
        self.trusted = bool(data.get("trusted", False))
        self._orient = data.get("orient") if isinstance(data.get("orient"), bool) else None
        if self.auto_side and data.get("side_decided") and data.get("sides"):
            self.sides = [bool(c) for c in data["sides"]]
            self._side_decided = True
        order = [n for n in data.get("book_order", []) if n in self.book.allowed]
        if order:
            self.book.order = order
        self.log(f"Carrying on the game from before ({len(self.moves)} moves seen). New game to start over.")

    # -- openings ------------------------------------------------------------

    def _start_game(self, from_start: bool) -> None:
        self.from_start, self.in_book = from_start, False
        self.trusted = from_start  # a game followed from the start labels its photos
        self.book.shuffle()
        if from_start and self.book.enabled:
            picks = self.book.this_game(self.sides)
            if picks:
                self.log("Openings this game: " + " · ".join(picks))

    def _load_prefs(self) -> dict:
        try:
            data = json.loads(self.prefs.read_text())
            return data if isinstance(data, dict) else {}
        except (OSError, ValueError):
            return {}

    def _save_prefs(self) -> None:
        try:
            self.prefs.parent.mkdir(parents=True, exist_ok=True)
            self.prefs.write_text(json.dumps({"enabled": self.book.enabled, "allowed": sorted(self.book.allowed)}, indent=1))
        except OSError as e:
            self.log(f"Couldn't save opening choices: {e}")

    def update_openings(self, enabled: Optional[bool] = None, allowed: Optional[List[str]] = None) -> None:
        with self._lock:
            if enabled is not None:
                self.book.enabled = bool(enabled)
            if allowed is not None:
                self.book.set_allowed(str(n) for n in allowed)
            self._save_prefs()
            self.log(f"Openings {'on' if self.book.enabled else 'off'}: {len(self.book.allowed)} allowed")

    def shuffle_openings(self) -> None:
        with self._lock:
            self.book.shuffle()
            self.log("Openings shuffled: " + " · ".join(self.book.this_game(self.sides, self.moves) or ["none fit now"]))

    # -- what the Mac app shows ----------------------------------------------

    def info(self) -> dict:
        # No lock: the app polls this while a photo is being read (to show "Thinking").
        board = self.last_board
        return {
            "engine": {"state": self.engine_state, "error": self.engine_error,
                       "name": getattr(self.engine, "name", "") if self.engine else "",
                       "last_search": self.last_search},
            "settings": {"side": self.side, "playing": self.playing,
                         "side_decided": self._side_decided or not self.auto_side,
                         "think_time": self.think_time, "threat": self.threat,
                         "paused": self.paused},
            "calibration": {"name": self.calibration.stem,
                            "calibrated": self.classifier is not None or self.board_vision is not None,
                            "photos": (self.vision or self.classifier).photo_count if self.classifier else 0,
                            "board_photos": self.board_vision.photo_count if self.board_vision else 0,
                            "next_pinch_calibrates": self.calibrate_next is not None,
                            "next_kind": self.calibrate_next or "",
                            "learned": (self.vision or self.classifier).learned_count if self.classifier else 0,
                            "reader": "Apple Vision" if self.vision is not None else "classic",
                            "trained_reader": bool(self.board_vision is not None and self.board_vision.model is not None)},
            "training": {**self.training.public(), "running": self.training_running},
            "pickup": self.pickup.public("white" if self._pickup_turn() == chess.WHITE else "black")
            if self.pickup is not None else {"active": False},
            "photo": dict(self.photo_info),
            "game": {"following": board is not None, "moves": list(self.moves), "evals": list(self.evals),
                     "to_move": ("white" if board.turn else "black") if board else "",
                     "fen": board.fen() if board else ""},
            "openings": {
                "enabled": self.book.enabled,
                "white": [{"name": n, "on": n in self.book.allowed} for n in names_for(chess.WHITE)],
                "black": [{"name": n, "on": n in self.book.allowed} for n in names_for(chess.BLACK)],
                "this_game": self.book.this_game(self.sides, self.moves) if self.book.enabled else [],
                "in_book": self.in_book,
            },
            "log": [{"t": t, "message": m} for t, m in list(self._log)[-60:]],
        }
