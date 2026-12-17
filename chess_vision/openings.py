"""A small opening book: named lines to suggest on the glasses in the first moves.

Each game, the openings ticked for your colour are shuffled. When it's your move
and the game so far is the start of some of those lines, their next moves are
offered as "Book" pages (up to 3, preferring different moves), before
Stockfish's own picks. When your opponent leaves every line, Stockfish takes over.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence

import chess


@dataclass(frozen=True)
class Opening:
    name: str
    side: chess.Color      # the colour that chooses this opening
    moves: Sequence[str]   # main line in SAN, from the starting position

    def next_move(self, played: Sequence[str]) -> Optional[str]:
        """This line's next move after `played`, if the game is still in it."""
        n = len(played)
        if n >= len(self.moves) or list(self.moves[:n]) != list(played):
            return None
        return self.moves[n]


W, B = chess.WHITE, chess.BLACK

OPENINGS: List[Opening] = [
    # You play White
    Opening("Italian Game", W, "e4 e5 Nf3 Nc6 Bc4 Bc5 c3 Nf6 d3 d6 O-O O-O".split()),
    Opening("Scotch Game", W, "e4 e5 Nf3 Nc6 d4 exd4 Nxd4 Nf6 Nxc6 bxc6 e5".split()),
    Opening("Ruy Lopez", W, "e4 e5 Nf3 Nc6 Bb5 a6 Ba4 Nf6 O-O Be7 Re1 b5 Bb3".split()),
    Opening("Vienna Game", W, "e4 e5 Nc3 Nf6 f4 d5 fxe5 Nxe4 Nf3".split()),
    Opening("King's Gambit", W, "e4 e5 f4 exf4 Nf3 g5 h4".split()),
    Opening("Queen's Gambit", W, "d4 d5 c4 e6 Nc3 Nf6 Bg5 Be7 e3 O-O Nf3".split()),
    Opening("London System", W, "d4 d5 Bf4 Nf6 e3 e6 Nf3 c5 c3 Nc6 Nbd2 Bd6 Bg3".split()),
    Opening("English Opening", W, "c4 e5 Nc3 Nf6 g3 d5 cxd5 Nxd5 Bg2 Nb6 Nf3".split()),
    # You play Black: each follows White's first move
    Opening("Sicilian Defence", B, "e4 c5 Nf3 d6 d4 cxd4 Nxd4 Nf6 Nc3 a6".split()),
    Opening("French Defence", B, "e4 e6 d4 d5 Nc3 Nf6 Bg5 Be7 e5 Nfd7".split()),
    Opening("Caro-Kann Defence", B, "e4 c6 d4 d5 Nc3 dxe4 Nxe4 Bf5 Ng3 Bg6".split()),
    Opening("Scandinavian Defence", B, "e4 d5 exd5 Qxd5 Nc3 Qa5 d4 Nf6 Nf3 c6".split()),
    Opening("King's Indian Defence", B, "d4 Nf6 c4 g6 Nc3 Bg7 e4 d6 Nf3 O-O Be2 e5".split()),
    Opening("Queen's Gambit Declined", B, "d4 d5 c4 e6 Nc3 Nf6 Bg5 Be7 e3 O-O Nf3 h6".split()),
    Opening("Slav Defence", B, "d4 d5 c4 c6 Nf3 Nf6 Nc3 dxc4 a4 Bf5".split()),
    Opening("Nimzo-Indian Defence", B, "d4 Nf6 c4 e6 Nc3 Bb4 e3 O-O Bd3 d5".split()),
    Opening("English: Reversed Sicilian", B, "c4 e5 Nc3 Nf6 g3 d5 cxd5 Nxd5 Bg2 Nb6".split()),
    Opening("Réti: King's Indian setup", B, "Nf3 Nf6 c4 g6 Nc3 Bg7 e4 d6 d4 O-O".split()),
]

BY_NAME: Dict[str, Opening] = {o.name: o for o in OPENINGS}
# Ticked when nothing has been chosen yet: three for each first move you might face.
DEFAULT_ON = {o.name for o in OPENINGS if o.name not in ("King's Gambit", "Vienna Game")}


def names_for(side: chess.Color) -> List[str]:
    return [o.name for o in OPENINGS if o.side == side]


@dataclass
class BookMove:
    opening: Opening
    san: str


class Book:
    """The openings you allow, shuffled once per game."""

    def __init__(self, enabled: bool = True, allowed: Optional[Iterable[str]] = None,
                 rng: Optional[random.Random] = None):
        self.enabled = enabled
        self.allowed = set(allowed if allowed is not None else DEFAULT_ON) & set(BY_NAME)
        self.rng = rng or random.Random()
        self.order: List[str] = []
        self.shuffle()

    def shuffle(self) -> None:
        """A new order for a new game (only the first three that fit are offered)."""
        self.order = [o.name for o in OPENINGS if o.name in self.allowed]
        self.rng.shuffle(self.order)

    def set_allowed(self, names: Iterable[str]) -> None:
        self.allowed = set(names) & set(BY_NAME)
        self.shuffle()

    def moves(self, played: Sequence[str], sides: Sequence[chess.Color], limit: int = 3) -> List[BookMove]:
        """Book moves for the side to move after `played`, in this game's order, up to `limit`.
        Different moves come first; two openings that share a move only fill spare places."""
        if not self.enabled:
            return []
        turn = chess.WHITE if len(played) % 2 == 0 else chess.BLACK
        if turn not in sides:
            return []
        fits = []
        for name in self.order:
            o = BY_NAME[name]
            if o.side != turn:
                continue
            san = o.next_move(played)
            if san:
                fits.append(BookMove(o, san))
        distinct, repeats, seen = [], [], set()
        for m in fits:
            (repeats if m.san in seen else distinct).append(m)
            seen.add(m.san)
        return (distinct + repeats)[:limit]

    def this_game(self, sides: Sequence[chess.Color], played: Sequence[str] = ()) -> List[str]:
        """The openings this game offers next (for the Mac app)."""
        picks = self.moves(played, sides)
        if picks:
            return [m.opening.name for m in picks]
        return [n for n in self.order if BY_NAME[n].side in sides][:3] if not played else []
