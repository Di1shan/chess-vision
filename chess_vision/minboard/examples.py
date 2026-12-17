"""Example positions covering the tricky cases the mini-board must handle."""
from __future__ import annotations

from typing import NamedTuple, Optional


class Example(NamedTuple):
    slug: str
    title: str
    fen: str
    uci: str
    eval_text: Optional[str] = None


EXAMPLES = [
    Example("knight-capture", "Knight f3 takes e5",
            "rnbqkb1r/pppp1ppp/5n2/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3", "f3e5", "+0.4"),
    Example("queen-mate", "Queen takes f7, mate",
            "r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4", "h5f7", "M1"),
    Example("castle-kingside", "Castle kingside",
            "r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4", "e1g1", "+0.3"),
    Example("castle-queenside", "Castle queenside",
            "r3kbnr/pppqpppp/2n5/3p1b2/3P1B2/2N5/PPPQPPPP/R3KBNR w KQkq - 6 5", "e1c1", "+0.2"),
    Example("long-bishop", "Bishop b2 takes h8 (long move)",
            "r6r/pp3k2/8/8/8/8/PB4PP/6K1 w - - 0 1", "b2h8", "+5.1"),
    Example("promotion", "Pawn promotes with check",
            "6k1/4P3/8/8/8/8/5K2/8 w - - 0 1", "e7e8q", "+9.8"),
    Example("en-passant", "En passant",
            "4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 2", "e5d6", "+3.2"),
    Example("knight-fork", "Knight fork: check and win the rook",
            "r3k3/8/8/3N4/8/8/8/4K3 w - - 0 1", "d5c7", "+5.0"),
    Example("black-queen", "Black to move (board from Black's side)",
            "rnbqkbnr/ppp1pppp/8/3P4/8/8/PPPP1PPP/RNBQKBNR b KQkq - 0 2", "d8d5", "0.0"),
]
