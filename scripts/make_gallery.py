"""Render every example move to examples/*.svg plus an index.html to view them.

Run from the project folder:  .venv/bin/python scripts/make_gallery.py
"""
from __future__ import annotations

import html
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import chess  # noqa: E402

from chess_vision.minboard import analyse_move, describe_move, render, select_window  # noqa: E402
from chess_vision.minboard.examples import EXAMPLES  # noqa: E402

OUT = ROOT / "examples"

PAGE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Chess Vision mini-board examples</title>
<style>
body {{ background:#141414; color:#ddd; font:14px system-ui, sans-serif; margin:24px; }}
h1 {{ font-weight:500; font-size:20px; }}
.grid {{ display:grid; grid-template-columns:repeat(auto-fill, minmax(320px, 1fr)); gap:20px; }}
figure {{ margin:0; }}
.pair {{ display:flex; gap:8px; }}
.raw, .lens {{ width:50%; aspect-ratio:1; border-radius:8px; overflow:hidden; }}
.raw img, .lens img {{ width:100%; display:block; }}
.lens {{ background:#4a3a2e repeating-conic-gradient(#6e5139 0 25%, #8c7150 0 50%) 0 0/25% 25%; }}
.lens img {{ mix-blend-mode:screen; }}
figcaption {{ margin-top:6px; line-height:1.5; }}
figcaption small {{ color:#999; }}
</style></head><body>
<h1>Mini-board examples</h1>
<p>Left: what the glasses receive. Right: the same image blended over a real-looking board, the way a see-through display adds light (black disappears).</p>
<div class="grid">
{figures}
</div></body></html>
"""


def main() -> None:
    OUT.mkdir(exist_ok=True)
    figures = []
    for i, ex in enumerate(EXAMPLES, 1):
        board = chess.Board(ex.fen)
        ctx = analyse_move(board, chess.Move.from_uci(ex.uci))
        window = select_window(ctx)
        name = f"{i:02d}-{ex.slug}.svg"
        (OUT / name).write_text(render(ctx, window, eval_text=ex.eval_text), encoding="utf-8")
        kept = ", ".join(f"{chess.square_name(s)} {role}" for s, role in ctx.context.items()) or "none"
        figures.append(
            f'<figure><div class="pair"><div class="raw"><img src="{name}" alt=""></div>'
            f'<div class="lens"><img src="{name}" alt=""></div></div>'
            f'<figcaption>{html.escape(ex.title)}<br><small>{html.escape(describe_move(ctx))}<br>'
            f'Window: {html.escape(window.describe())} · Context: {html.escape(kept)}</small></figcaption></figure>')
        print(f"{name:28s} {window.describe():40s} context: {kept}")
    (OUT / "index.html").write_text(PAGE.format(figures="\n".join(figures)), encoding="utf-8")
    print(f"Open {OUT / 'index.html'}")


if __name__ == "__main__":
    main()
