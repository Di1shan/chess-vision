"""Adaptive mini-board: show only the part of the board a move needs."""
from .render_svg import Theme, describe_move, render, render_move
from .window import MoveContext, Window, analyse_move, select_window

__all__ = ["Theme", "describe_move", "render", "render_move",
           "MoveContext", "Window", "analyse_move", "select_window"]
