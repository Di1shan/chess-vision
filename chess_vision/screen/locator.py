"""Find a chessboard in an image and flatten it to a top-down square.

Approach:
1. Collect four-sided outlines (quadrilaterals) from edge maps.
2. For each, flatten it and score how much it looks like a checkerboard,
   also trying slightly shrunken versions to skip frames and borders.
3. Keep the best-scoring one (preferring larger boards when scores are close).

A real board always has a light square in its top-left corner, whichever
side is at the bottom (a8 or h1), so the score is signed: light must come
first. That rejects outlines shifted by one square.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import cv2
import numpy as np

WARP_SIZE = 512             # flattened board size: 64 px per square
SCORE_SIZE = 256            # size used while scoring candidates
MIN_AREA_FRACTION = 0.015   # ignore outlines smaller than this share of the image
MIN_SCORE = 1.0             # below this, nothing looks enough like a board


@dataclass
class BoardDetection:
    quad: np.ndarray        # 4x2 float32 corners in the source image: tl, tr, br, bl
    warped: np.ndarray      # WARP_SIZE x WARP_SIZE BGR image, top-left square first
    score: float


def order_corners(pts: np.ndarray) -> np.ndarray:
    pts = np.asarray(pts, np.float32).reshape(4, 2)
    s, d = pts.sum(1), np.diff(pts, axis=1).ravel()
    return np.float32([pts[np.argmin(s)], pts[np.argmin(d)], pts[np.argmax(s)], pts[np.argmax(d)]])


def warp(img: np.ndarray, quad: np.ndarray, size: int = WARP_SIZE) -> np.ndarray:
    dst = np.float32([[0, 0], [size, 0], [size, size], [0, size]])
    m = cv2.getPerspectiveTransform(np.float32(quad), dst)
    return cv2.warpPerspective(img, m, (size, size), flags=cv2.INTER_AREA)


def square_backgrounds(warped_gray: np.ndarray) -> np.ndarray:
    """8x8 estimate of each square's background brightness, from its corners.

    Pieces sit in the middle of a square, so the corners show the square
    colour. Taking the median of the four corners ignores one corner covered
    by a coordinate label.
    """
    size = warped_gray.shape[0]
    cell = size / 8
    patch = max(2, int(cell * 0.16))
    inset = max(1, int(cell * 0.06))
    out = np.zeros((8, 8), np.float32)
    for r in range(8):
        for c in range(8):
            y0, x0 = int(r * cell), int(c * cell)
            y1, x1 = int((r + 1) * cell), int((c + 1) * cell)
            corners = [
                warped_gray[y0 + inset:y0 + inset + patch, x0 + inset:x0 + inset + patch],
                warped_gray[y0 + inset:y0 + inset + patch, x1 - inset - patch:x1 - inset],
                warped_gray[y1 - inset - patch:y1 - inset, x0 + inset:x0 + inset + patch],
                warped_gray[y1 - inset - patch:y1 - inset, x1 - inset - patch:x1 - inset],
            ]
            out[r, c] = np.median([np.median(p) for p in corners])
    return out


_LIGHT = (np.add.outer(np.arange(8), np.arange(8)) % 2) == 0  # top-left square is light


def checker_score(warped_bgr: np.ndarray) -> float:
    gray = cv2.cvtColor(warped_bgr, cv2.COLOR_BGR2GRAY) if warped_bgr.ndim == 3 else warped_bgr
    bg = square_backgrounds(gray)
    a, b = bg[_LIGHT], bg[~_LIGHT]
    gap = np.median(a) - np.median(b)
    spread = (np.percentile(a, 75) - np.percentile(a, 25)) + (np.percentile(b, 75) - np.percentile(b, 25))
    # Fraction of squares on the expected side of the midpoint: kills near-misses.
    mid = (np.median(a) + np.median(b)) / 2
    agree = (np.sum(a > mid) + np.sum(b < mid)) / 64.0
    return float(gap / (spread + 4.0) * agree ** 4)


def _candidate_quads(img: np.ndarray) -> List[np.ndarray]:
    h, w = img.shape[:2]
    min_area = MIN_AREA_FRACTION * h * w
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    quads = []
    kernel = np.ones((3, 3), np.uint8)
    for lo, hi in ((20, 60), (40, 120), (80, 200)):
        edges = cv2.dilate(cv2.Canny(gray, lo, hi), kernel)
        contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            if cv2.contourArea(cnt) < min_area:
                continue
            # Simplify the convex hull: edge contours trace both sides of a
            # line, and small things touching the board add extra corners.
            hull = cv2.convexHull(cnt)
            peri = cv2.arcLength(hull, True)
            for eps in (0.01, 0.02, 0.04, 0.06):
                approx = cv2.approxPolyDP(hull, eps * peri, True)
                if len(approx) == 4:
                    quads.append(order_corners(approx))
                    break
            # The rotated bounding box is a good guess for flat screenshots.
            quads.append(order_corners(cv2.boxPoints(cv2.minAreaRect(cnt))))
    # Drop near-duplicates.
    unique: List[np.ndarray] = []
    for q in quads:
        if not any(np.abs(q - u).max() < 6 for u in unique):
            unique.append(q)
    return unique


def _square_cells(img: np.ndarray) -> List[np.ndarray]:
    """Small square outlines of similar size: probably the board's squares."""
    h, w = img.shape[:2]
    gray = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (3, 3), 0)
    lo_area, hi_area = (min(h, w) * 0.02) ** 2, (min(h, w) * 0.14) ** 2
    cells = []
    masks = [(cv2.Canny(gray, lo, hi), cv2.RETR_LIST) for lo, hi in ((15, 45), (30, 90), (60, 160))]
    # Thresholded light/dark squares, shrunk so diagonal neighbours separate.
    block = int(min(h, w) / 6) | 1
    kernel = np.ones((3, 3), np.uint8)
    for c in (0, 4):
        th = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, block, -c)
        for m in (th, 255 - th):
            masks.append((cv2.erode(m, kernel, iterations=2), cv2.RETR_EXTERNAL))
    for mask, mode in masks:
        contours, _ = cv2.findContours(mask, mode, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            hull = cv2.convexHull(cnt)
            area = cv2.contourArea(hull)
            if not lo_area < area < hi_area:
                continue
            approx = cv2.approxPolyDP(hull, 0.06 * cv2.arcLength(hull, True), True)
            if len(approx) != 4:
                continue
            q = order_corners(approx)
            if not _shape_ok(q, min_side=6):
                continue
            # Must be roughly as full as a square (rejects thin slivers).
            if area < 0.8 * cv2.contourArea(q):
                continue
            cells.append(q)
    if len(cells) < 6:
        return []
    areas = np.array([cv2.contourArea(c) for c in cells])
    logs = np.log(areas)
    hist, edges = np.histogram(logs, bins=24)
    peak = (edges[np.argmax(hist)] + edges[np.argmax(hist) + 1]) / 2
    keep = [c for c, la in zip(cells, logs) if abs(la - peak) < 0.3]
    unique: List[np.ndarray] = []
    for q in keep:
        if not any(np.abs(q - u).max() < 4 for u in unique):
            unique.append(q)
    return unique


def _grid_candidates(img: np.ndarray) -> List[np.ndarray]:
    """Fit an 8x8 grid through detected squares; works when the board has no
    visible outer edge (e.g. light squares on a light page)."""
    cells = _square_cells(img)
    if len(cells) < 6:
        return []
    centres = np.float32([c.mean(0) for c in cells])
    ref_i = int(np.argmin(np.linalg.norm(centres - np.median(centres, 0), axis=1)))
    unit = np.float32([[0, 0], [1, 0], [1, 1], [0, 1]])
    # Start with an affine grid from the average square shape, centred on the
    # middle square, then refit a full perspective grid, reaching further out
    # each round.
    u = np.median([(c[1] - c[0] + c[2] - c[3]) / 2 for c in cells], axis=0)
    v = np.median([(c[3] - c[0] + c[2] - c[1]) / 2 for c in cells], axis=0)
    origin = cells[ref_i][0]
    affine = np.float32([[u[0], v[0], origin[0]], [u[1], v[1], origin[1]], [0, 0, 1]])
    h_mat = np.linalg.inv(affine)
    for radius in (2.5, 4.5, 9):
        g = cv2.perspectiveTransform(centres[None], h_mat)[0] - 0.5
        gi = np.round(g)
        ref_g = gi[ref_i]
        close = (np.abs(g - gi).max(1) < 0.3) & (np.abs(gi - ref_g).max(1) <= radius)
        if close.sum() < 2:  # too few nearby: widen the radius with the current fit
            continue
        src, dst = [], []
        for cell, (gx, gy), ok in zip(cells, gi, close):
            if ok:
                src.extend(cell)
                dst.extend(unit + [gx, gy])
        fitted, _ = cv2.findHomography(np.float32(src), np.float32(dst), cv2.RANSAC, 0.15)
        if fitted is not None:
            h_mat = fitted
    g = cv2.perspectiveTransform(centres[None], h_mat)[0] - 0.5
    on_grid = np.abs(g - np.round(g)).max(1) < 0.3
    if on_grid.sum() < 5:
        return []
    g = np.round(g[on_grid]).astype(int)
    # Square-like things elsewhere in a photo (a book, a remote) can land on the
    # grid by chance, far from the board. Use the 8x8 windows holding the most
    # squares, rather than the spread of all of them.
    lo, hi = g.min(0), g.max(0)
    if (hi - lo).max() > 60:  # nonsense fit
        return []
    windows = []
    for x0 in range(lo[0] - 7, hi[0] + 1):
        for y0 in range(lo[1] - 7, hi[1] + 1):
            inside = ((g[:, 0] >= x0) & (g[:, 0] < x0 + 8) & (g[:, 1] >= y0) & (g[:, 1] < y0 + 8)).sum()
            windows.append((int(inside), x0, y0))
    best = max(w[0] for w in windows)
    if best < 5:
        return []
    inv = np.linalg.inv(h_mat)
    out = []
    for inside, x0, y0 in windows:
        if inside < best:
            continue
        box = np.float32([[[x0, y0], [x0 + 8, y0], [x0 + 8, y0 + 8], [x0, y0 + 8]]])
        out.append(order_corners(cv2.perspectiveTransform(box, inv)[0]))
    return out


def grid_edge_score(warped_bgr: np.ndarray) -> float:
    """How well the 7 inner grid lines sit on real square edges."""
    gray = cv2.cvtColor(warped_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    n = gray.shape[0]
    gx = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))
    gy = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
    cell = n / 8
    total = 0.0
    for k in range(1, 8):
        p = int(round(k * cell))
        total += np.median(gx[:, p - 1:p + 1].max(1)) + np.median(gy[p - 1:p + 1, :].max(0))
    return float(total / 14)


def _polish(img: np.ndarray, quad: np.ndarray, size: int = SCORE_SIZE) -> np.ndarray:
    """Nudge each corner a pixel at a time so grid lines sit on square edges."""
    quad = np.float32(quad).copy()
    best = grid_edge_score(warp(img, quad, size))
    side = np.linalg.norm(quad[0] - quad[1]) / 8
    step = max(1.0, side * 0.12)
    while step >= 0.75:
        improved = False
        for i in range(4):
            for d in ((step, 0), (-step, 0), (0, step), (0, -step)):
                trial = quad.copy()
                trial[i] += d
                s = grid_edge_score(warp(img, trial, size))
                if s > best:
                    best, quad, improved = s, trial, True
        if not improved:
            step /= 2
    return quad


def _shape_ok(quad: np.ndarray, min_side: float = 40) -> bool:
    sides = [np.linalg.norm(quad[i] - quad[(i + 1) % 4]) for i in range(4)]
    if min(sides) < min_side:
        return False
    w, h = (sides[0] + sides[2]) / 2, (sides[1] + sides[3]) / 2
    return 0.6 < w / h < 1.6


def _refine(img: np.ndarray, quad: np.ndarray):
    """Try shrinking the quad inwards to skip frames and coordinate borders."""
    big = warp(img, quad, SCORE_SIZE * 2)
    m_inv = cv2.getPerspectiveTransform(
        np.float32([[0, 0], [SCORE_SIZE * 2, 0], [SCORE_SIZE * 2, SCORE_SIZE * 2], [0, SCORE_SIZE * 2]]),
        np.float32(quad))
    n = SCORE_SIZE * 2
    best = (checker_score(cv2.resize(big, (SCORE_SIZE, SCORE_SIZE), interpolation=cv2.INTER_AREA)), 0)
    for inset in range(4, n // 8, 4):
        crop = big[inset:n - inset, inset:n - inset]
        s = checker_score(cv2.resize(crop, (SCORE_SIZE, SCORE_SIZE), interpolation=cv2.INTER_AREA))
        if s > best[0] * 1.05:
            best = (s, inset)
    score, inset = best
    if inset:
        pts = np.float32([[[inset, inset], [n - inset, inset], [n - inset, n - inset], [inset, n - inset]]])
        quad = cv2.perspectiveTransform(pts, m_inv)[0]
    return score, np.float32(quad)


def _within(quad: np.ndarray, w: int, h: int, margin: float = 0.03) -> bool:
    """All four corners inside the image (give or take `margin` of its size)."""
    q = np.asarray(quad, np.float64)
    return bool(q[:, 0].min() >= -w * margin and q[:, 0].max() <= w * (1 + margin)
                and q[:, 1].min() >= -h * margin and q[:, 1].max() <= h * (1 + margin))


def find_board(img: np.ndarray, min_score: float = MIN_SCORE) -> Optional[BoardDetection]:
    """Return the most board-like region of `img`, or None."""
    if img is None or img.size == 0:
        return None
    h, w = img.shape[:2]
    quads = [q for q in _candidate_quads(img) if _shape_ok(q)]
    quads.extend(q for q in _grid_candidates(img) if _shape_ok(q))
    quads.append(np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]]))  # already cropped?

    # Cheap pre-score, then refine only the most promising outlines.
    scored = []
    for q in quads:
        s = checker_score(warp(img, q, SCORE_SIZE))
        scored.append((s, q))
    scored.sort(key=lambda t: -t[0])
    refined = [_refine(img, q) for s, q in scored[:12] if s > min_score * 0.3]
    if not refined:
        return None
    best_score = max(s for s, _ in refined)
    if best_score < min_score:
        return None
    # Among near-best candidates prefer the largest (a sub-block of squares can also look checkered).
    good = [(s, q) for s, q in refined if s >= best_score * 0.75]
    # ...but not one that runs off the photo when the best-scoring outline is inside it: with
    # the far rows hidden behind standing pieces, the grid can also fit shifted a row or two
    # towards the camera, and that larger outline would win (and then look cut off). When the
    # best outline itself runs off the photo, the board really is cut off.
    top = max(refined, key=lambda t: t[0])[1]
    if _within(top, w, h):
        good = [(s, q) for s, q in good if _within(q, w, h)]
    score, quad = max(good, key=lambda t: cv2.contourArea(t[1]))
    quad = _polish(img, quad)
    return BoardDetection(quad=quad, warped=warp(img, quad, WARP_SIZE), score=score)
