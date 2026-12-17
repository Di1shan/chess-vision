"""Keep only the best training photos of the physical board.

Scores every labelled photo (arrangements, archived arrangements, game photos):
  - in view: the whole board, near pieces included, inside the photo
  - detail: pixels per square
  - sharpness: how crisp the straightened board is (variance of the Laplacian)
  - agreement: how many of its 64 squares a reader trained on the OTHER photos reads as
    labelled (empty / white / black). Low agreement means a wrong label (an arrangement set
    up differently from the plan) or a photo too poor to learn from.
Photos that fail are taken out of the label files into rejected-<time>.jsonl beside them
(the photos stay on disk), so nothing is lost and they can be put back.

  .venv/bin/python scripts/curate_training.py            # report only
  .venv/bin/python scripts/curate_training.py --apply    # take the poor ones out
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from chess_vision import training as tr  # noqa: E402
from chess_vision.photo import PHYSICAL_EDGE, board_square_pixels, cut_off_edge, decode_photo  # noqa: E402
from chess_vision.screen.board_model import COLOURS, SquareModel, colour_of  # noqa: E402
from chess_vision.screen.vision_classifier import VisionClassifier, board_path, board_view  # noqa: E402

FOLDER = ROOT / "calibration" / "training"
MIN_AGREEMENT = 60     # of 64 squares read as labelled by a reader that never saw the photo
MIN_SQUARE_PX = 18
SHARPNESS_FLOOR = 0.45  # of the median sharpness


def entries():
    """(label file, line index, example with its photo path from FOLDER)."""
    files = sorted(FOLDER.glob("archive-*/labels.jsonl")) + [FOLDER / "labels.jsonl", FOLDER / "games.jsonl"]
    for f in files:
        if not f.exists():
            continue
        base = "" if f.parent == FOLDER else f.parent.name + "/"
        for i, line in enumerate(f.read_text().splitlines()):
            if line.strip():
                e = json.loads(line)
                yield f, i, {**e, "photo": base + e["photo"]}


def sharpness(view: np.ndarray) -> float:
    grey = cv2.cvtColor(view, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(grey, cv2.CV_64F).var())


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--apply", action="store_true", help="take the poor photos out of the label files")
    args = p.parse_args()
    session = tr.TrainingSession.load(FOLDER)
    reader = VisionClassifier.load(board_path(ROOT / "calibration" / "glasses.npz"))
    rows = list(entries())
    feats, truths, info = [], [], []
    for f, i, e in rows:
        img = decode_photo((FOLDER / e["photo"]).read_bytes())
        quad = np.float32(e["quad"])
        plain, mirrored, view = tr._square_features(session, e, decode_photo, reader)
        feats.append((plain, mirrored))
        truths.append(tr.square_labels(e["fen"], e["white_at_bottom"]))
        info.append({"photo": e["photo"], "px": board_square_pixels(quad),
                     "cut": bool(cut_off_edge(quad, img.shape, PHYSICAL_EDGE)), "sharp": sharpness(view)})
    # Agreement: each photo read by a colour model trained on all the others (leave one out
    # is slow with many photos, so 8 folds).
    n = len(rows)
    order = np.random.default_rng(0).permutation(n)
    for k in range(8):
        held = set(order[k::8].tolist())
        learn = [i for i in range(n) if i not in held]
        x = np.array([fe[j] for i in learn for fe in feats[i] for j in range(64)])
        y = [colour_of(truths[i][j]) for i in learn for _ in feats[i] for j in range(64)]
        model = SquareModel.fit(x, y, classes=COLOURS)
        for i in held:
            probs = model.probabilities(feats[i][0])
            got = [model.classes[c] for c in probs.argmax(1)]
            info[i]["agree"] = sum(1 for j in range(64) if got[j] == colour_of(truths[i][j]))
    median_sharp = float(np.median([r["sharp"] for r in info]))
    keep, drop = [], []
    for (f, i, e), r in zip(rows, info):
        why = []
        if r["cut"]:
            why.append("board cut off")
        if r["px"] < MIN_SQUARE_PX:
            why.append(f"small ({r['px']:.0f} px/square)")
        if r["sharp"] < SHARPNESS_FLOOR * median_sharp:
            why.append(f"blurry ({r['sharp'] / median_sharp:.2f} of median)")
        if r["agree"] < MIN_AGREEMENT:
            why.append(f"label doubtful ({r['agree']}/64 agree)")
        (drop if why else keep).append((f, i, r, why))
        print(f"{'DROP' if why else 'keep'}  {r['photo']:<55} {r['px']:5.0f} px  sharp {r['sharp'] / median_sharp:4.2f}  "
              f"agree {r['agree']:2d}/64  {'; '.join(why)}")
    print(f"\nKeep {len(keep)}, drop {len(drop)} of {n}")
    if args.apply and drop:
        stamp = time.strftime("%Y%m%d-%H%M%S")
        for f in {d[0] for d in drop}:
            lines = f.read_text().splitlines()
            gone = {i for g, i, _, _ in drop if g == f}
            rejected = [json.loads(lines[i]) | {"rejected": why} for g, i, _, why in drop if g == f]
            (f.parent / f"rejected-{stamp}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rejected))
            f.write_text("".join(l + "\n" for k, l in enumerate(lines) if k not in gone))
        print(f"Taken out: listed in rejected-{stamp}.jsonl beside each label file (photos kept).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
