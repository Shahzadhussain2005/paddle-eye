"""Check a saved calibration against evidence that was not clicked.

    python scripts/check_calibration.py data/raw/test_2.mp4

1. Centre line: distance in pixels between the predicted and the painted line.
2. Labelled bounces (if annotations exist): how many land on the table. The ball
   centre is 2 cm above the surface at a bounce, so positions shift slightly.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.calibrate_table import read_frame, write_previews  # noqa: E402
from ttvision.annotations import load_ball, load_events  # noqa: E402
from ttvision.table import LENGTH, NET_X, WIDTH, TableCalibration  # noqa: E402


def centre_line_offsets(image: np.ndarray, cal: TableCalibration, reach: int = 10, contrast: float = 15) -> np.ndarray:
    """Signed vertical pixel offsets, painted minus predicted, where the line is visible."""
    xs = np.linspace(0.1, LENGTH - 0.1, 120)
    xs = xs[abs(xs - NET_X) > 0.15]  # the net hides the line
    offsets = []
    for x, y in cal.to_image(np.c_[xs, np.full(len(xs), WIDTH / 2)]):
        col, row = int(round(x)), int(round(y))
        if not (1 <= col < image.shape[1] - 1 and reach <= row < image.shape[0] - reach):
            continue
        strip = image[row - reach:row + reach + 1, col - 1:col + 2, 1].mean(axis=1)
        strip = np.clip(strip - np.median(strip) - contrast, 0, None)  # green: bright on white, dark on blue
        if strip.sum() > 0:
            offsets.append(row - reach + (strip * np.arange(len(strip))).sum() / strip.sum() - y)
    return np.array(offsets)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("video", type=Path)
    p.add_argument("--calibration", type=Path)
    p.add_argument("--annotations", type=Path)
    p.add_argument("--previews", type=Path, help="also write preview images to this folder")
    a = p.parse_args()
    cal = TableCalibration.load(a.calibration or ROOT / "calibration" / f"{a.video.stem}.json")
    image = read_frame(a.video, cal.frame)
    if (image.shape[1], image.shape[0]) != tuple(cal.image_size):
        p.error(f"calibration is for {cal.image_size}, video is {image.shape[1]}x{image.shape[0]}")
    print(f"Calibration source: {cal.source}")
    off = centre_line_offsets(image, cal)
    if len(off) < 20:
        print(f"Centre line: only {len(off)} usable samples, no result")
    else:
        print(f"Centre line: median |offset| {np.median(abs(off)):.2f} px, 95th percentile "
              f"{np.percentile(abs(off), 95):.2f} px, mean {off.mean():+.2f} px ({len(off)} samples)")
    folder = a.annotations or ROOT / "data" / "annotations" / a.video.stem
    if folder.exists():
        ball = load_ball(folder)
        hits = [(f, ball[f]) for f, e in load_events(folder).items() if e == "bounce" and ball.get(f)]
        if hits:
            xy = cal.to_table([pos for _, pos in hits])
            inside = ((xy >= 0) & (xy <= [LENGTH, WIDTH])).all(axis=1)
            print(f"Labelled bounces on the table: {inside.sum()} of {len(hits)}")
            for (f, _), (x, y), ok in zip(hits, xy, inside):
                print(f"  frame {f:5d}  x {x:5.2f} m  y {y:5.2f} m{'' if ok else '  OUTSIDE'}")
    if a.previews:
        write_previews(image, cal, a.previews)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
