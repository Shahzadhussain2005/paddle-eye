"""Draw the ball and its trail on the video.

    python scripts/render_ball.py outputs/test_2/ball_blurball.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def draw_trail(image: np.ndarray, track: dict, frame: int, length: int) -> None:
    """Fading line through detected positions; gaps in detection stay gaps."""
    for f in range(max(frame - length, 0) + 1, frame + 1):
        a, b = track.get(f - 1), track.get(f)
        if a and b:
            age = 1 - (frame - f) / length
            cv2.line(image, *(tuple(int(round(v * 16)) for v in p) for p in (a, b)),
                     (0, int(80 + 175 * age), 255), 1 + int(round(5 * age)), cv2.LINE_AA, 4)
    if ball := track.get(frame):
        cv2.circle(image, tuple(int(round(v)) for v in ball), 16, (0, 255, 0), 2, cv2.LINE_AA)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("track", type=Path)
    p.add_argument("--trail", type=float, default=0.25, help="trail length in seconds")
    p.add_argument("--slow", type=float, default=2, help="slow-motion factor (default: 2)")
    a = p.parse_args()
    d = json.loads(a.track.read_text(encoding="utf-8"))
    track = {int(f): b for f, b in d["track"].items()}
    video = ROOT / "data" / "raw" / d["video"]
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        p.error(f"cannot open {video}")
    out = a.track.with_suffix(".mp4")
    half = d["image_size"][0] // 2, d["image_size"][1] // 2
    step = max(1, round(d["fps"] / 60))  # write at most about 60 distinct frames per second of play
    writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), d["fps"] / step / a.slow, half)
    if not writer.isOpened():
        raise OSError(f"cannot write {out}")
    frame = 0
    while cap.grab():
        if frame % step == 0:
            image = cap.retrieve()[1]
            draw_trail(image, track, frame, max(1, round(a.trail * d["fps"])))
            cv2.putText(image, f"frame {frame}" + ("" if track.get(frame) else "  no ball"), (20, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2, cv2.LINE_AA)
            writer.write(cv2.resize(image, half, interpolation=cv2.INTER_AREA))
        frame += 1
    writer.release()
    cap.release()
    print(f"Saved {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
