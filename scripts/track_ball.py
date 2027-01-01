"""Run a pretrained ball detector over a video.

    python scripts/track_ball.py data/raw/test_2.mp4
    python scripts/track_ball.py data/raw/test_2.mp4 --model wasb_tennis --labelled-only

Saves raw candidates and the linked track to outputs/<video>/ball_<model>.json.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ttvision import ball_model as bm  # noqa: E402
from ttvision.annotations import load_ball  # noqa: E402
from ttvision.ball_track import link  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("video", type=Path)
    p.add_argument("--model", choices=bm.MODELS, default="blurball")
    p.add_argument("--threshold", type=float, default=0.5, help="heatmap threshold (default: the authors' 0.5)")
    p.add_argument("--provider", default="auto", help="ONNX Runtime provider, e.g. CPUExecutionProvider")
    p.add_argument("--labelled-only", action="store_true", help="only process frame triplets that contain labels")
    a = p.parse_args()

    wanted = None
    if a.labelled_only:
        wanted = {f // bm.FRAMES for f in load_ball(ROOT / "data" / "annotations" / a.video.stem)}
    cap = cv2.VideoCapture(str(a.video))
    if not cap.isOpened():
        p.error(f"cannot open {a.video}")
    size = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps, total = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    net = bm.session(a.model, a.provider)
    print(f"{a.model} on {net.get_providers()[0]}, {total} frames", flush=True)

    candidates: dict[int, list] = {}
    start = shown = time.time()
    frame = 0
    while True:
        use = wanted is None or frame // bm.FRAMES in wanted
        batch = []
        for _ in range(bm.FRAMES):  # read in order: exact frame numbers on any codec
            if not cap.grab():
                break
            if use:
                ok, image = cap.retrieve()
                if not ok:
                    raise OSError(f"cannot decode frame {frame + len(batch)}")
                batch.append(bm.preprocess(image))
            else:
                batch.append(None)
        if not batch:
            break
        real = len(batch)
        if use:
            batch += [batch[-1]] * (bm.FRAMES - real)  # pad the last triplet
            maps = net.run(None, {"frames": np.concatenate(batch)[None]})[0][0]
            for i in range(real):
                candidates[frame + i] = bm.blobs(maps[i], size, a.threshold)
        frame += real
        if time.time() - shown > 15:
            shown = time.time()
            print(f"{frame}/{total} frames, {shown - start:.0f} s", flush=True)
    cap.release()
    if frame != total:
        print(f"Warning: the file reports {total} frames but {frame} were read", file=sys.stderr)

    track = link(candidates)
    out = ROOT / "outputs" / a.video.stem / f"ball_{a.model}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "video": a.video.name, "model": a.model, "threshold": a.threshold, "fps": fps, "image_size": size,
        "track": {f: None if b is None else [round(v, 2) for v in b] for f, b in track.items()},
        "candidates": {f: [[round(v, 2) for v in c] for c in cs] for f, cs in candidates.items()},
    }), encoding="utf-8")
    found = sum(b is not None for b in track.values())
    print(f"{found} of {len(track)} processed frames have a ball. {time.time() - start:.0f} s. Saved {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
