"""Precision and recall of a saved ball track on the labelled frames.

    python scripts/evaluate_ball.py outputs/test_2/ball_blurball.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ttvision.annotations import load_ball  # noqa: E402
from ttvision.ball_track import evaluate  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("tracks", type=Path, nargs="+")
    p.add_argument("--tolerance", type=float, nargs="+", default=[5, 10, 20], help="pixels at full resolution")
    p.add_argument("--list-errors", action="store_true", help="list failed frames at the largest tolerance")
    a = p.parse_args()
    for path in a.tracks:
        d = json.loads(path.read_text(encoding="utf-8"))
        track = {int(f): None if b is None else tuple(b) for f, b in d["track"].items()}
        labels = load_ball(ROOT / "data" / "annotations" / Path(d["video"]).stem)
        present = sum(v is not None for v in labels.values())
        print(f"{d['model']} on {d['video']}: {present} frames with a labelled ball, {len(labels) - present} labelled absent")
        for t in a.tolerance:
            s = evaluate(track, labels, t)
            print(f"  within {t:4.0f} px: precision {s.precision:.3f}  recall {s.recall:.3f}  "
                  f"(hit {s.hits}, wrong place {s.wrong}, missed {s.missed}, phantom {s.phantom})")
        if s.errors:
            print(f"  distance to label: median {np.median(s.errors):.1f} px, 95th percentile {np.percentile(s.errors, 95):.1f} px")
        if a.list_errors:
            t = max(a.tolerance)
            for f, truth in labels.items():
                one = evaluate(track, {f: truth}, t)
                if one.wrong or one.missed or one.phantom:
                    print(f"  frame {f}: label {truth}, track {track[f]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
