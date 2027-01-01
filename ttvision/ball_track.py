"""Turn per-frame ball candidates into one track, and score it against labels."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

Point = tuple[float, float]


def link(candidates: dict[int, list[tuple[float, float, float]]], max_jump: float = 300.0) -> dict[int, Point | None]:
    """Best-scoring candidate per frame, within max_jump pixels of the previous frame's ball.

    Same rule as the WASB and BlurBall online tracker: no gap filling, and after a
    frame without a ball any candidate is accepted again.
    """
    track: dict[int, Point | None] = {}
    for f in sorted(candidates):
        options = candidates[f]
        last = track.get(f - 1)
        if last is not None:
            options = [c for c in options if np.hypot(c[0] - last[0], c[1] - last[1]) < max_jump]
        best = max(options, key=lambda c: c[2], default=None)
        track[f] = None if best is None else (best[0], best[1])
    return track


@dataclass(frozen=True)
class Score:
    hits: int       # ball labelled, prediction within tolerance
    wrong: int      # ball labelled, prediction too far away
    missed: int     # ball labelled, no prediction
    phantom: int    # labelled absent, but predicted
    absent_ok: int  # labelled absent, and no prediction
    errors: tuple[float, ...]  # pixel distance wherever both exist

    @property
    def precision(self) -> float:
        return _ratio(self.hits, self.hits + self.wrong + self.phantom)

    @property
    def recall(self) -> float:
        """Hits over all labelled balls, so a prediction in the wrong place also costs recall."""
        return _ratio(self.hits, self.hits + self.wrong + self.missed)


def _ratio(a: int, b: int) -> float:
    return a / b if b else float("nan")


def evaluate(track: dict[int, Point | None], labels: dict[int, Point | None], tolerance: float) -> Score:
    if unprocessed := [f for f in labels if f not in track]:
        raise ValueError(f"{len(unprocessed)} labelled frames were never processed, e.g. {unprocessed[0]}")
    hits = wrong = missed = phantom = absent_ok = 0
    errors = []
    for f, truth in labels.items():
        guess = track[f]
        if truth is None:
            phantom += guess is not None
            absent_ok += guess is None
        elif guess is None:
            missed += 1
        else:
            d = float(np.hypot(guess[0] - truth[0], guess[1] - truth[1]))
            errors.append(d)
            hits += d <= tolerance
            wrong += d > tolerance
    return Score(hits, wrong, missed, phantom, absent_ok, tuple(errors))
