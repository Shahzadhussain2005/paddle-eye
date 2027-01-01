"""Readers for the OpenTTGames markup files."""
from __future__ import annotations

import json
from pathlib import Path


def load_ball(folder: Path) -> dict[int, tuple[int, int] | None]:
    """Frame to ball centre in full-resolution pixels; None where labelled absent."""
    raw = json.loads((Path(folder) / "ball_markup.json").read_text(encoding="utf-8"))
    return {int(f): None if p["x"] < 0 or p["y"] < 0 else (p["x"], p["y"])
            for f, p in sorted(raw.items(), key=lambda kv: int(kv[0]))}


def load_events(folder: Path) -> dict[int, str]:
    """Frame to "bounce", "net" or "empty_event"."""
    raw = json.loads((Path(folder) / "events_markup.json").read_text(encoding="utf-8"))
    return {int(f): e for f, e in sorted(raw.items(), key=lambda kv: int(kv[0]))}
