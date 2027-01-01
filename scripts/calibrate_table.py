"""Click the table corners and net posts for one video.

    python scripts/calibrate_table.py data/raw/test_2.mp4

Saves calibration/<video>.json and preview images in outputs/<video>/.

Mouse: click to place the next point, or drag a placed point to move it.
Keys:  arrows or W/A/S/D  move the last point by 1 pixel
       U undo   R restart   Enter save   Esc or Q quit without saving
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ttvision.table import POINT_NAMES, CalibrationError, TableCalibration, draw_overlay, top_down  # noqa: E402

PROMPTS = {
    "near_left": "NEAR LEFT corner (outer edge of the white line)",
    "near_right": "NEAR RIGHT corner",
    "far_right": "FAR RIGHT corner",
    "far_left": "FAR LEFT corner",
    "net_top_near": "NET TOP at the NEAR post (top end of the net closest to you)",
    "net_top_far": "NET TOP at the FAR post",
}
WINDOW = "Table calibration"
GRAB_PX = 10  # on-screen distance for grabbing a placed point
ARROWS = {2424832: (-1, 0), 2490368: (0, -1), 2555904: (1, 0), 2621440: (0, 1),   # Windows
          65361: (-1, 0), 65362: (0, -1), 65363: (1, 0), 65364: (0, 1)}           # Linux
LETTERS = {"a": (-1, 0), "w": (0, -1), "d": (1, 0), "s": (0, 1)}


class Picker:
    """Click state, in full-resolution pixels. Holds no window code so it can be tested."""

    def __init__(self, width: int, height: int, scale: float):
        self.width, self.height, self.scale = width, height, scale
        self.points: list[tuple[float, float]] = []
        self.cursor = (width / 2, height / 2)
        self.active = -1
        self.dragging = False

    def _clamp(self, x: float, y: float) -> tuple[float, float]:
        return min(max(x, 0.0), self.width - 1.0), min(max(y, 0.0), self.height - 1.0)

    def mouse(self, event: int, sx: int, sy: int, flags: int = 0, param=None) -> None:
        pos = self._clamp((sx + 0.5) / self.scale - 0.5, (sy + 0.5) / self.scale - 0.5)
        self.cursor = pos
        if event == cv2.EVENT_LBUTTONDOWN:
            near = [i for i, p in enumerate(self.points)
                    if np.hypot(p[0] - pos[0], p[1] - pos[1]) * self.scale <= GRAB_PX]
            if near:
                self.active, self.dragging = near[-1], True
            elif len(self.points) < len(POINT_NAMES):
                self.points.append(pos)
                self.active, self.dragging = len(self.points) - 1, True
        elif event == cv2.EVENT_MOUSEMOVE and self.dragging:
            self.points[self.active] = pos
        elif event == cv2.EVENT_LBUTTONUP:
            self.dragging = False

    def nudge(self, dx: int, dy: int) -> None:
        if self.points:
            x, y = self.points[self.active]
            self.points[self.active] = self.cursor = self._clamp(x + dx, y + dy)

    def undo(self) -> None:
        if self.points:
            self.points.pop()
        self.active, self.dragging = len(self.points) - 1, False

    def reset(self) -> None:
        self.points.clear()
        self.active, self.dragging = -1, False

    @property
    def done(self) -> bool:
        return len(self.points) == len(POINT_NAMES)

    def named(self) -> dict[str, tuple[float, float]]:
        return dict(zip(POINT_NAMES, self.points))


def read_frame(video: Path, index: int) -> np.ndarray:
    cap = cv2.VideoCapture(str(video))
    try:
        if not cap.isOpened():
            raise SystemExit(f"Cannot open {video}")
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not 0 <= index < count:
            raise SystemExit(f"Frame {index} is outside 0 to {count - 1}")
        cap.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, image = cap.read()
        if not ok:
            raise SystemExit(f"Cannot read frame {index} of {video}")
        return image
    finally:
        cap.release()


def render(image: np.ndarray, small: np.ndarray, picker: Picker, message: str) -> np.ndarray:
    view = small.copy()
    for i, (x, y) in enumerate(picker.points):
        p = int(round(x * picker.scale)), int(round(y * picker.scale))
        cv2.drawMarker(view, p, (0, 255, 255) if i == picker.active else (0, 255, 0), cv2.MARKER_CROSS, 16, 1)
        cv2.putText(view, str(i + 1), (p[0] + 8, p[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    # Magnifier: 41x41 source pixels at 6x, in the corner away from the cursor.
    half, zoom = 20, 6
    cx, cy = (int(round(v)) for v in picker.cursor)
    padded = cv2.copyMakeBorder(image[max(cy - half, 0):cy + half + 1, max(cx - half, 0):cx + half + 1],
                                max(half - cy, 0), max(cy + half + 1 - picker.height, 0),
                                max(half - cx, 0), max(cx + half + 1 - picker.width, 0), cv2.BORDER_CONSTANT)
    lens = cv2.resize(padded, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_NEAREST)
    mid = half * zoom + zoom // 2
    cv2.line(lens, (mid, 0), (mid, lens.shape[0]), (0, 255, 255), 1)
    cv2.line(lens, (0, mid), (lens.shape[1], mid), (0, 255, 255), 1)
    s = lens.shape[0]
    x0 = 0 if cx > picker.width / 2 else view.shape[1] - s
    view[36:36 + s, x0:x0 + s] = lens
    cv2.rectangle(view, (0, 0), (view.shape[1], 36), (0, 0, 0), -1)
    cv2.putText(view, message, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return view


def pick(image: np.ndarray, make, max_width: int = 1280) -> TableCalibration | None:
    """Run the window. `make` turns named points into a calibration or raises CalibrationError."""
    h, w = image.shape[:2]
    scale = min(1.0, max_width / w)
    small = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    picker = Picker(w, h, scale)
    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(WINDOW, picker.mouse)
    try:
        while True:
            cal, backdrop = None, small
            if picker.done:
                try:
                    cal = make(picker.named())
                    message = "Check the lines. Drag or nudge to fix. Enter = save, U = undo, Esc = quit"
                    backdrop = cv2.resize(draw_overlay(image, cal), (small.shape[1], small.shape[0]), interpolation=cv2.INTER_AREA)
                except CalibrationError as e:
                    message = f"Problem: {e}. Drag to fix, or U to undo"
            else:
                i = len(picker.points)
                message = f"{i + 1}/{len(POINT_NAMES)}  Click {PROMPTS[POINT_NAMES[i]]}"
            cv2.imshow(WINDOW, render(image, backdrop, picker, message))
            key = cv2.waitKeyEx(20)
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                return None
            if key == -1:
                continue
            letter = chr(key).lower() if 0 <= key < 128 else ""
            if key in ARROWS or letter in LETTERS:
                picker.nudge(*(ARROWS.get(key) or LETTERS[letter]))
            elif letter == "u":
                picker.undo()
            elif letter == "r":
                picker.reset()
            elif key in (10, 13) and cal is not None:
                return cal
            elif key == 27 or letter == "q":
                return None
    finally:
        cv2.destroyAllWindows()


def write_previews(image: np.ndarray, cal: TableCalibration, folder: Path) -> list[Path]:
    folder.mkdir(parents=True, exist_ok=True)
    files = [folder / "table_overlay.png", folder / "table_top_down.png"]
    for path, picture in zip(files, (draw_overlay(image, cal), top_down(image, cal))):
        if not cv2.imwrite(str(path), picture):
            raise OSError(f"could not write {path}")
    return files


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("video", type=Path)
    p.add_argument("--frame", type=int, default=0, help="frame to click on (default: 0)")
    p.add_argument("--out", type=Path, help="calibration file (default: calibration/<video>.json)")
    p.add_argument("--force", action="store_true", help="replace an existing calibration")
    a = p.parse_args()
    out = a.out or ROOT / "calibration" / f"{a.video.stem}.json"
    if out.exists() and not a.force:
        p.error(f"{out} already exists; use --force to replace it")
    image = read_frame(a.video, a.frame)
    size = (image.shape[1], image.shape[0])
    cal = pick(image, lambda pts: TableCalibration(a.video.name, a.frame, size, pts))
    if cal is None:
        print("Cancelled, nothing saved.")
        return 1
    cal.save(out)
    print(f"Saved {out}")
    for f in write_previews(image, cal, ROOT / "outputs" / a.video.stem):
        print(f"Preview {f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
