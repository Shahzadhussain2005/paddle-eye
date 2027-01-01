"""Table geometry and the image-to-table homography.

Table coordinates are metres on the playing surface, seen from the camera:
x runs left to right along the length (0 to 2.74), y runs from the near side
line to the far one (0 to 1.525). Corners are the outer edges of the white lines.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

LENGTH = 2.74
WIDTH = 1.525
NET_X = LENGTH / 2
NET_HEIGHT = 0.1525
NET_OVERHANG = 0.1525  # the net extends this far past each side line

CORNERS = ("near_left", "near_right", "far_right", "far_left")
NET_TOPS = ("net_top_near", "net_top_far")
POINT_NAMES = CORNERS + NET_TOPS
CORNERS_M = np.array([[0, 0], [LENGTH, 0], [LENGTH, WIDTH], [0, WIDTH]], dtype=np.float64)


class CalibrationError(ValueError):
    """The marked points cannot be a table seen from the side."""


@dataclass(frozen=True)
class TableCalibration:
    video: str
    frame: int
    image_size: tuple[int, int]  # width, height
    points: dict[str, tuple[float, float]]
    source: str = "manual"

    def __post_init__(self) -> None:
        if missing := [n for n in POINT_NAMES if n not in self.points]:
            raise CalibrationError(f"missing points: {', '.join(missing)}")
        corners = np.array([self.points[n] for n in CORNERS], dtype=np.float64)
        if not np.isfinite([self.points[n] for n in POINT_NAMES]).all():
            raise CalibrationError("points must be finite numbers")
        nl, nr, fr, fl = corners
        if not (nl[0] < nr[0] and fl[0] < fr[0]):
            raise CalibrationError("left and right corners are swapped")
        if not (fl[1] < nl[1] and fr[1] < nr[1]):
            raise CalibrationError("near and far corners are swapped (near is lower in the image)")
        if not cv2.isContourConvex(corners.astype(np.float32).reshape(-1, 1, 2)):
            raise CalibrationError("corners do not form a convex quadrilateral")
        h = cv2.getPerspectiveTransform(corners.astype(np.float32), CORNERS_M.astype(np.float32))
        object.__setattr__(self, "homography", h)
        for name, y in zip(NET_TOPS, (-NET_OVERHANG, WIDTH + NET_OVERHANG)):
            base = self.to_image([(NET_X, y)])[0]
            top = np.array(self.points[name])
            rise = base[1] - top[1]
            if rise <= 0 or abs(top[0] - base[0]) > rise:
                raise CalibrationError(f"{name} is not above the net line implied by the corners")

    def to_table(self, points) -> np.ndarray:
        """Image pixels to table metres. Only valid for points on the table surface."""
        return _transform(points, self.homography)

    def to_image(self, points) -> np.ndarray:
        """Table metres to image pixels."""
        return _transform(points, np.linalg.inv(self.homography))

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({
            "version": 1,
            "video": self.video,
            "frame": self.frame,
            "image_size": list(self.image_size),
            "source": self.source,
            "points": {n: [round(float(v), 2) for v in self.points[n]] for n in POINT_NAMES},
            "homography_image_to_table": self.homography.tolist(),
        }, indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "TableCalibration":
        # The homography is recomputed, so hand-edited points always take effect.
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(d["video"], int(d["frame"]), tuple(d["image_size"]),
                   {k: tuple(v) for k, v in d["points"].items()}, d.get("source", "manual"))


def _transform(points, h: np.ndarray) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(pts, h).reshape(-1, 2)


def draw_overlay(image: np.ndarray, cal: TableCalibration) -> np.ndarray:
    """Draw the table outline, centre line and net implied by the calibration."""
    out = image.copy()

    def line(a, b, colour):
        p, q = (tuple(int(round(v * 16)) for v in pt) for pt in (a, b))
        cv2.line(out, p, q, colour, 2, cv2.LINE_AA, shift=4)

    corners = cal.to_image(CORNERS_M)
    for i in range(4):
        line(corners[i], corners[(i + 1) % 4], (0, 255, 255))
    line(*cal.to_image([(0, WIDTH / 2), (LENGTH, WIDTH / 2)]), (0, 165, 255))
    base = cal.to_image([(NET_X, -NET_OVERHANG), (NET_X, WIDTH + NET_OVERHANG)])
    tops = [cal.points[n] for n in NET_TOPS]
    for a, b in ((base[0], base[1]), (tops[0], tops[1]), (base[0], tops[0]), (base[1], tops[1])):
        line(a, b, (255, 0, 255))
    return out


def top_down(image: np.ndarray, cal: TableCalibration, px_per_m: int = 300, margin_m: float = 0.15) -> np.ndarray:
    """Rectified view of the playing surface, near side at the bottom."""
    w = int(round((LENGTH + 2 * margin_m) * px_per_m))
    h = int(round((WIDTH + 2 * margin_m) * px_per_m))
    to_px = np.array([[px_per_m, 0, margin_m * px_per_m],
                      [0, -px_per_m, (WIDTH + margin_m) * px_per_m],
                      [0, 0, 1]], dtype=np.float64)
    return cv2.warpPerspective(image, to_px @ cal.homography, (w, h))
