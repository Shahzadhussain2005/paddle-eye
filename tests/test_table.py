import numpy as np
import pytest

from ttvision.table import (CORNERS_M, LENGTH, NET_HEIGHT, NET_OVERHANG, NET_TOPS, NET_X, POINT_NAMES, WIDTH,
                            CalibrationError, TableCalibration, draw_overlay, top_down)


def camera(xyz):
    """Synthetic pinhole camera: 4 m in front of the table, 1.2 m above it, tilted down."""
    p = np.asarray(xyz, float) - [LENGTH / 2 - 0.2, -4.0, 1.2]
    t = np.radians(12)
    right, depth = p[:, 0], p[:, 1] * np.cos(t) - p[:, 2] * np.sin(t)
    down = -(p[:, 1] * np.sin(t) + p[:, 2] * np.cos(t))
    return np.stack([960 + 1500 * right / depth, 540 + 1500 * down / depth], 1)


@pytest.fixture
def points():
    world = [(*c, 0) for c in CORNERS_M] + [(NET_X, -NET_OVERHANG, NET_HEIGHT), (NET_X, WIDTH + NET_OVERHANG, NET_HEIGHT)]
    return dict(zip(POINT_NAMES, map(tuple, camera(world))))


def make(points):
    return TableCalibration("v.mp4", 0, (1920, 1080), points)


def test_recovers_points_not_used_in_the_fit(points):
    rng = np.random.default_rng(0)
    xy = rng.uniform([0, 0], [LENGTH, WIDTH], (200, 2))
    image = camera(np.c_[xy, np.zeros(200)])
    cal = make(points)
    np.testing.assert_allclose(cal.to_table(image), xy, atol=1e-4)
    np.testing.assert_allclose(cal.to_image(xy), image, atol=0.05)


def test_save_and_load(points, tmp_path):
    cal = make(points)
    cal.save(tmp_path / "a" / "v.json")
    back = TableCalibration.load(tmp_path / "a" / "v.json")
    assert (back.video, back.frame, back.image_size, back.source) == ("v.mp4", 0, (1920, 1080), "manual")
    np.testing.assert_allclose(back.to_table([(900, 600)]), cal.to_table([(900, 600)]), atol=1e-3)


@pytest.mark.parametrize("a,b,text", [
    ("near_left", "near_right", "left and right"),
    ("near_left", "far_left", "near and far"),
    ("net_top_near", "net_top_far", "above the net"),
])
def test_rejects_swapped_points(points, a, b, text):
    points[a], points[b] = points[b], points[a]
    with pytest.raises(CalibrationError, match=text):
        make(points)


def test_rejects_missing_nonfinite_and_concave(points):
    with pytest.raises(CalibrationError, match="missing"):
        make({k: v for k, v in points.items() if k != "far_left"})
    with pytest.raises(CalibrationError, match="finite"):
        make(points | {"far_left": (float("nan"), 1.0)})
    nl, nr, fr = (np.array(points[n]) for n in ("near_left", "near_right", "far_right"))
    inside = nl * .4 + nr * .3 + fr * .3
    with pytest.raises(CalibrationError):
        make(points | {"far_left": tuple(inside)})


def test_drawing_keeps_input_and_orients_top_down(points):
    cal = make(points)
    image = np.zeros((1080, 1920, 3), np.uint8)
    x, y = cal.to_image([(0.3, 0.2)])[0].round().astype(int)
    image[y - 3:y + 4, x - 3:x + 4] = 255
    before = image.copy()
    assert draw_overlay(image, cal).any()
    np.testing.assert_array_equal(image, before)
    flat = top_down(image, cal)
    ys, xs = np.nonzero(flat[..., 0] > 128)
    # near-left of the table must be at the bottom-left of the picture
    assert abs(xs.mean() - (0.3 + .15) * 300) < 3 and abs(ys.mean() - (WIDTH + .15 - 0.2) * 300) < 3
