import cv2
import numpy as np
import pytest

from scripts import calibrate_table as ui
from ttvision.table import POINT_NAMES, TableCalibration

PTS = [(356, 634), (1484, 659), (1341, 537), (556, 519), (903, 600), (948, 478)]
DOWN, MOVE, UP = cv2.EVENT_LBUTTONDOWN, cv2.EVENT_MOUSEMOVE, cv2.EVENT_LBUTTONUP


def click(p, x, y):
    p.mouse(DOWN, x, y)
    p.mouse(UP, x, y)


def test_clicks_scale_to_full_resolution():
    p = ui.Picker(1920, 1080, 0.5)
    click(p, 100, 200)
    assert p.points == [(200.5, 400.5)]


def test_drag_nudge_undo_and_limits():
    p = ui.Picker(1920, 1080, 1.0)
    click(p, 100, 100)
    click(p, 300, 300)
    p.mouse(DOWN, 103, 100)          # grabs point 1 instead of adding a third
    p.mouse(MOVE, 120, 130)
    p.mouse(UP, 120, 130)
    p.mouse(MOVE, 500, 500)          # released, must not follow
    assert p.points == [(120, 130), (300, 300)]
    p.nudge(-1, 1)
    assert p.points[0] == (119, 131)
    p.undo()
    assert p.points == [(119, 131)] and p.active == 0
    for i in range(10):
        click(p, 400 + 50 * i, 700)
    assert len(p.points) == len(POINT_NAMES)


@pytest.mark.parametrize("cursor", [(0, 0), (1919, 1079), (960, 540)])
def test_magnifier_works_at_image_borders(cursor):
    image = np.zeros((1080, 1920, 3), np.uint8)
    p = ui.Picker(1920, 1080, 1.0)
    p.cursor = cursor
    assert ui.render(image, image, p, "x").shape == image.shape


def fake_window(monkeypatch, steps):
    """Replace the window with a script of mouse clicks (x, y) and key codes."""
    state, todo = {}, list(steps)

    def wait(_):
        if not todo:
            raise AssertionError("window never closed")
        s = todo.pop(0)
        if isinstance(s, tuple):
            state["cb"](DOWN, *s, 0, None)
            state["cb"](UP, *s, 0, None)
            return -1
        return s

    monkeypatch.setattr(cv2, "namedWindow", lambda *a: None)
    monkeypatch.setattr(cv2, "setMouseCallback", lambda _, cb: state.update(cb=cb))
    monkeypatch.setattr(cv2, "imshow", lambda *a: None)
    monkeypatch.setattr(cv2, "getWindowProperty", lambda *a: 1.0)
    monkeypatch.setattr(cv2, "destroyAllWindows", lambda: None)
    monkeypatch.setattr(cv2, "waitKeyEx", wait)


def run(image):
    return ui.pick(image, lambda pts: TableCalibration("v", 0, (1920, 1080), pts), max_width=1920)


def test_full_session_saves_only_when_complete(monkeypatch):
    image = np.zeros((1080, 1920, 3), np.uint8)
    fake_window(monkeypatch, PTS[:3] + [13] + PTS[3:] + [2555904, -1, 13])  # early Enter ignored, then nudge right
    cal = run(image)
    assert cal.points["near_left"] == PTS[0] and cal.points["net_top_far"] == (949, 478)


def test_bad_points_cannot_be_saved_and_quit_returns_none(monkeypatch):
    image = np.zeros((1080, 1920, 3), np.uint8)
    fake_window(monkeypatch, [PTS[1], PTS[0]] + PTS[2:] + [13, 27])
    assert run(image) is None
