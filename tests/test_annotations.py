import json

from ttvision.annotations import load_ball, load_events


def test_absent_ball_and_numeric_order(tmp_path):
    (tmp_path / "ball_markup.json").write_text(json.dumps({"100": {"x": 5, "y": 6}, "99": {"x": -1, "y": -1}}))
    (tmp_path / "events_markup.json").write_text(json.dumps({"100": "bounce", "99": "net"}))
    assert list(load_ball(tmp_path).items()) == [(99, None), (100, (5, 6))]
    assert list(load_events(tmp_path).items()) == [(99, "net"), (100, "bounce")]
