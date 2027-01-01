import math

import numpy as np
import pytest

from ttvision.ball_model import HEIGHT, WIDTH, blobs, preprocess
from ttvision.ball_track import evaluate, link


def test_link_prefers_score_but_rejects_jumps():
    c = {0: [(100, 100, 5)], 1: [(900, 900, 50), (110, 100, 3)], 2: [], 3: [(900, 900, 50)]}
    assert link(c) == {0: (100, 100), 1: (110, 100), 2: None, 3: (900, 900)}


def test_evaluate_counts_every_case():
    labels = {0: (10, 10), 1: (10, 10), 2: (10, 10), 3: None, 4: None}
    track = {0: (13, 14), 1: (60, 10), 2: None, 3: (5, 5), 4: None, 99: (1, 1)}
    s = evaluate(track, labels, 5)
    assert (s.hits, s.wrong, s.missed, s.phantom, s.absent_ok) == (1, 1, 1, 1, 1)
    assert s.precision == pytest.approx(1 / 3) and s.recall == pytest.approx(1 / 3)
    assert s.errors == (5.0, 50.0)


def test_evaluate_refuses_unprocessed_frames_and_has_no_fake_score():
    with pytest.raises(ValueError, match="never processed"):
        evaluate({}, {0: (1, 1)}, 5)
    assert math.isnan(evaluate({0: None}, {0: None}, 5).precision)


@pytest.mark.parametrize("size", [(1920, 1080), (1280, 720), (1440, 1080)])
def test_position_survives_preprocess_and_blobs(size):
    w, h = size
    image = np.zeros((h, w, 3), np.uint8)
    x, y = int(w * 0.7), int(h * 0.3)
    image[y - 12:y + 13, x - 12:x + 13] = 255
    small = preprocess(image)
    assert small.shape == (3, HEIGHT, WIDTH)
    bright = (small[0] - small[0].min()) / np.ptp(small[0])
    (found,) = blobs(bright, size)
    assert abs(found[0] - x) < 2 and abs(found[1] - y) < 2


def test_blobs_sorted_and_empty():
    hm = np.zeros((HEIGHT, WIDTH), np.float32)
    assert blobs(hm, (1920, 1080)) == []
    hm[10:12, 10:12] = 0.9
    hm[100:105, 100:105] = 0.9
    assert [round(b[2], 1) for b in blobs(hm, (1920, 1080))] == [22.5, 3.6]
