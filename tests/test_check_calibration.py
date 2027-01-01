import cv2
import numpy as np

from scripts.check_calibration import centre_line_offsets
from tests.test_calibrate_ui import PTS
from ttvision.table import LENGTH, POINT_NAMES, WIDTH, TableCalibration


def test_measures_a_known_shift():
    cal = TableCalibration("v", 0, (1920, 1080), dict(zip(POINT_NAMES, PTS)))
    for shift in (0, 4):
        image = np.zeros((1080, 1920, 3), np.uint8)
        a, b = cal.to_image([(0, WIDTH / 2), (LENGTH, WIDTH / 2)]) + [0, shift]
        cv2.line(image, *(tuple(int(round(v * 16)) for v in p) for p in (a, b)), (255, 255, 255), 2, cv2.LINE_AA, 4)
        off = centre_line_offsets(image, cal)
        assert len(off) > 80 and abs(np.median(off) - shift) < 0.5
    assert len(centre_line_offsets(np.zeros((1080, 1920, 3), np.uint8), cal)) == 0
