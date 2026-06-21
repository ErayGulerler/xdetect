"""Detector tests against synthetic fixtures.

Asserts the X is detected across random rotation and scale, that the reported
centroid is close to ground truth, and that non-X shapes are rejected.
"""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from xdetect.config import DetectorConfig, PreprocessConfig
from xdetect.detector import Detector
from xdetect.preprocess import preprocess


def _run(path, det):
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    mask = preprocess(img, PreprocessConfig())
    return det.detect(mask, img.shape)


def test_detects_all_x_fixtures(fixtures):
    det = Detector(DetectorConfig())
    for f in fixtures["fixtures"]:
        result = _run(fixtures["dir"] / f["filename"], det)
        assert result.detected, f"failed to detect {f['filename']}"


def test_centroid_accuracy_under_rotation_and_scale(fixtures):
    det = Detector(DetectorConfig())
    for f in fixtures["fixtures"]:
        result = _run(fixtures["dir"] / f["filename"], det)
        assert result.detected
        err = np.hypot(result.center_px[0] - f["center_x"],
                       result.center_px[1] - f["center_y"])
        # Centroid must be within a few percent of the X size of ground truth.
        tolerance = max(6.0, f["scale_px"] * 0.06)
        assert err <= tolerance, f"{f['filename']} centroid off by {err:.1f}px"


def test_offset_norm_in_range_and_consistent(fixtures):
    det = Detector(DetectorConfig())
    for f in fixtures["fixtures"]:
        result = _run(fixtures["dir"] / f["filename"], det)
        dx, dy = result.offset_norm
        assert -1.0 <= dx <= 1.0 and -1.0 <= dy <= 1.0
        # Sign of the offset must match which side of center the X is on.
        assert np.sign(dx) == np.sign(f["center_x"] - f["width"] / 2.0) or abs(
            f["center_x"] - f["width"] / 2.0) < 1.0


def test_confidence_is_high_for_x(fixtures):
    det = Detector(DetectorConfig())
    confidences = []
    for f in fixtures["fixtures"]:
        result = _run(fixtures["dir"] / f["filename"], det)
        confidences.append(result.confidence)
    assert min(confidences) > 0.3
    assert np.mean(confidences) > 0.6


@pytest.mark.parametrize("name", ["neg_circle.png", "neg_square.png", "neg_line.png"])
def test_rejects_non_x_shapes(fixtures, name):
    det = Detector(DetectorConfig())
    result = _run(fixtures["dir"] / name, det)
    assert not result.detected, f"{name} was wrongly detected as an X"


def test_no_detection_on_empty_scene():
    det = Detector(DetectorConfig())
    img = np.full((480, 640), 110, dtype=np.uint8)
    mask = preprocess(img, PreprocessConfig())
    result = det.detect(mask, img.shape)
    assert not result.detected
    assert result.confidence == 0.0
