"""Tests for the preprocessing pipeline."""

from __future__ import annotations

import cv2
import numpy as np

from xdetect.config import PreprocessConfig
from xdetect.preprocess import preprocess, to_gray


def test_to_gray_accepts_bgr_and_gray():
    bgr = np.zeros((10, 10, 3), dtype=np.uint8)
    gray = np.zeros((10, 10), dtype=np.uint8)
    assert to_gray(bgr).ndim == 2
    assert to_gray(gray).ndim == 2


def test_preprocess_returns_binary_mask():
    img = np.full((480, 640), 110, dtype=np.uint8)
    cv2.rectangle(img, (300, 220), (340, 260), 245, -1)
    mask = preprocess(img, PreprocessConfig())
    assert mask.dtype == np.uint8
    assert set(np.unique(mask)).issubset({0, 255})


def test_otsu_isolates_bright_object():
    img = np.full((480, 640), 110, dtype=np.uint8)
    cv2.circle(img, (320, 240), 40, 245, -1)
    mask = preprocess(img, PreprocessConfig(use_otsu=True))
    # The bright disk should survive as foreground, the grey background should not.
    assert mask[240, 320] == 255
    assert mask[10, 10] == 0


def test_fixed_threshold_override():
    img = np.full((480, 640), 110, dtype=np.uint8)
    cv2.circle(img, (320, 240), 40, 245, -1)
    cfg = PreprocessConfig(use_otsu=False, fixed_thresh=200)
    mask = preprocess(img, cfg)
    assert mask[240, 320] == 255
    assert mask[10, 10] == 0


def test_morphology_removes_speckle():
    img = np.full((480, 640), 110, dtype=np.uint8)
    cv2.circle(img, (320, 240), 40, 245, -1)
    img[5, 5] = 255  # a single bright speckle pixel
    cfg = PreprocessConfig(morph_ksize=3, morph_iterations=1)
    mask = preprocess(img, cfg)
    assert mask[5, 5] == 0
