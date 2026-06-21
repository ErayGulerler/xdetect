"""Preprocessing: grayscale, blur, threshold, and morphology.

Turns a raw camera frame into a clean binary mask where the white X is
foreground (255) and everything else is background (0). On an IR bandpass
filtered scene the beacon is by far the brightest object, so a simple bright
threshold isolates it well. Otsu adapts automatically; a fixed threshold is
available for scenes where Otsu is fooled by large bright regions.
"""

from __future__ import annotations

import cv2
import numpy as np

from .config import PreprocessConfig


def to_gray(frame: np.ndarray) -> np.ndarray:
    """Return a single channel uint8 image. Accepts BGR, BGRA, or gray input."""
    if frame.ndim == 2:
        return frame
    if frame.shape[2] == 4:
        return cv2.cvtColor(frame, cv2.COLOR_BGRA2GRAY)
    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)


def preprocess(frame: np.ndarray, cfg: PreprocessConfig) -> np.ndarray:
    """Return a binary mask (uint8, 0 or 255) isolating the bright beacon.

    Steps: grayscale, Gaussian blur to suppress sensor noise, threshold (Otsu by
    default or a fixed cutoff), then morphological open followed by close to drop
    speckle and fill small holes in the X strokes.
    """
    gray = to_gray(frame)

    k = cfg.blur_ksize
    if k >= 3:
        gray = cv2.GaussianBlur(gray, (k, k), 0)

    if cfg.use_otsu:
        _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    else:
        _, mask = cv2.threshold(gray, cfg.fixed_thresh, 255, cv2.THRESH_BINARY)

    if cfg.morph_ksize >= 1 and cfg.morph_iterations >= 1:
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (cfg.morph_ksize, cfg.morph_ksize)
        )
        mask = cv2.morphologyEx(
            mask, cv2.MORPH_OPEN, kernel, iterations=cfg.morph_iterations
        )
        mask = cv2.morphologyEx(
            mask, cv2.MORPH_CLOSE, kernel, iterations=cfg.morph_iterations
        )

    return mask
