"""Detect the X beacon in a binary mask.

Classification combines two rotation and scale invariant cues so the detector
accepts an X but rejects circles, squares, lines, and blobs:

1. cv2.matchShapes against a programmatic reference X (Hu moments). Low distance
   means the silhouette matches an X. This alone is fooled by some convex blobs.
2. Convexity defect count. An X has four deep notches between its arms. Circles
   and squares have none, a thick line has none. Requiring several deep defects
   rejects the convex shapes that pass matchShapes.

A candidate must satisfy both to be reported.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .config import DetectorConfig

# The reference X is built programmatically in the synthetic generator, so there
# is no binary asset dependency and the reference matches what we render. When a
# script is run directly its own folder, not the repo root, is on sys.path, so we
# add the repo root as a fallback to keep this import working in every entry mode.
try:
    from scripts.gen_synthetic import reference_x_contour
except ModuleNotFoundError:  # pragma: no cover - exercised via direct script runs
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from scripts.gen_synthetic import reference_x_contour


@dataclass
class Detection:
    """Result of one detection pass."""
    detected: bool
    center_px: tuple[float, float]      # centroid in pixels, (x, y)
    offset_norm: tuple[float, float]    # offset from image center, each in [-1, 1]
    area: float                         # contour area in pixels
    confidence: float                   # 0..1, higher is a stronger X match


# A failed detection, reused so callers always get a Detection.
NO_DETECTION = Detection(False, (0.0, 0.0), (0.0, 0.0), 0.0, 0.0)


def count_deep_defects(contour: np.ndarray, area: float, depth_frac: float) -> int:
    """Count convexity defects deeper than depth_frac * sqrt(area).

    Scaling the depth threshold by sqrt(area) keeps the test scale invariant: the
    notches of a large X and a small X are flagged equally.
    """
    if len(contour) < 4:
        return 0
    hull = cv2.convexHull(contour, returnPoints=False)
    if hull is None or len(hull) < 3:
        return 0
    defects = cv2.convexityDefects(contour, hull)
    if defects is None:
        return 0
    min_depth = depth_frac * float(np.sqrt(max(area, 1.0)))
    # defects[:, 0, 3] is fixed point distance, units are 1/256 pixel.
    depths = defects[:, 0, 3] / 256.0
    return int(np.count_nonzero(depths > min_depth))


class Detector:
    """Stateful detector holding the reference contour and tuning config."""

    def __init__(self, cfg: DetectorConfig):
        self.cfg = cfg
        self.reference = reference_x_contour(200)

    def _confidence(self, match_dist: float, defects: int) -> float:
        """Map match distance and defect count to a 0..1 confidence."""
        tol = self.cfg.match_tolerance
        # 1.0 when match is perfect, 0.0 at the tolerance boundary.
        shape_score = max(0.0, 1.0 - match_dist / tol)
        # Saturates at 4 defects, the number a clean X has.
        defect_score = min(defects, 4) / 4.0
        return float(shape_score * defect_score)

    def detect(self, mask: np.ndarray, frame_shape: tuple[int, int]) -> Detection:
        """Find the best X candidate in mask. frame_shape is (height, width)."""
        height, width = frame_shape[:2]
        contours, _ = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        best: Detection = NO_DETECTION
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < self.cfg.min_area or area > self.cfg.max_area:
                continue

            match_dist = cv2.matchShapes(
                contour, self.reference, cv2.CONTOURS_MATCH_I1, 0.0
            )
            if match_dist > self.cfg.match_tolerance:
                continue

            defects = count_deep_defects(contour, area, self.cfg.defect_depth_frac)
            if defects < self.cfg.min_defects:
                continue

            moments = cv2.moments(contour)
            if moments["m00"] == 0:
                continue
            cx = moments["m10"] / moments["m00"]
            cy = moments["m01"] / moments["m00"]

            confidence = self._confidence(match_dist, defects)
            if confidence <= best.confidence and best.detected:
                continue

            dx = (cx - width / 2.0) / (width / 2.0)
            dy = (cy - height / 2.0) / (height / 2.0)
            best = Detection(
                detected=True,
                center_px=(cx, cy),
                offset_norm=(float(np.clip(dx, -1.0, 1.0)),
                             float(np.clip(dy, -1.0, 1.0))),
                area=float(area),
                confidence=confidence,
            )

        return best
