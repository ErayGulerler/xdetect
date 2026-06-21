"""Debug overlay drawing and a thin highgui wrapper.

draw() is pure image drawing with no GUI dependency, so it can be unit tested and
used to write annotated frames to disk. show/wait_quit/destroy wrap cv2 highgui
for interactive use and only matter when a display is available.
"""

from __future__ import annotations

from typing import Optional

import cv2
import numpy as np

_GREEN = (0, 220, 0)
_RED = (0, 0, 255)
_YELLOW = (0, 220, 220)
_WHITE = (255, 255, 255)


def _as_bgr(frame: np.ndarray) -> np.ndarray:
    if frame.ndim == 2:
        return cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    if frame.shape[2] == 4:
        return cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
    return frame.copy()


def draw(frame, detection, fps: float = 0.0, pose=None, mask=None) -> np.ndarray:
    """Return a BGR copy of frame annotated with detection state.

    Draws the image center crosshair, and when detected, the beacon contour (from
    mask if provided), centroid, the offset vector from center to beacon, plus a
    text panel with offset, area, confidence, FPS, and pose if available.
    """
    vis = _as_bgr(frame)
    h, w = vis.shape[:2]
    cx_img, cy_img = w // 2, h // 2

    # Image center crosshair.
    cv2.drawMarker(vis, (cx_img, cy_img), _WHITE, cv2.MARKER_CROSS, 20, 1)

    if mask is not None and detection.detected:
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            biggest = max(contours, key=cv2.contourArea)
            cv2.drawContours(vis, [biggest], -1, _GREEN, 2)

    if detection.detected:
        cx, cy = int(round(detection.center_px[0])), int(round(detection.center_px[1]))
        cv2.circle(vis, (cx, cy), 6, _RED, -1)
        # Offset vector from image center to the beacon centroid.
        cv2.arrowedLine(vis, (cx_img, cy_img), (cx, cy), _YELLOW, 2, tipLength=0.2)

    lines = []
    status = "DETECTED" if detection.detected else "searching"
    lines.append(f"{status}  conf {detection.confidence:.2f}")
    if detection.detected:
        dx, dy = detection.offset_norm
        lines.append(f"offset ({dx:+.2f}, {dy:+.2f})  area {int(detection.area)}")
    if pose is not None:
        lines.append(_pose_line(pose))
    lines.append(f"FPS {fps:4.1f}")

    _draw_panel(vis, lines)
    return vis


def _pose_line(pose) -> str:
    """Format a pose object for the overlay, tolerant of which fields are set."""
    dist = getattr(pose, "distance_m", None)
    tvec = getattr(pose, "tvec", None)
    if tvec is not None:
        x, y, z = (float(v) for v in np.ravel(tvec)[:3])
        return f"pose x{x:+.2f} y{y:+.2f} z{z:+.2f} m"
    if dist is not None:
        return f"distance ~{dist:.2f} m"
    return "pose n/a"


def _draw_panel(vis, lines) -> None:
    """Draw a semi transparent text panel in the top left corner."""
    pad = 6
    line_h = 20
    width = 320
    height = pad * 2 + line_h * len(lines)
    overlay = vis.copy()
    cv2.rectangle(overlay, (0, 0), (width, height), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.45, vis, 0.55, 0, vis)
    y = pad + 14
    for text in lines:
        cv2.putText(vis, text, (pad, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, _WHITE, 1,
                    cv2.LINE_AA)
        y += line_h


def show(window: str, img: np.ndarray) -> None:
    cv2.imshow(window, img)


def wait_quit(delay_ms: int = 1) -> bool:
    """Pump the GUI event loop. Return True if the user pressed q or Esc."""
    key = cv2.waitKey(delay_ms) & 0xFF
    return key in (ord("q"), 27)


def destroy() -> None:
    cv2.destroyAllWindows()
