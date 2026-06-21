"""Camera source abstraction.

One interface, three backends:
- picamera2 on a Raspberry Pi (apt package python3-picamera2, never a pip dep).
- cv2.VideoCapture on a webcam for dev machines.
- cv2.VideoCapture on a video file for repeatable offline runs.

picamera2 is imported lazily so the package installs and runs on a dev machine
that does not have it. When source is auto we prefer picamera2 if it imports,
otherwise we fall back to the webcam.
"""

from __future__ import annotations

from typing import Optional

import cv2
import numpy as np

from .config import CameraConfig


class CameraSource:
    """Base class. Subclasses implement read and release."""

    def read(self) -> tuple[bool, Optional[np.ndarray]]:
        """Return (ok, frame). frame is BGR or grayscale. ok is False at stream end."""
        raise NotImplementedError

    def release(self) -> None:
        """Free the underlying device or file handle."""
        raise NotImplementedError

    def __enter__(self) -> "CameraSource":
        return self

    def __exit__(self, *exc) -> None:
        self.release()


class PiCamera2Source(CameraSource):
    """Raspberry Pi camera via picamera2. Configured for short, low noise frames."""

    def __init__(self, cfg: CameraConfig):
        from picamera2 import Picamera2  # imported lazily, Pi only

        self.cam = Picamera2()
        video_cfg = self.cam.create_video_configuration(
            main={"size": (cfg.width, cfg.height), "format": "RGB888"}
        )
        self.cam.configure(video_cfg)
        self.cam.start()

    def read(self) -> tuple[bool, Optional[np.ndarray]]:
        frame = self.cam.capture_array()
        if frame is None:
            return False, None
        # picamera2 returns RGB, convert to BGR for consistency with cv2.
        return True, cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

    def release(self) -> None:
        try:
            self.cam.stop()
        finally:
            self.cam.close()


class VideoCaptureSource(CameraSource):
    """Webcam (integer index) or video file (path) via cv2.VideoCapture."""

    def __init__(self, target, cfg: CameraConfig, is_file: bool):
        self.cap = cv2.VideoCapture(target)
        if not self.cap.isOpened():
            kind = "video file" if is_file else "webcam"
            raise RuntimeError(f"Could not open {kind}: {target}")
        if not is_file:
            # Request resolution and fps. Webcams may ignore unsupported values.
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg.width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg.height)
            self.cap.set(cv2.CAP_PROP_FPS, cfg.fps)

    def read(self) -> tuple[bool, Optional[np.ndarray]]:
        ok, frame = self.cap.read()
        if not ok:
            return False, None
        return True, frame

    def release(self) -> None:
        self.cap.release()


def _picamera2_available() -> bool:
    try:
        import picamera2  # noqa: F401
        return True
    except Exception:
        return False


def create_camera(cfg: CameraConfig) -> CameraSource:
    """Build a CameraSource from config, honoring source and falling back sensibly."""
    source = cfg.source

    if source == "auto":
        source = "picamera2" if _picamera2_available() else "webcam"

    if source == "picamera2":
        if not _picamera2_available():
            raise RuntimeError(
                "camera.source is picamera2 but picamera2 is not importable. "
                "Install python3-picamera2 via apt on the Pi, or use webcam/video."
            )
        return PiCamera2Source(cfg)

    if source == "video":
        if not cfg.video_path:
            raise RuntimeError("camera.source is video but camera.video_path is empty")
        return VideoCaptureSource(cfg.video_path, cfg, is_file=True)

    if source == "webcam":
        return VideoCaptureSource(cfg.device, cfg, is_file=False)

    raise RuntimeError(f"Unknown camera source: {cfg.source}")
