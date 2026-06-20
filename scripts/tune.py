"""Live threshold tuner.

Opens a trackbar window and runs the real preprocess and detect pipeline on a
webcam or video, so you can tune every threshold against the actual scene and
see the mask and overlay update in real time. Press s to save the values back to
config.yaml, r to rewind a video, q or Esc to quit.

This is an interactive tool and needs a display. The trackbar to config mapping
is factored into pure helpers (trackbars_to_config, config_to_trackbars) so it
can be exercised without a GUI.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2

from xdetect import overlay as overlay_mod
from xdetect.camera import create_camera
from xdetect.config import load_config, save_config
from xdetect.detector import Detector
from xdetect.preprocess import preprocess

WINDOW = "xdetect tuner"

# Each trackbar: name, max value, and a scale factor to convert the integer
# slider value into the real config value (real = slider / scale).
TRACKBARS = [
    ("blur_ksize", 31, 1),
    ("use_otsu", 1, 1),
    ("fixed_thresh", 255, 1),
    ("morph_ksize", 15, 1),
    ("morph_iter", 5, 1),
    ("min_area/100", 2000, 1),       # stored as area/100 to keep the slider usable
    ("match_tol_x100", 200, 100),    # match_tolerance times 100
    ("min_defects", 8, 1),
    ("defect_depth_x1000", 200, 1000),
]


def _odd(value: int, minimum: int = 1) -> int:
    """Round up to the nearest odd integer, GaussianBlur needs an odd kernel."""
    value = max(value, minimum)
    return value if value % 2 == 1 else value + 1


def trackbars_to_config(values: dict, cfg):
    """Apply slider values onto cfg.preprocess and cfg.detector. Returns cfg."""
    cfg.preprocess.blur_ksize = _odd(values["blur_ksize"], 1)
    cfg.preprocess.use_otsu = bool(values["use_otsu"])
    cfg.preprocess.fixed_thresh = values["fixed_thresh"]
    cfg.preprocess.morph_ksize = max(values["morph_ksize"], 1)
    cfg.preprocess.morph_iterations = max(values["morph_iter"], 1)
    cfg.detector.min_area = max(values["min_area/100"], 0) * 100
    cfg.detector.match_tolerance = max(values["match_tol_x100"], 1) / 100.0
    cfg.detector.min_defects = values["min_defects"]
    cfg.detector.defect_depth_frac = max(values["defect_depth_x1000"], 1) / 1000.0
    return cfg


def config_to_trackbars(cfg) -> dict:
    """Inverse mapping, used to initialize the sliders from a loaded config."""
    return {
        "blur_ksize": cfg.preprocess.blur_ksize,
        "use_otsu": int(cfg.preprocess.use_otsu),
        "fixed_thresh": cfg.preprocess.fixed_thresh,
        "morph_ksize": cfg.preprocess.morph_ksize,
        "morph_iter": cfg.preprocess.morph_iterations,
        "min_area/100": max(cfg.detector.min_area // 100, 0),
        "match_tol_x100": int(round(cfg.detector.match_tolerance * 100)),
        "min_defects": cfg.detector.min_defects,
        "defect_depth_x1000": int(round(cfg.detector.defect_depth_frac * 1000)),
    }


def _read_trackbars() -> dict:
    return {name: cv2.getTrackbarPos(name, WINDOW) for name, _, _ in TRACKBARS}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Live tuner for xdetect thresholds.")
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--source", choices=["auto", "picamera2", "webcam", "video"])
    p.add_argument("--video")
    p.add_argument("--device", type=int)
    return p.parse_args(argv)


def main(argv=None) -> int:  # pragma: no cover - interactive GUI loop
    args = parse_args(argv)
    cfg = load_config(args.config)
    if args.video:
        cfg.camera.source = "video"
        cfg.camera.video_path = args.video
    elif args.source:
        cfg.camera.source = args.source
    if args.device is not None:
        cfg.camera.device = args.device

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    init = config_to_trackbars(cfg)
    for name, maxval, _ in TRACKBARS:
        cv2.createTrackbar(name, WINDOW, min(init.get(name, 0), maxval), maxval,
                           lambda _v: None)

    detector = Detector(cfg.detector)
    print("Tuner running. s save, r rewind, q quit.")

    with create_camera(cfg.camera) as cam:
        while True:
            ok, frame = cam.read()
            if not ok:
                # Loop a video file so tuning is continuous.
                if cfg.camera.source == "video":
                    cam.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                break

            cfg = trackbars_to_config(_read_trackbars(), cfg)
            detector.cfg = cfg.detector
            mask = preprocess(frame, cfg.preprocess)
            detection = detector.detect(mask, frame.shape)

            vis = overlay_mod.draw(frame, detection, mask=mask)
            mask_bgr = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
            cv2.imshow(WINDOW, vis)
            cv2.imshow("xdetect mask", mask_bgr)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("s"):
                save_config(cfg, args.config)
                print(f"saved thresholds to {args.config}")
            if key == ord("r") and cfg.camera.source == "video":
                cam.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    overlay_mod.destroy()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
