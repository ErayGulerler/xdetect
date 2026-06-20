"""Main detection loop: capture, preprocess, detect, then report.

This is the runtime entry point on both the Pi and dev machines. Pose estimation,
output backends, and the debug overlay are layered in by later stages and are
imported optionally so the loop runs even before they exist.

Examples:
  python scripts/run.py                          # use config.yaml
  python scripts/run.py --source webcam
  python scripts/run.py --source video --video clip.avi --max-frames 100
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict

from xdetect.camera import create_camera
from xdetect.config import load_config
from xdetect.detector import Detector
from xdetect.preprocess import preprocess

# Optional modules added in later stages. Import defensively so Stage 3 runs alone.
try:
    from xdetect.pose import estimate_pose  # noqa: F401
except Exception:  # pragma: no cover - present from Stage 5 on
    estimate_pose = None

try:
    from xdetect.output import make_sink  # noqa: F401
except Exception:  # pragma: no cover - present from Stage 5 on
    make_sink = None

try:
    from xdetect import overlay as overlay_mod  # noqa: F401
except Exception:  # pragma: no cover - present from Stage 4 on
    overlay_mod = None


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Run the X beacon detector.")
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--source", choices=["auto", "picamera2", "webcam", "video"],
                   help="override camera.source")
    p.add_argument("--video", help="path to a video file, sets source to video")
    p.add_argument("--device", type=int, help="override webcam index")
    p.add_argument("--max-frames", type=int, default=0,
                   help="stop after N frames, 0 means run until the stream ends")
    p.add_argument("--show", action="store_true",
                   help="show the debug overlay window (needs a display)")
    p.add_argument("--quiet", action="store_true", help="do not print per frame JSON")
    return p.parse_args(argv)


def apply_overrides(cfg, args):
    if args.video:
        cfg.camera.source = "video"
        cfg.camera.video_path = args.video
    elif args.source:
        cfg.camera.source = args.source
    if args.device is not None:
        cfg.camera.device = args.device
    return cfg


def main(argv=None) -> int:
    args = parse_args(argv)
    cfg = apply_overrides(load_config(args.config), args)

    detector = Detector(cfg.detector)

    sink = None
    if make_sink is not None:
        sink = make_sink(cfg.output)

    show = args.show and overlay_mod is not None
    if args.show and overlay_mod is None:
        print("overlay module not available yet, ignoring --show", file=sys.stderr)

    total = 0          # all frames processed, used for --max-frames
    fps_frames = 0     # frames since the last fps sample
    t0 = time.time()
    fps = 0.0

    with create_camera(cfg.camera) as cam:
        while True:
            ok, frame = cam.read()
            if not ok:
                break

            mask = preprocess(frame, cfg.preprocess)
            detection = detector.detect(mask, frame.shape)

            pose = None
            if estimate_pose is not None:
                pose = estimate_pose(detection, frame.shape, cfg.pose)

            if sink is not None:
                sink.emit(detection, pose)
            elif not args.quiet:
                record = asdict(detection)
                if pose is not None:
                    record["pose"] = asdict(pose)
                print(json.dumps(record))

            total += 1
            fps_frames += 1
            elapsed = time.time() - t0
            if elapsed >= 1.0:
                fps = fps_frames / elapsed
                fps_frames = 0
                t0 = time.time()

            if show:
                vis = overlay_mod.draw(frame, detection, fps=fps, pose=pose, mask=mask)
                overlay_mod.show("xdetect", vis)
                if overlay_mod.wait_quit():
                    break

            if args.max_frames and total >= args.max_frames:
                break

    if sink is not None:
        sink.close()
    if show:
        overlay_mod.destroy()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
