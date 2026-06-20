# Build journal

Chronological record of each build stage: what was built, key design decisions,
and current test status.

## 2026-06-20 Stage 1: Scaffold and synthetic generator (#1)

Built:
- pyproject.toml managed by uv, Python 3.12. Dev deps numpy, opencv-python,
  pyyaml, pymavlink, pytest. picamera2 deliberately excluded, it is apt only on Pi.
- config.yaml with camera, preprocess, detector, pose, and output sections.
- src/xdetect/config.py loads config.yaml into validated dataclasses, ignores
  unknown keys, and falls back to defaults when the file is absent.
- scripts/gen_synthetic.py renders a white X on a grey background with random
  scale, rotation, optional glare, and IR-like Gaussian noise. It also exposes
  reference_x_contour, the single programmatic source for the detector reference,
  so there is no binary asset dependency. Writes PNG fixtures plus labels.json
  with ground truth centers, and three negatives (circle, square, line).
- .gitignore extended for .venv, fixtures output, npy calibration files, and test videos.

Design decisions:
- The X is built as a plus sign outline rotated 45 degrees. This guarantees four
  deep notches (convexity defects) and four pointed arms, which the detector relies on.
- Fixtures use a fixed seed so detector tests are reproducible.

Test status: no tests yet, that is Stage 2. Generator verified by rendering a batch.

## 2026-06-20 Stage 2: Preprocessing and X detector (#2)

Built:
- src/xdetect/preprocess.py: grayscale, Gaussian blur, threshold (Otsu default
  with a fixed override), then morphological open and close. Returns a 0/255 mask.
- src/xdetect/detector.py: finds external contours and classifies each with two
  rotation and scale invariant cues, cv2.matchShapes against the programmatic
  reference X plus a deep convexity defect count. A candidate must pass both.
  Returns a Detection dataclass (detected, center_px, offset_norm in [-1,1],
  area, confidence). Picks the highest confidence candidate.
- tests/conftest.py regenerates fixtures with a fixed seed each session.
- tests/test_preprocess.py and tests/test_detector.py.

Design decisions:
- Defect depth threshold scales with sqrt(area) so the four X notches are
  detected at any beacon size. This is what rejects circles and squares, which
  can slip under the matchShapes tolerance but have zero deep defects.
- Confidence is shape_score (distance vs tolerance) times defect_score
  (saturating at 4 defects), so a clean centered X scores near 1.0.

Test status: 13 passed. All 12 X fixtures detected across random rotation and
scale, centroids within tolerance, all three negatives rejected.

## 2026-06-20 Stage 3: Camera abstraction and run loop (#3)

Built:
- src/xdetect/camera.py: CameraSource base with three backends. PiCamera2Source
  (lazy import, Pi only), VideoCaptureSource for webcam index or video file. A
  create_camera factory honors camera.source and auto prefers picamera2 when
  importable, otherwise the webcam. Context manager releases the device.
- scripts/run.py: capture, preprocess, detect, then print per frame JSON. Pose,
  output sinks, and the overlay are imported optionally so the loop runs now and
  later stages just plug in. Flags for source, video, device, max-frames, show,
  and quiet. Tracks a rolling FPS.

Design decisions:
- picamera2 import is deferred to the moment a Pi source is created, so dev
  machines without it still import and run the whole package.

Test status: 13 passed (unchanged). Smoke tested run.py against a synthetic 30
frame clip, 30 of 30 frames detected at 0.977 mean confidence.

## 2026-06-20 Stage 4: Debug overlay and live tuner (#4)

Built:
- src/xdetect/overlay.py: draw() annotates a frame with the image center
  crosshair, the beacon contour (from the mask), centroid, the offset vector,
  and a text panel with offset, area, confidence, FPS, and pose. draw() is pure
  drawing with no GUI dependency. show, wait_quit, and destroy wrap cv2 highgui.
- scripts/tune.py: trackbar window over the real preprocess and detect pipeline
  on a webcam or video. Sliders cover blur, Otsu toggle, fixed threshold, morph
  size and iterations, min area, match tolerance, min defects, and defect depth.
  Press s to save back to config.yaml, r to rewind a video, q to quit. The
  slider to config mapping is in pure helpers so it is testable without a GUI.
- config.py gained save_config to write a validated Config back to YAML.
- run.py now passes the mask to overlay.draw so the contour is drawn.

Test status: 13 passed (unchanged). Smoke tested overlay.draw on a fixture, the
tuner slider round trip, and save_config round trip headlessly.
