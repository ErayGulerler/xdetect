Build a Python project called `xdetect` in this repo: a Raspberry Pi computer-vision
system that detects a white X-shaped IR beacon on a grey background from a drone camera
and outputs its position relative to image center for precision landing on a charge station.

ENVIRONMENT
- You are running in WSL2 Ubuntu (Linux). Use Linux paths and shell. Python 3.12, manage
  with uv and a pyproject.toml. Create and use a local .venv.
- The deployment target is Raspberry Pi OS (also Linux), but all dev and tests run here on
  WSL2 against synthetic data and a webcam/video fallback.

CONSTRAINTS
- Target: Raspberry Pi 4/5, NoIR camera, IR bandpass-filtered scene. Must also run on this
  dev machine via webcam or video file. 20-30 FPS at 640x480 on Pi is the target.
- Classical OpenCV only, no deep learning.
- picamera2 is apt-only on Pi, NOT a pip dependency. Use `try: import picamera2` with a
  cv2.VideoCapture fallback. Dev deps (opencv-python, numpy, pyyaml, pymavlink, pytest)
  are pip-installable and go in pyproject.
- No em dashes in any file (README, docstrings, markdown). Use commas and periods.

REPO STRUCTURE
xdetect/
  pyproject.toml
  config.yaml                 # resolution, thresholds, morph kernel, match tolerance, output mode
  log.md                      # running build journal (see DOCUMENTATION)
  lessons.md                  # fixes and gotchas log (see DOCUMENTATION)
  src/xdetect/
    camera.py                 # CameraSource abstraction: picamera2 | cv2 webcam | video file
    preprocess.py             # grayscale, blur, threshold (Otsu + fixed override), morphology
    detector.py               # contours, X classification (matchShapes + convexity defects), centroid, area, confidence
    pose.py                   # normalized-pixel-offset (default path) plus optional solvePnP metric pose when camera calibration and beacon size are available; area-based distance proxy
    output.py                 # emit results: stdout JSON | serial | MAVLink LANDING_TARGET via pymavlink
    overlay.py                # debug draw: contours, centroid, offset vector, FPS, confidence
    config.py                 # load + validate config.yaml into a dataclass
  scripts/
    run.py                    # main loop: capture -> preprocess -> detect -> pose -> output -> overlay
    tune.py                   # trackbar GUI to tune all thresholds live against video/webcam
    gen_synthetic.py          # render white X on grey: random scale, rotation, glare, IR-like noise -> test fixtures
    calibrate_camera.py       # chessboard intrinsics calibration, saves camera_matrix.npy + dist_coeffs.npy
  tests/
    test_preprocess.py
    test_detector.py          # run on synthetic fixtures: assert detection, centroid accuracy under rotation/scale
    test_pose.py

DETECTOR REQUIREMENTS
- X classification must be rotation- and scale-invariant.
- Combine cv2.matchShapes (Hu moments vs a generated reference X contour) AND convexity
  defect count (an X has 4 deep notches) so it rejects circles, squares, lines, blobs.
- Build the reference X contour programmatically in gen_synthetic so there is no binary asset dependency.
- Return a dataclass: detected(bool), center_px(x,y), offset_norm(dx,dy in [-1,1]), area, confidence.

DOCUMENTATION (maintain throughout, do not leave to the end)
- log.md: chronological build journal. Each stage, append a dated entry: what was built, key
  design decisions, current test status. Concise and factual.
- lessons.md: fix and gotcha log. For every bug, install problem, API quirk, or wrong
  assumption, add an entry: symptom, root cause, fix applied, how to avoid next time.

GIT WORKFLOW
- You are on branch `develop`. Do all work here.
- Append to .gitignore: .venv/, __pycache__/, generated synthetic fixture output,
  *.npy calibration files, and *.mp4 / *.avi test videos.
- Commit after each stage with a clear message that references the matching issue number.
- Do NOT push and do NOT open a pull request. I will review commits, push develop, and open
  the PR into main myself.

BUILD ORDER WITH COMMITS (update log.md every stage, lessons.md on every fix)
1. Scaffold (pyproject, config, structure, .gitignore additions, empty log.md + lessons.md)
   + synthetic generator. Commit: "feat: scaffold project and synthetic generator (#1)"
2. preprocess + detector, proven against synthetic fixtures with passing pytest.
   Commit: "feat: preprocessing and X detector with passing tests (#2)"
3. Camera abstraction + run.py main loop.
   Commit: "feat: camera source abstraction and run loop (#3)"
4. overlay + tune.py.
   Commit: "feat: debug overlay and live tuner (#4)"
5. pose.py (angular-offset default, optional solvePnP metric pose when calibrated) + output.py (stdout, then serial, then MAVLink).
   Commit: "feat: pose estimation and output backends (#5)"
6. README (hardware notes: NoIR + IR bandpass matched to LED wavelength, short exposure,
   manual gain; WSL dev vs Pi install; tuning workflow; LANDING_TARGET wiring for
   ArduPilot/PX4). Commit: "docs: readme and hardware notes (#6)"

Run the test suite and confirm detection works on synthetic data before finishing.
