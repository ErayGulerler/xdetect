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
