"""Generate synthetic test fixtures: a white X on a grey background.

This module is also the single source of truth for the reference X contour used
by the detector (cv2.matchShapes). Building the X programmatically means there is
no binary asset dependency, and the reference matches exactly what we render.

Run as a script to write a batch of PNG fixtures plus a labels.json with ground
truth centers, used by tests/test_detector.py.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass, asdict
from pathlib import Path

import cv2
import numpy as np


@dataclass
class Fixture:
    """One rendered scene and its ground truth label."""
    filename: str
    width: int
    height: int
    center_x: float
    center_y: float
    rotation_deg: float
    scale_px: int       # nominal X bounding box size in pixels
    has_glare: bool


def make_x_polygon(size: float, arm_width_frac: float = 0.34) -> np.ndarray:
    """Return the outline of an X as an (N, 2) float array centered at the origin.

    The X is built as a plus sign rotated by 45 degrees. A plus outline has 12
    vertices, which gives the rotated X its four deep notches (convexity defects)
    and four pointed arms. size is the full width of the bounding box before
    rotation, arm_width_frac is the bar thickness as a fraction of size.
    """
    half = size / 2.0
    w = (size * arm_width_frac) / 2.0   # half thickness of each bar
    # Plus sign outline, clockwise, centered at origin.
    plus = np.array(
        [
            [-w, -half], [w, -half], [w, -w], [half, -w],
            [half, w], [w, w], [w, half], [-w, half],
            [-w, w], [-half, w], [-half, -w], [-w, -w],
        ],
        dtype=np.float64,
    )
    # Rotate by 45 degrees to turn the plus into an X.
    theta = math.radians(45.0)
    rot = np.array([[math.cos(theta), -math.sin(theta)],
                    [math.sin(theta), math.cos(theta)]])
    return plus @ rot.T


def reference_x_contour(size: int = 200) -> np.ndarray:
    """Return a canonical X contour as a cv2 contour array of shape (N, 1, 2) int32.

    Hu moments (and therefore cv2.matchShapes) are translation, scale, and
    rotation invariant, so this single upright reference matches X shapes at any
    orientation and scale in the scene.
    """
    pts = make_x_polygon(size)
    pts = pts + size  # shift fully into positive coordinates
    return pts.reshape(-1, 1, 2).astype(np.int32)


def render_x(
    width: int,
    height: int,
    center: tuple[float, float],
    scale_px: int,
    rotation_deg: float,
    bg_gray: int = 110,
    fg_gray: int = 245,
    glare: bool = False,
    noise_sigma: float = 6.0,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Render a single grayscale scene with a white X on a grey background."""
    if rng is None:
        rng = np.random.default_rng()
    img = np.full((height, width), bg_gray, dtype=np.uint8)

    poly = make_x_polygon(scale_px)
    theta = math.radians(rotation_deg)
    rot = np.array([[math.cos(theta), -math.sin(theta)],
                    [math.sin(theta), math.cos(theta)]])
    poly = poly @ rot.T
    poly = poly + np.array(center)
    cv2.fillPoly(img, [poly.astype(np.int32)], int(fg_gray))

    if glare:
        # A bright blown out spot, as an IR LED or sun reflection would appear.
        gx = int(center[0] + rng.uniform(-scale_px * 0.3, scale_px * 0.3))
        gy = int(center[1] + rng.uniform(-scale_px * 0.3, scale_px * 0.3))
        radius = int(scale_px * rng.uniform(0.08, 0.16))
        cv2.circle(img, (gx, gy), max(radius, 2), 255, -1)
        img = cv2.GaussianBlur(img, (0, 0), sigmaX=scale_px * 0.03 + 1)

    if noise_sigma > 0:
        noise = rng.normal(0.0, noise_sigma, img.shape)
        img = np.clip(img.astype(np.float64) + noise, 0, 255).astype(np.uint8)

    return img


def generate(out_dir: Path, count: int, width: int, height: int, seed: int) -> list[Fixture]:
    """Render count fixtures into out_dir and write labels.json. Returns the labels."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    fixtures: list[Fixture] = []

    for i in range(count):
        scale_px = int(rng.uniform(min(width, height) * 0.18, min(width, height) * 0.5))
        margin = scale_px * 0.75
        cx = float(rng.uniform(margin, width - margin))
        cy = float(rng.uniform(margin, height - margin))
        rotation = float(rng.uniform(0.0, 90.0))   # X has 90 deg rotational symmetry
        has_glare = bool(rng.random() < 0.4)

        img = render_x(
            width, height, (cx, cy), scale_px, rotation,
            glare=has_glare, rng=rng,
        )
        filename = f"x_{i:03d}.png"
        cv2.imwrite(str(out_dir / filename), img)
        fixtures.append(
            Fixture(filename, width, height, cx, cy, rotation, scale_px, has_glare)
        )

    # A few negative fixtures: circle, square, line. These must NOT be detected as X.
    negatives = [
        ("neg_circle.png", lambda im, c, s: cv2.circle(im, c, s // 2, 245, -1)),
        ("neg_square.png", lambda im, c, s: cv2.rectangle(
            im, (c[0] - s // 2, c[1] - s // 2), (c[0] + s // 2, c[1] + s // 2), 245, -1)),
        ("neg_line.png", lambda im, c, s: cv2.line(
            im, (c[0] - s // 2, c[1]), (c[0] + s // 2, c[1]), 245, max(s // 12, 3))),
    ]
    for name, draw in negatives:
        img = np.full((height, width), 110, dtype=np.uint8)
        draw(img, (width // 2, height // 2), int(min(width, height) * 0.4))
        noise = rng.normal(0.0, 6.0, img.shape)
        img = np.clip(img.astype(np.float64) + noise, 0, 255).astype(np.uint8)
        cv2.imwrite(str(out_dir / name), img)

    with (out_dir / "labels.json").open("w", encoding="utf-8") as handle:
        json.dump(
            {"fixtures": [asdict(f) for f in fixtures],
             "negatives": [n[0] for n in negatives]},
            handle,
            indent=2,
        )
    return fixtures


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic X beacon fixtures.")
    parser.add_argument("--out", default="tests/fixtures", help="output directory")
    parser.add_argument("--count", type=int, default=12, help="number of X fixtures")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    fixtures = generate(Path(args.out), args.count, args.width, args.height, args.seed)
    print(f"Wrote {len(fixtures)} X fixtures and 3 negatives to {args.out}")


if __name__ == "__main__":
    main()
