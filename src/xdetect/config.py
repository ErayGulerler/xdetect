"""Load and validate config.yaml into typed dataclasses."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path

import yaml


@dataclass
class CameraConfig:
    source: str = "auto"          # auto | picamera2 | webcam | video
    device: int = 0
    video_path: str = ""
    width: int = 640
    height: int = 480
    fps: int = 30


@dataclass
class PreprocessConfig:
    blur_ksize: int = 5
    use_otsu: bool = True
    fixed_thresh: int = 200
    morph_ksize: int = 3
    morph_iterations: int = 1


@dataclass
class DetectorConfig:
    min_area: int = 200
    max_area: int = 200000
    match_tolerance: float = 0.35
    min_defects: int = 3
    defect_depth_frac: float = 0.02


@dataclass
class PoseConfig:
    mode: str = "offset"          # offset | pnp
    beacon_size_m: float = 0.5
    camera_matrix_path: str = "camera_matrix.npy"
    dist_coeffs_path: str = "dist_coeffs.npy"


@dataclass
class OutputConfig:
    mode: str = "stdout"          # stdout | serial | mavlink
    serial_port: str = "/dev/ttyUSB0"
    serial_baud: int = 115200
    mavlink_url: str = "udp:127.0.0.1:14550"


@dataclass
class Config:
    camera: CameraConfig = field(default_factory=CameraConfig)
    preprocess: PreprocessConfig = field(default_factory=PreprocessConfig)
    detector: DetectorConfig = field(default_factory=DetectorConfig)
    pose: PoseConfig = field(default_factory=PoseConfig)
    output: OutputConfig = field(default_factory=OutputConfig)


_SECTIONS = {
    "camera": CameraConfig,
    "preprocess": PreprocessConfig,
    "detector": DetectorConfig,
    "pose": PoseConfig,
    "output": OutputConfig,
}


def _build_section(cls, data: dict):
    """Construct a section dataclass, ignoring unknown keys and coercing types."""
    if data is None:
        data = {}
    if not isinstance(data, dict):
        raise ValueError(f"Config section for {cls.__name__} must be a mapping")
    known = {f.name: f for f in cls.__dataclass_fields__.values()}
    kwargs = {}
    for key, value in data.items():
        if key not in known:
            # Unknown keys are ignored so old configs stay forward compatible.
            continue
        kwargs[key] = value
    return cls(**kwargs)


def _validate(cfg: Config) -> None:
    """Raise ValueError on values that would break the pipeline."""
    if cfg.preprocess.blur_ksize % 2 == 0 or cfg.preprocess.blur_ksize < 1:
        raise ValueError("preprocess.blur_ksize must be a positive odd integer")
    if cfg.preprocess.morph_ksize < 1:
        raise ValueError("preprocess.morph_ksize must be >= 1")
    if not 0 <= cfg.preprocess.fixed_thresh <= 255:
        raise ValueError("preprocess.fixed_thresh must be in 0..255")
    if cfg.detector.min_area < 0 or cfg.detector.max_area <= cfg.detector.min_area:
        raise ValueError("detector requires 0 <= min_area < max_area")
    if cfg.detector.match_tolerance <= 0:
        raise ValueError("detector.match_tolerance must be > 0")
    if cfg.pose.mode not in ("offset", "pnp"):
        raise ValueError("pose.mode must be offset or pnp")
    if cfg.output.mode not in ("stdout", "serial", "mavlink"):
        raise ValueError("output.mode must be stdout, serial, or mavlink")
    if cfg.camera.source not in ("auto", "picamera2", "webcam", "video"):
        raise ValueError("camera.source must be auto, picamera2, webcam, or video")


def load_config(path: str | Path = "config.yaml") -> Config:
    """Load config.yaml and return a validated Config. Missing file yields defaults."""
    path = Path(path)
    raw = {}
    if path.exists():
        with path.open("r", encoding="utf-8") as handle:
            raw = yaml.safe_load(handle) or {}
    if not isinstance(raw, dict):
        raise ValueError("Top level of config.yaml must be a mapping")
    sections = {name: _build_section(cls, raw.get(name)) for name, cls in _SECTIONS.items()}
    cfg = Config(**sections)
    _validate(cfg)
    return cfg


def save_config(cfg: Config, path: str | Path = "config.yaml") -> None:
    """Validate and write a Config back to YAML. Used by the live tuner."""
    _validate(cfg)
    data = {name: asdict(getattr(cfg, name)) for name in _SECTIONS}
    with Path(path).open("w", encoding="utf-8") as handle:
        handle.write("# xdetect configuration\n")
        handle.write("# Written by scripts/tune.py. Edit by hand or retune live.\n\n")
        yaml.safe_dump(data, handle, sort_keys=False, default_flow_style=False)
