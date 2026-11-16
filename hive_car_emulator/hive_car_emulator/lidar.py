"""Emulated 2D LiDAR scan (pure numpy, no ROS): a Scene and the pose of frame `laser` in, LaserScan arrays out.

Everything here is emulated. The scan copies what sllidar_ros2's sllidar_node publishes on the car
(knowledge/cache/sllidar_ros2/src/sllidar_node.cpp; the car's view_sllidar_a1_launch.py sets angle_compensate
true and inverted false):

- One revolution takes n = round(sample_rate_hz / rate_hz) samples at clockwise lidar angles
  a_j = (phase + j * 360 / n) mod 360 degrees, j = 0..n-1. In frame `laser` (x forward, y left, angles
  counter-clockwise) sample j looks along theta = pi - radians(a_j).
- Angle compensation (cpp:379-392, after the SDK's ascendScanData_ sorted the samples by angle): every sample
  with a return is written into bin int(a_j), so the largest-angle sample with a return stays in its bin. A bin
  no sample wrote stays empty: with fewer than 360 samples per revolution the scan is gappy.
- publish_scan (cpp:216-251), reversed and not inverted: message index k = beams - 1 - bin. Index 0 and index
  beams - 1 both look along -x of frame `laser`; +y (left) is at positive angles, high indices.

Geometry is exact 2D ray casting against every Prism edge and every Cylinder circle. Heights are ignored, so
every solid is hit. The caller removes the sensor's own car first (Scene.without). Not modelled: the angle
(q14) and distance (q2) quantisation, and the driver's revolution without any return (it then publishes the
raw samples, cpp:421-428); here that is a scan of 360 empty beams.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, fields
from typing import Any, Mapping

import numpy as np

from hive_car_emulator.scene import Pose2D, Scene

BINS = 360  # the driver's buffer is 360 * angle_compensate_multiple, and the multiple is 1 below 360 samples/rev
_FLOAT_FIELDS = (
    "angle_min_rad",
    "angle_max_rad",
    "range_min_m",
    "range_max_m",
    "rate_hz",
    "sample_rate_hz",
    "min_detect_m",
    "noise_sigma_m",
    "dropout_prob",
    "intensity_valid",
)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _check(ok: bool, problem: str) -> None:
    if not ok:
        raise ValueError(problem)


def _required(values: Mapping[str, Any], key: str) -> Any:
    value = values.get(key)
    _check(value is not None, f"{key} is missing or null; the emulated LiDAR needs it (unknown never defaults)")
    return value


@dataclass(frozen=True)
class LidarParams:
    """LiDAR parameters, each named like its fact `lidar.<field>` (COMMON contract 2). Validated on creation."""

    beams: int
    angle_min_rad: float
    angle_max_rad: float
    range_min_m: float
    range_max_m: float
    rate_hz: float
    sample_rate_hz: float
    min_detect_m: float
    noise_sigma_m: float
    dropout_prob: float
    intensity_valid: float
    invalid_is_inf: bool

    def __post_init__(self):
        beams = self.beams
        _check(
            isinstance(beams, int) and not isinstance(beams, bool) and beams == BINS,
            f"lidar.beams must be the integer {BINS}: the driver's angle-compensation binning is defined for "
            f"{BINS} bins, got {beams!r}",
        )
        for name in _FLOAT_FIELDS:
            value = getattr(self, name)
            _check(_is_number(value), f"lidar.{name} must be a finite number, got {value!r}")
        _check(isinstance(self.invalid_is_inf, bool),
               f"lidar.invalid_is_inf must be a boolean, got {self.invalid_is_inf!r}")
        _check(self.angle_min_rad < self.angle_max_rad,
               f"lidar.angle_max_rad ({self.angle_max_rad}) must be above lidar.angle_min_rad ({self.angle_min_rad})")
        _check(self.range_min_m >= 0, f"lidar.range_min_m must be >= 0, got {self.range_min_m}")
        _check(self.range_max_m > self.range_min_m,
               f"lidar.range_max_m ({self.range_max_m}) must be above lidar.range_min_m ({self.range_min_m})")
        _check(self.rate_hz > 0, f"lidar.rate_hz must be > 0, got {self.rate_hz}")
        _check(self.sample_rate_hz > 0, f"lidar.sample_rate_hz must be > 0, got {self.sample_rate_hz}")
        _check(
            self.samples_per_revolution >= 1,
            f"lidar.sample_rate_hz / lidar.rate_hz = {self.sample_rate_hz} / {self.rate_hz} rounds to "
            f"{self.samples_per_revolution} samples per revolution; at least 1 is needed",
        )
        for name in ("min_detect_m", "noise_sigma_m", "intensity_valid"):
            _check(getattr(self, name) >= 0, f"lidar.{name} must be >= 0, got {getattr(self, name)}")
        _check(0 <= self.dropout_prob <= 1, f"lidar.dropout_prob must be within 0..1, got {self.dropout_prob}")

    @classmethod
    def from_facts(cls, values: Mapping[str, Any]) -> "LidarParams":
        """Parameters from a mapping "lidar.<field>" -> value; other keys are ignored."""
        return cls(**{f.name: _required(values, f"lidar.{f.name}") for f in fields(cls)})

    @property
    def samples_per_revolution(self) -> int:
        return round(self.sample_rate_hz / self.rate_hz)


@dataclass(frozen=True)
class Scan:
    """One emulated LaserScan: the message's numeric fields; `ranges` and `intensities` are read-only float32."""

    angle_min: float
    angle_max: float
    angle_increment: float
    time_increment: float
    scan_time: float
    range_min: float
    range_max: float
    ranges: np.ndarray
    intensities: np.ndarray


def simulate_scan(scene: Scene, sensor_pose: Pose2D, params: LidarParams, rng: np.random.Generator,
                  phase_deg: float | None = None) -> Scan:
    """One emulated revolution seen from `sensor_pose`, the pose of frame `laser` in the arena frame.

    `phase_deg` is the lidar angle of the first sample; None draws it uniformly from `rng`. The rng is drawn in
    a fixed order: the phase (when None), then range noise for every sample, then dropout for every sample.
    """
    phase = rng.uniform(0.0, 360.0) if phase_deg is None else float(phase_deg)
    _check(math.isfinite(phase), f"phase_deg must be a finite angle in degrees, got {phase_deg!r}")
    n = params.samples_per_revolution
    angles = np.mod(phase + np.arange(n) * (360.0 / n), 360.0)
    distance = _nearest_hit(scene, sensor_pose, sensor_pose.yaw + math.pi - np.radians(angles))
    reported = distance + params.noise_sigma_m * rng.standard_normal(n)
    kept = rng.random(n) >= params.dropout_prob
    returned = (distance >= params.min_detect_m) & (distance <= params.range_max_m) & kept
    bin_ranges, bin_intensities = _compensate(angles, returned, reported, params)
    scan_time = 1.0 / params.rate_hz
    return Scan(
        angle_min=float(params.angle_min_rad),
        angle_max=float(params.angle_max_rad),
        angle_increment=(params.angle_max_rad - params.angle_min_rad) / (params.beams - 1),
        time_increment=scan_time / (params.beams - 1),
        scan_time=scan_time,
        range_min=float(params.range_min_m),
        range_max=float(params.range_max_m),
        ranges=_read_only(bin_ranges[::-1]),  # message index k = beams - 1 - bin (cpp:244-251)
        intensities=_read_only(bin_intensities[::-1]),
    )


def _nearest_hit(scene: Scene, origin: Pose2D, theta: np.ndarray) -> np.ndarray:
    """Distance from `origin` along each arena direction `theta` to the nearest solid; +inf where none is hit."""
    dx, dy = np.cos(theta)[:, None], np.sin(theta)[:, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        edges = _edge_hits(scene, origin.x, origin.y, dx, dy)
        circles = _circle_hits(scene, origin.x, origin.y, dx, dy)
    return np.minimum(edges, circles)


def _edge_hits(scene: Scene, ox: float, oy: float, dx: np.ndarray, dy: np.ndarray) -> np.ndarray:
    """Nearest crossing of each ray (rows) with any prism edge (columns), solved in closed form."""
    start = np.array([v for p in scene.prisms for v in p.polygon], dtype=float).reshape(-1, 2)
    end = np.array([v for p in scene.prisms for v in p.polygon[1:] + p.polygon[:1]], dtype=float).reshape(-1, 2)
    ex, ey = end[:, 0] - start[:, 0], end[:, 1] - start[:, 1]
    wx, wy = start[:, 0] - ox, start[:, 1] - oy
    denom = dx * ey - dy * ex  # 0 for a ray parallel to the edge: t and u are then inf or NaN and never hit
    t = (wx * ey - wy * ex) / denom
    u = (wx * dy - wy * dx) / denom
    hit = (t > 0) & (u >= 0) & (u <= 1)
    return np.where(hit, t, np.inf).min(axis=1, initial=np.inf)


def _circle_hits(scene: Scene, ox: float, oy: float, dx: np.ndarray, dy: np.ndarray) -> np.ndarray:
    """First crossing of each ray (rows) with any cylinder circle (columns); the far crossing from inside."""
    centre = np.array([c.center for c in scene.cylinders], dtype=float).reshape(-1, 2)
    radius = np.array([c.radius for c in scene.cylinders], dtype=float)
    fx, fy = ox - centre[:, 0], oy - centre[:, 1]
    half_b = dx * fx + dy * fy
    root = np.sqrt(half_b * half_b - (fx * fx + fy * fy - radius * radius))  # NaN where the ray misses
    near, far = -half_b - root, -half_b + root
    t = np.where(near > 0, near, far)
    return np.where(t > 0, t, np.inf).min(axis=1, initial=np.inf)


def _compensate(angles: np.ndarray, returned: np.ndarray, reported: np.ndarray,
                params: LidarParams) -> tuple[np.ndarray, np.ndarray]:
    """The driver's angle-compensation bins (cpp:379-392): ranges and intensities indexed by bin = int(angle)."""
    ranges = np.full(BINS, math.inf if params.invalid_is_inf else 0.0, dtype=np.float32)
    intensities = np.zeros(BINS, dtype=np.float32)
    order = np.argsort(angles, kind="stable")
    order = order[returned[order]]  # ascending angle like ascendScanData_; samples without a return write nothing
    bins = np.minimum(angles[order].astype(np.int64), BINS - 1)  # the driver clamps the index (cpp:387-388)
    last = np.ones(bins.size, dtype=bool)
    last[:-1] = bins[1:] != bins[:-1]  # the last sample of a bin overwrote the others
    ranges[bins[last]] = reported[order[last]]
    intensities[bins[last]] = params.intensity_valid
    return ranges, intensities


def _read_only(values: np.ndarray) -> np.ndarray:
    out = values.copy()
    out.setflags(write=False)
    return out
