"""The geometric snapshot the emulated sensors look at (pure data, no ROS, no physics).

The world (world.py) builds one Scene per sensor reading; the LiDAR (lidar.py) and the camera
(camera.py) only ever see a Scene and a sensor pose. Everything is in the arena frame: metres,
x east, y north, z up, yaw counter-clockwise from +x.

A Scene is emulator truth. It never leaves the emulator process except as sensor data.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Optional, Tuple

Point = Tuple[float, float]
Rgb = Tuple[int, int, int]

KINDS = ("wall", "obstacle", "block", "car")


@dataclass(frozen=True)
class Pose2D:
    """A planar pose in the arena frame."""

    x: float
    y: float
    yaw: float


@dataclass(frozen=True)
class Prism:
    """A convex polygon (counter-clockwise, arena frame) extruded from z0 up to z1."""

    kind: str  # one of KINDS
    ident: str  # arena id, block id or robot id
    polygon: Tuple[Point, ...]
    z0: float
    z1: float
    rgb: Rgb

    def __post_init__(self):
        if self.kind not in KINDS:
            raise ValueError(f"Prism.kind must be one of {KINDS}, got {self.kind!r}")
        if len(self.polygon) < 3:
            raise ValueError(f"Prism {self.ident!r} needs at least 3 vertices, got {len(self.polygon)}")
        if not self.z1 > self.z0:
            raise ValueError(f"Prism {self.ident!r} needs z1 > z0, got z0={self.z0} z1={self.z1}")


@dataclass(frozen=True)
class Cylinder:
    """A vertical cylinder from z0 up to z1."""

    kind: str  # one of KINDS
    ident: str
    center: Point
    radius: float
    z0: float
    z1: float
    rgb: Rgb

    def __post_init__(self):
        if self.kind not in KINDS:
            raise ValueError(f"Cylinder.kind must be one of {KINDS}, got {self.kind!r}")
        if not self.radius > 0:
            raise ValueError(f"Cylinder {self.ident!r} needs radius > 0, got {self.radius}")
        if not self.z1 > self.z0:
            raise ValueError(f"Cylinder {self.ident!r} needs z1 > z0, got z0={self.z0} z1={self.z1}")


@dataclass(frozen=True)
class Scene:
    """Everything a sensor can hit. The boundary walls are already in `prisms` (kind "wall")."""

    boundary: Tuple[float, float, float, float]  # x_min, y_min, x_max, y_max
    prisms: Tuple[Prism, ...]
    cylinders: Tuple[Cylinder, ...]
    floor_rgb: Rgb
    background_rgb: Rgb
    # B3: (cell_m, shade) of the arena's world-anchored texture, or None (plain surfaces): on the floor, the walls and
    # the obstacles (not on blocks or cars) each cell of cell_m is its colour times a fixed pseudo-random factor in
    # [1 - shade, 1 + shade] (camera.py), so a visual odometry finds corners as on real surfaces. Hue and saturation
    # are unchanged.
    texture: Optional[Tuple[float, float]] = None

    def without(self, ident: str) -> "Scene":
        """The same scene without the solids named `ident` (a sensor does not see its own car)."""
        return replace(
            self,
            prisms=tuple(p for p in self.prisms if p.ident != ident),
            cylinders=tuple(c for c in self.cylinders if c.ident != ident),
        )
