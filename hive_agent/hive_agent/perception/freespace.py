"""Free space ahead from depth points over the fitted floor (B2).

A point is an obstacle when its height above the floor is above floor_clear_m and below the camera's height +
head_clear_m (higher points pass over the robot). Points are placed on the floor in a floor frame: forward = the
optical axis projected on the floor, left = up x forward; distances are horizontal, from below the optical centre.

Per sector of sector_deg across the camera's field of view: the nearest obstacle's horizontal range (None: no
obstacle point in that sector) and the farthest floor point seen (None: no floor seen, nothing known there).
The corridor is the strip ahead of the robot's width, centred on the optical axis's floor track: clear_m is the
forward distance to its nearest obstacle point, capped by the farthest floor point seen in it (free floor is
claimed only as far as it was seen; no floor seen -> 0, limited_by "no_data").
B3: the view is the same reading without a width, for a robot whose footprint is unknown (the depth bumper's view
basis, the person's choice): every obstacle point ahead in the field of view counts, and free floor is claimed as far
as it was seen within one sector of the optical axis's floor track.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .depth import Floor


@dataclass(frozen=True)
class FreeSpace:
    sector_deg: float
    sectors: tuple           # ({bearing_deg, nearest_m, floor_seen_m}, ...) right to left
    corridor: dict | None    # {width_m, clear_m, nearest_obstacle_m, floor_seen_m, limited_by} or None (width unknown)
    obstacle_points: int
    floor_points: int
    view: dict | None = None  # B3: {clear_m, nearest_obstacle_m, floor_seen_m, limited_by}, no width

    @property
    def corridor_clear_m(self):
        return None if self.corridor is None else self.corridor["clear_m"]

    def as_dict(self) -> dict:
        return {"sector_deg": self.sector_deg, "sectors": list(self.sectors), "corridor": self.corridor,
                "corridor_clear_m": self.corridor_clear_m, "obstacle_points": self.obstacle_points,
                "floor_points": self.floor_points, "view": self.view}


def floor_axes(floor: Floor) -> tuple:
    """(forward, left) unit vectors on the floor plane, in the optical frame."""
    n = np.asarray(floor.normal, dtype=float)
    z = np.array([0.0, 0.0, 1.0])
    forward = z - (z @ n) * n
    norm = np.linalg.norm(forward)
    if norm < 1e-6:
        raise ValueError("the optical axis is perpendicular to the floor: no forward direction")
    forward /= norm
    return forward, np.cross(n, forward)


def free_space(pts: np.ndarray, floor: Floor, *, hfov_deg: float, sector_deg: float, floor_clear_m: float,
               head_clear_m: float, floor_tol_m: float, width_m: float | None) -> FreeSpace:
    """FreeSpace of optical-frame points (N, 3) over `floor` (see the module doc). width_m None: no corridor."""
    if sector_deg <= 0:
        raise ValueError(f"sector_deg must be > 0, got {sector_deg}")
    heights = floor.heights(pts)
    forward, left = floor_axes(floor)
    x, y = pts @ forward, pts @ left
    rng_h = np.hypot(x, y)
    bearing = np.degrees(np.arctan2(y, x))
    obstacle = (heights > floor_clear_m) & (heights < floor.camera_height_m + head_clear_m) & (x > 0)
    on_floor = (np.abs(heights) < floor_tol_m) & (x > 0)
    half = math.ceil(hfov_deg / 2 / sector_deg) * sector_deg
    edges = np.arange(-half, half + sector_deg / 2, sector_deg)
    sectors = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        in_sector = (bearing >= lo) & (bearing < hi)
        obs, flo = rng_h[in_sector & obstacle], rng_h[in_sector & on_floor]
        sectors.append({"bearing_deg": round(float((lo + hi) / 2), 2),
                        "nearest_m": round(float(obs.min()), 3) if obs.size else None,
                        "floor_seen_m": round(float(flo.max()), 3) if flo.size else None})
    corridor = None
    if width_m is not None:
        if not width_m > 0:
            raise ValueError(f"width_m must be > 0, got {width_m}")
        inside = np.abs(y) <= width_m / 2
        corridor = {"width_m": width_m, **_clearance(x[inside & obstacle], x[inside & on_floor])}
    view = _clearance(x[obstacle], x[on_floor & (np.abs(bearing) <= sector_deg)])
    return FreeSpace(sector_deg, tuple(sectors), corridor, int(np.count_nonzero(obstacle)),
                     int(np.count_nonzero(on_floor)), view)


def _clearance(obs: np.ndarray, flo: np.ndarray) -> dict:
    """{clear_m, nearest_obstacle_m, floor_seen_m, limited_by} of obstacle and floor forward distances."""
    nearest = float(obs.min()) if obs.size else None
    seen = float(flo.max()) if flo.size else None
    if seen is None:
        clear, limited = 0.0, "no_data"
    elif nearest is not None and nearest <= seen:
        clear, limited = nearest, "obstacle"
    else:
        clear, limited = seen, "floor_seen"
    return {"clear_m": round(clear, 3), "nearest_obstacle_m": None if nearest is None else round(nearest, 3),
            "floor_seen_m": None if seen is None else round(seen, 3), "limited_by": limited}
