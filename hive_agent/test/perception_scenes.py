"""Synthetic scenes for the B2 perception tests: a pinhole camera above a floor, axis-aligned boxes, ray cast.

World frame: X forward, Y left, Z up; the camera's optical centre at (0, 0, height), pitched down by pitch_deg.
Depth is the optical-axis z (as a RealSense reports it), 0 where a ray meets nothing within max_range_m.
"""
import math

import numpy as np

from hive_agent.perception.depth import Intrinsics


def intrinsics(width=160, height=120, hfov_deg=70.0, frame_id="cam"):
    f = width / 2 / math.tan(math.radians(hfov_deg) / 2)
    return Intrinsics(width, height, f, f, (width - 1) / 2, (height - 1) / 2, frame_id)


def _axes(pitch_deg):
    t = math.radians(pitch_deg)
    z = np.array([math.cos(t), 0.0, -math.sin(t)])   # optical axis
    x = np.array([0.0, -1.0, 0.0])                   # image right = world -Y
    y = np.cross(z, x)                               # image down
    return x, y, z


def depth_image(k, *, height_m, pitch_deg, boxes=(), max_range_m=10.0):
    """Float metres (k.height, k.width). boxes: ((x0, x1), (y0, y1), (z0, z1)) world, axis aligned."""
    ax, ay, az = _axes(pitch_deg)
    v, u = np.mgrid[0:k.height, 0:k.width].astype(float)
    a, b = (u - k.cx) / k.fx, (v - k.cy) / k.fy
    d = a[..., None] * ax + b[..., None] * ay + az            # world ray per unit optical z
    origin = np.array([0.0, 0.0, height_m])
    t = np.full(a.shape, np.inf)
    with np.errstate(divide="ignore", invalid="ignore"):
        floor_t = np.where(d[..., 2] < 0, -height_m / d[..., 2], np.inf)
    t = np.minimum(t, floor_t)
    for (x0, x1), (y0, y1), (z0, z1) in boxes:
        lo = np.array([x0, y0, z0]) - origin
        hi = np.array([x1, y1, z1]) - origin
        with np.errstate(divide="ignore", invalid="ignore"):
            t0, t1 = lo / d, hi / d
        tmin = np.nanmax(np.minimum(t0, t1), axis=-1)
        tmax = np.nanmin(np.maximum(t0, t1), axis=-1)
        hit = (tmax >= tmin) & (tmin > 0)
        t = np.where(hit & (tmin < t), tmin, t)
    t[~np.isfinite(t) | (t > max_range_m)] = 0.0
    return t.astype(np.float32)


def project(k, *, height_m, pitch_deg, point):
    """Pixel (u, v) of a world point."""
    ax, ay, az = _axes(pitch_deg)
    rel = np.asarray(point, dtype=float) - np.array([0.0, 0.0, height_m])
    z = rel @ az
    return k.cx + k.fx * (rel @ ax) / z, k.cy + k.fy * (rel @ ay) / z


def colour_image(k, depth, rgb_floor=(120, 120, 118), rgb_sky=(200, 205, 210)):
    img = np.empty((k.height, k.width, 3), np.uint8)
    img[:] = rgb_sky
    img[depth > 0] = rgb_floor
    return img
