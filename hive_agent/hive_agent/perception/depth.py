"""Depth geometry (B2): camera intrinsics, a box's range, bearing and xyz, the floor plane.

Depth images are float metres (0 = no return) registered to the colour image: same size, same intrinsics, same
frame. The camera frame is the optical frame: x right, y down, z forward. A bearing is degrees, positive to the
left: -atan((u - cx) / fx). range_m is the distance from the optical centre to the box's point (|xyz|).

The floor is the plane, among RANSAC candidates over the depth points, with the most inliers (|signed distance| <
tol_m) whose upward normal (pointing to the camera's side) is within max_tilt_deg of the optical frame's up (-y)
and which lies below the camera. The candidates are drawn from, and the plane must hold min_inlier_share of, the
points below the optical centre (optical y > 0; the cameras look level or down): points above the camera can never
be floor. B3, the real camera car facing an open room: 78 % of the depth points were shelves and chairs above it;
drawn from all points, 150 RANSAC tries missed a pure floor triple in about 30 % of frames, and a share counted
only below the camera then let those wrong planes through (camera height 0.043-0.113 m, the corridor's clearance
0.14-2.75 m with toy cars at 0.72 m). When the body knows the camera's height (camera.mount_z_m: self-measured,
observed or emulated), a candidate more than perception.floor.height_tol_m from it is not the floor: on the real
camera car (0.050 m) clutter far off below the optical centre once won as a "floor" 0.22-0.29 m below the camera,
and the real floor ahead then read as an obstacle 0.15 m away. Its normal and offset give every point's height above
the floor (n . p + d) and the camera's own height (d).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .color import inner_box

UP = np.array([0.0, -1.0, 0.0])  # the optical frame's up


@dataclass(frozen=True)
class Intrinsics:
    """A pinhole camera from sensor_msgs/CameraInfo (K), its image size and frame."""

    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    frame_id: str

    def __post_init__(self):
        if not (self.width > 0 and self.height > 0 and self.fx > 0 and self.fy > 0):
            raise ValueError(f"intrinsics need a positive size and focal lengths, got {self}")

    @classmethod
    def from_k(cls, width, height, k, frame_id):
        """From a row-major 3x3 K (CameraInfo.k)."""
        k = [float(v) for v in k]
        if len(k) != 9:
            raise ValueError(f"K must have 9 entries, got {len(k)}")
        return cls(int(width), int(height), k[0], k[4], k[2], k[5], str(frame_id))

    def same_geometry(self, other: "Intrinsics", tol_px: float = 0.5) -> bool:
        """Same frame, size and K within tol_px: one is registered to the other."""
        return (self.frame_id == other.frame_id and (self.width, self.height) == (other.width, other.height)
                and all(abs(a - b) <= tol_px for a, b in ((self.fx, other.fx), (self.fy, other.fy),
                                                         (self.cx, other.cx), (self.cy, other.cy))))

    @property
    def hfov_deg(self) -> float:
        return math.degrees(2 * math.atan(self.width / 2 / self.fx))


def bearing_deg(u: float, k: Intrinsics) -> float:
    """Bearing of image column u, positive to the left."""
    return -math.degrees(math.atan2(u - k.cx, k.fx))


def xyz_cam(u: float, v: float, z: float, k: Intrinsics) -> tuple:
    """The optical-frame point at pixel (u, v) with depth z (metres along the optical axis)."""
    return ((u - k.cx) * z / k.fx, (v - k.cy) * z / k.fy, z)


@dataclass(frozen=True)
class BoxDepth:
    """The median depth of a box's inner part over its valid pixels, and the share of valid pixels."""

    z_m: float | None
    valid_share: float
    pixels: int


def box_depth(depth_m: np.ndarray, bbox, frac: float) -> BoxDepth:
    """Median of the valid (> 0, finite) depths in the inner part of bbox; holes (0, nan, inf) are ignored."""
    x0, y0, x1, y1 = inner_box(bbox, frac, depth_m.shape[1], depth_m.shape[0])
    region = depth_m[y0:y1, x0:x1].ravel()
    valid = region[np.isfinite(region) & (region > 0)]
    share = float(valid.size) / region.size if region.size else 0.0
    if valid.size == 0:
        return BoxDepth(None, 0.0, int(region.size))
    return BoxDepth(float(np.median(valid)), round(share, 4), int(region.size))


def depth_to_metres(raw: np.ndarray, encoding: str) -> np.ndarray:
    """float32 metres from a depth image: 16UC1 / mono16 in millimetres (0 = no return) or 32FC1 in metres."""
    if encoding in ("16UC1", "mono16"):
        return raw.astype(np.float32) * 0.001
    if encoding == "32FC1":
        out = raw.astype(np.float32)
        out[~np.isfinite(out)] = 0.0
        return out
    raise ValueError(f"depth encoding {encoding!r} is not 16UC1, mono16 or 32FC1")


def points(depth_m: np.ndarray, k: Intrinsics, stride: int) -> tuple:
    """(points (N, 3), pixel rows, pixel cols) of the valid depth pixels on a stride grid."""
    if stride < 1:
        raise ValueError(f"stride must be >= 1, got {stride}")
    rows = np.arange(0, depth_m.shape[0], stride)
    cols = np.arange(0, depth_m.shape[1], stride)
    vv, uu = np.meshgrid(rows, cols, indexing="ij")
    z = depth_m[vv, uu]
    ok = np.isfinite(z) & (z > 0)
    z, uu, vv = z[ok], uu[ok], vv[ok]
    pts = np.column_stack([(uu - k.cx) * z / k.fx, (vv - k.cy) * z / k.fy, z]).astype(np.float64)
    return pts, vv, uu


@dataclass(frozen=True)
class Floor:
    """The floor plane in the optical frame: n . p + d = height above the floor (n unit, pointing up)."""

    normal: tuple
    d: float
    inlier_share: float
    inliers: int
    tilt_deg: float      # angle between n and the optical frame's up (-y): the camera's pitch / roll off level

    @property
    def camera_height_m(self) -> float:
        return self.d

    def heights(self, pts: np.ndarray) -> np.ndarray:
        return pts @ np.asarray(self.normal) + self.d


def _plane(p0, p1, p2):
    n = np.cross(p1 - p0, p2 - p0)
    norm = np.linalg.norm(n)
    if norm < 1e-9:
        return None
    n = n / norm
    if n @ UP < 0:
        n = -n
    return n, -float(n @ p0)


def fit_floor(pts: np.ndarray, *, tol_m: float, iterations: int, max_tilt_deg: float, min_inlier_share: float,
              rng: np.random.Generator, max_points: int, expected_height_m: float | None = None,
              height_tol_m: float | None = None) -> Floor | None:
    """The floor plane of a point cloud (optical frame), or None when no candidate passes (see the module doc).
    expected_height_m (the body's camera.mount_z_m, when known) and height_tol_m: a candidate whose camera height is
    farther than height_tol_m from it is not the floor."""
    pts = pts[pts[:, 1] > 0]   # below the optical centre (optical y points down): the only points that can be floor
    if len(pts) < 3:
        return None
    if len(pts) > max_points:
        pts = pts[rng.choice(len(pts), max_points, replace=False)]
    cos_tilt = math.cos(math.radians(max_tilt_deg))
    best = None
    for _ in range(iterations):
        plane = _plane(*pts[rng.choice(len(pts), 3, replace=False)])
        if plane is None:
            continue
        n, d = plane
        if n @ UP < cos_tilt or d <= 0:  # too tilted, or the camera is not above it
            continue
        if expected_height_m is not None and abs(d - expected_height_m) > height_tol_m:
            continue  # the camera is rigid on the robot: a plane at another height is something else
        count = int(np.count_nonzero(np.abs(pts @ n + d) < tol_m))
        if best is None or count > best[0]:
            best = (count, n, d)
    if best is None or best[0] / len(pts) < min_inlier_share:
        return None
    _, n, d = best
    inliers = pts[np.abs(pts @ n + d) < tol_m]
    centroid = inliers.mean(axis=0)  # least-squares refinement on the inliers
    _, _, vt = np.linalg.svd(inliers - centroid, full_matrices=False)
    n2 = vt[2] / np.linalg.norm(vt[2])
    if n2 @ UP < 0:
        n2 = -n2
    d2 = -float(n2 @ centroid)
    if n2 @ UP >= cos_tilt and d2 > 0 and (expected_height_m is None or abs(d2 - expected_height_m) <= height_tol_m):
        n, d = n2, d2
    count = int(np.count_nonzero(np.abs(pts @ n + d) < tol_m))
    tilt = math.degrees(math.acos(max(-1.0, min(1.0, float(n @ UP)))))
    return Floor(tuple(round(float(v), 6) for v in n), round(d, 5), round(count / len(pts), 4), count, round(tilt, 3))


def floor_depth_check(depth_m: np.ndarray, k: Intrinsics, floor: Floor, *, rows_frac: float, rel_tol: float,
                      stride: int, min_row_valid: float) -> dict:
    """The depth sanity check: over the valid pixels of the lowest rows that see the floor (a band rows_frac of the
    image high), the median of |z_measured - z_plane| / z_plane, where z_plane is where the pixel's ray meets the
    fitted floor. ok when it is at most rel_tol. The band ends at the lowest sampled row with depth on at least
    min_row_valid of its pixels whose rays meet the floor ahead: rows below it are closer than the sensor's minimum
    range (on the B2 camera car the bottom quarter had no depth) and are reported as rows_skipped, not judged."""
    h = depth_m.shape[0]
    rows = np.arange(0, h, stride)
    cols = np.arange(0, depth_m.shape[1], stride)
    vv, uu = np.meshgrid(rows, cols, indexing="ij")
    z = depth_m[vv, uu]
    rays = np.stack([(uu - k.cx) / k.fx, (vv - k.cy) / k.fy, np.ones_like(z, dtype=np.float64)], axis=-1)
    denom = rays @ np.asarray(floor.normal)
    with np.errstate(divide="ignore", invalid="ignore"):
        z_plane = -floor.d / denom
    ahead = np.isfinite(z_plane) & (z_plane > 0)
    ok = np.isfinite(z) & (z > 0) & ahead
    share = ok.sum(axis=1) / np.maximum(ahead.sum(axis=1), 1)
    seen = np.nonzero((share >= min_row_valid) & (ahead.sum(axis=1) > 0))[0]
    if seen.size == 0:
        return {"ok": False, "median_rel_err": None, "pixels": 0, "rows_from": None, "rows_to": None,
                "rows_skipped": None, "rel_tol": rel_tol,
                "why": f"no row has depth on {min_row_valid:g} of its pixels where the floor lies ahead"}
    last = int(rows[seen[-1]])
    first = max(0, last - int(math.floor(h * rows_frac)) + 1)
    band = (rows >= first) & (rows <= last)
    ok = ok & band[:, None]
    rel = np.abs(z[ok] - z_plane[ok]) / z_plane[ok]
    med = float(np.median(rel))
    return {"ok": bool(med <= rel_tol), "median_rel_err": round(med, 5), "pixels": int(np.count_nonzero(ok)),
            "rows_from": first, "rows_to": last, "rows_skipped": h - 1 - last, "rel_tol": rel_tol}
