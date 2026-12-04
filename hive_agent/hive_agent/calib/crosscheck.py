"""The camera's own cross-checks of a visual odometry result (B3, pure; cv2 + numpy).

    homography_yaw(frames, K, up, min_inliers)   a turn from colour frames: ORB matches of each consecutive pair, the
                                                 RANSAC homography's rotation (nearest rotation of K^-1 H K), its
                                                 rotation vector along the floor's up; refined per pair by the
                                                 inliers' depth and the camera's self-measured offset from the turn
                                                 axis (camera.mount_x_m); the sum over the pairs is the turn
    wall_distance(depth_m, K, up, height_m, ...) the horizontal distance along the floor track of the optical axis
                                                 to what the image's central column band sees above the floor (a
                                                 wall ahead): the median of those depth points (a camera looking down
                                                 sees floor at its image centre, the wall above it)
A homography is exact for a pure rotation; the camera on a turning car also moves (it sits off the turn axis), which
makes the homography read a turn larger by about r / d (measured on the emulator: +4.4 % at r 0.10 m), hence the
refinement. The floor plane's homography decomposition was tried and was noisier (+3 to +9 %). Two independent measurements of the same motion: VO is RGB-D (depth + features,
frame to local map), the homography is 2-D (colour only, frame to frame).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from . import frames

ORB_FEATURES = 1500  # features per frame for the cross-check (not a mission number: more only costs time)


@dataclass(frozen=True)
class YawCheck:
    yaw_rad: float | None
    pairs: int
    min_inliers: int | None       # the weakest pair's RANSAC inliers
    failed_pair: int | None       # the first pair below min_inliers (yaw None then)
    refined_pairs: int = 0        # pairs refined by depth and the camera's offset from the turn axis


def _nearest_rotation(m):
    u, _, vt = np.linalg.svd(m)
    r = u @ vt
    if np.linalg.det(r) < 0:
        r = u @ np.diag([1.0, 1.0, -1.0]) @ vt
    return r


def _rot_about(axis, angle):
    """Rodrigues: the rotation by angle (rad) about the unit axis."""
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + math.sin(angle) * k + (1 - math.cos(angle)) * (k @ k)


def _refine(theta0, pts0, uv1, k, up, r_axis):
    """The turn angle that best reprojects the frame-0 points pts0 (optical frame, metres) to their frame-1 pixels uv1
    when the camera turns by it about the vertical axis r_axis metres behind it (along the floor track of its optical
    axis): least squares over theta0 +- 3 deg, golden section."""
    forward, _ = frames.floor_axes(up)
    centre_axis = -r_axis * forward

    def cost(theta):
        rot = _rot_about(up, theta)                        # camera-1 axes in camera-0 coordinates
        c1 = centre_axis + rot @ (-centre_axis)            # camera-1 centre in camera-0 coordinates
        q = (pts0 - c1) @ rot                              # rot^T (P - c1), row-wise
        uv = (q[:, :2] / q[:, 2:3]) * [k[0, 0], k[1, 1]] + [k[0, 2], k[1, 2]]
        return float(np.sum((uv - uv1) ** 2))
    lo, hi = theta0 - math.radians(3), theta0 + math.radians(3)
    g = (math.sqrt(5) - 1) / 2
    for _ in range(40):
        m1, m2 = hi - g * (hi - lo), lo + g * (hi - lo)
        if cost(m1) < cost(m2):
            hi = m2
        else:
            lo = m1
    return (lo + hi) / 2


def _pair_rotation(img0, img1, k, up, orb, matcher, min_inliers, depth0=None, r_axis=None):
    """(yaw, inliers, model) of one frame pair: the pure-rotation homography R = nearest rotation of K^-1 H K over
    the RANSAC inliers, its rotation vector along up (model "rotation"); with the frame-0 depth and the camera's offset
    from the turn axis, refined by the inliers' 3-D points (model "rotation+offset": the homography alone reads a turn
    larger by about r / d, the camera's own move off the axis seen against surfaces d away)."""
    g0, g1 = (cv2.cvtColor(i, cv2.COLOR_RGB2GRAY) if i.ndim == 3 else i for i in (img0, img1))
    kp0, des0 = orb.detectAndCompute(g0, None)
    kp1, des1 = orb.detectAndCompute(g1, None)
    if des0 is None or des1 is None or len(kp0) < min_inliers or len(kp1) < min_inliers:
        return None, 0, None
    matches = matcher.match(des0, des1)
    if len(matches) < min_inliers:
        return None, len(matches), None
    p0 = np.float32([kp0[m.queryIdx].pt for m in matches])
    p1 = np.float32([kp1[m.trainIdx].pt for m in matches])
    h, mask = cv2.findHomography(p0, p1, cv2.RANSAC, 3.0)
    inliers = int(mask.sum()) if mask is not None else 0
    if h is None or inliers < min_inliers:
        return None, inliers, None
    u = frames.up_from_normal(up)
    m = np.linalg.inv(k) @ h @ k
    rel = _nearest_rotation(m / np.cbrt(np.linalg.det(m))).T   # the camera's rotation from frame 0 to frame 1
    theta = float(frames.rotvec(rel) @ u)
    if depth0 is None or r_axis is None:
        return theta, inliers, "rotation"
    keep = mask.ravel().astype(bool)
    px, py = np.rint(p0[keep, 0]).astype(int), np.rint(p0[keep, 1]).astype(int)
    hgt, wid = depth0.shape
    inside = (px >= 0) & (px < wid) & (py >= 0) & (py < hgt)
    z = np.zeros(len(px))
    z[inside] = depth0[py[inside], px[inside]]
    good = z > 0
    if int(good.sum()) < min_inliers:
        return theta, inliers, "rotation"
    pts0 = np.column_stack([(p0[keep][good, 0] - k[0, 2]) / k[0, 0] * z[good],
                            (p0[keep][good, 1] - k[1, 2]) / k[1, 1] * z[good], z[good]])
    return _refine(theta, pts0, p1[keep][good], k, u, r_axis), inliers, "rotation+offset"


def homography_yaw(images, k, up, min_inliers: int, depths=None, r_axis=None) -> YawCheck:
    """The turn over a sequence of colour frames (module doc). k: 3x3 intrinsics; up: the floor's up in the optical
    frame; depths (registered to the frames, metres) and r_axis (the camera's offset ahead of the turn axis,
    camera.mount_x_m) refine each pair (see _pair_rotation)."""
    k = np.asarray(k, dtype=float).reshape(3, 3)
    u = frames.up_from_normal(up)
    orb = cv2.ORB_create(ORB_FEATURES)
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    total, weakest, refined = 0.0, None, 0
    for i in range(len(images) - 1):
        depth0 = None if depths is None else depths[i]
        yaw, inliers, model = _pair_rotation(images[i], images[i + 1], k, u, orb, matcher, min_inliers, depth0, r_axis)
        weakest = inliers if weakest is None else min(weakest, inliers)
        if yaw is None:
            return YawCheck(None, len(images) - 1, weakest, i, refined)
        refined += model == "rotation+offset"
        total += yaw
    return YawCheck(total, max(len(images) - 1, 0), weakest, None, refined)


@dataclass(frozen=True)
class WallCheck:
    distance_m: float | None
    points: int
    why: str | None


def wall_distance(depth_m, k, up, height_m: float, *, band_frac: float, floor_clear_m: float,
                  min_points: int) -> WallCheck:
    """The horizontal distance to what the central column band sees above the floor (module doc). depth_m: metres,
    0 = no return. band_frac: the band's share of the image width, every row; points nearer the floor than
    floor_clear_m are floor, not wall. None (with why) when fewer than min_points wall points are seen there."""
    depth = np.asarray(depth_m, dtype=float)
    k = np.asarray(k, dtype=float).reshape(3, 3)
    hgt, wid = depth.shape
    dw = max(1, int(wid * band_frac / 2))
    v0, v1, u0, u1 = 0, hgt, wid // 2 - dw, wid // 2 + dw
    z = depth[v0:v1, u0:u1]
    vv, uu = np.mgrid[v0:v1, u0:u1]
    ok = z > 0
    if not ok.any():
        return WallCheck(None, 0, "no depth in the central band")
    x = (uu[ok] - k[0, 2]) / k[0, 0] * z[ok]
    y = (vv[ok] - k[1, 2]) / k[1, 1] * z[ok]
    pts = np.column_stack([x, y, z[ok]])
    u = frames.up_from_normal(up)
    above = pts @ u + height_m > floor_clear_m
    if int(above.sum()) < min_points:
        return WallCheck(None, int(above.sum()), f"under {min_points} points above the floor in the central band")
    forward, _ = frames.floor_axes(u)
    return WallCheck(round(float(np.median(pts[above] @ forward)), 4), int(above.sum()), None)


def angle_deg(rad: float | None) -> float | None:
    return None if rad is None else round(math.degrees(rad), 2)
