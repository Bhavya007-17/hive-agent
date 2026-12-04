"""Visual odometry poses in the camera's optical frame (x right, y down, z forward) -> motion on the floor (B3).

rtabmap's rgbd_odometry runs with frame_id = the colour image's frame, so its odometry frame is the optical frame of
its first image and every pose is the optical frame's (R, p). The camera is fixed on the robot, so the floor's up
vector `up` is one constant vector in the optical frame (from the floor plane: the normal pointing up), and a robot
on the floor turns about `up`:

    yaw between two poses = the rotation vector of R0^T R1 along up (counter-clockwise seen from above positive)
    motion between two poses = R0^T (p1 - p0) along forward (the optical axis's floor track) and left (up x forward)

pitch_down_deg / roll_deg describe `up` in the optical frame (the facts camera.pitch_down_deg / camera.roll_deg):

    up = (cos(pitch) sin(roll), -cos(pitch) cos(roll), -sin(pitch))
    pitch_down_deg = asin(-up_z)      (> 0: the camera looks down)
    roll_deg = atan2(up_x, -up_y)     (> 0: the floor's up leans toward the image's +x, the camera rolled clockwise)
"""
from __future__ import annotations

import math

import numpy as np


def quat_to_rot(x: float, y: float, z: float, w: float) -> np.ndarray:
    """The 3x3 rotation matrix of a unit quaternion (normalised first)."""
    q = np.array([x, y, z, w], dtype=float)
    n = np.linalg.norm(q)
    if not n > 0:
        raise ValueError("a zero quaternion is not a rotation")
    x, y, z, w = q / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def rotvec(rot: np.ndarray) -> np.ndarray:
    """The rotation vector (axis * angle, rad) of a rotation matrix; exact up to and near pi."""
    rot = np.asarray(rot, dtype=float)
    cos = max(-1.0, min(1.0, (np.trace(rot) - 1.0) / 2.0))
    angle = math.acos(cos)
    axis = np.array([rot[2, 1] - rot[1, 2], rot[0, 2] - rot[2, 0], rot[1, 0] - rot[0, 1]])
    s = np.linalg.norm(axis)
    if angle < 1e-9:
        return 0.5 * axis  # small angle: sin(a) ~ a
    if s > 1e-6:
        return axis / s * angle
    # angle ~ pi: the axis from the symmetric part
    sym = (rot + np.eye(3)) / 2.0
    k = int(np.argmax(np.diag(sym)))
    v = sym[:, k] / math.sqrt(max(sym[k, k], 1e-12))
    return v / np.linalg.norm(v) * angle


def up_from_normal(normal) -> np.ndarray:
    """The unit up vector of a floor normal (optical frame, pointing up as hive_agent.perception.depth.Floor's)."""
    n = np.asarray(normal, dtype=float)
    norm = np.linalg.norm(n)
    if not norm > 0:
        raise ValueError("a zero floor normal")
    return n / norm


def pitch_roll_deg(up) -> tuple[float, float]:
    """(pitch_down_deg, roll_deg) of the floor's up vector in the optical frame (module doc)."""
    u = up_from_normal(up)
    return math.degrees(math.asin(max(-1.0, min(1.0, -u[2])))), math.degrees(math.atan2(u[0], -u[1]))


def up_from_pitch_roll(pitch_down_deg: float, roll_deg: float) -> np.ndarray:
    """The floor's up vector in the optical frame from pitch_down_deg and roll_deg (module doc)."""
    p, r = math.radians(pitch_down_deg), math.radians(roll_deg)
    return np.array([math.cos(p) * math.sin(r), -math.cos(p) * math.cos(r), -math.sin(p)])


def floor_axes(up) -> tuple[np.ndarray, np.ndarray]:
    """(forward, left) unit vectors on the floor in the optical frame: the optical axis's floor track, up x forward."""
    u = up_from_normal(up)
    z = np.array([0.0, 0.0, 1.0])
    forward = z - (z @ u) * u
    norm = np.linalg.norm(forward)
    if norm < 1e-6:
        raise ValueError("the optical axis is perpendicular to the floor: no forward direction")
    forward = forward / norm
    return forward, np.cross(u, forward)


def yaw_between(r0, r1, up) -> float:
    """The robot's turn (rad, counter-clockwise seen from above positive) from optical pose R0 to R1."""
    return float(rotvec(np.asarray(r0).T @ np.asarray(r1)) @ up_from_normal(up))


def floor_motion(r0, p0, r1, p1, up) -> tuple[float, float, float]:
    """(forward, left, up) metres the camera moved from pose (R0, p0) to (R1, p1), in the frame of pose 0."""
    t = np.asarray(r0).T @ (np.asarray(p1, dtype=float) - np.asarray(p0, dtype=float))
    forward, left = floor_axes(up)
    return float(t @ forward), float(t @ left), float(t @ up_from_normal(up))


def wrap(angle: float) -> float:
    """An angle wrapped to (-pi, pi]."""
    return math.atan2(math.sin(angle), math.cos(angle))
