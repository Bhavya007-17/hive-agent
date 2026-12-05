"""Self-calibration of a lidar body (B5), pure: what scripts/calibrate.py reads from a 2D ICP odometry run in the
lidar's own frame, and the lidar's mount solved from the robot's own steps.

The ICP odometry (rtabmap icp_odometry, nav_up's parameters, frame_id = the lidar's frame) gives the laser's pose
(x, y, yaw) in an odom frame that is the laser frame where it started. Nothing here needs the mount:

    displacement(ref, now)      the laser's translation since ref, in ref's laser frame, and its yaw change
    clearance(scan, reach_m)    the room the body has in every direction: the nearest return less the body's reach
                                from the lidar (its footprint diagonal: wherever the lidar sits on the body, no part is
                                farther from it). The step's direction is not known before its sign is measured.
    solve_mount(...)            the lidar mount (x, y ahead / left of the axle midpoint, yaw of the laser frame in the
                                base frame) and the straight drive's sign, from
                                  straight steps  the base moves along its x: R(yaw) d = (s, 0), so the laser's
                                                  direction of travel d fixes yaw up to pi (s = +-1, the v sign)
                                  pivot steps     a turn by theta about one wheel c = (0, +-b/2) moves the laser
                                                  (R(theta) - I)(p - c); with yaw known, p - c is solved per step
                                and two declared discrete facts of the body's CAD: the lidar is ahead of (or behind)
                                the axle (picks s), and it sits nearer the centreline than either wheel (picks c).
                                The values are measured; the CAD only picks among the solutions, and its own numbers
                                are reported beside them, never written.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass

from pathlib import Path

import numpy as np

MIN_PIVOT_RAD = 0.1   # a pivot step turned less than this says too little about the offset (sin, 1 - cos small)


class MountError(ValueError):
    """The steps do not determine the mount; the message says why."""


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def displacement(ref, now):
    """(dx, dy, dyaw): the laser's motion from pose ref to pose now (each (x, y, yaw) in the odom frame), the
    translation expressed in ref's laser frame."""
    x0, y0, a0 = ref
    x1, y1, a1 = now
    c, s = math.cos(a0), math.sin(a0)
    dx, dy = x1 - x0, y1 - y0
    return (c * dx + s * dy, -s * dx + c * dy, wrap(a1 - a0))


def clearance(ranges, range_min, range_max, reach_m, mask=None):
    """(clear_m, nearest_m, beams): the nearest valid return less reach_m, the beams in mask (the robot's own
    returns, self_mask) left out; (None, None, 0) without a valid return."""
    r = np.asarray(ranges, dtype=float)
    valid = np.isfinite(r) & (r >= range_min) & (r <= range_max)
    if mask is not None:
        valid &= ~np.asarray(mask, dtype=bool)
    if not valid.any():
        return None, None, 0
    nearest = float(r[valid].min())
    return nearest - reach_m, nearest, int(valid.sum())


def self_mask(scans, range_min, range_max, reach_m, min_share=0.5):
    """(mask, medians): the beams (and their neighbours) that return in at least min_share of the scans of a
    standing robot nearer than reach_m, the farthest point of its own body from the lidar: the robot's own
    returns (a post, a cable). self_moved() refuses them once the robot moved and they did not stay put."""
    stack = np.array([np.asarray(s, dtype=float) for s in scans])
    valid = np.isfinite(stack) & (stack >= range_min) & (stack <= range_max)
    share = valid.mean(axis=0)
    med = np.full(stack.shape[1], np.inf)
    seen = valid.any(axis=0)
    med[seen] = np.nanmedian(np.where(valid, stack, np.nan)[:, seen], axis=0)
    core = (share >= min_share) & (med < reach_m)
    mask = core | np.roll(core, 1) | np.roll(core, -1)
    return mask, med


def self_moved(mask, medians, ranges, range_min, range_max, tol_m):
    """[(beam, start_m, now_m)] of the masked beams whose return now lies nearer than reach and differs from the
    start's median of the beam and its neighbours by more than tol_m: a near return that moved with respect to
    the lidar is not the robot."""
    r = np.asarray(ranges, dtype=float)
    valid = np.isfinite(r) & (r >= range_min) & (r <= range_max)
    out = []
    n = len(r)
    for i in np.nonzero(np.asarray(mask, dtype=bool) & valid)[0]:
        ref = [medians[(i + k) % n] for k in (-1, 0, 1) if np.isfinite(medians[(i + k) % n])]
        if ref and min(abs(r[i] - m) for m in ref) > tol_m:
            out.append((int(i), float(min(ref, key=lambda m: abs(r[i] - m))), float(r[i])))
    return out


def _rot(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s], [s, c]])


@dataclass(frozen=True)
class Mount:
    x_m: float          # ahead of the axle midpoint (base frame)
    y_m: float          # left of it
    yaw_rad: float      # the laser frame's x in the base frame
    v_sign: int         # +1: a +v command drives the base forward
    pivot_side: int     # +1: the steps pivot about the left wheel (y = +b/2), -1: the right
    straight_steps: int
    pivot_steps: int
    yaw_spread_rad: float
    offset_spread_m: float


def travel_direction(straight):
    """The laser frame's direction of travel of +v commands: straight = [(cmd_sign, dx, dy)], each step's laser
    translation; a -v step counts reversed. Returns (theta, spread): the median direction and its MAD."""
    angles = []
    for sign, dx, dy in straight:
        if math.hypot(dx, dy) <= 0:
            continue
        angles.append(math.atan2(sign * dy, sign * dx))
    if not angles:
        raise MountError("no straight step moved: the direction of travel is unknown")
    ref = angles[0]
    rel = sorted(wrap(a - ref) for a in angles)
    med = rel[len(rel) // 2]
    spread = sorted(abs(wrap(a - med)) for a in rel)[len(rel) // 2]
    return wrap(ref + med), spread


def solve_mount(straight, pivots, track_m, ahead_sign=None, yaw_hint=None):
    """The Mount (module doc). straight: [(cmd_sign, dx, dy)]; pivots: [(dx, dy, dyaw)] laser displacements of
    pivot steps (any command sign); track_m: the distance between the wheels' contact points (the pivot wheel sits
    track_m / 2 off the axle midpoint); ahead_sign: +1 when the body's CAD puts the lidar ahead of the axle, -1 behind;
    or yaw_hint: the mount yaw the profile already knows (the laptop's emulated body: a lidar on the axle has no
    ahead or behind), which picks the solution whose yaw is nearer. Raises MountError when the steps do not
    determine it."""
    if yaw_hint is not None and ahead_sign is None:
        return _solve_by_yaw(straight, pivots, track_m, yaw_hint)
    if ahead_sign not in (1, -1):
        raise MountError(f"ahead_sign must be +1 or -1, got {ahead_sign!r}")
    theta_f, yaw_spread = travel_direction(straight)
    usable = [(dx, dy, a) for dx, dy, a in pivots if abs(a) >= MIN_PIVOT_RAD]
    if not usable:
        raise MountError(f"no pivot step turned {MIN_PIVOT_RAD} rad or more: the offset is unknown")
    yaw0 = wrap(-theta_f)        # v_sign +1: R(yaw0) d = +x
    us = []
    for dx, dy, a in usable:
        m = _rot(a) - np.eye(2)
        us.append(np.linalg.solve(m, _rot(yaw0) @ np.array([dx, dy])))
    us = np.array(us)
    u = np.median(us, axis=0)
    spread = float(np.median(np.linalg.norm(us - u, axis=1)))
    half = track_m / 2.0
    options = []
    for v_sign in (1, -1):
        for side in (1, -1):
            p = np.array([0.0, side * half]) + v_sign * u   # yaw0 + pi flips u
            options.append((v_sign, side, p))
    ahead = [o for o in options if np.sign(o[2][0]) == ahead_sign]
    if not ahead:
        raise MountError(f"no solution puts the lidar {'ahead of' if ahead_sign > 0 else 'behind'} the axle "
                         f"(offset from the pivot {u.round(4).tolist()})")
    ahead.sort(key=lambda o: abs(o[2][1]))
    best = ahead[0]
    if abs(best[2][1]) > half / 2.0:
        raise MountError(f"the lidar would sit {best[2][1]:+.3f} m off the centreline (more than a quarter of the "
                         f"track {track_m:g} m) on either pivot side: the pivot is not one wheel")
    v_sign, side, p = best
    yaw = yaw0 if v_sign > 0 else wrap(yaw0 + math.pi)
    return Mount(float(p[0]), float(p[1]), float(yaw), int(v_sign), int(side), len(straight), len(usable),
                 float(yaw_spread), spread)


def _solve_by_yaw(straight, pivots, track_m, yaw_hint):
    theta_f, yaw_spread = travel_direction(straight)
    yaw0 = wrap(-theta_f)
    v_sign = 1 if abs(wrap(yaw0 - yaw_hint)) <= math.pi / 2 else -1
    yaw = yaw0 if v_sign > 0 else wrap(yaw0 + math.pi)
    usable = [(dx, dy, a) for dx, dy, a in pivots if abs(a) >= MIN_PIVOT_RAD]
    if not usable:
        raise MountError(f"no pivot step turned {MIN_PIVOT_RAD} rad or more: the offset is unknown")
    us = np.array([np.linalg.solve(_rot(a) - np.eye(2), _rot(yaw) @ np.array([dx, dy])) for dx, dy, a in usable])
    u = np.median(us, axis=0)
    spread = float(np.median(np.linalg.norm(us - u, axis=1)))
    half = track_m / 2.0
    side = min((1, -1), key=lambda s: abs(s * half + u[1]))
    p = np.array([0.0, side * half]) + u
    if abs(p[1]) > half / 2.0:
        raise MountError(f"the lidar would sit {p[1]:+.3f} m off the centreline (more than a quarter of the track "
                         f"{track_m:g} m) on either pivot side: the pivot is not one wheel")
    return Mount(float(p[0]), float(p[1]), float(yaw), int(v_sign), int(side), len(straight), len(usable),
                 float(yaw_spread), spread)


def urdf_xy(xml_text):
    """{link: (x, y, yaw)} of every link in the root link's frame (joint origins composed in the floor plane;
    refuses a joint with roll or pitch: the mount would leave the floor plane)."""
    import xml.etree.ElementTree as ET
    root = ET.fromstring(xml_text)
    links = [link.get("name") for link in root.findall("link")]
    joints = {}
    for j in root.findall("joint"):
        parent, child = j.find("parent").get("link"), j.find("child").get("link")
        origin = j.find("origin")
        xyz = [float(v) for v in (origin.get("xyz", "0 0 0") if origin is not None else "0 0 0").split()]
        rpy = [float(v) for v in (origin.get("rpy", "0 0 0") if origin is not None else "0 0 0").split()]
        if abs(rpy[0]) > 1e-6 or abs(rpy[1]) > 1e-6:
            raise MountError(f"joint {j.get('name')} has roll/pitch {rpy[:2]}: not a floor-plane mount")
        joints[child] = (parent, xyz[0], xyz[1], rpy[2], j.get("type"))
    roots = [n for n in links if n not in joints]
    if len(roots) != 1:
        raise MountError(f"the URDF has {len(roots)} root links {roots}")
    out = {roots[0]: (0.0, 0.0, 0.0)}

    def pose(name):
        if name not in out:
            parent, x, y, yaw, _ = joints[name]
            px, py, pyaw = pose(parent)
            c, s = math.cos(pyaw), math.sin(pyaw)
            out[name] = (px + c * x - s * y, py + s * x + c * y, pyaw + yaw)
        return out[name]

    for name in links:
        pose(name)
    return out, {child: j[4] for child, j in joints.items()}


def cad_lidar(xml_text, kind="lidar"):
    """(lidar link, its (x, y) from the axle midpoint, ahead sign, track) from a body's CAD: the axle midpoint is the
    mean of the continuous joints' child links (the wheels), the lidar the one link named after the sensor kind
    besides the root, the track the wheels' y distance. The track is the pivot geometry solve_mount needs (the
    car code's drive.wheel_base_m is its mixing constant, not where the wheels are); the lidar's numbers only pick
    ahead / behind and are reported."""
    poses, types = urdf_xy(xml_text)
    wheels = [n for n, t in types.items() if t == "continuous"]
    if len(wheels) != 2:
        raise MountError(f"the URDF has {len(wheels)} continuous (wheel) joints, a differential drive has 2")
    ax = sum(poses[w][0] for w in wheels) / 2
    ay = sum(poses[w][1] for w in wheels) / 2
    named = [n for n in poses if kind in n and n in types]
    if len(named) != 1:
        raise MountError(f"the URDF has {len(named)} links named after {kind!r}: {named}")
    x, y, _ = poses[named[0]]
    track = abs(poses[wheels[0]][1] - poses[wheels[1]][1])
    return named[0], (round(x - ax, 4), round(y - ay, 4)), cad_ahead_sign(x, ax), round(track, 4)


URDF_RE = re.compile(r"hive_description/urdf/[A-Za-z0-9_.-]+\.urdf")


def cited_urdf(root, robot_id):
    """The one URDF the body file robots/<robot_id>.yaml cites (hive_description/urdf/<name>.urdf) when it exists,
    else None (none, several, or missing)."""
    text = (Path(root) / "robots" / f"{robot_id}.yaml").read_text(encoding="utf-8")
    found = sorted(set(URDF_RE.findall(text)))
    if len(found) != 1:
        return None
    path = Path(root) / found[0]
    return path if path.exists() else None


def _wheels(xml_text):
    """(wheel poses [(x, y)], largest wheel cylinder radius) of a URDF with two continuous wheel joints."""
    import xml.etree.ElementTree as ET
    poses, types = urdf_xy(xml_text)
    wheels = [n for n, t in types.items() if t == "continuous"]
    root = ET.fromstring(xml_text)
    radii = []
    for link in root.findall("link"):
        if link.get("name") in wheels:
            radii += [float(c.get("radius")) for c in link.iter("cylinder")]
    if len(wheels) != 2 or not radii:
        raise MountError("the URDF's wheels (2 continuous joints with cylinders) are not there")
    return [poses[w][:2] for w in wheels], max(radii), poses, types


def cad_footprint(xml_text, length_m, width_m):
    """The body's footprint box from the axle midpoint (x ahead, y left), from the CAD: from the wheels' rear (their
    centre less the largest wheel cylinder radius) forward body.length_m, +- width_m / 2 about the wheels' midline.
    {rear_m, front_m, right_m, left_m}. Declared geometry: the base frame of the nav stack is the axle midpoint."""
    wheels, radius, _, _ = _wheels(xml_text)
    axle_x = sum(x for x, _ in wheels) / 2
    rear = min(x for x, _ in wheels) - radius - axle_x
    return {"rear_m": round(rear, 6), "front_m": round(rear + length_m, 6), "right_m": round(-width_m / 2, 6),
            "left_m": round(width_m / 2, 6)}


def cad_reach(xml_text, length_m, width_m, kind="lidar"):
    """The farthest point of the body's footprint from the lidar, from the CAD: the footprint runs from the wheels'
    rear (their centre less the largest cylinder radius of a wheel link) forward body.length_m, +- width_m / 2
    about the wheels' midline; the lidar at its link. Declared geometry, direction free (no mount yaw needed)."""
    wheels, radius, poses, types = _wheels(xml_text)
    rear = min(x for x, _ in wheels) - radius
    mid_y = sum(y for _, y in wheels) / 2
    named = [n for n in poses if kind in n and n in types]
    if len(named) != 1:
        raise MountError(f"the URDF has {len(named)} links named after {kind!r}: {named}")
    lx, ly, _ = poses[named[0]]
    corners = [(x, mid_y + s * width_m / 2) for x in (rear, rear + length_m) for s in (1, -1)]
    return round(max(math.hypot(x - lx, y - ly) for x, y in corners), 4)


def cad_ahead_sign(lidar_x_m, axle_x_m):
    """+1 when the CAD puts the lidar ahead of the axle midpoint, -1 behind; MountError when it sits on it."""
    d = lidar_x_m - axle_x_m
    if abs(d) < 1e-3:
        raise MountError("the CAD puts the lidar on the axle: ahead or behind is not declared")
    return 1 if d > 0 else -1
