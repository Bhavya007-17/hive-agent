"""Test fixture of the track core: the recorded emulator scans with truth (scripts/track_record.py) and the
observer's map as the laptop arena rasterized (emulated geometry, test-only: no node reads this).

The map is what the observer's SLAM map holds when tracking starts: the arena walls, divider, crate, post and block,
camera_01 parked at its start pose and the tracked car at its initial pose (the dropoff mark), 0.05 m cells, unknown
outside the walls. The laser pose is the observer's truth composed with its lidar mount (yaw pi).
"""
import dataclasses
import gzip
import json
import math
from pathlib import Path

import numpy as np
import yaml

from hive_car_stack import track_core as tc

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
RECORDING = HERE / "data" / "track_rec_laptop.json.gz"
ARENA = ROOT / "arena" / "arena.laptop.yaml"
RES = 0.05
MOUNT_YAW = math.pi  # robots/lidar_01.emulated.yaml lidar.mount_yaw_rad
NOISE_SIGMA = 0.015  # robots/lidar_01.emulated.yaml lidar.noise_sigma_m
GRIPPER = tc.Box(0.26, 0.22)  # robots/gripper_01.emulated.yaml body.length_m / width_m
CAMERA_CAR = tc.Box(0.26, 0.22)  # camera_01's emulated footprint (robots/camera_01.emulated.yaml)
INITIAL = (0.55, 0.55, 0.0)  # arena start_poses gripper_01: where it stood while the observer mapped
CAMERA_PARKED = (1.8, 2.5, 0.0)


def load_recording():
    with gzip.open(RECORDING, "rt") as handle:
        return json.load(handle)


# A11 gate run 12's L3 end scene (runs/selfcheck/a11/20261130T005139): 60 scans of the emulator's own lidar model
# (hive_car_emulator.lidar.simulate_scan from lidar_01's truth, seeds 0-59: its phase, binning and dropout), the
# laser's TF pose the live tracker used, the car's and the block's truth (runs/scratch/a11/s172_record.py)
A11_RUN12_L3 = HERE / "data" / "track_a11_run12_l3.json.gz"


def load_a11_run12_l3():
    with gzip.open(A11_RUN12_L3, "rt") as handle:
        return json.load(handle)


def arena():
    return yaml.safe_load(ARENA.read_text())


def boundary(doc=None):
    b = (doc or arena())["boundary"]
    return (b["x_min"], b["y_min"], b["x_max"], b["y_max"])


def rasterize(doc=None, tracked_at=INITIAL):
    doc = doc or arena()
    x0, y0, x1, y1 = boundary(doc)
    pad = 0.2
    w, h = int(round((x1 - x0 + 2 * pad) / RES)), int(round((y1 - y0 + 2 * pad) / RES))
    grid = tc.Grid(np.full((h, w), -1, dtype=np.int16), RES, x0 - pad, y0 - pad)
    xs, ys = grid.centres()
    data = grid.data.copy()
    inside = (xs > x0) & (xs < x1) & (ys > y0) & (ys < y1)
    data[inside] = 0
    ring = (~inside) & (xs > x0 - 0.06) & (xs < x1 + 0.06) & (ys > y0 - 0.06) & (ys < y1 + 0.06)
    data[ring] = 100

    def box(cx, cy, sx, sy, yaw=0.0):
        pts = np.stack([xs.ravel(), ys.ravel()], axis=1)
        m = tc.Box(sx, sy).contains(pts, cx, cy, yaw, margin=RES / 2).reshape(data.shape)
        data[m] = 100

    for wall in doc.get("walls", []):
        (ax, ay), (bx, by) = wall["from"], wall["to"]
        length = math.hypot(bx - ax, by - ay)
        box((ax + bx) / 2, (ay + by) / 2, length, wall["thickness_m"], math.atan2(by - ay, bx - ax))
    for ob in doc.get("obstacles", []):
        if ob["shape"] == "box":
            box(ob["center"][0], ob["center"][1], ob["size"][0], ob["size"][1], ob.get("yaw", 0.0))
        else:
            m = np.hypot(xs - ob["center"][0], ys - ob["center"][1]) <= ob["radius_m"] + RES / 2
            data[m] = 100
    for bl in doc.get("blocks", []):
        box(bl["center"][0], bl["center"][1], bl["size_m"], bl["size_m"], bl.get("yaw", 0.0))
    box(CAMERA_PARKED[0], CAMERA_PARKED[1], CAMERA_CAR.length_m, CAMERA_CAR.width_m, CAMERA_PARKED[2])
    if tracked_at is not None:
        box(tracked_at[0], tracked_at[1], GRIPPER.length_m, GRIPPER.width_m, tracked_at[2])
    return tc.Grid(data, RES, grid.origin_x, grid.origin_y)


def static_map(clearance_m=0.10, clear_margin_m=0.10, initial=INITIAL):
    return tc.StaticMap.build(rasterize(), boundary(), clearance_m, GRIPPER, initial, clear_margin_m)


def truth_at(segment, wall, car):
    """The car's truth (x, y, yaw) interpolated at a wall time (by the samples' arrival times)."""
    samples = segment["truth"]
    ts = np.array([s["arrival"] for s in samples])
    i = int(np.searchsorted(ts, wall))
    if i <= 0:
        s = samples[0]["cars"][car]
        return s["x"], s["y"], s["yaw"]
    if i >= len(samples):
        s = samples[-1]["cars"][car]
        return s["x"], s["y"], s["yaw"]
    a, b = samples[i - 1], samples[i]
    f = (wall - a["arrival"]) / max(1e-9, b["arrival"] - a["arrival"])
    pa, pb = a["cars"][car], b["cars"][car]
    yaw = pa["yaw"] + f * tc.wrap(pb["yaw"] - pa["yaw"])
    return pa["x"] + f * (pb["x"] - pa["x"]), pa["y"] + f * (pb["y"] - pa["y"]), tc.wrap(yaw)


def laser_pose(segment, wall, observer):
    x, y, yaw = truth_at(segment, wall, observer)
    return x, y, tc.wrap(yaw + MOUNT_YAW)


def points_of(segment, scan, observer):
    pose = laser_pose(segment, scan["tick_wall"], observer)
    ranges = [r if r >= 0 else float("inf") for r in scan["ranges"]]
    return tc.scan_points(ranges, scan["angle_min"], scan["angle_increment"], scan["range_min"], scan["range_max"],
                          pose)


def segment(doc, name):
    for seg in doc["segments"]:
        if seg["name"] == name:
            return seg
    raise KeyError(name)


def events(seg):
    """The segment's scans and commands in wall-time order: ("scan", t, scan) / ("cmd", t, (v, w))."""
    out = [("scan", s["tick_wall"], s) for s in seg["scans"]]
    out += [("cmd", c["arrival"], (c["v"], c["w"])) for c in seg["cmd"]]
    return sorted(out, key=lambda e: e[1])


def params(**overrides):
    return tc.TrackParams(box=GRIPPER, cluster=tc.ClusterParams(noise_sigma_m=NOISE_SIGMA), **overrides)


def run_track(doc, seg, initial=None, sigma_xy=0.10, confirmed=True, track_params=None, smap=None):
    """Run the tracker over a segment from the tracked car's truth at the first scan (or `initial`); returns
    [(t, state, observation, truth)] per scan."""
    observer, tracked = doc["observer"], doc["tracked"]
    tp = track_params or params()
    smap = smap or static_map()
    first = seg["scans"][0]["tick_wall"]
    pose = initial or truth_at(seg, first, tracked)
    state = dataclasses.replace(tc.initial_state(pose, first - 1e-3, sigma_xy=sigma_xy), confirmed=confirmed)
    cmd, cmd_t, out = (0.0, 0.0), None, []
    for kind, t, payload in events(seg):
        if kind == "cmd":
            state = tc.predict(state, t, cmd if cmd_t is not None and t - cmd_t <= 0.25 else (0.0, 0.0), tp)
            cmd, cmd_t = payload, t
            continue
        use = cmd if cmd_t is not None and t - cmd_t <= 0.25 else (0.0, 0.0)
        state = tc.predict(state, t, use, tp)
        sp = points_of(seg, payload, observer)
        state, ob = tc.observe(state, sp, smap, tp, t)
        out.append((t, state, ob, truth_at(seg, t, tracked)))
    return out
