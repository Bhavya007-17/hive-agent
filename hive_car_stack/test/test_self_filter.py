"""B5: the scan self filter (hive_car_stack/self_filter.py): a real car's lidar sees parts of its own body (lidar_01's
Pi stack at 0.13 m). Box mode drops the returns inside the body's CAD footprint (plus a margin) seen through the
measured mount; learn mode drops the beams that return persistently nearer than the body's reach while the car
stands still at the start. Nothing else changes."""
import math

import numpy as np
import pytest

from hive_car_stack import self_filter as sf

BOX = {"rear_m": -0.0325, "front_m": 0.231, "right_m": -0.0835, "left_m": 0.0835}
MOUNT = (0.195, 0.007, -math.pi / 2)    # the lidar ahead of the axle, its +y along the car's heading
ANGLE_MIN, INC, N = -math.pi, math.radians(1.0), 360


def scan_with(points_base, far=2.0):
    """Ranges of a 360-beam scan in the laser frame: `far` everywhere, and the given base-frame points."""
    ranges = np.full(N, far)
    mx, my, myaw = MOUNT
    for bx, by in points_base:
        dx, dy = bx - mx, by - my
        lx = math.cos(myaw) * dx + math.sin(myaw) * dy
        ly = -math.sin(myaw) * dx + math.cos(myaw) * dy
        i = int(round((math.atan2(ly, lx) - ANGLE_MIN) / INC)) % N
        ranges[i] = math.hypot(lx, ly)
    return ranges


def test_box_mode_drops_the_returns_on_the_body_only():
    own = [(0.065, 0.0), (0.0, 0.05)]           # the Pi stack, a standoff: inside the footprint
    wall = [(0.40, 0.0), (0.0, 0.30), (-0.20, 0.06)]  # a wall ahead, one to the left, one behind: outside
    ranges = scan_with(own + wall)
    drop = sf.box_mask(ranges, ANGLE_MIN, INC, 0.05, 12.0, MOUNT, BOX, 0.02)
    out = sf.filtered(ranges, drop)
    kept = {round(r, 3) for r in out if np.isfinite(r) and r < 1.9}
    assert len(kept) == 3 and drop.sum() == 2
    assert np.isinf(out[drop]).all() and np.array_equal(out[~drop], ranges[~drop])


def test_box_mode_keeps_a_return_just_outside_the_margin():
    ranges = scan_with([(0.231 + 0.03, 0.06)])  # 3 cm ahead of the front, margin 2 cm
    assert sf.box_mask(ranges, ANGLE_MIN, INC, 0.05, 12.0, MOUNT, BOX, 0.02).sum() == 0
    ranges = scan_with([(0.231 + 0.01, 0.06)])  # 1 cm ahead: inside the margin
    assert sf.box_mask(ranges, ANGLE_MIN, INC, 0.05, 12.0, MOUNT, BOX, 0.02).sum() == 1


def test_learn_mode_drops_persistent_near_beams():
    rng = np.random.default_rng(1)
    scans = []
    for _ in range(12):
        r = np.full(N, 1.5) + rng.normal(0, 0.004, N)
        r[60:66] = 0.13 + rng.normal(0, 0.002, 6)
        scans.append(r)
    learner = sf.Learner(reach_m=0.245, share=0.5, range_min=0.05, range_max=12.0)
    for r in scans:
        learner.add(r)
    drop = learner.mask()
    assert drop[60:66].all() and drop.sum() == 8      # the beams and their neighbours
    out = sf.filtered(scans[0], drop)
    assert np.isinf(out[60:66]).all() and np.array_equal(out[70:], scans[0][70:])


def test_refusals():
    with pytest.raises(ValueError, match="front_m"):
        sf.box_mask(np.ones(N), ANGLE_MIN, INC, 0.05, 12.0, MOUNT, {**BOX, "front_m": -0.1}, 0.02)
    with pytest.raises(ValueError, match="margin"):
        sf.box_mask(np.ones(N), ANGLE_MIN, INC, 0.05, 12.0, MOUNT, BOX, -0.01)
    with pytest.raises(ValueError, match="no scan"):
        sf.Learner(reach_m=0.245, share=0.5, range_min=0.05, range_max=12.0).mask()
