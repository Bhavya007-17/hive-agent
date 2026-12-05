"""Phase B5 FIRST CHECK: scan_change against synthetic scans of a standing observer."""
import math

import numpy as np
import pytest

from hive_car_stack import scan_change as sc

BEAMS = 360
INC = 2 * math.pi / BEAMS
RMIN, RMAX = 0.15, 12.0


def room_scan(rng, radius=3.5, noise=0.01, dropout=0.0):
    r = radius + rng.normal(0, noise, BEAMS)
    if dropout:
        r[rng.random(BEAMS) < dropout] = np.inf
    return r


def with_box(scan, centre, half=0.08):
    """The scan with a square of side 2*half at centre (x, y) in front of the wall: every beam whose ray hits it."""
    out = scan.copy()
    cx, cy = centre
    for i in range(BEAMS):
        th = i * INC
        dx, dy = math.cos(th), math.sin(th)
        t0, t1 = 0.0, math.inf
        for d, lo, hi in ((dx, cx - half, cx + half), (dy, cy - half, cy + half)):
            if abs(d) < 1e-12:
                if not lo <= 0.0 <= hi:
                    t0, t1 = 1.0, 0.0
                continue
            a, b = sorted((lo / d, hi / d))
            t0, t1 = max(t0, a), min(t1, b)
        if t0 <= t1 and t0 > 0 and t0 < out[i]:
            out[i] = t0
    return out


def test_background_noise_and_near():
    rng = np.random.default_rng(1)
    bg = sc.background([room_scan(rng) for _ in range(30)], RMIN, RMAX)
    assert bg.scans == 30
    assert 0.006 < bg.noise_m < 0.014        # 1 cm Gaussian noise measured from MAD
    assert np.all(bg.near < 3.5) and np.all(bg.near > 3.4)


def test_box_at_two_metres_is_one_object_with_its_points():
    rng = np.random.default_rng(2)
    bg = sc.background([room_scan(rng) for _ in range(30)], RMIN, RMAX)
    tol = sc.tolerance(bg, 0.05, 3)
    scans = [with_box(room_scan(rng), (2.0, 0.0)) for _ in range(10)]
    per = [sc.scan_objects(bg, s, 0.0, INC, RMIN, RMAX, tol) for s in scans]
    obs = sc.objects(per, 0.15)
    assert len(obs) == 1
    ob = obs[0]
    assert ob.presence == 1.0
    assert abs(ob.range_m - 1.95) < 0.06       # the near face of the box
    assert abs(ob.bearing_deg) < 2.0
    # a 0.16 m face at 1.92 m at 1 deg per beam: 4-5 beams
    assert 4 <= ob.stats["median"] <= 6


def test_something_removed_is_not_new():
    rng = np.random.default_rng(3)
    base = [with_box(room_scan(rng), (1.0, 1.0)) for _ in range(20)]
    bg = sc.background(base, RMIN, RMAX)
    tol = sc.tolerance(bg, 0.05, 3)
    per = [sc.scan_objects(bg, room_scan(rng), 0.0, INC, RMIN, RMAX, tol) for _ in range(5)]
    assert sc.objects(per, 0.15) == []


def test_intermittent_beams_and_noise_give_no_object():
    rng = np.random.default_rng(4)
    bg = sc.background([room_scan(rng, dropout=0.25) for _ in range(30)], RMIN, RMAX)
    tol = sc.tolerance(bg, 0.05, 3)
    per = [sc.scan_objects(bg, room_scan(rng, dropout=0.25), 0.0, INC, RMIN, RMAX, tol) for _ in range(20)]
    assert sc.objects(per, 0.15) == []


def test_tolerance_follows_measured_noise():
    rng = np.random.default_rng(5)
    bg = sc.background([room_scan(rng, noise=0.04) for _ in range(30)], RMIN, RMAX)
    assert sc.tolerance(bg, 0.05, 3) == pytest.approx(3 * bg.noise_m)
    assert sc.tolerance(bg, 0.5, 3) == 0.5


def test_absent_scans_count_as_zero_points():
    rng = np.random.default_rng(6)
    bg = sc.background([room_scan(rng) for _ in range(20)], RMIN, RMAX)
    tol = sc.tolerance(bg, 0.05, 3)
    scans = [with_box(room_scan(rng), (2.0, 0.0)) if i % 2 == 0 else room_scan(rng) for i in range(10)]
    obs = sc.objects([sc.scan_objects(bg, s, 0.0, INC, RMIN, RMAX, tol) for s in scans], 0.15)
    assert len(obs) == 1 and obs[0].presence == 0.5
    assert obs[0].stats["min"] == 0 and obs[0].stats["scans_seen"] == 5


def test_refuses_mismatched_scans():
    with pytest.raises(ValueError):
        sc.background([np.ones(10), np.ones(11)], RMIN, RMAX)
    bg = sc.background([np.ones(10)], RMIN, RMAX)
    with pytest.raises(ValueError):
        sc.foreground(bg, np.ones(11), 0.05, RMIN, RMAX)
