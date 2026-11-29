"""scan_route's classifier (hive_agent.skills.scan_classify) on synthetic scans; the recorded emulated scans are in
test_scan_recorded.py. Never "clear" on missing, malformed or stale data."""
import math

import pytest

from hive_agent.skills import scan_classify as sc
from hive_agent.teach import model
from teach_builders import route_entry

N = 360
GEOM = {"angle_min_rad": -math.pi, "angle_increment_rad": 2 * math.pi / N, "beams": N}
BEAMS = tuple(range(20, 40))
BASE = tuple(1.5 for _ in BEAMS)
PARAMS = model.ScanRouteParams(scans=5, baseline_scans=5, blocked_votes=3, min_points=3, margin_m=0.10)


def route(beams=BEAMS, baseline=BASE, distance=(0.5, 2.0)):
    return model.RouteTeach.model_validate(route_entry(beams=beams, baseline=baseline, distance_m=list(distance),
                                                       scan=dict(GEOM)))


def scan(stamp, overrides=None, fill=1.5):
    ranges = [fill] * N
    for i, v in (overrides or {}).items():
        ranges[i] = v
    return {"header": {"stamp": {"sec": 100 + stamp, "nanosec": 0}, "frame_id": "laser"},
            "angle_min": GEOM["angle_min_rad"], "angle_max": math.pi, "angle_increment": GEOM["angle_increment_rad"],
            "range_min": 0.15, "range_max": 12.0, "ranges": ranges}


def scans(blocked_in=(), closer=None, n=5):
    closer = closer if closer is not None else {i: 1.0 for i in (25, 26, 27, 28)}
    return [scan(k, closer if k in blocked_in else None) for k in range(n)]


def test_clear():
    v = sc.classify(scans(), route(), PARAMS)
    assert (v.status, v.votes, v.counts) == ("clear", 0, (0, 0, 0, 0, 0))


def test_blocked_needs_three_of_five():
    assert sc.classify(scans(blocked_in=(0, 2, 4)), route(), PARAMS).status == "blocked"
    v = sc.classify(scans(blocked_in=(0, 2)), route(), PARAMS)
    assert (v.status, v.votes) == ("clear", 2)


def test_min_points_and_margin():
    two = {25: 1.0, 26: 1.0}
    assert sc.classify(scans(blocked_in=range(5), closer=two), route(), PARAMS).status == "clear"
    shallow = {i: 1.45 for i in (25, 26, 27, 28)}  # 5 cm closer: inside the 0.10 m margin
    assert sc.classify(scans(blocked_in=range(5), closer=shallow), route(), PARAMS).status == "clear"


def test_only_returns_inside_the_distance_range_count():
    r = route(baseline=tuple(3.0 for _ in BEAMS), distance=(0.5, 2.0))
    beyond = {i: 2.5 for i in (25, 26, 27, 28)}   # closer than baseline but beyond 2.0 m
    near = {i: 0.3 for i in (25, 26, 27, 28)}     # closer than the region's 0.5 m
    inside = {i: 1.2 for i in (25, 26, 27, 28)}
    assert sc.classify([scan(k, beyond, 3.0) for k in range(5)], r, PARAMS).status == "clear"
    assert sc.classify([scan(k, near, 3.0) for k in range(5)], r, PARAMS).status == "clear"
    assert sc.classify([scan(k, inside, 3.0) for k in range(5)], r, PARAMS).status == "blocked"


def test_a_return_where_the_baseline_had_none_counts():
    base = tuple(None if i in (25, 26, 27, 28) else 1.5 for i in BEAMS)
    s = [scan(k, {i: 1.8 for i in (25, 26, 27, 28)}) for k in range(5)]
    assert sc.classify(s, route(baseline=base), PARAMS).status == "blocked"


def test_beams_outside_the_region_never_count():
    outside = {i: 0.6 for i in (100, 101, 102, 103)}
    assert sc.classify(scans(blocked_in=range(5), closer=outside), route(), PARAMS).status == "clear"


@pytest.mark.parametrize("make, reason", [
    (lambda: scans(n=4), "4 of 5 scans"),
    (lambda: [scan(0)] * 5, "stale"),
    (lambda: [scan(k, fill=None) for k in range(5)], "returns"),
    (lambda: [dict(scan(k), ranges=[1.5] * 10) for k in range(5)], "beams"),
    (lambda: [dict(scan(k), angle_increment=0.02) for k in range(5)], "geometry"),
    (lambda: [{k2: v for k2, v in scan(k).items() if k2 != "ranges"} for k in range(5)], "ranges"),
    (lambda: [None] * 5, "not a scan"),
])
def test_missing_malformed_or_stale_data_is_unknown_never_clear(make, reason):
    v = sc.classify(make(), route(), PARAMS)
    assert v.status == "unknown", v
    assert reason in v.reason, v.reason


def test_values_drop_inf_nan_null_and_below_range_min():
    msg = scan(0, {20: None, 21: float("inf"), 22: float("nan"), 23: 0.1, 24: "x"})
    vals = sc.scan_values(msg, model.ScanGeometry(**GEOM))
    assert vals[20:25] == [None, None, None, None, None]
    assert vals[25] == 1.5


def test_region_beams_with_and_without_wrap():
    g = model.ScanGeometry(**GEOM)
    beams = sc.region_beams(g, (-180.0, -171.0))
    assert beams[0] == 0 and len(beams) == 10
    wrap = sc.region_beams(g, (175.0, -175.0))
    assert wrap == (0, 1, 2, 3, 4, 5, 355, 356, 357, 358, 359)
    assert sc.region_beams(g, (10.2, 10.7)) == ()


def test_baseline_is_the_median_and_none_only_when_no_scan_had_a_return():
    # A11 run 1: the driver's angle binning left wall beams empty in 8 of 15 baseline scans. A None baseline counts
    # every later return in the band as closer, so a beam that returned at all keeps its surface (beam 21: 2 of 5)
    a = [scan(k, {20: 1.0 + 0.1 * k, 21: None if k < 3 else 2.0, 23: None}) for k in range(5)]
    g = model.ScanGeometry(**GEOM)
    values = [sc.scan_values(m, g) for m in a]
    base = sc.baseline_of(values, (20, 21, 22, 23))
    assert base == (pytest.approx(1.2), pytest.approx(2.0), pytest.approx(1.5), None)
