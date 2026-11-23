"""The arena sections the agent may read: `perception` (thresholds) and `teach` (taught regions), hive.arena.v1.

Each validator is shown refusing a bad case before the shipped values pass."""
import math

import pytest

from hive_agent.teach import model
from teach_builders import CAMERA_ROBOT, ROBOT, area_entry, perception, place_entry, route_entry, teach


# ------------------------------------------------------------------ perception


@pytest.mark.parametrize("changes", [
    {"scan_route__blocked_votes": 6},          # more votes than scans
    {"scan_route__margin_m": 0},
    {"scan_route__min_points": 0},
    {"scan_route__scans": 2.5},
    {"scan_route__margin_m": "0.1"},           # a string is not a number
    {"freshness__periods": -1},
    {"inspect_area__hsv_profiles__red__hue": [[10, 5]]},
    {"inspect_area__hsv_profiles__red__hue": [[0, 180]]},
    {"inspect_area__hsv_profiles__red__s_min": 300},
    {"inspect_area__labels__green_block": "green"},   # no such hsv profile
    {"inspect_area__min_blob_fraction": 0},
    {"inspect_area__min_blob_fraction": 1.5},
    {"inspect_area__morph_kernel_px": 0},
    {"capture_image__min_pixel_std": -1},
    {"scan_route__extra": 1},
    {"navigate_to__arrival_xy_m": 0},
    {"navigate_to__arrival_yaw_rad": 4.0},               # more than half a turn tolerates any heading
    {"navigate_to__nav_timeout_ms": 120001},             # longer than one nav mission may run (step_plan)
    {"navigate_to__path_timeout_ms": 0},
    {"navigate_to__nav_timeout_ms": 6.5e4},
])
def test_bad_perception_is_refused(changes):
    with pytest.raises(model.ArenaDataError):
        model.parse_perception(perception(**changes))


def test_good_perception_parses_and_exposes_profiles():
    p = model.parse_perception(perception())
    assert p.scan_route.scans == 5 and p.scan_route.margin_m == pytest.approx(0.10)
    red = p.inspect_area.profile_for("red_block")
    assert red.hue == ((0, 6), (170, 179)) and red.s_min == 100
    assert p.inspect_area.profile_for("green_block") is None
    assert isinstance(p.scan_route.margin_m, float)
    assert (p.navigate_to.arrival_xy_m, p.navigate_to.arrival_yaw_rad) == (0.2, 0.3)


def test_perception_without_navigate_to_parses_with_none():
    data = perception()
    del data["navigate_to"]
    assert model.parse_perception(data).navigate_to is None


# ------------------------------------------------------------------ teach


def _parse(t, profile="laptop"):
    return model.parse_teach(t, profile)


@pytest.mark.parametrize("bad", [
    teach(routes={"corridor": {ROBOT: route_entry(profile="desktop")}}),             # another profile's entry
    teach(routes={"corridor": {ROBOT: route_entry(evidence="observed")}}),           # laptop teach is emulated
    teach(routes={"corridor": {ROBOT: route_entry(beams=(1, 2), baseline=(1.0,))}}),  # lengths differ
    teach(routes={"corridor": {ROBOT: route_entry(beams=(359, 360), baseline=(1.0, 1.0))}}),  # beam out of range
    teach(routes={"corridor": {ROBOT: route_entry(beams=(), baseline=())}}),         # empty region
    teach(routes={"corridor": {ROBOT: route_entry(distance_m=[2.0, 1.0])}}),
    teach(routes={"corridor": {ROBOT: route_entry(bearing_deg=[-190.0, 10.0])}}),
    teach(routes={"corridor": {ROBOT: route_entry(baseline=(1.5, -1.0, None, 1.7))}}),
    teach(routes={"Corridor": {ROBOT: route_entry()}}),                               # id pattern
    teach(routes={"corridor": {ROBOT: route_entry(record_sha256="xyz")}}),
    teach(areas={"work_area": {CAMERA_ROBOT: area_entry(polygon=((1, 1), (5, 5)))}}),  # 2 vertices
    teach(areas={"work_area": {CAMERA_ROBOT: area_entry(polygon=((1, 1), (500, 5), (5, 50)))}}),  # outside image
    teach(areas={"work_area": {CAMERA_ROBOT: area_entry(polygon=((1, 1), (2, 2), (3, 3)))}}),  # zero area
    teach(areas={"work_area": {CAMERA_ROBOT: area_entry(profile="desktop")}}),
    teach(areas={"work_area": {CAMERA_ROBOT: {**area_entry(), "extra": 1}}}),
])
def test_bad_teach_is_refused(bad):
    with pytest.raises(model.ArenaDataError):
        _parse(bad)


def test_desktop_teach_may_not_be_emulated():
    with pytest.raises(model.ArenaDataError):
        _parse(teach(routes={"corridor": {ROBOT: route_entry(profile="desktop", evidence="emulated")}}), "desktop")
    ok = _parse(teach(routes={"corridor": {ROBOT: route_entry(profile="desktop")}}), "desktop")
    assert ok.route("corridor", ROBOT).evidence == "observed"


def test_good_teach_parses_and_looks_up():
    t = _parse(teach(routes={"corridor": {ROBOT: route_entry()}},
                     areas={"work_area": {CAMERA_ROBOT: area_entry()},
                            "pickup_zone": {CAMERA_ROBOT: area_entry(polygon=((20, 20), (60, 20), (60, 60)))}}))
    r = t.route("corridor", ROBOT)
    assert r.beams == (10, 11, 12, 13) and r.baseline_m == (1.5, 1.6, None, 1.7)
    assert t.route("corridor", "other") is None and t.route("other", ROBOT) is None
    assert t.area("work_area", CAMERA_ROBOT).polygon_px[0] == (10.0, 10.0)
    assert set(t.areas_of(CAMERA_ROBOT)) == {"work_area", "pickup_zone"}
    assert t.areas_of(ROBOT) == {}


def test_empty_teach_is_allowed():
    assert _parse(None).routes == {} and _parse(teach()).areas == {} and _parse(teach()).places == {}


# ------------------------------------------------------------------ places (A6)


def _place(**changes):
    return teach(places={"dropoff_zone": {ROBOT: place_entry(**changes)}})


@pytest.mark.parametrize("bad", [
    _place(frame_id="odom"),                                   # a place is a map pose
    _place(pose=(0.0, 0.0, 3.5)),                              # yaw outside [-pi, pi]
    _place(pose=(float("nan"), 0.0, 0.0)),
    _place(pose=(0.0, "1", 0.0)),
    _place(epoch=-1),
    _place(epoch=True),
    _place(epoch=2.0),
    _place(map={"id": "m", "path": "m.pgm", "sha256": "xyz"}),
    _place(map={"id": "bad id", "path": "m.pgm", "sha256": "c" * 64}),
    _place(map={"id": "m", "path": "", "sha256": "c" * 64}),
    _place(profile="desktop"),                                 # another profile's entry
    _place(evidence="observed"),
    teach(places={"Dropoff": {ROBOT: place_entry()}}),         # id pattern
    teach(places={"dropoff_zone": {ROBOT: {**place_entry(), "extra": 1}}}),
    teach(places={"dropoff_zone": {ROBOT: {**place_entry(), "pose": {"x": 1.0, "y": 2.0}}}}),  # no yaw
    teach(places={"dropoff_zone": {ROBOT: {k: v for k, v in place_entry().items() if k != "epoch"}}}),
])
def test_bad_place_is_refused(bad):
    with pytest.raises(model.ArenaDataError):
        _parse(bad)


def test_a_place_parses_and_looks_up():
    t = _parse(teach(places={"dropoff_zone": {ROBOT: place_entry()},
                             "pickup_zone": {ROBOT: place_entry(pose=(-2, 0, -math.pi), epoch=0)}}))
    p = t.place("dropoff_zone", ROBOT)
    assert (p.frame_id, p.pose.x, p.pose.y, p.epoch) == ("map", 1.25, -0.5, 3)
    assert p.pose.yaw == pytest.approx(math.pi / 2) and p.map.sha256 == "c" * 64
    assert t.place("pickup_zone", ROBOT).pose.yaw == pytest.approx(-math.pi)
    assert t.place("dropoff_zone", "other") is None and t.place("work_area", ROBOT) is None
