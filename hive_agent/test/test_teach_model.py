"""The arena sections the agent may read: `perception` (thresholds) and `teach` (taught regions), hive.arena.v1.

Each validator is shown refusing a bad case before the shipped values pass."""
import math

import pytest

from hive_agent.teach import model
from teach_builders import CAMERA_ROBOT, approach_entry, FLOOR_XY, ROBOT, area_entry, floor_entry, floor_project, perception, \
    place_entry, route_entry, teach


# ------------------------------------------------------------------ perception


@pytest.mark.parametrize("changes", [
    {"scan_route__blocked_votes": 6},          # more votes than scans
    {"scan_route__margin_m": 0},
    {"scan_route__min_points": 0},
    {"scan_route__scans": 2.5},
    {"scan_route__baseline_scans": 4},         # fewer than the scans the teach self-check classifies
    {"scan_route__baseline_scans": 7.5},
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
    assert p.scan_route.baseline_scans == 5
    red = p.inspect_area.profile_for("red_block")
    assert red.hue == ((0, 6), (170, 179)) and red.s_min == 100
    assert p.inspect_area.profile_for("green_block") is None
    assert isinstance(p.scan_route.margin_m, float)
    assert (p.navigate_to.arrival_xy_m, p.navigate_to.arrival_yaw_rad) == (0.2, 0.3)


@pytest.mark.parametrize("changes", [
    {"map_area__coverage_target": 0},
    {"map_area__coverage_target": 1.01},                 # more than every cell
    {"map_area__time_budget_s": 601},                    # longer than any envelope's timeout_s
    {"map_area__areas": {}},
    {"map_area__areas": {"Arena": {"x_min": 0, "y_min": 0, "x_max": 4, "y_max": 3}}},  # not an id
    {"map_area__areas__arena__x_max": 0.0},              # empty area
    {"map_area__areas__arena__y_min": 3.5},              # y_min above y_max
    {"map_area__areas__arena__z_max": 1.0},
    {"map_area__margin_m": 1.5},                         # nothing of the 3 m side is left inside the margin
    {"map_area__margin_m": -0.1},
    {"map_area__new_evidence_cells": 0},
    {"map_area__max_probes": 0},
    {"map_area__max_probes": 2.5},
    {"map_area__nav_timeout_ms": 120001},
    {"map_area__backoff_speed_mps": 0},
    {"map_area__sensing_range_m": "8"},
    {"map_area__extra": 1},
])
def test_bad_map_area_policy_is_refused(changes):
    with pytest.raises(model.ArenaDataError):
        model.parse_perception(perception(**changes))


def test_good_map_area_policy_parses_with_its_areas():
    m = model.parse_perception(perception()).map_area
    assert m.coverage_target == 0.95 and m.max_probes == 10 and isinstance(m.time_budget_s, float)
    assert m.area("arena").as_dict() == {"x_min": 0.0, "y_min": 0.0, "x_max": 4.0, "y_max": 3.0}
    assert m.area("garage") is None


def test_perception_without_map_area_parses_with_none():
    data = perception()
    del data["map_area"]
    assert model.parse_perception(data).map_area is None


def test_perception_without_navigate_to_parses_with_none():
    data = perception()
    del data["navigate_to"]
    assert model.parse_perception(data).navigate_to is None


@pytest.mark.parametrize("changes", [
    {"navigate_to_tracked__arrival_xy_m": 0},
    {"navigate_to_tracked__arrival_yaw_rad": 4.0},
    {"navigate_to_tracked__arrival_updates": 0},         # an arrival needs at least one fresh update
    {"navigate_to_tracked__arrival_updates": 2.5},
    {"navigate_to_tracked__coast_scans": 0},             # no coasting: one missed scan would be a loss
    {"navigate_to_tracked__sigma_max_m": 0},
    {"navigate_to_tracked__confirm_v_mps": 0},
    {"navigate_to_tracked__confirm_s": 3.5},             # longer than the guard's timed input (3 s)
    {"navigate_to_tracked__confirm_s": 0},
    {"navigate_to_tracked__nav_timeout_ms": 120001},
    {"navigate_to_tracked__extra": 1},
])
def test_bad_tracked_navigate_to_policy_is_refused(changes):
    with pytest.raises(model.ArenaDataError):
        model.parse_perception(perception(**changes))


def test_tracked_navigate_to_policy_parses_and_is_optional():
    t = model.parse_perception(perception()).navigate_to_tracked
    assert (t.arrival_xy_m, t.arrival_yaw_rad, t.arrival_updates, t.coast_scans) == (0.2, 0.5, 3, 5)
    assert (t.sigma_max_m, t.confirm_v_mps, t.confirm_s) == (0.08, 0.25, 0.3)
    data = perception()
    del data["navigate_to_tracked"]
    assert model.parse_perception(data).navigate_to_tracked is None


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
    _place(note="slam"),                                       # the one note is "tracked" (A10)
    _place(note=""),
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


def test_a_tracked_place_carries_its_note():
    assert _parse(_place(note="tracked")).place("dropoff_zone", ROBOT).note == "tracked"
    assert _parse(_place()).place("dropoff_zone", ROBOT).note is None


# ------------------------------------------------------------------ floors (A11)


@pytest.mark.parametrize("changes", [
    {"floor__min_marks": 4},                 # 4 marks fit any homography exactly: the RMS gate would check nothing
    {"floor__min_marks": 5.0},
    {"floor__max_reprojection_px": 0},
    {"floor__mark_profile__hue": [[40, 30]]},
    {"floor__min_mark_px": 0},
    {"floor__min_mark_gap_px": 0},
    {"floor__extra": 1},
])
def test_bad_floor_policy_is_refused(changes):
    with pytest.raises(model.ArenaDataError):
        model.parse_perception(perception(**changes))


# ------------------------------------------------------------------ A13: search, approach, camera-home


@pytest.mark.parametrize("changes", [
    {"search_object__min_blob_px": 0},
    {"search_object__center_tol_px": 0},
    {"search_object__step_deg": 0},
    {"search_object__max_steps": 0},
    {"search_object__turn_max_s": 10},             # above the guard's longest timed move
    {"search_object__settle_s": -0.1},
    {"approach_object__min_step_s": 0.5},          # above step_s
    {"approach_object__stop_tol_past_px": 0},
    {"approach_object__max_elapsed_s": 0},
    {"approach_object__extra": 1},
    {"camera_home__min_matches": 3},               # a homography needs 4
    {"camera_home__max_offset_px": 0},
])
def test_bad_a13_policy_is_refused(changes):
    with pytest.raises(model.ArenaDataError):
        model.parse_perception(perception(**changes))


def test_a13_policies_parse_and_are_optional():
    p = model.parse_perception(perception())
    assert (p.search_object.center_tol_px, p.search_object.step_deg, p.search_object.max_steps) == (20, 45, 8)
    assert (p.approach_object.stop_tol_before_px, p.approach_object.step_s) == (8, 0.4)
    assert (p.camera_home.max_offset_px, p.camera_home.min_matches) == (4.0, 25)
    data = perception()
    for key in ("search_object", "approach_object", "camera_home"):
        del data[key]
    bare = model.parse_perception(data)
    assert bare.search_object is None and bare.approach_object is None and bare.camera_home is None


@pytest.mark.parametrize("bad, expect", [
    (approach_entry(stop_row=480), "outside"),
    (approach_entry(stop_row=-1), "stop_row"),
    (approach_entry(standoff_m=0), "standoff_m"),
    (approach_entry(camera_epoch="20261202T120000Z-abc123"), "camera_epoch"),   # a mount property: no epoch
])
def test_bad_approach_is_refused(bad, expect):
    with pytest.raises(model.ArenaDataError, match=expect):
        model.parse_teach(teach(approaches={CAMERA_ROBOT: bad}), "laptop")


def test_an_approach_parses_and_looks_up():
    t = model.parse_teach(teach(approaches={CAMERA_ROBOT: approach_entry()}), "laptop")
    a = t.approach(CAMERA_ROBOT)
    assert (a.stop_row, a.standoff_m, a.label) == (305, 0.30, "red_block") and t.approach(ROBOT) is None
    with pytest.raises(model.ArenaDataError, match="taught on profile laptop"):
        model.parse_teach(teach(approaches={CAMERA_ROBOT: approach_entry()}), "desktop")


def test_floor_policy_parses_and_is_optional():
    f = model.parse_perception(perception()).floor
    assert (f.max_reprojection_px, f.min_marks, f.min_mark_px, f.min_mark_gap_px) == (2.5, 5, 8, 4)
    assert f.mark_profile.to_profile().hue == ((20, 35),)
    data = perception()
    del data["floor"]
    assert model.parse_perception(data).floor is None


def _floor(entry):
    return teach(floors={CAMERA_ROBOT: entry})


def _edited_h():
    entry = floor_entry()
    entry["h_px_to_m"] = [list(row) for row in entry["h_px_to_m"]]
    entry["h_px_to_m"][0][2] += 1e-3   # a hand-edited H: no longer the fit of the marks
    return entry


def _marks(entry, fn):
    return {**entry, "marks": fn(entry["marks"])}


@pytest.mark.parametrize("bad, expect", [
    (_floor(floor_entry(rms_px=0.01)), "rms_px"),                                  # not the RMS of the marks
    (_floor(_edited_h()), "h_px_to_m"),
    (_floor(_marks(floor_entry(), lambda m: m[:3])), "at least"),
    (_floor(_marks(floor_entry(), lambda m: [{**m[0], "px": [700.0, 10.0]}] + m[1:])), "outside"),
    (_floor(_marks(floor_entry(), lambda m: m[:4] + [m[0]])), "twice"),
    (_floor(floor_entry(profile="desktop")), "profile"),
    (_floor(floor_entry(evidence="observed")), "evidence"),
    (_floor(floor_entry(mode="auto")), "mode"),
    (_floor({**floor_entry(), "extra": 1}), "extra"),
    (_floor({**floor_entry(), "h_px_to_m": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]}), "h_px_to_m"),
    (teach(floors={"Rover_C": floor_entry()}), "robot id"),
])
def test_bad_floor_is_refused(bad, expect):
    with pytest.raises(model.ArenaDataError, match=expect):
        _parse(bad)


def test_a_floor_parses_and_maps_pixels_to_metres():
    from hive_agent.skills import floor
    t = _parse(_floor(floor_entry()))
    f = t.floor(CAMERA_ROBOT)
    assert len(f.marks) == len(FLOOR_XY) and f.mode == "blobs" and f.rms_px < 1.0
    assert floor.to_floor(f.h_px_to_m, floor_project(3.4, 2.4)) == pytest.approx((3.4, 2.4), abs=0.01)
    assert t.floor(ROBOT) is None
    assert _parse(teach()).floors == {}