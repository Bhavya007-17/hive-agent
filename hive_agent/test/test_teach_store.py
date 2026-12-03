"""hive_agent.teach.store: the agent reads only `perception` and `teach` of an arena file; teach writes replace only
the file's last `teach:` block and keep every other byte."""
from pathlib import Path

import pytest
import yaml

from hive_agent.teach import model, store
from teach_builders import CAMERA_ROBOT, FLOOR_XY, PERCEPTION, ROBOT, approach_entry, area_entry, floor_entry, \
    floor_project, \
    place_entry, route_entry

WORLD = """# header comment kept
schema: hive.arena.v1
profile: laptop
evidence: emulated
blocks:
  - {id: secret_block, label: red_block, center: [1, 2]}   # emulator truth: never read by the agent
start_poses:
  rover_a: {x: 1.0, y: 2.0, yaw: 0.0}
"""


def make(tmp_path, text):
    (tmp_path / "arena").mkdir(exist_ok=True)
    path = tmp_path / "arena" / "arena.laptop.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def with_perception(text=WORLD):
    return text + yaml.safe_dump({"perception": PERCEPTION}, sort_keys=False, default_flow_style=None)


def test_view_exposes_only_perception_and_teach(tmp_path):
    make(tmp_path, with_perception())
    view = store.load_view(tmp_path, "laptop")
    assert view.perception.scan_route.scans == 5
    assert view.teach.routes == {} and view.teach.areas == {}
    assert not hasattr(view, "blocks") and "secret_block" not in repr(view)


@pytest.mark.parametrize("text, expect", [
    (WORLD, "no perception section"),
    (with_perception() + "teach: {routes: {c: {rover_a: {profile: desktop}}}}\n", "teach"),
    ("a: 1\na: 2\n", "duplicate key"),
])
def test_view_refuses(tmp_path, text, expect):
    make(tmp_path, text)
    with pytest.raises(model.ArenaDataError, match=expect):
        store.load_view(tmp_path, "laptop")


def test_view_refuses_a_missing_file(tmp_path):
    with pytest.raises(model.ArenaDataError, match="no arena file"):
        store.load_view(tmp_path, "desktop")


def test_write_appends_then_replaces_only_the_teach_block(tmp_path):
    path = make(tmp_path, with_perception())
    before = path.read_text(encoding="utf-8")
    store.write_entry(tmp_path, "laptop", "routes", "corridor", ROBOT, route_entry())
    after = path.read_text(encoding="utf-8")
    assert after.startswith(before)
    store.write_entry(tmp_path, "laptop", "areas", "work_area", CAMERA_ROBOT, area_entry())
    store.write_entry(tmp_path, "laptop", "routes", "corridor", ROBOT, route_entry(baseline=(2.0, 2.0, 2.0, 2.0)))
    final = path.read_text(encoding="utf-8")
    assert final.startswith(before) and final.count("\nteach:") == 1
    view = store.load_view(tmp_path, "laptop")
    assert view.teach.route("corridor", ROBOT).baseline_m == (2.0, 2.0, 2.0, 2.0)
    assert view.teach.area("work_area", CAMERA_ROBOT) is not None


@pytest.mark.parametrize("entry, expect", [
    (route_entry(profile="desktop"), "never copied"),
    (route_entry(beams=(1,), baseline=()), "baseline"),
])
def test_write_refuses_a_bad_entry_and_leaves_the_file(tmp_path, entry, expect):
    path = make(tmp_path, with_perception())
    before = path.read_text(encoding="utf-8")
    with pytest.raises(model.ArenaDataError, match=expect):
        store.write_entry(tmp_path, "laptop", "routes", "corridor", ROBOT, entry)
    assert path.read_text(encoding="utf-8") == before


def test_write_refuses_when_teach_is_not_the_last_section(tmp_path):
    path = make(tmp_path, with_perception() + "teach: {routes: {}, areas: {}}\nzones: []\n")
    before = path.read_text(encoding="utf-8")
    with pytest.raises(model.ArenaDataError, match="last"):
        store.write_entry(tmp_path, "laptop", "routes", "corridor", ROBOT, route_entry())
    assert path.read_text(encoding="utf-8") == before


def test_a_place_is_written_beside_routes_and_areas(tmp_path):
    path = make(tmp_path, with_perception())
    before = path.read_text(encoding="utf-8")
    store.write_entry(tmp_path, "laptop", "routes", "corridor", ROBOT, route_entry())
    store.write_entry(tmp_path, "laptop", "places", "dropoff_zone", ROBOT, place_entry())
    store.write_entry(tmp_path, "laptop", "places", "dropoff_zone", ROBOT, place_entry(epoch=4))
    final = path.read_text(encoding="utf-8")
    assert final.startswith(before) and final.count("\nteach:") == 1
    view = store.load_view(tmp_path, "laptop")
    assert view.teach.place("dropoff_zone", ROBOT).epoch == 4 and view.teach.route("corridor", ROBOT) is not None


def test_write_refuses_a_bad_place_and_leaves_the_file(tmp_path):
    path = make(tmp_path, with_perception())
    before = path.read_text(encoding="utf-8")
    with pytest.raises(model.ArenaDataError, match="frame_id"):
        store.write_entry(tmp_path, "laptop", "places", "dropoff_zone", ROBOT, place_entry(frame_id="odom"))
    assert path.read_text(encoding="utf-8") == before


def test_write_refuses_an_unknown_kind(tmp_path):
    make(tmp_path, with_perception())
    with pytest.raises(ValueError):
        store.write_entry(tmp_path, "laptop", "zones", "x", ROBOT, {})
    with pytest.raises(ValueError):   # a floor has no section id: write_floor
        store.write_entry(tmp_path, "laptop", "floors", "x", ROBOT, floor_entry())


# ------------------------------------------------------------------ floors (A11)


def _wrong_mark():
    xy = list(FLOOR_XY)
    xy[2] = (xy[2][0], xy[2][1] + 0.3)   # a typed coordinate 0.3 m off
    px = [floor_project(x, y) for x, y in FLOOR_XY]
    return floor_entry(xy=xy, px=px)


def _no_floor_policy():
    data = {k: v for k, v in PERCEPTION.items() if k != "floor"}
    return WORLD + yaml.safe_dump({"perception": data}, sort_keys=False, default_flow_style=None)


@pytest.mark.parametrize("text, entry, expect", [
    (None, _wrong_mark(), r"RMS .* above perception.floor.max_reprojection_px"),
    (None, floor_entry(xy=FLOOR_XY[:4]), r"4 marks, perception.floor.min_marks is 5"),
    (None, floor_entry(rms_px=0.0), "rms_px"),
    (_no_floor_policy(), floor_entry(), "perception.floor"),
])
def test_write_floor_refuses_and_leaves_the_file(tmp_path, text, entry, expect):
    path = make(tmp_path, text or with_perception())
    before = path.read_text(encoding="utf-8")
    with pytest.raises(model.ArenaDataError, match=expect):
        store.write_floor(tmp_path, "laptop", CAMERA_ROBOT, entry)
    assert path.read_text(encoding="utf-8") == before


def test_a_floor_is_written_and_kept_by_later_writes(tmp_path):
    path = make(tmp_path, with_perception())
    before = path.read_text(encoding="utf-8")
    store.write_floor(tmp_path, "laptop", CAMERA_ROBOT, floor_entry())
    store.write_entry(tmp_path, "laptop", "areas", "pickup_zone", CAMERA_ROBOT, area_entry())
    store.write_entry(tmp_path, "laptop", "routes", "corridor", ROBOT, route_entry())
    final = path.read_text(encoding="utf-8")
    assert final.startswith(before) and final.count("\nteach:") == 1
    view = store.load_view(tmp_path, "laptop")
    f = view.teach.floor(CAMERA_ROBOT)
    assert f is not None and f.rms_px < 1.0 and len(f.marks) == len(FLOOR_XY)
    assert view.teach.area("pickup_zone", CAMERA_ROBOT) is not None
    # a re-teach replaces the floor
    store.write_floor(tmp_path, "laptop", CAMERA_ROBOT, floor_entry(noise_px=0.0))
    assert store.load_view(tmp_path, "laptop").teach.floor(CAMERA_ROBOT).rms_px < 1e-6


# ------------------------------------------------------------------ approaches (A13)


def _without(section):
    data = {k: v for k, v in PERCEPTION.items() if k != section}
    return WORLD + yaml.safe_dump({"perception": data}, sort_keys=False, default_flow_style=None)


@pytest.mark.parametrize("text, entry, expect", [
    (_without("approach_object"), approach_entry(), "perception.approach_object"),
    (None, approach_entry(label="green_block"), "label green_block has no colour profile"),
    (None, approach_entry(stop_row=471), r"8 rows above the frame's last row, under .*stop_tol_past_px 8 \+ 1"),
    (None, approach_entry(stop_row=480), "outside"),
])
def test_write_approach_refuses_and_leaves_the_file(tmp_path, text, entry, expect):
    path = make(tmp_path, text or with_perception())
    before = path.read_text(encoding="utf-8")
    with pytest.raises(model.ArenaDataError, match=expect):
        store.write_approach(tmp_path, "laptop", CAMERA_ROBOT, entry)
    assert path.read_text(encoding="utf-8") == before


def test_an_approach_is_written_and_kept_by_later_writes(tmp_path):
    make(tmp_path, with_perception())
    store.write_approach(tmp_path, "laptop", CAMERA_ROBOT, approach_entry(stop_row=470))   # 9 rows to the edge: ok
    store.write_floor(tmp_path, "laptop", CAMERA_ROBOT, floor_entry())
    store.write_entry(tmp_path, "laptop", "areas", "pickup_zone", CAMERA_ROBOT, area_entry())
    view = store.load_view(tmp_path, "laptop")
    assert view.teach.approach(CAMERA_ROBOT).stop_row == 470 and view.teach.floor(CAMERA_ROBOT) is not None
    store.write_approach(tmp_path, "laptop", CAMERA_ROBOT, approach_entry())   # a re-teach replaces it
    assert store.load_view(tmp_path, "laptop").teach.approach(CAMERA_ROBOT).stop_row == 305
