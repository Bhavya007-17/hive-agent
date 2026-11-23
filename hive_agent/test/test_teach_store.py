"""hive_agent.teach.store: the agent reads only `perception` and `teach` of an arena file; teach writes replace only
the file's last `teach:` block and keep every other byte."""
from pathlib import Path

import pytest
import yaml

from hive_agent.teach import model, store
from teach_builders import CAMERA_ROBOT, PERCEPTION, ROBOT, area_entry, place_entry, route_entry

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
