"""Tests for scripts/arena.py: arena/arena.<profile>.yaml, schema hive.arena.v1 (COMMON contract 3).

Falsification first: one deliberately bad arena per rule must be REJECTED (built in memory or in
tmp_path) before the real arena/arena.laptop.yaml is accepted (tests at the end).
"""
import copy
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

import arena

REPO = Path(__file__).resolve().parents[2]
ARENA_PY = REPO / "scripts" / "arena.py"
REAL_LAPTOP_ARENA = REPO / "arena" / "arena.laptop.yaml"


def laptop_arena():
    """COMMON contract 3, value for value."""
    return {
        "schema": "hive.arena.v1",
        "profile": "laptop",
        "evidence": "emulated",
        "frame": {"name": "arena", "origin": "south-west corner", "x": "east", "y": "north", "units": "m",
                  "angles": "rad"},
        "boundary": {"x_min": 0.0, "y_min": 0.0, "x_max": 4.0, "y_max": 3.0, "wall_height_m": 0.30},
        "surfaces": {"floor_rgb": [120, 120, 118], "background_rgb": [200, 205, 210], "wall_rgb": [235, 235, 230],
                     "texture": {"cell_m": 0.05, "shade": 0.25},  # B3: the emulator's surface texture
                     "obstacle_rgb": [150, 110, 70]},
        "colors": {"red": [215, 30, 35], "green": [40, 170, 70], "blue": [35, 70, 210], "yellow": [235, 205, 40]},
        "walls": [{"id": "divider", "from": [1.2, 2.1], "to": [1.2, 3.0], "thickness_m": 0.04, "height_m": 0.30}],
        "obstacles": [
            {"id": "crate_1", "shape": "box", "center": [2.6, 2.05], "size": [0.30, 0.20], "yaw": 0.0,
             "height_m": 0.25},
            {"id": "post_1", "shape": "cylinder", "center": [2.4, 1.0], "radius_m": 0.06, "height_m": 0.30},
        ],
        "blocks": [{"id": "red_block_1", "label": "red_block", "color": "red", "center": [3.4, 2.4], "yaw": 0.0,
                    "size_m": 0.05, "mass_kg": 0.10}],
        "zones": [
            {"id": "dropoff_zone", "rect": [0.2, 0.2, 0.9, 0.9]},
            {"id": "lidar_post", "rect": [0.2, 1.2, 0.9, 1.8]},
            {"id": "camera_post", "rect": [1.5, 2.2, 2.1, 2.8]},
            {"id": "pickup_zone", "rect": [3.0, 2.0, 3.8, 2.8]},
            {"id": "work_area", "rect": [2.4, 1.4, 3.9, 2.9]},
        ],
        "routes": [{"id": "pickup_corridor", "from": "dropoff_zone", "to": "pickup_zone",
                    "waypoints": [[0.55, 0.55], [3.4, 0.55], [3.4, 2.2]]}],
        "start_poses": {"camera_01": {"x": 1.8, "y": 2.5, "yaw": 0.0}, "lidar_01": {"x": 0.55, "y": 1.5, "yaw": 0.0},
                        "gripper_01": {"x": 0.55, "y": 0.55, "yaw": 0.0}},
    }


def desktop_arena():
    return {**laptop_arena(), "profile": "desktop", "evidence": "measured"}


def with_top(data, **changes):
    return {**copy.deepcopy(data), **changes}


def without_top(data, key):
    return {k: v for k, v in copy.deepcopy(data).items() if k != key}


def with_in(data, section, key, **changes):
    """Change fields of data[section][key] (key: list index or mapping key)."""
    out = copy.deepcopy(data)
    out[section][key] = {**out[section][key], **changes}
    return out


def without_in(data, section, key, field):
    out = copy.deepcopy(data)
    out[section][key] = {k: v for k, v in out[section][key].items() if k != field}
    return out


def assert_rejected(problems, expect):
    print("REJECTED: " + " | ".join(problems))
    assert problems, "bad arena was ACCEPTED"
    assert any(expect in p for p in problems), f"no problem mentions {expect!r}: {problems}"


INSIDE = "is not inside the boundary"

ARENA_REJECTED = [
    pytest.param(lambda: None, "laptop", "top level must be a mapping", id="empty_file"),
    pytest.param(lambda: with_top(laptop_arena(), lights=[]), "laptop", "unknown key 'lights'", id="unknown_top_key"),
    pytest.param(lambda: without_top(laptop_arena(), "zones"), "laptop", "missing key 'zones'", id="missing_top_key"),
    pytest.param(lambda: with_top(laptop_arena(), schema="hive.arena.v2"), "laptop", "schema", id="wrong_schema"),
    pytest.param(lambda: with_top(laptop_arena(), profile="desktop"), "laptop", "profile", id="profile_not_file"),
    pytest.param(lambda: with_top(laptop_arena(), evidence="measured"), "laptop", "must be 'emulated'",
                 id="laptop_not_emulated"),
    pytest.param(lambda: with_top(desktop_arena(), evidence="emulated"), "desktop", "must not be 'emulated'",
                 id="desktop_emulated"),
    pytest.param(lambda: with_top(laptop_arena(), frame={**laptop_arena()["frame"], "units": "cm"}), "laptop", "frame",
                 id="frame_in_cm"),
    pytest.param(lambda: with_top(laptop_arena(), boundary={**laptop_arena()["boundary"], "x_max": 0.0}), "laptop",
                 "x_max (0.0) must be > x_min (0.0)", id="boundary_max_not_above_min"),
    pytest.param(lambda: with_top(laptop_arena(), boundary={**laptop_arena()["boundary"], "wall_height_m": 0.0}),
                 "laptop", "wall_height_m must be > 0", id="boundary_wall_height_zero"),
    pytest.param(lambda: with_top(laptop_arena(), boundary={**laptop_arena()["boundary"], "y_max": "3"}), "laptop",
                 "boundary.y_max must be a finite number", id="boundary_not_number"),
    pytest.param(lambda: with_in(laptop_arena(), "walls", 0, id="Divider"), "laptop", "id must match",
                 id="id_pattern"),
    pytest.param(lambda: with_in(laptop_arena(), "obstacles", 0, id="divider"), "laptop", "duplicate id 'divider'",
                 id="id_duplicate_across_sections"),
    pytest.param(lambda: with_in(laptop_arena(), "walls", 0, to=[1.2, 3.1]), "laptop", INSIDE, id="wall_end_outside"),
    pytest.param(lambda: with_in(laptop_arena(), "walls", 0, to=[1.2, 2.1]), "laptop", "length must be > 0",
                 id="wall_zero_length"),
    pytest.param(lambda: with_in(laptop_arena(), "walls", 0, thickness_m=0.0), "laptop", "thickness_m must be",
                 id="wall_thickness_zero"),
    pytest.param(lambda: with_in(laptop_arena(), "walls", 0, height_m=0.0), "laptop", "height_m must be",
                 id="wall_height_zero"),
    pytest.param(lambda: with_in(laptop_arena(), "obstacles", 0, shape="sphere"), "laptop", "shape must be",
                 id="obstacle_shape_unknown"),
    pytest.param(lambda: with_in(laptop_arena(), "obstacles", 0, radius_m=0.1), "laptop",
                 "unknown key 'radius_m' for shape box", id="box_with_cylinder_key"),
    pytest.param(lambda: without_in(laptop_arena(), "obstacles", 1, "radius_m"), "laptop",
                 "missing key 'radius_m' for shape cylinder", id="cylinder_without_radius"),
    pytest.param(lambda: with_in(laptop_arena(), "obstacles", 0, size=[0.0, 0.2]), "laptop", "size must be",
                 id="box_size_zero"),
    pytest.param(lambda: with_in(laptop_arena(), "obstacles", 0, center=[3.9, 2.05]), "laptop", "inside the boundary",
                 id="box_outside"),
    pytest.param(lambda: with_in(laptop_arena(), "obstacles", 0, center=[3.83, 1.5], yaw=0.1), "laptop",
                 "inside the boundary", id="rotated_box_bounding_circle_outside"),
    pytest.param(lambda: with_in(laptop_arena(), "obstacles", 1, center=[0.03, 1.0]), "laptop", "inside the boundary",
                 id="cylinder_outside"),
    pytest.param(lambda: with_in(laptop_arena(), "obstacles", 1, rgb=[0, 0, 300]), "laptop", "rgb must be",
                 id="obstacle_rgb_bad"),
    pytest.param(lambda: with_in(laptop_arena(), "blocks", 0, color="purple"), "laptop", "not a key of colors",
                 id="block_color_unknown"),
    pytest.param(lambda: with_in(laptop_arena(), "blocks", 0, size_m=0.0), "laptop", "size_m must be",
                 id="block_size_zero"),
    pytest.param(lambda: with_in(laptop_arena(), "blocks", 0, mass_kg=0.0), "laptop", "mass_kg must be",
                 id="block_mass_zero"),
    pytest.param(lambda: with_in(laptop_arena(), "blocks", 0, center=[4.2, 2.4]), "laptop", INSIDE,
                 id="block_center_outside"),
    pytest.param(lambda: with_top(laptop_arena(), colors={**laptop_arena()["colors"], "red": [215, 30]}), "laptop",
                 "colors['red'] must be an rgb triple", id="color_not_rgb"),
    pytest.param(lambda: with_top(laptop_arena(), surfaces={**laptop_arena()["surfaces"], "floor_rgb": [1, 2, 999]}),
                 "laptop", "surfaces.floor_rgb must be an rgb triple", id="surface_not_rgb"),
    pytest.param(lambda: with_in(laptop_arena(), "zones", 0, rect=[0.9, 0.2, 0.2, 0.9]), "laptop", "with max > min",
                 id="zone_rect_inverted"),
    pytest.param(lambda: with_in(laptop_arena(), "zones", 3, rect=[3.0, 2.0, 3.8, 3.2]), "laptop", INSIDE,
                 id="zone_rect_outside"),
    pytest.param(lambda: with_in(laptop_arena(), "routes", 0, to="pickup"), "laptop", "is not a zone id",
                 id="route_unknown_zone"),
    pytest.param(lambda: with_in(laptop_arena(), "routes", 0, waypoints=[[0.55, 0.55]]), "laptop", "at least 2",
                 id="route_one_waypoint"),
    pytest.param(lambda: with_in(laptop_arena(), "routes", 0, waypoints=[[0.55, 0.55], [4.5, 0.55]]), "laptop",
                 INSIDE, id="route_waypoint_outside"),
    pytest.param(lambda: with_top(laptop_arena(), start_poses=[]), "laptop", "start_poses must be a mapping",
                 id="start_poses_not_mapping"),
    pytest.param(lambda: without_in(laptop_arena(), "start_poses", "camera_01", "yaw"), "laptop", "missing key 'yaw'",
                 id="start_pose_without_yaw"),
    pytest.param(lambda: with_in(laptop_arena(), "start_poses", "lidar_01", x=-0.1), "laptop", INSIDE,
                 id="start_pose_outside"),
    pytest.param(lambda: with_in(laptop_arena(), "start_poses", "camera_01", x=2.6, y=2.05), "laptop",
                 "inside obstacle 'crate_1'", id="start_pose_in_box"),
    pytest.param(lambda: with_in(laptop_arena(), "start_poses", "camera_01", x=2.4, y=1.03), "laptop",
                 "inside obstacle 'post_1'", id="start_pose_in_cylinder"),
    pytest.param(lambda: with_in(laptop_arena(), "start_poses", "camera_01", x=1.21, y=2.5), "laptop",
                 "inside wall 'divider'", id="start_pose_in_wall"),
    pytest.param(lambda: with_in(laptop_arena(), "start_poses", "camera_01", x=3.42, y=2.41), "laptop",
                 "inside block 'red_block_1'", id="start_pose_in_block"),
]


@pytest.mark.parametrize("build, profile, expect", ARENA_REJECTED)
def test_arena_rejected(build, profile, expect):
    assert_rejected(arena.validate_arena(build(), profile), expect)


def test_validate_refuses_unknown_profile():
    with pytest.raises(ValueError):
        arena.validate_arena(laptop_arena(), "prod")


def test_load_arena_refuses_missing_file_and_duplicate_key(tmp_path):
    with pytest.raises(arena.ArenaError, match="arena.laptop.yaml"):
        arena.load_arena(tmp_path / "arena.laptop.yaml")
    path = tmp_path / "arena.laptop.yaml"
    path.write_text("schema: hive.arena.v1\nschema: hive.arena.v1\n", encoding="utf-8")
    with pytest.raises(arena.ArenaError, match="duplicate key 'schema'"):
        arena.load_arena(path)


# ---------------------------------------------------------------- perception and teach (the agent's sections)

PERCEPTION = {
    "freshness": {"periods": 3},
    "scan_route": {"scans": 5, "baseline_scans": 5, "blocked_votes": 3, "min_points": 3, "margin_m": 0.10},
    "inspect_area": {"hsv_profiles": {"red": {"hue": [[0, 6], [170, 179]], "s_min": 100, "v_min": 60}},
                     "labels": {"red_block": "red"}, "morph_kernel_px": 3, "min_blob_fraction": 0.002},
    "capture_image": {"min_pixel_std": 4.0},
}


def route_entry(profile="laptop", evidence="emulated"):
    return {"profile": profile, "evidence": evidence, "taught_at": "2026-11-18T12:00:00+00:00", "sensor": "lidar",
            "topic": "/scan", "bearing_deg": [-170.0, -100.0], "distance_m": [0.5, 2.0],
            "scan": {"angle_min_rad": -3.14159, "angle_increment_rad": 0.0175, "beams": 360},
            "beams": [10, 11], "baseline_m": [1.5, None], "baseline_scans": 5,
            "record": "runs/teach/x.json", "record_sha256": "a" * 64}


def area_entry(profile="laptop", evidence="emulated"):
    return {"profile": profile, "evidence": evidence, "taught_at": "2026-11-18T12:00:00+00:00", "sensor": "camera",
            "topic": "/camera/raw", "image": {"width": 640, "height": 480, "path": "runs/teach/x.png", "sha256": "b" * 64},
            "polygon_px": [[10, 10], [300, 10], [300, 200]]}


def place_entry(profile="laptop", evidence="emulated"):
    return {"profile": profile, "evidence": evidence, "taught_at": "2026-11-21T12:00:00+00:00", "sensor": "robot_pose",
            "topic": "/hive/robot_pose", "frame_id": "map", "pose": {"x": 1.0, "y": -0.5, "yaw": 0.0}, "epoch": 2,
            "map": {"id": "m_1", "path": "runs/teach/m_1.pgm", "sha256": "c" * 64}}


MAP_AREA = {"areas": {"arena": {"x_min": 0.0, "y_min": 0.0, "x_max": 4.0, "y_max": 3.0}},
            "coverage_target": 0.95, "time_budget_s": 300, "min_frontier_m": 0.25, "segment_m": 1.0,
            "standoff_m": 0.5, "margin_m": 0.2, "clearance_m": 0.1, "failed_radius_m": 0.3, "new_evidence_cells": 10,
            "max_probes": 10, "region_min_m2": 0.05, "sensing_range_m": 8.0, "backoff_speed_mps": 0.15,
            "path_timeout_ms": 10000, "nav_timeout_ms": 60000}


def with_map_area(**areas):
    return {**PERCEPTION, "map_area": {**MAP_AREA, "areas": {**MAP_AREA["areas"], **areas}}}


def floor_entry(profile="laptop", evidence="emulated"):
    """A floor teach (A11) whose H is the exact fit of 5 marks under x = u / 100, y = v / 100."""
    from hive_agent.skills import floor
    px = [(100.0, 300.0), (500.0, 300.0), (300.0, 200.0), (150.0, 400.0), (480.0, 420.0)]
    xy = [(u / 100.0, v / 100.0) for u, v in px]
    fit = floor.fit(px, xy)
    return {"profile": profile, "evidence": evidence, "taught_at": "2026-11-28T12:00:00+00:00", "sensor": "camera",
            "topic": "/camera/raw", "image": {"width": 640, "height": 480, "path": "runs/teach/f.png", "sha256": "d" * 64},
            "mode": "clicked", "marks": [{"px": list(p), "xy_m": list(q)} for p, q in zip(px, xy)],
            "h_px_to_m": [list(row) for row in fit.h], "rms_px": fit.rms_px}


def with_teach(data, routes=None, areas=None, perception=PERCEPTION, places=None, floors=None):
    teach = {"routes": routes or {}, "areas": areas or {}}
    if places is not None:
        teach["places"] = places
    if floors is not None:
        teach["floors"] = floors
    return {**copy.deepcopy(data), "perception": copy.deepcopy(perception), "teach": teach}


ROBOTS = {"lidar_01", "camera_01", "gripper_01"}
AGENT_REJECTED = [
    pytest.param(with_teach(laptop_arena(), perception={**PERCEPTION, "scan_route": {"scans": 5}}), "laptop",
                 "perception:", id="perception_incomplete"),
    pytest.param(with_teach(laptop_arena(), routes={"pickup_corridor": {"lidar_01": route_entry("desktop", "observed")}}),
                 "laptop", "never copied between profiles", id="teach_from_other_profile"),
    pytest.param(with_teach(desktop_arena(), routes={"pickup_corridor": {"lidar_01": route_entry()}}), "desktop",
                 "never copied between profiles", id="laptop_teach_in_desktop_file"),
    pytest.param(with_teach(laptop_arena(), routes={"back_corridor": {"lidar_01": route_entry()}}), "laptop",
                 "teach.routes.back_corridor: not a route id", id="teach_unknown_route"),
    pytest.param(with_teach(laptop_arena(), areas={"kitchen": {"camera_01": area_entry()}}), "laptop",
                 "teach.areas.kitchen: not a zone id", id="teach_unknown_area"),
    pytest.param(with_teach(laptop_arena(), areas={"work_area": {"camera_09": area_entry()}}), "laptop",
                 "teach.areas.work_area.camera_09: not a robot of fleet.laptop.yaml", id="teach_unknown_robot"),
    pytest.param({**laptop_arena(), "teach": {"routes": {}, "areas": {}}}, "laptop",
                 "teach needs a perception section", id="teach_without_perception"),
    pytest.param(with_teach(laptop_arena(), places={"kitchen": {"lidar_01": place_entry()}}), "laptop",
                 "teach.places.kitchen: not a zone id", id="teach_unknown_place"),
    pytest.param(with_teach(laptop_arena(), places={"dropoff_zone": {"lidar_09": place_entry()}}), "laptop",
                 "teach.places.dropoff_zone.lidar_09: not a robot of fleet.laptop.yaml", id="teach_place_robot"),
    pytest.param(with_teach(laptop_arena(), places={"dropoff_zone": {"lidar_01": place_entry("desktop", "observed")}}),
                 "laptop", "never copied between profiles", id="teach_place_other_profile"),
    pytest.param(with_teach(laptop_arena(), floors={"camera_09": floor_entry()}), "laptop",
                 "teach.floors.camera_09: not a robot of fleet.laptop.yaml", id="teach_floor_robot"),
    pytest.param(with_teach(laptop_arena(), floors={"camera_01": floor_entry("desktop", "observed")}), "laptop",
                 "never copied between profiles", id="teach_floor_other_profile"),
    pytest.param(with_teach(laptop_arena(), perception=with_map_area(
        yard={"x_min": 2.0, "y_min": 0.0, "x_max": 4.5, "y_max": 3.0})), "laptop",
        "perception.map_area.areas.yard: not inside the boundary", id="map_area_outside_boundary"),
    pytest.param(with_teach({k: v for k, v in laptop_arena().items() if k != "boundary"},
                            perception=with_map_area()), "laptop",
                 "perception.map_area.areas.arena: cannot check it against the boundary", id="map_area_no_boundary"),
]


@pytest.mark.parametrize("data, profile, expect", AGENT_REJECTED)
def test_agent_sections_rejected(data, profile, expect):
    assert_rejected(arena.validate_arena(data, profile, robot_ids=ROBOTS), expect)


def test_agent_sections_accepted():
    good = with_teach(laptop_arena(), routes={"pickup_corridor": {"lidar_01": route_entry()}},
                      areas={"work_area": {"camera_01": area_entry()}, "pickup_zone": {"camera_01": area_entry()}},
                      places={"dropoff_zone": {"lidar_01": place_entry()}, "lidar_post": {"lidar_01": place_entry()}},
                      floors={"camera_01": floor_entry()})
    assert arena.validate_arena(good, "laptop", robot_ids=ROBOTS) == []
    desktop = with_teach(desktop_arena(), areas={"work_area": {"camera_01": area_entry("desktop", "observed")}})
    assert arena.validate_arena(desktop, "desktop", robot_ids=ROBOTS) == []
    mapped = with_teach(laptop_arena(), perception=with_map_area(west={"x_min": 0.0, "y_min": 0.0, "x_max": 1.2,
                                                                         "y_max": 3.0}))
    assert arena.validate_arena(mapped, "laptop", robot_ids=ROBOTS) == []


@pytest.mark.parametrize("teach", [{"areas": {"work_area": {"camera_01": area_entry()}}},
                                   {"floors": {"camera_01": floor_entry()}}])
def test_teach_robot_ids_need_the_fleet_file(tmp_path, capsys, teach):
    data = with_teach(laptop_arena(), **teach)
    root = make_root(tmp_path, {"arena.laptop.yaml": data})
    assert arena.main(["lint", "--root", str(root)], environ={"HIVE_FLEET": "laptop"}) == 1
    out = capsys.readouterr().out
    assert "cannot check the teach robot ids" in out, out


# ---------------------------------------------------------------- CLI lint (temp roots)


def make_root(tmp_path, files):
    root = tmp_path / "root"
    (root / "arena").mkdir(parents=True)
    for name, data in files.items():
        text = data if isinstance(data, str) else yaml.safe_dump(data, sort_keys=False)
        (root / "arena" / name).write_text(text, encoding="utf-8")
    return root


LINT_REJECTED = [
    pytest.param({"arena.laptop.yaml": with_top(laptop_arena(), schema="x")}, {"HIVE_FLEET": "laptop"},
                 "FAIL  arena/arena.laptop.yaml: schema", id="invalid_file"),
    pytest.param({"arena.laptop.yaml": laptop_arena()}, {"HIVE_FLEET": "desktop"},
                 "FAIL  arena/arena.desktop.yaml: missing", id="active_profile_file_missing"),
    pytest.param({"arena.laptop.yaml": laptop_arena(), "arena.prod.yaml": laptop_arena()}, {"HIVE_FLEET": "laptop"},
                 "FAIL  arena/arena.prod.yaml: unknown profile", id="unknown_profile_file"),
    pytest.param({"arena.laptop.yaml": laptop_arena(), "arena.desktop.yaml": laptop_arena()}, {"HIVE_FLEET": "laptop"},
                 "FAIL  arena/arena.desktop.yaml: profile must be 'desktop'", id="desktop_file_checked_too"),
    pytest.param({"arena.laptop.yaml": "a: 1\na: 2\n"}, {"HIVE_FLEET": "laptop"}, "duplicate key 'a'",
                 id="duplicate_yaml_key"),
    pytest.param({"arena.laptop.yaml": laptop_arena()}, {}, "FAIL  profile: HIVE_FLEET", id="profile_unresolved"),
]


@pytest.mark.parametrize("files, environ, expect", LINT_REJECTED)
def test_lint_rejected(tmp_path, capsys, files, environ, expect):
    root = make_root(tmp_path, files)
    assert arena.main(["lint", "--root", str(root)], environ=environ) == 1
    lines = capsys.readouterr().out.splitlines()
    print("\n".join(lines))
    assert any(expect in line for line in lines), lines
    assert lines[-1] == f"ARENA LINT: FAIL ({sum(1 for line in lines if line.startswith('FAIL  '))} problems)"


def test_cli_usage_error_exits_2():
    result = subprocess.run([sys.executable, str(ARENA_PY)], capture_output=True, text=True, timeout=60)
    assert result.returncode == 2
    assert result.stdout == ""


def test_lint_accepts_valid_temp_root(tmp_path, capsys):
    root = make_root(tmp_path, {"arena.laptop.yaml": laptop_arena(), "arena.desktop.yaml": desktop_arena()})
    assert arena.main(["lint", "--root", str(root)], environ={"HIVE_FLEET": "desktop"}) == 0
    assert capsys.readouterr().out.splitlines() == ["ARENA LINT: OK"]


def test_builders_are_valid_controls():
    assert arena.validate_arena(laptop_arena(), "laptop") == []
    assert arena.validate_arena(desktop_arena(), "desktop") == []
    rotated = with_in(laptop_arena(), "obstacles", 0, yaw=0.7)
    assert arena.validate_arena(rotated, "laptop") == []


# ---------------------------------------------------------------- the real arena file (after the rejections)


def test_real_laptop_arena_is_contract_3_and_validates():
    data = arena.load_arena(REAL_LAPTOP_ARENA)
    assert {k: v for k, v in data.items() if k not in arena.AGENT_KEYS} == laptop_arena()
    assert arena.validate_arena(data, "laptop", arena.fleet_robot_ids(REPO, "laptop")) == []


def test_real_laptop_arena_has_perception_and_only_laptop_teach():
    data = arena.load_arena(REAL_LAPTOP_ARENA)
    assert "perception" in data
    teach = data.get("teach") or {}
    entries = [entry for kind, section in teach.items() if kind != "floors"
               for robots in section.values() for entry in robots.values()]
    entries += list((teach.get("floors") or {}).values())   # teach.floors.<robot_id> (A11)
    for entry in entries:
        assert entry["profile"] == "laptop" and entry["evidence"] == "emulated"


def test_real_laptop_arena_header_says_emulated_units_frame_and_hive_ids():
    header = REAL_LAPTOP_ARENA.read_text(encoding="utf-8").split("\nschema:")[0]
    for word in ("emulated", "metres", "radians", "south-west", "Hive location ids"):
        assert word in header


def test_real_cli_lint_ok():
    env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": os.environ.get("HOME", "/tmp"),
           "LANG": "C.UTF-8", "HIVE_FLEET": "laptop"}
    result = subprocess.run([sys.executable, str(ARENA_PY), "lint"], env=env, capture_output=True, text=True,
                            timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.splitlines() == ["ARENA LINT: OK"]


# ---------------------------------------------------------------- B5: unknown world keys on the desktop (null)


def fenced_desktop():
    """The desktop arena B5 generates: a policy box for a boundary (its walls' height unknown), the rendering keys
    unknown, no world items, the mapping car's start at the box's centre (scripts/arena_desktop.py)."""
    return {"schema": "hive.arena.v1", "profile": "desktop", "evidence": "declared",
            "frame": copy.deepcopy(laptop_arena()["frame"]),
            "boundary": {"x_min": 0.0, "y_min": 0.0, "x_max": 3.0, "y_max": 3.0, "wall_height_m": None},
            "surfaces": None, "colors": None, "walls": [], "obstacles": [], "blocks": [], "zones": [], "routes": [],
            "start_poses": {"lidar_01": {"x": 1.5, "y": 1.5, "yaw": 0.0}}}


def with_boundary(data, **changes):
    return with_top(data, boundary={**data["boundary"], **changes})


def without_boundary(data, key):
    return with_top(data, boundary={k: v for k, v in data["boundary"].items() if k != key})


@pytest.mark.parametrize("build, profile, expect", [
    # an unknown (null) is the desktop's alone: the laptop arena is the emulator's world, fully given
    pytest.param(lambda: with_top(laptop_arena(), boundary=None), "laptop", "boundary must be a mapping",
                 id="laptop_boundary_null"),
    pytest.param(lambda: with_top(laptop_arena(), surfaces=None), "laptop", "surfaces must be a mapping",
                 id="laptop_surfaces_null"),
    pytest.param(lambda: with_top(laptop_arena(), colors=None), "laptop", "colors must be a mapping",
                 id="laptop_colors_null"),
    pytest.param(lambda: with_boundary(laptop_arena(), wall_height_m=None), "laptop", "wall_height_m",
                 id="laptop_wall_height_null"),
    # the desktop still writes every unknown out: a key left out is refused, not read as unknown
    pytest.param(lambda: without_top(fenced_desktop(), "surfaces"), "desktop", "missing key 'surfaces'",
                 id="desktop_surfaces_left_out"),
    pytest.param(lambda: without_boundary(fenced_desktop(), "wall_height_m"), "desktop",
                 "missing key 'wall_height_m'", id="desktop_wall_height_left_out"),
    pytest.param(lambda: with_top(fenced_desktop(), colors="unknown"), "desktop", "colors must be a mapping",
                 id="desktop_colors_word_not_null"),
    pytest.param(lambda: with_top(fenced_desktop(), blocks=copy.deepcopy(laptop_arena()["blocks"])), "desktop",
                 "not a key of colors (none)", id="desktop_block_without_colors"),
    pytest.param(lambda: with_boundary(fenced_desktop(), wall_height_m=0.0), "desktop",
                 "wall_height_m must be > 0", id="desktop_wall_height_given_is_still_checked"),
    pytest.param(lambda: with_in(fenced_desktop(), "start_poses", "lidar_01", x=3.5), "desktop", "boundary",
                 id="desktop_start_outside_the_box"),
])
def test_unknown_world_keys_rejected(build, profile, expect):
    assert_rejected(arena.validate_arena(build(), profile), expect)


def test_a_fenced_desktop_with_unknown_world_keys_validates():
    assert arena.validate_arena(fenced_desktop(), "desktop") == []
