"""Tests for scripts/emulator_config.py: the emulator config (COMMON contract 1).

Falsification first: every refusal is shown on a temp copy of the real repo files (fleet.laptop.yaml,
arena/, robots/) with one deliberate break; the real files are accepted afterwards. Citations are not
checked by this module (body.py lint does that).
"""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

import arena
import body
import emulator_config

REPO = Path(__file__).resolve().parents[2]
CONFIG_PY = REPO / "scripts" / "emulator_config.py"
CARS = [("camera_01", 42, 9091), ("lidar_01", 43, 9092), ("gripper_01", 44, 9093)]  # the real fleet.laptop.yaml


def copy_root(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    shutil.copy(REPO / "fleet.laptop.yaml", root / "fleet.laptop.yaml")
    shutil.copytree(REPO / "arena", root / "arena")
    shutil.copytree(REPO / "robots", root / "robots")
    return root


def edit_yaml(path, change):
    path.write_text(yaml.safe_dump(change(yaml.safe_load(path.read_text(encoding="utf-8"))), sort_keys=False),
                    encoding="utf-8")


def drop_fact(key):
    return lambda data: {**data, "facts": {k: v for k, v in data["facts"].items() if k != key}}


def set_robot(robot_id, **changes):
    return lambda data: {**data, "robots": [{**r, **changes} if r["id"] == robot_id else r for r in data["robots"]]}


def set_poses(poses):
    return lambda data: {**data, "start_poses": poses}


POSES = {"camera_01": {"x": 1.8, "y": 2.5, "yaw": 0.0}, "lidar_01": {"x": 0.55, "y": 1.5, "yaw": 0.0}}

BREAKS = [
    pytest.param([("fleet.laptop.yaml", set_robot("camera_01", camera_type="sensor_msgs/msg/CompressedImage"))],
                 "camera_type must be exactly", id="fleet_invalid"),
    pytest.param([("arena/arena.laptop.yaml",
                   lambda d: {**d, "boundary": {**d["boundary"], "wall_height_m": 0.0}})],
                 "arena/arena.laptop.yaml: boundary.wall_height_m must be > 0", id="arena_invalid"),
    pytest.param([("robots/lidar_01.yaml", lambda d: {**d, "extra": 1})], "lidar_01.yaml: unknown key 'extra'",
                 id="body_invalid"),
    pytest.param([("arena/arena.laptop.yaml", set_poses(POSES))], "start_poses has no pose for 'gripper_01'",
                 id="start_pose_missing"),
    pytest.param([("arena/arena.laptop.yaml",
                   set_poses({**POSES, "gripper_01": {"x": 0.55, "y": 0.55, "yaw": 0.0},
                              "tank_07": {"x": 3.5, "y": 0.5, "yaw": 0.0}}))],
                 "start_poses names 'tank_07'", id="start_pose_extra"),
    pytest.param([("robots/lidar_01.emulated.yaml", drop_fact("drive.top_speed_mps"))],
                 "lidar_01: drive.top_speed_mps has no value", id="drive_value_unknown"),
    # hive.body.v1 lists every fact of a group in the body file: body.color_rgb is unknown there, nothing fills it
    pytest.param([("robots/camera_01.emulated.yaml", drop_fact("body.color_rgb"))],
                 "camera_01: body.color_rgb has no value", id="body_value_unknown"),
    pytest.param([("robots/lidar_01.emulated.yaml", drop_fact("lidar.rate_hz"))],
                 "lidar_01: lidar.rate_hz has no value", id="lidar_group_incomplete"),
    pytest.param([("robots/camera_01.emulated.yaml", drop_fact("camera.hfov_deg"))],
                 "camera_01: camera.hfov_deg has no value", id="camera_group_incomplete"),
    pytest.param([("robots/gripper_01.emulated.yaml", drop_fact("gripper.actuation_s"))],
                 "gripper_01: gripper.actuation_s has no value", id="gripper_group_incomplete"),
    pytest.param([("fleet.laptop.yaml",
                   set_robot("gripper_01", camera_topic="/camera/raw", camera_type="sensor_msgs/msg/Image"))],
                 "gripper_01: fleet.laptop.yaml gives camera_topic", id="camera_topic_for_car_without_camera"),
]


@pytest.mark.parametrize("edits, expect", BREAKS)
def test_build_refused(tmp_path, edits, expect):
    root = copy_root(tmp_path)
    for name, change in edits:
        edit_yaml(root / name, change)
    with pytest.raises(emulator_config.ConfigError) as excinfo:
        emulator_config.build(root)
    print("REJECTED: " + " | ".join(excinfo.value.problems))
    assert any(expect in p for p in excinfo.value.problems), excinfo.value.problems


def test_build_lists_every_problem(tmp_path):
    root = copy_root(tmp_path)
    edit_yaml(root / "arena" / "arena.laptop.yaml", set_poses(POSES))
    edit_yaml(root / "robots" / "lidar_01.emulated.yaml", drop_fact("drive.top_speed_mps"))
    with pytest.raises(emulator_config.ConfigError) as excinfo:
        emulator_config.build(root)
    assert len(excinfo.value.problems) == 2
    assert "2 problems" in str(excinfo.value)


def test_cli_refusal_exits_1_with_problems_on_stderr(tmp_path):
    root = copy_root(tmp_path)
    edit_yaml(root / "arena" / "arena.laptop.yaml", set_poses(POSES))
    result = subprocess.run([sys.executable, str(CONFIG_PY), "--root", str(root)],
                            capture_output=True, text=True, timeout=60)
    assert result.returncode == 1
    assert result.stdout == ""
    assert "start_poses has no pose for 'gripper_01'" in result.stderr


def test_cli_usage_error_exits_2():
    result = subprocess.run([sys.executable, str(CONFIG_PY), "--bogus"], capture_output=True, text=True, timeout=60)
    assert result.returncode == 2


# ---------------------------------------------------------------- acceptance (after the refusals)


def test_fleet_camera_topic_that_differs_replaces_the_body_value_as_emulated(tmp_path):
    root = copy_root(tmp_path)
    edit_yaml(root / "fleet.laptop.yaml", set_robot("camera_01", camera_topic="/front_cam/image"))
    facts = emulator_config.build(root)["cars"][0]["facts"]
    assert facts["camera.topic"] == {"value": "/front_cam/image", "evidence": "emulated", "source": None,
                                     "note": "ASSUMED: fleet.laptop.yaml camera_topic overrides the body file"}
    assert facts["camera.type"]["evidence"] == "declared"


def test_real_files_build_contract_1():
    config = emulator_config.build(REPO)
    assert config["schema"] == "hive.emulator-config.v1"
    assert config["profile"] == "laptop"
    assert config["control_domain_id"] == 99
    assert config["arena"] == arena.load_arena(REPO / "arena" / "arena.laptop.yaml")
    assert [(c["id"], c["domain_id"], c["rosbridge_port"]) for c in config["cars"]] == CARS
    json.dumps(config, allow_nan=False)
    groups = {"camera_01": "camera", "lidar_01": "lidar", "gripper_01": "gripper"}
    for car in config["cars"]:
        facts = car["facts"]
        for key in body.group_keys("drive") + body.group_keys(groups[car["id"]]):
            assert facts[key]["value"] is not None, (car["id"], key)
        assert all(set(f) == {"value", "evidence", "source", "note"} for f in facts.values())
        # B2: camera_01 has a depth (emulated: the render's own depth buffer, registered to its colour image)
        depth = {"depth"} if car["id"] == "camera_01" else set()
        assert {body.fact_group(k) for k in facts} == {"drive", groups[car["id"]]} | depth
        for key in body.group_keys("depth") if depth else ():
            assert facts[key]["value"] is not None and facts[key]["evidence"] == "emulated", (car["id"], key)
        if depth:
            assert facts["depth.registered_topic"]["value"] == facts["depth.topic"]["value"]
    camera = config["cars"][0]["facts"]
    assert camera["camera.topic"]["evidence"] == "declared"  # fleet and body agree: no override


def test_real_cli_prints_and_writes_the_config(tmp_path):
    result = subprocess.run([sys.executable, str(CONFIG_PY)], capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr
    assert [car["id"] for car in json.loads(result.stdout)["cars"]] == [c[0] for c in CARS]
    out = tmp_path / "config.json"
    assert emulator_config.main(["--out", str(out)]) == 0
    assert json.loads(out.read_text(encoding="utf-8")) == json.loads(result.stdout)
