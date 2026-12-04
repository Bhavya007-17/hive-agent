"""Tests for scripts/track_params.py: the peer localizer's parameters (hive.track-params.v1, phase A10).

Falsification first: every refusal (a body that is not tracked, an observer that is not its own or cannot localize,
an unknown footprint or lidar fact the tracker needs, no tracked navigate_to policy in the arena) is shown on a temp
root (copies of the real fleet files, robots/ and arena/) with one deliberate break, before the real gripper_01 is
built. The built document is then fed to its consumer, hive_car_stack.localizer_core.params_from_dict."""
import json
import shutil

import pytest
import yaml

import track_params
from hive_car_stack import localizer_core

from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def copy_root(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    for name in ("fleet.laptop.yaml", "fleet.desktop.yaml"):
        shutil.copy(REPO / name, root / name)
    for name in ("robots", "arena"):
        shutil.copytree(REPO / name, root / name)
    return root


def edit_yaml(path, change):
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    path.write_text(yaml.safe_dump(change(data), sort_keys=False), encoding="utf-8")


def drop_fact(key):
    return lambda d: {**d, "facts": {k: v for k, v in d["facts"].items() if k != key}}


def refused(root, tracked="gripper_01", observer="lidar_01", profile="laptop"):
    with pytest.raises(track_params.TrackParamsError) as info:
        track_params.build(root, tracked, observer, profile)
    print("REJECTED: " + str(info.value))
    return str(info.value)


# ---------------------------------------------------------------- refusals first


def test_a_body_that_is_not_tracked_is_refused(tmp_path):
    assert "localization.method is 'slam'" in refused(copy_root(tmp_path), tracked="lidar_01", observer="lidar_01")


def test_an_observer_that_is_not_the_bodys_own_is_refused(tmp_path):
    assert "observer is lidar_01" in refused(copy_root(tmp_path), observer="camera_01")


def test_an_observer_without_slam_is_refused(tmp_path):
    root = copy_root(tmp_path)
    edit_yaml(root / "robots" / "gripper_01.yaml",
              lambda d: {**d, "localization": {**d["localization"], "observer": "camera_01"}})
    assert "camera_01: localization.method is 'none'" in refused(root, observer="camera_01")


@pytest.mark.parametrize("robot,key", [
    ("gripper_01", "body.length_m"), ("gripper_01", "body.width_m"),   # the tracked footprint: the size gate
    ("lidar_01", "body.length_m"),                                     # the observer is an obstacle in the nav map
    ("lidar_01", "lidar.rate_hz"), ("lidar_01", "lidar.noise_sigma_m"),
])
def test_an_unknown_fact_the_tracker_needs_is_refused_not_ready(tmp_path, robot, key):
    root = copy_root(tmp_path)
    if key.startswith("body."):   # B3: the footprints are the URDFs' (the body file), not the emulator's
        name = key.split(".", 1)[1]
        edit_yaml(root / "robots" / f"{robot}.yaml",
                  lambda d: {**d, "body": {**d["body"], name: {"value": None, "evidence": {"class": "unknown"}}}})
    else:
        edit_yaml(root / "robots" / f"{robot}.emulated.yaml", drop_fact(key))
    text = refused(root)
    assert f"{robot}: {key} is unknown" in text and "not_ready" in text


def test_the_desktop_gripper_footprint_is_the_urdfs_and_is_not_what_is_refused():
    """B3: the real gripper car's footprint is inferred from its final-design URDF; what the desktop still lacks is
    the observer's LiDAR noise."""
    text = refused(REPO, profile="desktop")
    assert "gripper_01: body.length_m" not in text and "lidar_01: lidar.noise_sigma_m is unknown" in text


def test_an_arena_without_a_tracked_navigate_to_policy_is_refused(tmp_path):
    root = copy_root(tmp_path)
    edit_yaml(root / "arena" / "arena.laptop.yaml",
              lambda d: {**d, "perception": {k: v for k, v in d["perception"].items() if k != "navigate_to_tracked"}})
    assert "perception.navigate_to_tracked" in refused(root)


def test_a_bad_tracked_navigate_to_policy_is_refused(tmp_path):
    root = copy_root(tmp_path)
    edit_yaml(root / "arena" / "arena.laptop.yaml", lambda d: {**d, "perception": {
        **d["perception"], "navigate_to_tracked": {**d["perception"]["navigate_to_tracked"], "coast_scans": 0}}})
    assert "coast_scans" in refused(root)


def test_the_cli_refuses_with_exit_1(tmp_path, capsys):
    rc = track_params.main(["--root", str(REPO), "check", "lidar_01", "--observer", "lidar_01"],
                           environ={"HIVE_FLEET": "laptop"})
    assert rc == 1 and "REFUSED" in capsys.readouterr().err


# ---------------------------------------------------------------- the real gripper_01


def test_the_laptop_gripper_builds_and_its_localizer_accepts_it():
    doc = track_params.build(REPO, "gripper_01", "lidar_01", "laptop")
    assert doc["schema"] == localizer_core.SCHEMA
    assert doc["tracked"] == {"id": "gripper_01", "domain_id": 44, "cmd_vel_topic": "/cmd_vel",
                              "base_frame": "base_footprint"}
    assert doc["observer"]["id"] == "lidar_01" and doc["observer"]["domain_id"] == 43
    assert doc["observer"]["scan_topic"] == "/scan" and doc["observer"]["base_frame"] == "base_footprint"
    assert doc["observer"]["lidar_frame"] == "laser"
    assert doc["tracked_box"] == {"length_m": 0.2785, "width_m": 0.167}
    assert doc["boundary"] == {"x_min": 0.0, "y_min": 0.0, "x_max": 4.0, "y_max": 3.0}
    t = doc["tracking"]
    assert (t["scan_rate_hz"], t["noise_sigma_m"], t["coast_scans"], t["sigma_max_m"]) == (7.2, 0.015, 5, 0.08)
    assert (t["confirm_v_mps"], t["confirm_s"]) == (0.25, 0.3)
    assert doc["topics"]["nav_in"] == "/hive/track/cmd_vel_nav" and doc["topics"]["nav_out"] == "/hive/cmd_vel_nav"
    assert doc["topics"]["lease"] == "/hive/observer_lease"
    # every body input carries its evidence class: the numbers emulated on the laptop, the lidar frame declared
    # (cited from the car repo), the base frames inferred (frames of ours)
    assert {v["evidence"] for v in doc["inputs"].values()} == {"emulated", "inferred", "declared"}
    assert doc["inputs"]["lidar_01.lidar.frame_id"]["evidence"] == "declared"
    assert doc["inputs"]["gripper_01.body.length_m"] == {"value": 0.2785, "evidence": "inferred"}
    p = localizer_core.params_from_dict(doc)
    assert p.tracked_id == "gripper_01" and p.observer_id == "lidar_01"
    assert p.track.coast_s == pytest.approx(5 / 7.2) and p.strip_m == pytest.approx(1.5 * 0.25 * 0.3)


# ---------------------------------------------------------------- the operator's start (track_up.sh --at --initial)


@pytest.mark.parametrize("at,initial,why", [
    ("nowhere", "0.55,0.55,0", "is not a zone"),               # a location the arena does not have
    ("pickup_zone", "0.55,0.55,0", "is not inside pickup_zone"),  # a pose outside the zone it is said to be in
    ("dropoff_zone", "0.55,0.55", "x,y,yaw"),
    ("dropoff_zone", "0.55,nan,0", "finite"),
])
def test_a_wrong_operator_start_is_refused(at, initial, why):
    with pytest.raises(track_params.TrackParamsError) as info:
        track_params.start(REPO, "laptop", at, initial)
    print("REJECTED: " + str(info.value))
    assert why in str(info.value)


def test_an_operator_start_inside_its_zone_passes():
    assert track_params.start(REPO, "laptop", "dropoff_zone", " 0.55, 0.5 ,0.1") == {
        "at": "dropoff_zone", "initial": [0.55, 0.5, 0.1], "evidence": "operator"}


def test_the_cli_checks_the_start(capsys):
    env = {"HIVE_FLEET": "laptop"}
    assert track_params.main(["--root", str(REPO), "start", "pickup_zone", "--initial", "0.55,0.55,0"],
                             environ=env) == 1
    assert "REFUSED" in capsys.readouterr().err
    assert track_params.main(["--root", str(REPO), "start", "dropoff_zone", "--initial", "0.55,0.55,0"],
                             environ=env) == 0
    assert capsys.readouterr().out.strip() == "0.55,0.55,0.0"


def test_the_cli_writes_the_document(tmp_path, capsys):
    out = tmp_path / "track"
    rc = track_params.main(["--root", str(REPO), "build", "gripper_01", "--observer", "lidar_01", "--out", str(out)],
                           environ={"HIVE_FLEET": "laptop"})
    assert rc == 0, capsys.readouterr().err
    doc = json.loads((out / "track-params.json").read_text(encoding="utf-8"))
    assert doc == track_params.build(REPO, "gripper_01", "lidar_01", "laptop")
