"""Tests for scripts/car_params.py: guard caps, a car's resolved A1 parameters and the guard params file (G2).

Falsification first: every refusal is shown on a temp root (copies of the real fleet files and robots/) with one
deliberate break; the real repo files are accepted afterwards. The caps and the kind come from the robot body
(safety.*, agenticros.kind of robots/<id>.yaml, schema hive.body.v1); hive_car_stack/config/guard_caps.yaml is
gone. The real cars carry the floor of the deadband commissioning (scripts/measure_deadband.py,
robots/<id>.emulated.yaml); the other floor cases go through a patched body.resolved_facts.
Every guard params file the tests accept is also accepted by the guard's own loader (guard_core).
"""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

import body
import car_params
from hive_car_stack import guard_core

REPO = Path(__file__).resolve().parents[2]
CAR_PARAMS_PY = REPO / "scripts" / "car_params.py"
ROBOT_IDS = ("camera_01", "lidar_01", "gripper_01")
LAPTOP = {"HIVE_FLEET": "laptop"}
FLOOR = "deadband.wheel_start_mps"
CAPS = {"v_max_mps": 0.3, "w_max_radps": 2.5}
COMMISSIONED_FLOOR = {"value": 0.15, "evidence": "emulated"}  # the deadband block of robots/<id>.emulated.yaml


# ---------------------------------------------------------------- temp roots and builders


def copy_root(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    for name in ("fleet.laptop.yaml", "fleet.desktop.yaml"):
        shutil.copy(REPO / name, root / name)
    shutil.copytree(REPO / "robots", root / "robots")
    shutil.copytree(REPO / "arena", root / "arena")  # A6: a slam car's goal fence is the arena boundary
    return root


def edit_yaml(path, change):
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    path.write_text(yaml.safe_dump(change(data), sort_keys=False), encoding="utf-8")


def body_path(root, robot_id):
    return root / "robots" / f"{robot_id}.yaml"


def set_top(key, value):
    return lambda data: {**data, key: value}


def without_top(key):
    return lambda data: {k: v for k, v in data.items() if k != key}


def set_safety(**changes):
    return lambda data: {**data, "safety": {**data["safety"], **changes}}


def safety_without(key):
    return lambda data: {**data, "safety": {k: v for k, v in data["safety"].items() if k != key}}


def set_kind(kind):
    return lambda data: {**data, "agenticros": {**data["agenticros"], "kind": kind}}


def set_drive_fact(field, fact):
    """A fact of the drive actuator of a hive.body.v1 body file."""
    def change(data):
        actuators = [{**a, field: fact} if a["kind"] == "differential_drive" else a for a in data["actuators"]]
        return {**data, "actuators": actuators}
    return change


def set_fleet_robot(robot_id, **changes):
    return lambda data: {**data, "robots": [{**r, **changes} if r["id"] == robot_id else r for r in data["robots"]]}


def patch_facts(monkeypatch, extra=None, drop=()):
    """body.resolved_facts with facts added (e.g. a deadband floor the files do not have) or removed."""
    real = body.resolved_facts

    def resolved_facts(loaded, for_emulator=False):
        facts = real(loaded, for_emulator=for_emulator)
        return {**{k: v for k, v in facts.items() if k not in drop}, **(extra or {})}

    monkeypatch.setattr(body, "resolved_facts", resolved_facts)


def floor_fact(value, evidence="self_measured"):
    """B0: the guard's floor is read only from a self_measured value (or an emulated one on the laptop)."""
    return {FLOOR: {"value": value, "evidence": evidence, "source": None, "note": None}}


def fill_desktop_fleet(root):
    filled = [{"id": rid, "ip": f"192.168.50.{11 + n}", "domain_id": 91 + n, "rosbridge_port": 9091 + n,
               "emulated": False, "placeholder": False} for n, rid in enumerate(ROBOT_IDS)]
    edit_yaml(root / "fleet.desktop.yaml", lambda d: {**d, "robots": filled})


def write_self_floor(root, robot_id, value, profile):
    """robots/<id>.self.yaml holding a self_measured deadband floor (what calibration code writes)."""
    evidence = {"class": "self_measured", "method": "test sweep", "data": "runs/calib/test/floor.jsonl",
                "date": "2026-12-03T12:00:00+00:00", "by": robot_id}
    (root / "robots" / f"{robot_id}.self.yaml").write_text(yaml.safe_dump({
        "schema": "hive.body-self.v1", "robot_id": robot_id, "profile": profile,
        "facts": {FLOOR: {"value": value, "evidence": evidence}}}, sort_keys=False), encoding="utf-8")


def g2_accepted(doc):
    return guard_core.params_from_json(json.dumps(doc))


# ---------------------------------------------------------------- the body's caps and kind: refusals


BODY_BREAKS = [
    pytest.param(set_safety(v_max_mps=0.0), "safety.v_max_mps must be a finite number > 0", id="v_zero"),
    pytest.param(set_safety(w_max_radps=-1.0), "safety.w_max_radps must be a finite number > 0", id="w_negative"),
    pytest.param(set_safety(v_max_mps=float("inf")), "v_max_mps must be a finite number > 0", id="v_infinite"),
    pytest.param(set_safety(w_max_radps=float("nan")), "w_max_radps must be a finite number > 0", id="w_nan"),
    pytest.param(set_safety(v_max_mps="0.3"), "got str '0.3'", id="v_string"),
    pytest.param(set_safety(v_max_mps=True), "got bool True", id="v_bool"),
    pytest.param(set_safety(w_max_radps=None), "got null", id="w_null"),
    pytest.param(safety_without("w_max_radps"), "safety: missing key 'w_max_radps'", id="key_missing"),
    pytest.param(set_safety(a_max_mps2=1.0), "safety: unknown key 'a_max_mps2'", id="key_unknown"),
    pytest.param(set_kind("tank"), "agenticros.kind must be one of", id="kind_unknown"),
    pytest.param(without_top("safety"), "missing key 'safety'", id="safety_missing"),
    pytest.param(without_top("agenticros"), "missing key 'agenticros'", id="agenticros_missing"),
    pytest.param(set_top("safety", [0.3, 2.0]), "safety must be a mapping", id="safety_not_mapping"),
]


@pytest.mark.parametrize("change, expect", BODY_BREAKS)
def test_body_caps_and_kind_refused_by_lint_and_by_resolve(tmp_path, change, expect):
    root = copy_root(tmp_path)
    edit_yaml(body_path(root, "lidar_01"), change)
    lines, count = car_params.lint(root, "laptop")
    print("REJECTED: " + " | ".join(lines))
    assert count >= 1 and lines[-1].startswith("GUARD CAPS LINT: FAIL")
    assert any(line.startswith("FAIL  robots/lidar_01.yaml: ") and expect in line for line in lines), lines
    with pytest.raises(car_params.CarParamsError) as excinfo:
        car_params.resolve(root, "lidar_01", "laptop")
    assert expect in str(excinfo.value)


def test_duplicate_key_in_the_body_refused(tmp_path):
    root = copy_root(tmp_path)
    path = body_path(root, "lidar_01")
    text = path.read_text(encoding="utf-8")
    assert text.count("\n  v_max_mps: 0.30\n") == 1
    path.write_text(text.replace("\n  v_max_mps: 0.30\n", "\n  v_max_mps: 0.30\n  v_max_mps: 0.9\n"), encoding="utf-8")
    lines, count = car_params.lint(root, "laptop")
    print("REJECTED: " + " | ".join(lines))
    assert count == 1 and "duplicate key 'v_max_mps'" in lines[0]
    with pytest.raises(car_params.CarParamsError, match="duplicate key 'v_max_mps'"):
        car_params.resolve(root, "lidar_01", "laptop")


def test_lint_refuses_a_fleet_robot_without_a_body(tmp_path):
    root = copy_root(tmp_path)
    body_path(root, "gripper_01").unlink()
    lines, count = car_params.lint(root, "laptop")
    print("REJECTED: " + " | ".join(lines))
    assert count == 1 and lines[0].startswith("FAIL  robots/gripper_01.yaml: ") and "cannot read" in lines[0]


def test_lint_reports_a_fleet_that_does_not_validate(tmp_path):
    root = copy_root(tmp_path)
    edit_yaml(root / "fleet.laptop.yaml", set_fleet_robot("lidar_01", domain_id=77))
    lines, count = car_params.lint(root, "laptop")
    print("REJECTED: " + " | ".join(lines))
    assert count == 1 and lines[0].startswith("FAIL  fleet.laptop.yaml:") and "domain_id 77" in lines[0]


def test_lint_lists_every_problem(tmp_path):
    root = copy_root(tmp_path)
    body_path(root, "gripper_01").unlink()
    edit_yaml(body_path(root, "lidar_01"), set_safety(v_max_mps=0))
    lines, count = car_params.lint(root, "laptop")
    assert count == 2 and lines[-1] == "GUARD CAPS LINT: FAIL (2 problems)"


def test_the_caps_file_is_gone():
    assert not (REPO / "hive_car_stack" / "config" / "guard_caps.yaml").exists()
    assert not hasattr(car_params, "CAPS_FILE")


# ---------------------------------------------------------------- resolve: refusals


def test_unknown_robot_refused(tmp_path):
    with pytest.raises(car_params.CarParamsError, match="unknown robot id 'tank_07'"):
        car_params.resolve(copy_root(tmp_path), "tank_07", "laptop")


def test_unknown_wheel_base_refused(tmp_path):
    """Without timed_move (whose binding needs the wheel base) the body loads; the guard still needs it."""
    root = copy_root(tmp_path)
    edit_yaml(body_path(root, "lidar_01"), lambda d: set_drive_fact(
        "wheel_base_m", {"value": None, "evidence": {"class": "unknown"}})({
            **d, "primitives": ["read", "check_fresh", "stop", "wait"],
            # A6 navigate_to, A7 map_area: they need the nav primitives
            "skills": {k: v for k, v in d["skills"].items() if k not in ("navigate_to", "map_area")},
            "agenticros": {**d["agenticros"], "capabilities": ["list_topics", "subscribe_once"]},
            "localization": {"method": "none"}}))
    with pytest.raises(car_params.CarParamsError) as excinfo:
        car_params.resolve(root, "lidar_01", "laptop")
    print("REJECTED: " + str(excinfo.value))
    assert "drive.wheel_base_m is unknown" in str(excinfo.value)
    assert "the cmd guard cannot run without it" in str(excinfo.value)


def test_unknown_wheel_base_refused_by_the_timed_move_binding(tmp_path):
    root = copy_root(tmp_path)
    edit_yaml(body_path(root, "lidar_01"), set_drive_fact("wheel_base_m", {"value": None,
                                                                          "evidence": {"class": "unknown"}}))
    with pytest.raises(car_params.CarParamsError, match="primitive 'timed_move' has no binding: it needs "
                                                        r"drive\.wheel_base_m known"):
        car_params.resolve(root, "lidar_01", "laptop")


def test_invalid_body_file_refused(tmp_path):
    root = copy_root(tmp_path)
    edit_yaml(body_path(root, "lidar_01"), set_top("extra", 1))
    with pytest.raises(car_params.CarParamsError, match="unknown key 'extra'"):
        car_params.resolve(root, "lidar_01", "laptop")


def test_fleet_camera_for_a_car_without_camera_facts_refused(tmp_path):
    root = copy_root(tmp_path)
    edit_yaml(root / "fleet.laptop.yaml",
              set_fleet_robot("gripper_01", camera_topic="/camera/raw", camera_type="sensor_msgs/msg/Image"))
    with pytest.raises(car_params.CarParamsError, match="gives camera_topic '/camera/raw' but robots/gripper_01.yaml"):
        car_params.resolve(root, "gripper_01", "laptop")


@pytest.mark.parametrize("robot_id", ROBOT_IDS)
def test_desktop_placeholder_refused(tmp_path, robot_id):
    root = copy_root(tmp_path)  # the robot a placeholder, whatever the real desktop file has filled in
    edit_yaml(root / "fleet.desktop.yaml", set_fleet_robot(robot_id, ip=None, placeholder=True))
    with pytest.raises(car_params.CarParamsError, match=f"refused: {robot_id} is a placeholder"):
        car_params.resolve(root, robot_id, "desktop")


def test_real_desktop_camera_01_is_filled_and_resolves():
    params = car_params.resolve(REPO, "camera_01", "desktop")
    assert params["profile"] == "desktop" and params["emulated"] is False
    assert params["domain_id"] == 42 and params["rosbridge_url"] == "ws://127.0.0.1:9091"


def test_missing_fleet_file_refused(tmp_path):
    root = copy_root(tmp_path)
    (root / "fleet.laptop.yaml").unlink()
    with pytest.raises(car_params.CarParamsError, match="cannot read"):
        car_params.resolve(root, "lidar_01", "laptop")


@pytest.mark.parametrize("value", [0.0, -0.1, "0.1", True, float("inf")], ids=["zero", "negative", "string", "bool",
                                                                                  "infinite"])
def test_invalid_floor_refused(tmp_path, monkeypatch, value):
    patch_facts(monkeypatch, floor_fact(value))
    with pytest.raises(car_params.CarParamsError, match=f"{FLOOR} must be a finite number > 0"):
        car_params.resolve(copy_root(tmp_path), "lidar_01", "laptop")


# ---------------------------------------------------------------- guard params: refusals


def test_floor_above_the_speed_cap_refused(tmp_path, monkeypatch):
    patch_facts(monkeypatch, floor_fact(0.35))
    params = car_params.resolve(copy_root(tmp_path), "lidar_01", "laptop")
    with pytest.raises(car_params.CarParamsError) as excinfo:
        car_params.guard_params(params)
    print("REJECTED: " + str(excinfo.value))
    assert "wheel_start_mps 0.35 is above v_max_mps 0.3" in str(excinfo.value)


def test_floor_whose_pure_spin_exceeds_the_turn_cap_refused(tmp_path, monkeypatch):
    patch_facts(monkeypatch, floor_fact(0.29))
    params = car_params.resolve(copy_root(tmp_path), "lidar_01", "laptop")
    with pytest.raises(car_params.CarParamsError) as excinfo:
        car_params.guard_params(params)
    print("REJECTED: " + str(excinfo.value))
    assert "2 * 0.29 / 0.2032 = 2.854 rad/s, above w_max_radps 2.5" in str(excinfo.value)


def test_car_without_a_base_has_no_guard(tmp_path, monkeypatch):
    patch_facts(monkeypatch, drop=("drive.cmd_topic",))
    params = car_params.resolve(copy_root(tmp_path), "gripper_01", "laptop")
    assert params["features"] == ["gripper"] and params["topics"]["cmd_vel"] is None
    with pytest.raises(car_params.CarParamsError, match="has no base"):
        car_params.guard_params(params)


def test_command_topic_that_is_not_a_twist_refused(tmp_path, monkeypatch):
    patch_facts(monkeypatch, {"drive.cmd_type": {"value": "geometry_msgs/msg/TwistStamped", "evidence": "declared",
                                                 "source": "x", "note": None}})
    params = car_params.resolve(copy_root(tmp_path), "lidar_01", "laptop")
    with pytest.raises(car_params.CarParamsError, match="publishes geometry_msgs/msg/Twist only"):
        car_params.guard_params(params)


# ---------------------------------------------------------------- CLI: refusals


def test_cli_lint_refusal_exits_1(tmp_path, capsys):
    root = copy_root(tmp_path)
    edit_yaml(body_path(root, "lidar_01"), set_safety(v_max_mps=-0.3))
    assert car_params.main(["--root", str(root), "lint"], environ=LAPTOP) == 1
    out = capsys.readouterr().out
    assert "FAIL  robots/lidar_01.yaml: safety.v_max_mps" in out
    assert out.rstrip().endswith("GUARD CAPS LINT: FAIL (1 problems)")


def test_cli_resolve_refusal_exits_1_with_nothing_on_stdout(tmp_path, capsys):
    assert car_params.main(["--root", str(copy_root(tmp_path)), "resolve", "tank_07"], environ=LAPTOP) == 1
    captured = capsys.readouterr()
    assert captured.out == "" and "car_params.py: unknown robot id 'tank_07'" in captured.err


def test_cli_without_a_profile_exits_1(tmp_path, capsys):
    assert car_params.main(["--root", str(copy_root(tmp_path)), "resolve", "lidar_01"], environ={}) == 1
    assert "HIVE_FLEET is not set" in capsys.readouterr().err


def test_cli_guard_refusal_writes_no_file(tmp_path, monkeypatch, capsys):
    patch_facts(monkeypatch, floor_fact(0.35))
    out = tmp_path / "guard.json"
    argv = ["--root", str(copy_root(tmp_path)), "guard", "lidar_01", "--out", str(out)]
    assert car_params.main(argv, environ=LAPTOP) == 1
    assert "wheel_start_mps 0.35 is above v_max_mps 0.3" in capsys.readouterr().err
    assert not out.exists()


def test_cli_guard_unwritable_out_exits_1(tmp_path, capsys):
    argv = ["--root", str(copy_root(tmp_path)), "guard", "lidar_01", "--out", str(tmp_path)]
    assert car_params.main(argv, environ=LAPTOP) == 1
    assert "cannot write" in capsys.readouterr().err


@pytest.mark.parametrize("argv", [["guard"], ["bogus"], []], ids=["guard_without_robot", "unknown_command", "none"])
def test_cli_usage_error_exits_2(argv):
    result = subprocess.run([sys.executable, str(CAR_PARAMS_PY), *argv], capture_output=True, text=True, timeout=60)
    assert result.returncode == 2, result.stderr


# ---------------------------------------------------------------- acceptance (after the refusals)


EXPECTED = {
    "camera_01": {
        "schema": "hive.car-params.v1", "robot_id": "camera_01", "profile": "laptop", "emulated": True,
        "kind": "rover", "domain_id": 42, "rosbridge_url": "ws://127.0.0.1:9091", "features": ["base", "camera"],
        "topics": {"cmd_vel": "/cmd_vel", "lidar": None, "camera": "/camera/camera/color/image_raw", "gripper": None},
        "types": {"cmd_vel": "geometry_msgs/msg/Twist", "lidar": None, "camera": "sensor_msgs/msg/Image",
                  "gripper": None},
        "caps": CAPS, "wheel_base_m": {"value": 0.2032, "evidence": "declared"}, "wheel_start_mps": COMMISSIONED_FLOOR,
        "localization": "none", "primitives": ["read", "check_fresh", "snapshot", "timed_move", "stop", "wait",
                                                "behavior"],
        "workspace": None,
    },
    "lidar_01": {
        "schema": "hive.car-params.v1", "robot_id": "lidar_01", "profile": "laptop", "emulated": True,
        "kind": "rover", "domain_id": 43, "rosbridge_url": "ws://127.0.0.1:9092", "features": ["base", "lidar"],
        "topics": {"cmd_vel": "/cmd_vel", "lidar": "/scan", "camera": None, "gripper": None},
        "types": {"cmd_vel": "geometry_msgs/msg/Twist", "lidar": "sensor_msgs/msg/LaserScan", "camera": None,
                  "gripper": None},
        "caps": CAPS, "wheel_base_m": {"value": 0.2032, "evidence": "declared"}, "wheel_start_mps": COMMISSIONED_FLOOR,
        # A6: localization slam -> the goal fence is the laptop arena's boundary (map frame = arena frame)
        "localization": "slam",
        "primitives": ["read", "check_fresh", "timed_move", "stop", "wait", "nav_goal", "path_check", "save_map"],
        "workspace": {"x_min": 0.0, "x_max": 4.0, "y_min": 0.0, "y_max": 3.0, "frame": "map",
                      "source": "arena/arena.laptop.yaml boundary"},
    },
    "gripper_01": {
        "schema": "hive.car-params.v1", "robot_id": "gripper_01", "profile": "laptop", "emulated": True,
        "kind": "rover", "domain_id": 44, "rosbridge_url": "ws://127.0.0.1:9093", "features": ["base", "gripper"],
        "topics": {"cmd_vel": "/cmd_vel", "lidar": None, "camera": None, "gripper": "/gripper_open"},
        "types": {"cmd_vel": "geometry_msgs/msg/Twist", "lidar": None, "camera": None,
                  "gripper": "std_msgs/msg/Bool"},
        "caps": CAPS, "wheel_base_m": {"value": 0.2032, "evidence": "declared"}, "wheel_start_mps": COMMISSIONED_FLOOR,
        # A10: tracked by lidar_01 -> its map frame is the observer's (the arena frame): the same goal fence
        "localization": "tracked",
        "primitives": ["read", "check_fresh", "timed_move", "stop", "gripper_set", "wait", "nav_goal", "path_check"],
        "workspace": {"x_min": 0.0, "x_max": 4.0, "y_min": 0.0, "y_max": 3.0, "frame": "map",
                      "source": "arena/arena.laptop.yaml boundary"},
    },
}
KEY_ORDER = ["schema", "robot_id", "profile", "emulated", "kind", "domain_id", "rosbridge_url", "features", "topics",
             "types", "caps", "wheel_base_m", "wheel_start_mps", "localization", "primitives", "workspace"]


def test_slam_car_without_an_arena_file_refused(tmp_path):
    root = copy_root(tmp_path)
    (root / "arena" / "arena.laptop.yaml").unlink()
    with pytest.raises(car_params.CarParamsError) as excinfo:
        car_params.resolve(root, "lidar_01", "laptop")
    print("REJECTED: " + str(excinfo.value))
    assert "localization slam needs the arena boundary" in str(excinfo.value)
    assert car_params.resolve(root, "camera_01", "laptop")["workspace"] is None  # no slam, no arena needed
    with pytest.raises(car_params.CarParamsError) as excinfo:
        car_params.resolve(root, "gripper_01", "laptop")
    print("REJECTED: " + str(excinfo.value))
    assert "localization tracked needs the arena boundary" in str(excinfo.value)


def test_fence_opt_out_resolves_a_slam_car_without_an_arena_file(tmp_path):
    # the guard and the deadband tools need no goal fence: a car whose profile has no arena file yet keeps its guard
    root = copy_root(tmp_path)
    (root / "arena" / "arena.laptop.yaml").unlink()
    params = car_params.resolve(root, "lidar_01", "laptop", fence=False)
    assert params["localization"] == "slam" and params["workspace"] is None
    assert car_params.guard_params(params)["robot_id"] == "lidar_01"


def test_cli_guard_needs_no_arena_but_resolve_does(tmp_path, capsys):
    root = copy_root(tmp_path)
    (root / "arena" / "arena.laptop.yaml").unlink()
    out = tmp_path / "guard.json"
    assert car_params.main(["--root", str(root), "guard", "lidar_01", "--out", str(out)], environ=LAPTOP) == 0
    assert out.exists()
    capsys.readouterr()
    assert car_params.main(["--root", str(root), "resolve", "lidar_01"], environ=LAPTOP) == 1
    assert "localization slam needs the arena boundary" in capsys.readouterr().err


def test_slam_car_with_an_inverted_boundary_refused(tmp_path):
    root = copy_root(tmp_path)
    edit_yaml(root / "arena" / "arena.laptop.yaml",
              lambda d: {**d, "boundary": {**d["boundary"], "x_min": 5.0}})
    with pytest.raises(car_params.CarParamsError, match="finite x_min < x_max"):
        car_params.resolve(root, "lidar_01", "laptop")


def test_kind_and_caps_come_from_the_body(tmp_path):
    root = copy_root(tmp_path)
    edit_yaml(body_path(root, "lidar_01"), lambda d: set_kind("amr")(set_safety(v_max_mps=0.25, w_max_radps=1.5)(d)))
    params = car_params.resolve(root, "lidar_01", "laptop")
    assert params["kind"] == "amr" and params["caps"] == {"v_max_mps": 0.25, "w_max_radps": 1.5}
    assert car_params.resolve(root, "camera_01", "laptop")["caps"] == CAPS  # one body, one car


@pytest.mark.parametrize("evidence", ["measured", "observed", "declared", "inferred"])
def test_b0_a_floor_that_no_sensor_of_ours_measured_is_no_floor(tmp_path, monkeypatch, evidence):
    """B0 (rules v2.0): the guard's floor reads deadband.wheel_start_mps only when it is self_measured (or, on the
    laptop, the emulator's emulated stand-in); any other class runs the guard with no floor, as before a floor
    was known. The note says why the value is not used."""
    patch_facts(monkeypatch, floor_fact(0.12, evidence))
    params = car_params.resolve(copy_root(tmp_path), "lidar_01", "laptop")
    floor = params["wheel_start_mps"]
    assert (floor["value"], floor["evidence"]) == (None, "unknown"), floor
    assert f"{FLOOR} is {evidence} (0.12)" in floor["note"] and "self_measured" in floor["note"]
    assert car_params.guard_params(params)["wheel_start_mps"] is None
    assert g2_accepted(car_params.guard_params(params)).wheel_start_mps is None


def test_b0_the_floor_comes_from_the_self_measured_overlay_on_both_profiles(tmp_path):
    root = copy_root(tmp_path)
    fill_desktop_fleet(root)
    assert car_params.resolve(root, "camera_01", "desktop")["wheel_start_mps"] == {"value": None, "evidence": "unknown"}
    write_self_floor(root, "camera_01", 0.12, "desktop")
    params = car_params.resolve(root, "camera_01", "desktop")
    assert params["wheel_start_mps"] == {"value": 0.12, "evidence": "self_measured"}
    assert g2_accepted(car_params.guard_params(params)).wheel_start_mps == 0.12
    # the laptop: the emulated floor (0.15) as before, until a laptop self overlay beats it
    assert car_params.resolve(root, "camera_01", "laptop")["wheel_start_mps"] == COMMISSIONED_FLOOR
    write_self_floor(root, "camera_01", 0.12, "laptop")
    assert car_params.resolve(root, "camera_01", "laptop")["wheel_start_mps"] == {"value": 0.12,
                                                                                  "evidence": "self_measured"}


def test_floor_from_the_body_fact_is_carried_and_switchable(tmp_path, monkeypatch):
    patch_facts(monkeypatch, floor_fact(0.12))
    params = car_params.resolve(copy_root(tmp_path), "lidar_01", "laptop")
    assert params["wheel_start_mps"] == {"value": 0.12, "evidence": "self_measured"}
    assert car_params.guard_params(params)["wheel_start_mps"] == 0.12
    assert car_params.guard_params(params, no_floor=True)["wheel_start_mps"] is None
    assert g2_accepted(car_params.guard_params(params)).wheel_start_mps == 0.12


def test_floor_exactly_at_both_caps_is_accepted(tmp_path, monkeypatch):
    patch_facts(monkeypatch, floor_fact(0.3))
    root = copy_root(tmp_path)
    edit_yaml(body_path(root, "lidar_01"), set_safety(w_max_radps=2 * 0.3 / 0.2032))
    doc = car_params.guard_params(car_params.resolve(root, "lidar_01", "laptop"))
    assert doc["wheel_start_mps"] == 0.3 == doc["v_max_mps"]
    assert g2_accepted(doc).wheel_start_mps == 0.3


def test_integer_caps_are_carried_as_floats(tmp_path):
    root = copy_root(tmp_path)
    edit_yaml(body_path(root, "lidar_01"), set_safety(w_max_radps=2))
    caps = car_params.resolve(root, "lidar_01", "laptop")["caps"]
    assert caps == {"v_max_mps": 0.3, "w_max_radps": 2.0} and isinstance(caps["w_max_radps"], float)


def test_fleet_camera_topic_wins_over_the_body(tmp_path):
    root = copy_root(tmp_path)
    edit_yaml(root / "fleet.laptop.yaml", set_fleet_robot("camera_01", camera_topic="/front_cam/image"))
    params = car_params.resolve(root, "camera_01", "laptop")
    assert params["topics"]["camera"] == "/front_cam/image"
    assert params["types"]["camera"] == "sensor_msgs/msg/Image"


def test_desktop_profile_never_reads_the_emulated_overlay(tmp_path):
    root = copy_root(tmp_path)
    fill_desktop_fleet(root)
    (root / "robots" / "camera_01.emulated.yaml").write_text("facts: [not, a, valid, overlay\n", encoding="utf-8")
    params = car_params.resolve(root, "camera_01", "desktop")
    assert params["emulated"] is False and params["profile"] == "desktop"
    assert params["rosbridge_url"] == "ws://127.0.0.1:9091"
    assert params["features"] == ["base", "camera"]
    assert params["wheel_start_mps"] == {"value": None, "evidence": "unknown"}
    with pytest.raises(car_params.CarParamsError, match="camera_01.emulated.yaml"):
        car_params.resolve(root, "camera_01", "laptop")


def test_real_bodies_lint_on_both_profiles():
    for profile in ("laptop", "desktop"):
        lines, count = car_params.lint(REPO, profile)
        assert (count, lines) == (0, ["GUARD CAPS LINT: OK"])


@pytest.mark.parametrize("robot_id", ROBOT_IDS)
def test_real_cars_resolve(robot_id):
    params = car_params.resolve(REPO, robot_id, "laptop")
    assert params == EXPECTED[robot_id]
    assert list(params) == KEY_ORDER
    json.dumps(params, allow_nan=False)


@pytest.mark.parametrize("robot_id", ROBOT_IDS)
def test_real_cars_guard_params(robot_id):
    doc = car_params.guard_params(car_params.resolve(REPO, robot_id, "laptop"))
    assert doc == {"schema": "hive.guard-params.v1", "robot_id": robot_id, "cmd_vel_topic": "/cmd_vel",
                   "v_max_mps": 0.3, "w_max_radps": 2.5, "wheel_base_m": 0.2032, "wheel_start_mps": 0.15}
    assert g2_accepted(doc).robot_id == robot_id


def test_real_cli_resolve_and_guard(tmp_path, capsys):
    assert car_params.main(["resolve", "lidar_01"], environ=LAPTOP) == 0
    printed = capsys.readouterr().out
    assert json.loads(printed) == EXPECTED["lidar_01"] and list(json.loads(printed)) == KEY_ORDER
    out = tmp_path / "lidar_01.guard.json"
    assert car_params.main(["guard", "lidar_01", "--no-floor", "--out", str(out)], environ=LAPTOP) == 0
    text = out.read_text(encoding="utf-8")
    assert text.endswith("}\n") and g2_accepted(json.loads(text)).wheel_start_mps is None
    assert car_params.main(["guard", "camera_01"], environ=LAPTOP) == 0
    assert json.loads(capsys.readouterr().out)["robot_id"] == "camera_01"


def test_real_cli_lint_subprocess():
    result = subprocess.run([sys.executable, str(CAR_PARAMS_PY), "lint"], capture_output=True, text=True, timeout=60,
                            env={"HIVE_FLEET": "laptop", "PATH": "/usr/bin:/bin"})
    assert result.returncode == 0, result.stderr
    assert result.stdout == "GUARD CAPS LINT: OK\n"
