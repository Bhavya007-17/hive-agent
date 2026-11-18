"""Tests for scripts/car_params.py: guard caps, a car's resolved A1 parameters and the guard params file (G2).

Falsification first: every refusal is shown on a temp root (copies of the real fleet files and robots/, plus a
caps file written by the test) with one deliberate break; the real repo files are accepted afterwards. The real
cars carry the floor of the deadband commissioning (scripts/measure_deadband.py, robots/<id>.emulated.yaml); the
other floor cases go through a patched body.resolve.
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
CAPS_REL = Path("hive_car_stack") / "config" / "guard_caps.yaml"
ROBOT_IDS = ("camera_01", "lidar_01", "gripper_01")
LAPTOP = {"HIVE_FLEET": "laptop"}
FLOOR = "deadband.wheel_start_mps"
CAPS = {"v_max_mps": 0.3, "w_max_radps": 2.0}
COMMISSIONED_FLOOR = {"value": 0.15, "evidence": "emulated"}  # the deadband block of robots/<id>.emulated.yaml
GOOD_CAPS = {"schema": "hive.guard-caps.v1",
             "robots": {rid: {"kind": "rover", **CAPS} for rid in ROBOT_IDS}}


# ---------------------------------------------------------------- temp roots and builders


def write_caps(root, data):
    path = root / CAPS_REL
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")


def copy_root(tmp_path, caps=GOOD_CAPS):
    root = tmp_path / "root"
    root.mkdir()
    for name in ("fleet.laptop.yaml", "fleet.desktop.yaml"):
        shutil.copy(REPO / name, root / name)
    shutil.copytree(REPO / "robots", root / "robots")
    write_caps(root, caps)
    return root


def edit_yaml(path, change):
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    path.write_text(yaml.safe_dump(change(data), sort_keys=False), encoding="utf-8")


def robot_caps(robot_id, **changes):
    return {**GOOD_CAPS, "robots": {**GOOD_CAPS["robots"], robot_id: {**GOOD_CAPS["robots"][robot_id], **changes}}}


def robot_caps_without(robot_id, key):
    entry = {k: v for k, v in GOOD_CAPS["robots"][robot_id].items() if k != key}
    return {**GOOD_CAPS, "robots": {**GOOD_CAPS["robots"], robot_id: entry}}


def caps_without_robot(robot_id):
    return {**GOOD_CAPS, "robots": {k: v for k, v in GOOD_CAPS["robots"].items() if k != robot_id}}


def set_fleet_robot(robot_id, **changes):
    return lambda data: {**data, "robots": [{**r, **changes} if r["id"] == robot_id else r for r in data["robots"]]}


def set_body_fact(key, fact):
    return lambda data: {**data, "facts": {**data["facts"], key: fact}}


def patch_facts(monkeypatch, extra=None, drop=()):
    """body.resolve with facts added (e.g. the deadband floor, unknown to body.py today) or removed."""
    real = body.resolve

    def resolve(robots_dir, robot_id, profile, for_emulator=False):
        facts = real(robots_dir, robot_id, profile, for_emulator=for_emulator)
        return {**{k: v for k, v in facts.items() if k not in drop}, **(extra or {})}

    monkeypatch.setattr(body, "resolve", resolve)


def floor_fact(value, evidence="measured"):
    return {FLOOR: {"value": value, "evidence": evidence, "source": "runs/commissioning/test.json", "note": None}}


def g2_accepted(doc):
    return guard_core.params_from_json(json.dumps(doc))


# ---------------------------------------------------------------- caps file: refusals


CAPS_BREAKS = [
    pytest.param(caps_without_robot("gripper_01"), "robot 'gripper_01' of fleet.laptop.yaml has no caps",
                 id="robot_missing"),
    pytest.param({**GOOD_CAPS, "robots": {**GOOD_CAPS["robots"], "tank_07": {"kind": "rover", **CAPS}}},
                 "robot 'tank_07' is not in fleet.laptop.yaml", id="robot_extra"),
    pytest.param(robot_caps("lidar_01", v_max_mps=0.0), "robots.lidar_01.v_max_mps must be a finite number > 0",
                 id="v_zero"),
    pytest.param(robot_caps("lidar_01", w_max_radps=-1.0), "robots.lidar_01.w_max_radps must be a finite number > 0",
                 id="w_negative"),
    pytest.param(robot_caps("lidar_01", v_max_mps=float("inf")), "v_max_mps must be a finite number > 0",
                 id="v_infinite"),
    pytest.param(robot_caps("lidar_01", w_max_radps=float("nan")), "w_max_radps must be a finite number > 0",
                 id="w_nan"),
    pytest.param(robot_caps("lidar_01", v_max_mps="0.3"), "got str '0.3'", id="v_string"),
    pytest.param(robot_caps("lidar_01", v_max_mps=True), "got bool True", id="v_bool"),
    pytest.param(robot_caps("lidar_01", w_max_radps=None), "got null", id="w_null"),
    pytest.param(robot_caps_without("camera_01", "w_max_radps"), "robots.camera_01: missing key 'w_max_radps'",
                 id="key_missing"),
    pytest.param(robot_caps("camera_01", a_max_mps2=1.0), "robots.camera_01: unknown key 'a_max_mps2'",
                 id="key_unknown"),
    pytest.param(robot_caps("gripper_01", kind="tank"), "robots.gripper_01.kind must be one of", id="kind_unknown"),
    pytest.param({**GOOD_CAPS, "schema": "hive.guard-caps.v2"}, "schema must be 'hive.guard-caps.v1'",
                 id="schema_wrong"),
    pytest.param({**GOOD_CAPS, "robtos": {}}, "unknown key 'robtos' at top level", id="top_key_unknown"),
    pytest.param({"schema": "hive.guard-caps.v1"}, "missing key 'robots' at top level", id="top_key_missing"),
    pytest.param({**GOOD_CAPS, "robots": [dict(GOOD_CAPS["robots"]["lidar_01"])]}, "robots must be a non-empty mapping",
                 id="robots_not_mapping"),
    pytest.param({**GOOD_CAPS, "robots": {}}, "robots must be a non-empty mapping", id="robots_empty"),
    pytest.param({**GOOD_CAPS, "robots": {**GOOD_CAPS["robots"], "lidar_01": [0.3, 2.0]}},
                 "robots.lidar_01 must be a mapping", id="entry_not_mapping"),
    pytest.param(["not", "a", "mapping"], "top level must be a mapping", id="top_not_mapping"),
    pytest.param(None, "top level must be a mapping, got null", id="empty_file"),
]


@pytest.mark.parametrize("caps, expect", CAPS_BREAKS)
def test_caps_refused_by_lint_and_by_resolve(tmp_path, caps, expect):
    root = copy_root(tmp_path, caps)
    lines, count = car_params.lint(root, "laptop")
    print("REJECTED: " + " | ".join(lines))
    assert count >= 1 and lines[-1].startswith("GUARD CAPS LINT: FAIL")
    assert any(expect in line for line in lines), lines
    with pytest.raises(car_params.CarParamsError) as excinfo:
        car_params.resolve(root, "lidar_01", "laptop")
    assert expect in str(excinfo.value)


DUPLICATES = [
    pytest.param("  lidar_01: {kind: rover, v_max_mps: 0.5, w_max_radps: 2.0}\n", "duplicate key 'lidar_01'",
                 id="duplicate_robot"),
    pytest.param("  tank_07: {kind: rover, v_max_mps: 0.3, v_max_mps: 0.9, w_max_radps: 2.0}\n",
                 "duplicate key 'v_max_mps'", id="duplicate_cap"),
]


@pytest.mark.parametrize("extra_line, expect", DUPLICATES)
def test_duplicate_key_refused(tmp_path, extra_line, expect):
    root = copy_root(tmp_path)
    path = root / CAPS_REL
    path.write_text(path.read_text(encoding="utf-8") + extra_line, encoding="utf-8")
    lines, count = car_params.lint(root, "laptop")
    print("REJECTED: " + " | ".join(lines))
    assert count == 1 and expect in lines[0]
    with pytest.raises(car_params.CarParamsError, match=expect):
        car_params.resolve(root, "lidar_01", "laptop")


def test_missing_caps_file_refused(tmp_path):
    root = copy_root(tmp_path)
    (root / CAPS_REL).unlink()
    lines, count = car_params.lint(root, "laptop")
    assert count == 1 and "cannot read" in lines[0]


def test_lint_reports_a_fleet_that_does_not_validate(tmp_path):
    root = copy_root(tmp_path)
    edit_yaml(root / "fleet.laptop.yaml", set_fleet_robot("lidar_01", domain_id=77))
    lines, count = car_params.lint(root, "laptop")
    print("REJECTED: " + " | ".join(lines))
    assert count == 1 and lines[0].startswith("FAIL  fleet.laptop.yaml:") and "domain_id 77" in lines[0]


def test_lint_lists_every_problem(tmp_path):
    caps = {**GOOD_CAPS, "robots": {**caps_without_robot("gripper_01")["robots"],
                                    "lidar_01": {"kind": "rover", "v_max_mps": 0, "w_max_radps": 2.0}}}
    lines, count = car_params.lint(copy_root(tmp_path, caps), "laptop")
    assert count == 2 and lines[-1] == "GUARD CAPS LINT: FAIL (2 problems)"


# ---------------------------------------------------------------- resolve: refusals


def test_unknown_robot_refused(tmp_path):
    with pytest.raises(car_params.CarParamsError, match="unknown robot id 'tank_07'"):
        car_params.resolve(copy_root(tmp_path), "tank_07", "laptop")


def test_unknown_wheel_base_refused(tmp_path):
    root = copy_root(tmp_path)
    edit_yaml(root / "robots" / "lidar_01.yaml", set_body_fact("drive.wheel_base_m", {"value": None,
                                                                                    "evidence": "unknown"}))
    with pytest.raises(car_params.CarParamsError) as excinfo:
        car_params.resolve(root, "lidar_01", "laptop")
    print("REJECTED: " + str(excinfo.value))
    assert "drive.wheel_base_m is unknown" in str(excinfo.value)
    assert "the cmd guard cannot run without it" in str(excinfo.value)


def test_invalid_body_file_refused(tmp_path):
    root = copy_root(tmp_path)
    edit_yaml(root / "robots" / "lidar_01.yaml", lambda d: {**d, "extra": 1})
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
    with pytest.raises(car_params.CarParamsError, match=f"refused: {robot_id} is a placeholder"):
        car_params.resolve(copy_root(tmp_path), robot_id, "desktop")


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
    patch_facts(monkeypatch, floor_fact(0.25))
    params = car_params.resolve(copy_root(tmp_path), "lidar_01", "laptop")
    with pytest.raises(car_params.CarParamsError) as excinfo:
        car_params.guard_params(params)
    print("REJECTED: " + str(excinfo.value))
    assert "2 * 0.25 / 0.2032 = 2.461 rad/s, above w_max_radps 2.0" in str(excinfo.value)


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
    root = copy_root(tmp_path, robot_caps("lidar_01", v_max_mps=-0.3))
    assert car_params.main(["--root", str(root), "lint"], environ=LAPTOP) == 1
    out = capsys.readouterr().out
    assert "FAIL  hive_car_stack/config/guard_caps.yaml: robots.lidar_01.v_max_mps" in out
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
        "kind": "rover", "domain_id": 91, "rosbridge_url": "ws://127.0.0.1:9091", "features": ["base", "camera"],
        "topics": {"cmd_vel": "/cmd_vel", "lidar": None, "camera": "/camera/raw", "gripper": None},
        "types": {"cmd_vel": "geometry_msgs/msg/Twist", "lidar": None, "camera": "sensor_msgs/msg/Image",
                  "gripper": None},
        "caps": CAPS, "wheel_base_m": {"value": 0.2032, "evidence": "inferred"}, "wheel_start_mps": COMMISSIONED_FLOOR,
    },
    "lidar_01": {
        "schema": "hive.car-params.v1", "robot_id": "lidar_01", "profile": "laptop", "emulated": True,
        "kind": "rover", "domain_id": 92, "rosbridge_url": "ws://127.0.0.1:9092", "features": ["base", "lidar"],
        "topics": {"cmd_vel": "/cmd_vel", "lidar": "/scan", "camera": None, "gripper": None},
        "types": {"cmd_vel": "geometry_msgs/msg/Twist", "lidar": "sensor_msgs/msg/LaserScan", "camera": None,
                  "gripper": None},
        "caps": CAPS, "wheel_base_m": {"value": 0.2032, "evidence": "declared"}, "wheel_start_mps": COMMISSIONED_FLOOR,
    },
    "gripper_01": {
        "schema": "hive.car-params.v1", "robot_id": "gripper_01", "profile": "laptop", "emulated": True,
        "kind": "rover", "domain_id": 93, "rosbridge_url": "ws://127.0.0.1:9093", "features": ["base", "gripper"],
        "topics": {"cmd_vel": "/cmd_vel", "lidar": None, "camera": None, "gripper": "/gripper_open"},
        "types": {"cmd_vel": "geometry_msgs/msg/Twist", "lidar": None, "camera": None,
                  "gripper": "std_msgs/msg/Bool"},
        "caps": CAPS, "wheel_base_m": {"value": 0.2032, "evidence": "inferred"}, "wheel_start_mps": COMMISSIONED_FLOOR,
    },
}
KEY_ORDER = ["schema", "robot_id", "profile", "emulated", "kind", "domain_id", "rosbridge_url", "features", "topics",
             "types", "caps", "wheel_base_m", "wheel_start_mps"]


def test_floor_from_the_body_fact_is_carried_and_switchable(tmp_path, monkeypatch):
    patch_facts(monkeypatch, floor_fact(0.12))
    params = car_params.resolve(copy_root(tmp_path), "lidar_01", "laptop")
    assert params["wheel_start_mps"] == {"value": 0.12, "evidence": "measured"}
    assert car_params.guard_params(params)["wheel_start_mps"] == 0.12
    assert car_params.guard_params(params, no_floor=True)["wheel_start_mps"] is None
    assert g2_accepted(car_params.guard_params(params)).wheel_start_mps == 0.12


def test_floor_exactly_at_both_caps_is_accepted(tmp_path, monkeypatch):
    patch_facts(monkeypatch, floor_fact(0.3))
    root = copy_root(tmp_path, robot_caps("lidar_01", w_max_radps=2 * 0.3 / 0.2032))
    doc = car_params.guard_params(car_params.resolve(root, "lidar_01", "laptop"))
    assert doc["wheel_start_mps"] == 0.3 == doc["v_max_mps"]
    assert g2_accepted(doc).wheel_start_mps == 0.3


def test_integer_caps_are_carried_as_floats(tmp_path):
    root = copy_root(tmp_path, robot_caps("lidar_01", w_max_radps=2))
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
    filled = [{"id": rid, "ip": f"192.168.50.{11 + n}", "domain_id": 91 + n, "rosbridge_port": 9091 + n,
               "emulated": False, "placeholder": False} for n, rid in enumerate(ROBOT_IDS)]
    edit_yaml(root / "fleet.desktop.yaml", lambda d: {**d, "robots": filled})
    (root / "robots" / "camera_01.emulated.yaml").write_text("facts: [not, a, valid, overlay\n", encoding="utf-8")
    params = car_params.resolve(root, "camera_01", "desktop")
    assert params["emulated"] is False and params["profile"] == "desktop"
    assert params["rosbridge_url"] == "ws://127.0.0.1:9091"
    assert params["features"] == ["base", "camera"]
    with pytest.raises(car_params.CarParamsError, match="camera_01.emulated.yaml"):
        car_params.resolve(root, "camera_01", "laptop")


def test_real_caps_file_lints_on_both_profiles():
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
                   "v_max_mps": 0.3, "w_max_radps": 2.0, "wheel_base_m": 0.2032, "wheel_start_mps": 0.15}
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
