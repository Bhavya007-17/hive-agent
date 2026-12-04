"""Tests for scripts/fleet.py and scripts/fleet_env.sh (fleet profiles laptop / desktop).

Falsification first: every rule has a deliberately bad fleet that must be REJECTED, and the
real fleet files are only accepted after the rejections. Bad fleets are built in memory or in
tmp_path; the real fleet files in the repo are never edited by these tests.
"""
import copy
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

import fleet

REPO = Path(__file__).resolve().parents[2]
FLEET_PY = REPO / "scripts" / "fleet.py"
FLEET_ENV_SH = REPO / "scripts" / "fleet_env.sh"
REAL_LAPTOP = REPO / "fleet.laptop.yaml"
REAL_DESKTOP = REPO / "fleet.desktop.yaml"

# (id, domain_id, rosbridge_port) of the three robots, in file order, for the in-memory fleets below.
CARS = [("camera_01", 91, 9091), ("lidar_01", 92, 9092), ("gripper_01", 93, 9093)]
# The same for the repo's real fleet files: the real cars' domains (camera_01 since the CAM session, the others B1).
REAL_CARS = [("camera_01", 42, 9091), ("lidar_01", 43, 9092), ("gripper_01", 44, 9093)]
# The robots of the real fleet.desktop.yaml that are filled in (camera_01: CAM session; lidar_01, gripper_01: B1), and
# the one that is still a placeholder (the simulated robot: no desktop run of the simulation).
REAL_DESKTOP_FILLED = {"camera_01": "192.168.0.142", "lidar_01": "192.168.0.143", "gripper_01": "192.168.0.144"}
REAL_DESKTOP_PLACEHOLDER = "sim_amr_01"


# ---------------------------------------------------------------- in-memory fleet builders


def laptop_fleet():
    return {
        "schema": "hive.fleet.v1",
        "profile": "laptop",
        "hive_domain_id": 77,
        "emulator_control_domain_id": 99,
        "robots": [
            {"id": rid, "ip": "127.0.0.1", "domain_id": dom, "rosbridge_port": port, "emulated": True}
            for rid, dom, port in CARS
        ],
    }


def desktop_fleet(filled=False):
    robots = []
    for n, (rid, dom, port) in enumerate(CARS):
        base = {"id": rid, "domain_id": dom, "rosbridge_port": port, "emulated": False}
        if filled:
            robots.append({**base, "ip": f"192.168.50.{11 + n}", "placeholder": False})
        else:
            robots.append({**base, "ip": None, "placeholder": True})
    return {
        "schema": "hive.fleet.v1",
        "profile": "desktop",
        "hive_domain_id": 77,
        "emulator_control_domain_id": 99,
        "robots": robots,
    }


def with_top(data, **changes):
    return {**copy.deepcopy(data), **changes}


def without_top(data, key):
    return {k: v for k, v in copy.deepcopy(data).items() if k != key}


def with_robot(data, index, **changes):
    out = copy.deepcopy(data)
    out["robots"] = [
        {**robot, **changes} if i == index else robot for i, robot in enumerate(out["robots"])
    ]
    return out


def without_robot_key(data, index, key):
    out = copy.deepcopy(data)
    out["robots"] = [
        {k: v for k, v in robot.items() if k != key} if i == index else robot
        for i, robot in enumerate(out["robots"])
    ]
    return out


def assert_rejected(problems, expect):
    assert problems, "bad fleet was ACCEPTED"
    assert any(expect in p for p in problems), f"no problem mentions {expect!r}: {problems}"


# ---------------------------------------------------------------- validate_fleet: rejections

DOMAIN_NOT_INT = "domain_id must be an integer"

LAPTOP_REJECTED = [
    pytest.param(lambda: with_top(laptop_fleet(), schema="hive.fleet.v2"), "schema", id="wrong_schema"),
    pytest.param(lambda: with_top(laptop_fleet(), profile="desktop"), "profile", id="profile_mismatch"),
    pytest.param(lambda: with_top(laptop_fleet(), robtos=[]), "unknown key", id="unknown_top_key"),
    pytest.param(lambda: without_top(laptop_fleet(), "hive_domain_id"), "missing key", id="missing_top_key"),
    pytest.param(lambda: with_top(laptop_fleet(), hive_domain_id=78), "hive_domain_id", id="hive_domain_not_77"),
    pytest.param(lambda: with_top(laptop_fleet(), hive_domain_id=77.0), "hive_domain_id", id="hive_domain_float"),
    pytest.param(
        lambda: with_top(laptop_fleet(), emulator_control_domain_id=98),
        "emulator_control_domain_id",
        id="emulator_control_not_99",
    ),
    pytest.param(lambda: with_top(laptop_fleet(), robots=[]), "robots", id="robots_empty"),
    pytest.param(lambda: with_top(laptop_fleet(), robots={"camera_01": {}}), "robots", id="robots_not_list"),
    pytest.param(lambda: with_top(laptop_fleet(), robots=["camera_01"]), "mapping", id="robot_not_mapping"),
    pytest.param(lambda: ["not", "a", "mapping"], "mapping", id="top_level_not_mapping"),
    pytest.param(lambda: None, "mapping", id="empty_file"),
    pytest.param(lambda: with_robot(laptop_fleet(), 0, domian_id=91), "unknown key", id="unknown_robot_key"),
    pytest.param(lambda: without_robot_key(laptop_fleet(), 0, "rosbridge_port"), "missing key", id="missing_robot_key"),
    pytest.param(lambda: without_robot_key(laptop_fleet(), 0, "ip"), "missing key", id="missing_ip_key"),
    pytest.param(lambda: with_robot(laptop_fleet(), 1, id="camera_01"), "duplicate id", id="duplicate_id"),
    pytest.param(lambda: with_robot(laptop_fleet(), 0, id="Camera-01"), "id must", id="bad_id_format"),
    pytest.param(lambda: with_robot(laptop_fleet(), 0, id="camera_01\n"), "id must", id="id_trailing_newline"),
    pytest.param(lambda: with_robot(laptop_fleet(), 0, id=""), "id must", id="id_empty"),
    pytest.param(lambda: with_robot(laptop_fleet(), 0, id=1), "id must", id="id_not_string"),
    pytest.param(lambda: with_robot(laptop_fleet(), 0, domain_id=77), "domain_id 77", id="domain_is_hive_77"),
    pytest.param(lambda: with_robot(laptop_fleet(), 0, domain_id=99), "domain_id 99", id="domain_is_emulator_99"),
    pytest.param(lambda: with_robot(laptop_fleet(), 1, domain_id=91), "duplicate domain_id", id="duplicate_domain"),
    pytest.param(lambda: with_robot(laptop_fleet(), 0, domain_id=102), "out of range", id="domain_above_101"),
    pytest.param(lambda: with_robot(laptop_fleet(), 0, domain_id=-1), "out of range", id="domain_negative"),
    pytest.param(lambda: with_robot(laptop_fleet(), 0, domain_id="91"), DOMAIN_NOT_INT, id="domain_string"),
    pytest.param(lambda: with_robot(laptop_fleet(), 0, domain_id=True), DOMAIN_NOT_INT, id="domain_bool"),
    pytest.param(lambda: with_robot(laptop_fleet(), 0, domain_id=91.0), DOMAIN_NOT_INT, id="domain_float"),
    pytest.param(lambda: with_robot(laptop_fleet(), 0, domain_id=None), DOMAIN_NOT_INT, id="domain_null"),
    pytest.param(
        lambda: with_robot(laptop_fleet(), 0, rosbridge_port=9090), "rosbridge_port 9090", id="port_below_9091"
    ),
    pytest.param(
        lambda: with_robot(laptop_fleet(), 2, rosbridge_port=9094), "rosbridge_port 9094", id="port_above_9093"
    ),
    pytest.param(
        lambda: with_robot(laptop_fleet(), 0, rosbridge_port="9091"),
        "rosbridge_port must be an integer",
        id="port_string",
    ),
    pytest.param(
        lambda: with_robot(laptop_fleet(), 1, rosbridge_port=9091), "duplicate rosbridge_port", id="duplicate_port"
    ),
    pytest.param(
        lambda: with_robot(laptop_fleet(), 0, emulated="true"), "emulated must be a boolean", id="emulated_string"
    ),
    pytest.param(lambda: with_robot(laptop_fleet(), 0, emulated=False), "emulated: true", id="laptop_emulated_false"),
    pytest.param(lambda: with_robot(laptop_fleet(), 0, ip="192.168.50.11"), "127.0.0.1", id="laptop_ip_lan"),
    pytest.param(lambda: with_robot(laptop_fleet(), 0, ip="127.0.0.2"), "127.0.0.1", id="laptop_ip_other_loopback"),
    pytest.param(lambda: with_robot(laptop_fleet(), 0, ip=None), "127.0.0.1", id="laptop_ip_null"),
    pytest.param(lambda: with_robot(laptop_fleet(), 0, placeholder=True), "placeholder", id="laptop_placeholder_true"),
]


@pytest.mark.parametrize("build, expect", LAPTOP_REJECTED)
def test_laptop_fleet_rejected(build, expect):
    assert_rejected(fleet.validate_fleet(build(), "laptop"), expect)


DESKTOP_REJECTED = [
    pytest.param(lambda: with_top(desktop_fleet(), profile="laptop"), "profile", id="desktop_profile_mismatch"),
    pytest.param(lambda: with_robot(desktop_fleet(), 0, emulated=True), "emulated: false", id="desktop_emulated_true"),
    pytest.param(
        lambda: with_robot(desktop_fleet(), 0, ip="192.168.50.11"), "ip: null", id="desktop_placeholder_with_ip"
    ),
    pytest.param(
        lambda: with_robot(desktop_fleet(), 0, placeholder="yes"),
        "placeholder must be a boolean",
        id="desktop_placeholder_not_bool",
    ),
    pytest.param(
        lambda: with_robot(desktop_fleet(), 0, placeholder=False), "ip is null", id="desktop_non_placeholder_null_ip"
    ),
    pytest.param(
        lambda: without_robot_key(desktop_fleet(), 0, "placeholder"),
        "ip is null",
        id="desktop_placeholder_key_absent_null_ip",
    ),
    pytest.param(
        lambda: with_robot(desktop_fleet(filled=True), 0, ip="127.0.0.1"), "loopback", id="desktop_loopback_ip"
    ),
    pytest.param(
        lambda: with_robot(desktop_fleet(filled=True), 0, ip="192.168.50.300"),
        "not a valid IPv4",
        id="desktop_invalid_ip_octet",
    ),
    pytest.param(
        lambda: with_robot(desktop_fleet(filled=True), 0, ip="car.local"), "not a valid IPv4", id="desktop_hostname"
    ),
    pytest.param(
        lambda: with_robot(desktop_fleet(filled=True), 0, ip="192.168.050.11"),
        "not a valid IPv4",
        id="desktop_ip_leading_zero",
    ),
    pytest.param(
        lambda: with_robot(desktop_fleet(filled=True), 0, ip="192.168.50.11; touch /tmp/pwned"),
        "not a valid IPv4",
        id="desktop_ip_shell_injection",
    ),
    pytest.param(
        lambda: with_robot(desktop_fleet(filled=True), 0, ip="fe80::1"), "not a valid IPv4", id="desktop_ipv6"
    ),
    pytest.param(
        lambda: with_robot(desktop_fleet(filled=True), 0, ip=3232248331),
        "IPv4 address string",
        id="desktop_ip_integer",
    ),
    pytest.param(
        lambda: with_robot(desktop_fleet(filled=True), 0, ip="0.0.0.0"),
        "cannot be a car's address",
        id="desktop_ip_unspecified",
    ),
    pytest.param(
        lambda: with_robot(desktop_fleet(filled=True), 0, ip="224.0.0.1"),
        "cannot be a car's address",
        id="desktop_ip_multicast",
    ),
]


@pytest.mark.parametrize("build, expect", DESKTOP_REJECTED)
def test_desktop_fleet_rejected(build, expect):
    assert_rejected(fleet.validate_fleet(build(), "desktop"), expect)


def test_validate_rejects_unknown_expected_profile():
    with pytest.raises(ValueError):
        fleet.validate_fleet(laptop_fleet(), "prod")


# ---------------------------------------------------------------- validate_pair: rejections


def test_pair_rejects_different_id_sets():
    desktop = with_robot(desktop_fleet(), 2, id="arm_01")
    assert fleet.validate_fleet(desktop, "desktop") == []  # the desktop file alone is fine
    problems = fleet.validate_pair(laptop_fleet(), desktop)
    assert_rejected(problems, "gripper_01")
    assert_rejected(problems, "arm_01")


def test_pair_rejects_missing_robot():
    desktop = with_top(desktop_fleet(), robots=desktop_fleet()["robots"][:2])
    assert fleet.validate_fleet(desktop, "desktop") == []
    assert_rejected(fleet.validate_pair(laptop_fleet(), desktop), "gripper_01")


def test_pair_rejects_different_domain_id():
    desktop = with_robot(desktop_fleet(), 1, domain_id=95)
    assert fleet.validate_fleet(desktop, "desktop") == []
    problems = fleet.validate_pair(laptop_fleet(), desktop)
    assert_rejected(problems, "domain_id")
    assert_rejected(problems, "lidar_01")


def test_pair_rejects_different_port():
    desktop = with_robot(with_robot(desktop_fleet(), 0, rosbridge_port=9092), 1, rosbridge_port=9091)
    assert fleet.validate_fleet(desktop, "desktop") == []
    assert_rejected(fleet.validate_pair(laptop_fleet(), desktop), "rosbridge_port")


# ---------------------------------------------------------------- resolve_profile: rejections


def test_resolve_rejects_unset_without_env_file(tmp_path):
    with pytest.raises(fleet.FleetError, match="HIVE_FLEET"):
        fleet.resolve_profile({}, tmp_path / ".env")


def test_resolve_rejects_empty_var_without_env_file(tmp_path):
    with pytest.raises(fleet.FleetError, match="HIVE_FLEET"):
        fleet.resolve_profile({"HIVE_FLEET": ""}, tmp_path / ".env")


def test_resolve_rejects_env_file_without_line_and_never_echoes_it(tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text("HIVE_AGENT_LLM_API_KEY=sk-test-not-a-real-key\n")
    with pytest.raises(fleet.FleetError) as excinfo:
        fleet.resolve_profile({}, env_file)
    assert "sk-test" not in str(excinfo.value)


def test_resolve_rejects_prod_from_env_var(tmp_path):
    with pytest.raises(fleet.FleetError, match="prod"):
        fleet.resolve_profile({"HIVE_FLEET": "prod"}, tmp_path / ".env")


def test_resolve_rejects_prod_from_env_file(tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text("HIVE_FLEET=prod\n")
    with pytest.raises(fleet.FleetError, match="prod"):
        fleet.resolve_profile({}, env_file)


@pytest.mark.parametrize("value", ["Laptop", "LAPTOP", "laptop ", " desktop", "lap"])
def test_resolve_rejects_near_miss_values(tmp_path, value):
    with pytest.raises(fleet.FleetError):
        fleet.resolve_profile({"HIVE_FLEET": value}, tmp_path / ".env")


def test_resolve_rejects_conflicting_env_file_lines(tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text("HIVE_FLEET=laptop\nHIVE_FLEET=desktop\n")
    with pytest.raises(fleet.FleetError, match="HIVE_FLEET"):
        fleet.resolve_profile({}, env_file)


# ---------------------------------------------------------------- robot_env: rejections


def test_robot_env_rejects_unknown_robot():
    with pytest.raises(fleet.FleetError, match="unknown robot"):
        fleet.robot_env(laptop_fleet(), "laptop", "tank_07")


def test_robot_env_refuses_desktop_placeholder():
    with pytest.raises(fleet.FleetError, match="placeholder"):
        fleet.robot_env(desktop_fleet(), "desktop", "camera_01")


def test_robot_env_refuses_fleet_that_does_not_validate():
    bad = with_robot(laptop_fleet(), 1, rosbridge_port=9091)
    with pytest.raises(fleet.FleetError, match="does not validate"):
        fleet.robot_env(bad, "laptop", "camera_01")


def test_load_fleet_rejects_duplicate_yaml_key(tmp_path):
    path = tmp_path / "fleet.laptop.yaml"
    text = REAL_LAPTOP.read_text().replace("    domain_id: 50\n", "    domain_id: 50\n    domain_id: 94\n")
    assert text.count("\n    domain_id: ") == 5  # the duplicate key really is in the text (four robots + 1)
    path.write_text(text)
    with pytest.raises(fleet.FleetError, match="duplicate key"):
        fleet.load_fleet(path)


def test_load_fleet_rejects_missing_file(tmp_path):
    with pytest.raises(fleet.FleetError):
        fleet.load_fleet(tmp_path / "fleet.laptop.yaml")


# ---------------------------------------------------------------- CLI helpers


def base_env(**extra):
    """A controlled environment: no HIVE_FLEET / ROS_* leaks in from the test runner."""
    env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": os.environ.get("HOME", "/tmp"),
        "LANG": "C.UTF-8",
    }
    return {**env, **extra}


def run_cli(*args, env):
    return subprocess.run(
        [sys.executable, str(FLEET_PY), *args], env=env, capture_output=True, text=True, timeout=60
    )


def make_root(tmp_path, laptop=None, desktop=None, dotenv=None, copy_real=False):
    """A temp --root holding its own fleet files and .env."""
    root = tmp_path / "root"
    root.mkdir()
    if copy_real:
        shutil.copy(REAL_LAPTOP, root / "fleet.laptop.yaml")
        shutil.copy(REAL_DESKTOP, root / "fleet.desktop.yaml")
    if laptop is not None:
        (root / "fleet.laptop.yaml").write_text(yaml.safe_dump(laptop, sort_keys=False))
    if desktop is not None:
        (root / "fleet.desktop.yaml").write_text(yaml.safe_dump(desktop, sort_keys=False))
    if dotenv is not None:
        (root / ".env").write_text(dotenv)
    return root


# ---------------------------------------------------------------- CLI: rejections


def test_cli_profile_rejects_unset_without_env_file(tmp_path):
    root = make_root(tmp_path, copy_real=True)
    result = run_cli("--root", str(root), "profile", env=base_env())
    assert result.returncode == 1
    assert result.stdout == ""
    assert "HIVE_FLEET" in result.stderr


def test_cli_profile_rejects_prod(tmp_path):
    root = make_root(tmp_path, copy_real=True)
    result = run_cli("--root", str(root), "profile", env=base_env(HIVE_FLEET="prod"))
    assert result.returncode == 1
    assert result.stdout == ""
    assert "prod" in result.stderr


def test_cli_env_rejects_unset_without_env_file(tmp_path):
    root = make_root(tmp_path, copy_real=True)
    result = run_cli("--root", str(root), "env", "camera_01", env=base_env())
    assert result.returncode == 1
    assert result.stdout == ""


def test_cli_env_rejects_unknown_robot():
    result = run_cli("env", "tank_07", env=base_env(HIVE_FLEET="laptop"))
    assert result.returncode == 1
    assert result.stdout == ""
    assert "unknown robot" in result.stderr


def test_cli_env_refuses_real_desktop_placeholder_and_prints_nothing():
    result = run_cli("env", REAL_DESKTOP_PLACEHOLDER, env=base_env(HIVE_FLEET="desktop"))
    assert result.returncode == 1
    assert result.stdout == ""
    assert "placeholder" in result.stderr


def test_cli_env_refuses_fleet_that_does_not_validate(tmp_path):
    root = make_root(tmp_path, laptop=with_robot(laptop_fleet(), 1, rosbridge_port=9091))
    result = run_cli("--root", str(root), "env", "camera_01", env=base_env(HIVE_FLEET="laptop"))
    assert result.returncode == 1
    assert result.stdout == ""


def test_cli_lint_fails_on_broken_copy(tmp_path):
    root = make_root(tmp_path, copy_real=True)
    path = root / "fleet.laptop.yaml"
    path.write_text(path.read_text().replace("rosbridge_port: 9092", "rosbridge_port: 9091"))
    result = run_cli("--root", str(root), "lint", env=base_env())
    assert result.returncode == 1
    assert "FLEET LINT: FAIL" in result.stdout
    assert any("fleet.laptop.yaml" in line and "rosbridge_port" in line for line in result.stdout.splitlines())


def test_cli_lint_fails_on_pair_mismatch_only(tmp_path):
    laptop = with_robot(laptop_fleet(), 1, domain_id=95)
    assert fleet.validate_fleet(laptop, "laptop") == []  # each file alone is valid
    root = make_root(tmp_path, laptop=laptop, desktop=desktop_fleet())
    result = run_cli("--root", str(root), "lint", env=base_env())
    assert result.returncode == 1
    assert "FLEET LINT: FAIL (1 problems)" in result.stdout


def test_cli_lint_fails_on_missing_file(tmp_path):
    root = make_root(tmp_path, laptop=laptop_fleet())
    result = run_cli("--root", str(root), "lint", env=base_env())
    assert result.returncode == 1
    assert "fleet.desktop.yaml" in result.stdout
    assert "FLEET LINT: FAIL" in result.stdout


def test_cli_lint_fails_on_duplicate_yaml_key(tmp_path):
    root = make_root(tmp_path, copy_real=True)
    path = root / "fleet.desktop.yaml"
    path.write_text(path.read_text().replace("    emulated: false\n", "    emulated: false\n    emulated: true\n", 1))
    result = run_cli("--root", str(root), "lint", env=base_env())
    assert result.returncode == 1
    assert "duplicate key" in result.stdout


# ---------------------------------------------------------------- acceptance (after the rejections)


def test_builders_are_valid_controls():
    """The bases the bad cases are mutated from are valid, so each rejection is the mutation's."""
    assert fleet.validate_fleet(laptop_fleet(), "laptop") == []
    assert fleet.validate_fleet(desktop_fleet(), "desktop") == []
    assert fleet.validate_fleet(desktop_fleet(filled=True), "desktop") == []
    assert fleet.validate_pair(laptop_fleet(), desktop_fleet()) == []


def test_real_files_validate_and_pass_pair_check():
    laptop = fleet.load_fleet(REAL_LAPTOP)
    desktop = fleet.load_fleet(REAL_DESKTOP)
    assert fleet.validate_fleet(laptop, "laptop") == []
    assert fleet.validate_fleet(desktop, "desktop") == []
    assert fleet.validate_pair(laptop, desktop) == []


@pytest.mark.parametrize("path", [REAL_LAPTOP, REAL_DESKTOP], ids=["laptop", "desktop"])
def test_real_files_list_exactly_the_three_cars_and_the_sim_robot(path):
    data = fleet.load_fleet(path)
    assert [(r["id"], r["domain_id"], r["rosbridge_port"]) for r in data["robots"]] == (
        REAL_CARS + [("sim_amr_01", 50, 9094)])


def test_real_desktop_robots_filled_or_placeholders():
    # Update this test when another real car is filled into fleet.desktop.yaml.
    desktop = fleet.load_fleet(REAL_DESKTOP)
    filled = {r["id"]: r["ip"] for r in desktop["robots"] if r["placeholder"] is False}
    assert filled == REAL_DESKTOP_FILLED
    assert all(r["placeholder"] is True and r["ip"] is None for r in desktop["robots"] if r["id"] not in filled)


def test_robot_env_laptop():
    env = fleet.robot_env(laptop_fleet(), "laptop", "camera_01")
    assert env == {"ROS_DOMAIN_ID": "91", "ROS_AUTOMATIC_DISCOVERY_RANGE": "LOCALHOST"}


def test_robot_env_desktop_filled():
    env = fleet.robot_env(desktop_fleet(filled=True), "desktop", "lidar_01")
    assert env == {
        "ROS_DOMAIN_ID": "92",
        "ROS_AUTOMATIC_DISCOVERY_RANGE": "LOCALHOST",
        "ROS_STATIC_PEERS": "192.168.50.12",
    }


def test_resolve_reads_env_file_when_var_unset(tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text("# comment\nHIVE_AGENT_LLM_MODEL=x\nHIVE_FLEET=desktop\n")
    assert fleet.resolve_profile({}, env_file) == "desktop"


def test_resolve_reads_env_file_when_var_empty(tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text('export HIVE_FLEET="desktop"\n')
    assert fleet.resolve_profile({"HIVE_FLEET": ""}, env_file) == "desktop"


def test_resolve_env_var_wins_over_env_file(tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text("HIVE_FLEET=desktop\n")
    assert fleet.resolve_profile({"HIVE_FLEET": "laptop"}, env_file) == "laptop"


def test_cli_lint_real_files_ok_with_a_note_per_placeholder():
    result = run_cli("lint", env=base_env())
    assert result.returncode == 0, result.stdout + result.stderr
    lines = result.stdout.splitlines()
    assert lines[-1] == "FLEET LINT: OK"
    notes = [line for line in lines if line.startswith("note") and "placeholder" in line]
    assert len(notes) == 4 - len(REAL_DESKTOP_FILLED)
    assert all("fleet.desktop.yaml" in note for note in notes)
    assert not any(robot_id in note for note in notes for robot_id in REAL_DESKTOP_FILLED)


@pytest.mark.parametrize("robot_id, domain_id, port", REAL_CARS)
def test_cli_env_laptop_real_files(robot_id, domain_id, port):
    result = run_cli("env", robot_id, env=base_env(HIVE_FLEET="laptop"))
    assert result.returncode == 0, result.stderr
    assert result.stdout == (
        f"export ROS_DOMAIN_ID={domain_id}\n"
        "export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST\n"
        "unset ROS_STATIC_PEERS\n"
    )
    assert "export ROS_STATIC_PEERS" not in result.stdout


def test_cli_env_desktop_filled_in_tmp_root(tmp_path):
    root = make_root(tmp_path, laptop=laptop_fleet(), desktop=desktop_fleet(filled=True))
    result = run_cli("--root", str(root), "env", "camera_01", env=base_env(HIVE_FLEET="desktop"))
    assert result.returncode == 0, result.stderr
    assert result.stdout == (
        "export ROS_DOMAIN_ID=91\n"
        "export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST\n"
        "export ROS_STATIC_PEERS=192.168.50.11\n"
    )


def test_cli_profile_from_env_file_when_var_unset(tmp_path):
    root = make_root(tmp_path, copy_real=True, dotenv="HIVE_FLEET=laptop\n")
    result = run_cli("--root", str(root), "profile", env=base_env())
    assert result.returncode == 0, result.stderr
    assert result.stdout == "laptop\n"
    result = run_cli("--root", str(root), "env", "gripper_01", env=base_env())
    assert result.returncode == 0, result.stderr
    assert result.stdout.startswith("export ROS_DOMAIN_ID=44\n")


def test_cli_env_var_wins_over_env_file(tmp_path):
    root = make_root(tmp_path, copy_real=True, dotenv="HIVE_FLEET=desktop\n")
    result = run_cli("--root", str(root), "profile", env=base_env(HIVE_FLEET="laptop"))
    assert result.returncode == 0, result.stderr
    assert result.stdout == "laptop\n"


def test_cli_root_option_also_accepted_after_subcommand(tmp_path):
    root = make_root(tmp_path, copy_real=True, dotenv="HIVE_FLEET=desktop\n")
    result = run_cli("profile", "--root", str(root), env=base_env())
    assert result.returncode == 0, result.stderr
    assert result.stdout == "desktop\n"


# ------------------------------------------- CLI in-process (same paths as above, visible to coverage)


def test_main_in_process_lint_refuses_broken_then_accepts_real(tmp_path, capsys):
    broken = make_root(tmp_path, laptop=with_robot(laptop_fleet(), 1, rosbridge_port=9091), desktop=desktop_fleet())
    assert fleet.main(["--root", str(broken), "lint"], environ={}) == 1
    assert "FLEET LINT: FAIL" in capsys.readouterr().out
    assert fleet.main(["--root", str(REPO), "lint"], environ={}) == 0
    assert capsys.readouterr().out.splitlines()[-1] == "FLEET LINT: OK"


def test_main_in_process_env_refuses_placeholder_then_prints_laptop(capsys):
    assert fleet.main(["--root", str(REPO), "env", REAL_DESKTOP_PLACEHOLDER], environ={"HIVE_FLEET": "desktop"}) == 1
    refused = capsys.readouterr()
    assert refused.out == ""
    assert "placeholder" in refused.err
    assert fleet.main(["--root", str(REPO), "env", "camera_01"], environ={"HIVE_FLEET": "laptop"}) == 0
    assert capsys.readouterr().out.startswith("export ROS_DOMAIN_ID=42\n")


def test_main_in_process_env_real_desktop_filled_camera_names_its_static_peer(capsys):
    assert fleet.main(["--root", str(REPO), "env", "camera_01"], environ={"HIVE_FLEET": "desktop"}) == 0
    assert capsys.readouterr().out == (
        "export ROS_DOMAIN_ID=42\n"
        "export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST\n"
        "export ROS_STATIC_PEERS=192.168.0.142\n"
    )


def test_main_in_process_profile_refuses_unset_then_accepts(tmp_path, capsys):
    assert fleet.main(["--root", str(tmp_path), "profile"], environ={}) == 1
    refused = capsys.readouterr()
    assert refused.out == ""
    assert "HIVE_FLEET" in refused.err
    assert fleet.main(["--root", str(tmp_path), "profile"], environ={"HIVE_FLEET": "desktop"}) == 0
    assert capsys.readouterr().out == "desktop\n"


def test_env_lines_refuses_unsafe_value():
    with pytest.raises(fleet.FleetError, match="unsafe"):
        fleet.env_lines({"ROS_DOMAIN_ID": "91; touch /tmp/pwned", "ROS_AUTOMATIC_DISCOVERY_RANGE": "LOCALHOST"})


# ---------------------------------------------------------------- shell wrapper fleet_env.sh

# Appended to each sourcing script: report rc, shell and exported state, flags, liveness.
REPORT = r"""
printf 'rc=%s\n' "$rc"
for v in ROS_DOMAIN_ID ROS_AUTOMATIC_DISCOVERY_RANGE ROS_STATIC_PEERS; do
  if [ -n "${!v+x}" ]; then printf 'var %s=%s\n' "$v" "${!v}"; else printf 'var %s unset\n' "$v"; fi
  if printenv "$v" >/dev/null; then printf 'env %s=%s\n' "$v" "$(printenv "$v")"; else printf 'env %s unset\n' "$v"; fi
done
if [ "$exports_before" = "$(export -p)" ]; then echo 'exports unchanged'; else echo 'exports changed'; fi
if [ "$flags_before" = "$-" ]; then echo 'flags unchanged'; else echo "flags changed: $flags_before -> $-"; fi
if declare -F __hive_fleet_env >/dev/null; then echo 'function leaked'; else echo 'no function leaked'; fi
echo alive
"""

PRE = r"""
exports_before="$(export -p)"
flags_before="$-"
"""


def run_bash(script, env):
    """Run `script` in a clean bash; $1 inside it is the path of fleet_env.sh."""
    return subprocess.run(
        ["bash", "--noprofile", "--norc", "-c", script, "bash", str(FLEET_ENV_SH)],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )


def test_wrapper_is_executable_bash_script():
    assert FLEET_ENV_SH.read_text().startswith("#!/usr/bin/env bash\n")
    assert os.access(FLEET_ENV_SH, os.X_OK)


def test_wrapper_sourced_unknown_robot_changes_nothing():
    script = PRE + 'source "$1" tank_07; rc=$?\n' + REPORT
    result = run_bash(script, base_env(HIVE_FLEET="laptop", ROS_DOMAIN_ID="5"))
    lines = result.stdout.splitlines()
    assert "rc=0" not in lines
    assert "unknown robot" in result.stderr  # refused by the resolver, not a missing script
    assert "env ROS_DOMAIN_ID=5" in lines
    assert "exports unchanged" in lines
    assert "no function leaked" in lines
    assert "alive" in lines


def test_wrapper_sourced_real_desktop_placeholder_refused_exports_nothing():
    script = PRE + f'source "$1" {REAL_DESKTOP_PLACEHOLDER}; rc=$?\n' + REPORT
    result = run_bash(script, base_env(HIVE_FLEET="desktop"))
    lines = result.stdout.splitlines()
    assert "rc=1" in lines
    assert "env ROS_DOMAIN_ID unset" in lines
    assert "env ROS_STATIC_PEERS unset" in lines
    assert "exports unchanged" in lines
    assert "alive" in lines
    assert "placeholder" in result.stderr


def test_wrapper_sourced_unset_profile_without_env_file_refused(tmp_path):
    root = make_root(tmp_path, copy_real=True)
    script = PRE + 'source "$1" camera_01; rc=$?\n' + REPORT
    result = run_bash(script, base_env(HIVE_FLEET_ROOT=str(root)))
    lines = result.stdout.splitlines()
    assert "rc=1" in lines
    assert "HIVE_FLEET" in result.stderr  # refused by the resolver, not a missing script
    assert "exports unchanged" in lines
    assert "alive" in lines


def test_wrapper_missing_argument_is_usage_error():
    # `source f` without arguments inherits the caller's positional parameters, so clear them
    # first, as in an interactive shell.
    script = PRE + 'f="$1"; set --; source "$f"; rc=$?\n' + REPORT
    sourced = run_bash(script, base_env(HIVE_FLEET="laptop"))
    assert "rc=2" in sourced.stdout.splitlines()
    assert "exports unchanged" in sourced.stdout.splitlines()
    assert "usage" in sourced.stderr
    executed = subprocess.run(
        ["bash", str(FLEET_ENV_SH)], env=base_env(HIVE_FLEET="laptop"), capture_output=True, text=True, timeout=60
    )
    assert executed.returncode == 2
    assert executed.stdout == ""
    assert "usage" in executed.stderr


def test_wrapper_sourced_failure_keeps_caller_set_eu_and_shell_alive():
    script = "set -eu\n" + PRE + 'rc=0; source "$1" tank_07 || rc=$?\n' + REPORT
    result = run_bash(script, base_env(HIVE_FLEET="laptop"))
    lines = result.stdout.splitlines()
    assert "rc=1" in lines
    assert "unknown robot" in result.stderr  # refused by the resolver, not a missing script
    assert "flags unchanged" in lines
    assert "exports unchanged" in lines
    assert "alive" in lines


def test_wrapper_executed_real_desktop_placeholder_prints_nothing():
    result = subprocess.run(
        [str(FLEET_ENV_SH), REAL_DESKTOP_PLACEHOLDER], env=base_env(HIVE_FLEET="desktop"), capture_output=True,
        text=True, timeout=60
    )
    assert result.returncode == 1
    assert result.stdout == ""


def test_wrapper_sourced_laptop_camera_clears_stale_static_peers():
    script = "export ROS_STATIC_PEERS=stale\n" + PRE + 'source "$1" camera_01; rc=$?\n' + REPORT
    result = run_bash(script, base_env(HIVE_FLEET="laptop"))
    lines = result.stdout.splitlines()
    assert "rc=0" in lines, result.stderr
    assert "env ROS_DOMAIN_ID=42" in lines
    assert "env ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST" in lines
    assert "var ROS_STATIC_PEERS unset" in lines
    assert "env ROS_STATIC_PEERS unset" in lines
    assert "no function leaked" in lines
    assert (
        "fleet_env: HIVE_FLEET=laptop robot=camera_01 ROS_DOMAIN_ID=42 "
        "ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST ROS_STATIC_PEERS=unset"
    ) in result.stderr


def test_wrapper_sourced_success_keeps_caller_set_eu():
    script = "set -eu\n" + PRE + 'source "$1" lidar_01; rc=$?\n' + REPORT
    result = run_bash(script, base_env(HIVE_FLEET="laptop"))
    lines = result.stdout.splitlines()
    assert "rc=0" in lines, result.stderr
    assert "env ROS_DOMAIN_ID=43" in lines
    assert "flags unchanged" in lines
    assert "alive" in lines


def test_wrapper_sourced_filled_desktop_sets_static_peers(tmp_path):
    root = make_root(tmp_path, laptop=laptop_fleet(), desktop=desktop_fleet(filled=True))
    script = PRE + 'source "$1" camera_01; rc=$?\n' + REPORT
    result = run_bash(script, base_env(HIVE_FLEET="desktop", HIVE_FLEET_ROOT=str(root)))
    lines = result.stdout.splitlines()
    assert "rc=0" in lines, result.stderr
    assert "env ROS_DOMAIN_ID=91" in lines
    assert "env ROS_STATIC_PEERS=192.168.50.11" in lines
    assert "HIVE_FLEET=desktop robot=camera_01" in result.stderr
    assert "ROS_STATIC_PEERS=192.168.50.11" in result.stderr


def test_wrapper_sourced_profile_from_env_file(tmp_path):
    root = make_root(tmp_path, copy_real=True, dotenv="HIVE_FLEET=laptop\n")
    script = PRE + 'source "$1" gripper_01; rc=$?\n' + REPORT
    result = run_bash(script, base_env(HIVE_FLEET_ROOT=str(root)))
    lines = result.stdout.splitlines()
    assert "rc=0" in lines, result.stderr
    assert "env ROS_DOMAIN_ID=44" in lines
    assert "fleet_env: HIVE_FLEET=laptop robot=gripper_01" in result.stderr


@pytest.mark.parametrize("robot_id, domain_id, port", REAL_CARS)
def test_wrapper_executed_prints_export_lines(robot_id, domain_id, port):
    result = subprocess.run(
        [str(FLEET_ENV_SH), robot_id], env=base_env(HIVE_FLEET="laptop"), capture_output=True, text=True, timeout=60
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout == (
        f"export ROS_DOMAIN_ID={domain_id}\n"
        "export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST\n"
        "unset ROS_STATIC_PEERS\n"
    )


def test_wrapper_eval_form():
    script = PRE + 'eval "$(bash "$1" gripper_01)"; rc=$?\n' + REPORT
    result = run_bash(script, base_env(HIVE_FLEET="laptop", ROS_STATIC_PEERS="stale"))
    lines = result.stdout.splitlines()
    assert "env ROS_DOMAIN_ID=44" in lines
    assert "env ROS_STATIC_PEERS unset" in lines


def test_wrapper_refuses_unexpected_resolver_output_all_or_nothing(tmp_path):
    """A fake python3 prints two valid lines then an injected command: nothing may be evaluated."""
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    pwned = tmp_path / "pwned"
    fake = fake_bin / "python3"
    fake.write_text(
        "#!/bin/sh\n"
        'case " $* " in *" profile "*) echo laptop; exit 0 ;; esac\n'
        "echo 'export ROS_DOMAIN_ID=91'\n"
        "echo 'export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST'\n"
        f"echo 'touch {pwned}'\n"
    )
    fake.chmod(0o755)
    script = PRE + 'source "$1" camera_01; rc=$?\n' + REPORT
    result = run_bash(script, base_env(PATH=f"{fake_bin}:{os.environ.get('PATH', '/usr/bin:/bin')}"))
    lines = result.stdout.splitlines()
    assert "rc=1" in lines
    assert "refusing unexpected line" in result.stderr
    assert "env ROS_DOMAIN_ID unset" in lines
    assert "exports unchanged" in lines
    assert not pwned.exists()


# ======================================================================================
# Phase A0E additions: optional camera keys and emulated_cars(). The tests above are unchanged.
# ======================================================================================

CAMERA_KEYS = {"camera_topic": "/camera/raw", "camera_type": "sensor_msgs/msg/Image"}


def with_camera(data, index=0, **changes):
    return with_robot(data, index, **{**CAMERA_KEYS, **changes})


def assert_rejected_verbose(problems, expect):
    print("REJECTED: " + " | ".join(problems))
    assert_rejected(problems, expect)


# ---------------------------------------------------------------- camera keys: rejections

TOPIC_PATTERN_MSG = "camera_topic must be"
ONLY_IMAGE_MSG = "the only type the emulator renders today"

CAMERA_REJECTED = [
    pytest.param(
        lambda: with_robot(laptop_fleet(), 0, camera_topic="/camera/raw"), "laptop", "both or neither",
        id="topic_without_type",
    ),
    pytest.param(
        lambda: with_robot(laptop_fleet(), 0, camera_type="sensor_msgs/msg/Image"), "laptop", "both or neither",
        id="type_without_topic",
    ),
    pytest.param(lambda: with_camera(laptop_fleet(), camera_topic="camera/raw"), "laptop", TOPIC_PATTERN_MSG,
                 id="topic_relative"),
    pytest.param(lambda: with_camera(laptop_fleet(), camera_topic="/camera/raw/"), "laptop", TOPIC_PATTERN_MSG,
                 id="topic_trailing_slash"),
    pytest.param(lambda: with_camera(laptop_fleet(), camera_topic="/camera//raw"), "laptop", TOPIC_PATTERN_MSG,
                 id="topic_empty_segment"),
    pytest.param(lambda: with_camera(laptop_fleet(), camera_topic="/camera-raw"), "laptop", TOPIC_PATTERN_MSG,
                 id="topic_dash"),
    pytest.param(lambda: with_camera(laptop_fleet(), camera_topic="/camera raw"), "laptop", TOPIC_PATTERN_MSG,
                 id="topic_space"),
    pytest.param(lambda: with_camera(laptop_fleet(), camera_topic="/"), "laptop", TOPIC_PATTERN_MSG,
                 id="topic_root_only"),
    pytest.param(lambda: with_camera(laptop_fleet(), camera_topic=""), "laptop", TOPIC_PATTERN_MSG, id="topic_empty"),
    pytest.param(lambda: with_camera(laptop_fleet(), camera_topic="/camera/raw\n"), "laptop", TOPIC_PATTERN_MSG,
                 id="topic_trailing_newline"),
    pytest.param(lambda: with_camera(laptop_fleet(), camera_topic=None), "laptop", TOPIC_PATTERN_MSG, id="topic_null"),
    pytest.param(lambda: with_camera(laptop_fleet(), camera_topic=["/camera/raw"]), "laptop", TOPIC_PATTERN_MSG,
                 id="topic_list"),
    pytest.param(lambda: with_camera(laptop_fleet(), camera_type="sensor_msgs/msg/CompressedImage"), "laptop",
                 ONLY_IMAGE_MSG, id="type_compressed_image"),
    pytest.param(lambda: with_camera(laptop_fleet(), camera_type="sensor_msgs/Image"), "laptop", ONLY_IMAGE_MSG,
                 id="type_ros1_name"),
    pytest.param(lambda: with_camera(laptop_fleet(), camera_type=None), "laptop", ONLY_IMAGE_MSG, id="type_null"),
    pytest.param(lambda: with_camera(desktop_fleet(), camera_topic="camera"), "desktop", TOPIC_PATTERN_MSG,
                 id="desktop_topic_relative"),
    pytest.param(lambda: with_robot(desktop_fleet(), 2, camera_type="sensor_msgs/msg/Image"), "desktop",
                 "both or neither", id="desktop_type_without_topic"),
]


@pytest.mark.parametrize("build, profile, expect", CAMERA_REJECTED)
def test_camera_keys_rejected(build, profile, expect):
    assert_rejected_verbose(fleet.validate_fleet(build(), profile), expect)


def test_cli_lint_fails_on_camera_topic_without_type(tmp_path):
    laptop = with_robot(laptop_fleet(), 0, camera_topic="/camera/raw")
    root = make_root(tmp_path, laptop=laptop, desktop=desktop_fleet())
    result = run_cli("--root", str(root), "lint", env=base_env())
    print(result.stdout)
    assert result.returncode == 1
    assert "both or neither" in result.stdout
    assert result.stdout.splitlines()[-1] == "FLEET LINT: FAIL (1 problems)"


# ---------------------------------------------------------------- emulated_cars: refusals

EMULATED_CARS_REFUSED = [
    pytest.param(desktop_fleet, "laptop", id="desktop_fleet"),
    pytest.param(lambda: with_top(laptop_fleet(), profile="desktop"), "laptop", id="laptop_file_claims_desktop"),
    pytest.param(lambda: without_top(laptop_fleet(), "profile"), "laptop", id="profile_missing"),
    pytest.param(lambda: with_robot(laptop_fleet(), 1, emulated=False), "emulated: true", id="robot_not_emulated"),
    pytest.param(lambda: without_robot_key(laptop_fleet(), 1, "emulated"), "'emulated'", id="robot_emulated_missing"),
    pytest.param(lambda: with_robot(laptop_fleet(), 0, camera_topic="/camera/raw"), "both or neither",
                 id="fleet_does_not_validate"),
    pytest.param(lambda: None, "laptop", id="not_a_mapping"),
]


@pytest.mark.parametrize("build, expect", EMULATED_CARS_REFUSED)
def test_emulated_cars_refused(build, expect):
    with pytest.raises(fleet.FleetError) as excinfo:
        fleet.emulated_cars(build())
    print(f"REJECTED: {excinfo.value}")
    assert expect in str(excinfo.value)


# ---------------------------------------------------------------- camera keys / emulated_cars: acceptance


def test_camera_keys_accepted_on_both_profiles():
    assert fleet.validate_fleet(with_camera(laptop_fleet()), "laptop") == []
    assert fleet.validate_fleet(with_camera(desktop_fleet()), "desktop") == []
    assert fleet.validate_fleet(with_camera(laptop_fleet(), camera_topic="/cam_2/image_raw"), "laptop") == []


def test_emulated_cars_lists_every_robot_with_camera_keys_or_none():
    assert fleet.emulated_cars(with_camera(laptop_fleet())) == [
        {"id": "camera_01", "domain_id": 91, "rosbridge_port": 9091,
         "camera_topic": "/camera/raw", "camera_type": "sensor_msgs/msg/Image"},
        {"id": "lidar_01", "domain_id": 92, "rosbridge_port": 9092, "camera_topic": None, "camera_type": None},
        {"id": "gripper_01", "domain_id": 93, "rosbridge_port": 9093, "camera_topic": None, "camera_type": None},
    ]


def test_emulated_cars_returns_new_dicts():
    data = with_camera(laptop_fleet())
    before = copy.deepcopy(data)
    cars = fleet.emulated_cars(data)
    cars[0]["id"] = "changed"
    assert data == before


def test_real_laptop_fleet_gives_camera_01_the_hive_preset_camera_keys():
    cars = {car["id"]: car for car in fleet.emulated_cars(fleet.load_fleet(REAL_LAPTOP))}
    assert [cars["camera_01"]["camera_topic"], cars["camera_01"]["camera_type"]] == [
        "/camera/camera/color/image_raw", "sensor_msgs/msg/Image"]  # hive src/fleet/presets.jsx:28
    assert [cars[rid]["camera_topic"] for rid in ("lidar_01", "gripper_01")] == [None, None]


def test_real_laptop_fleet_camera_comment_names_the_preset_and_phase_d0():
    text = REAL_LAPTOP.read_text()
    assert "src/fleet/presets.jsx:28" in text
    assert "D0" in text


def test_real_desktop_fleet_has_no_camera_keys():
    robots = fleet.load_fleet(REAL_DESKTOP)["robots"]
    assert not [r["id"] for r in robots if "camera_topic" in r or "camera_type" in r]


# ======================================================================================
# Phase A3 additions: each robot's car code repos (`repos`) and robot_repos(). The tests above are unchanged.
# ======================================================================================

CAR_REPO = {"name": "lid-bot-ws", "url": "https://github.com/eshaqam23/lid-bot-ws",
            "commit": "87ba556ebeef13a058d1f2f0b5998de6a105ece0", "role": "car"}
DEP_REPO = {"name": "sllidar_ros2", "url": "https://github.com/Slamtec/sllidar_ros2",
            "commit": "34300099fadfc772965962dec837bf436706188f", "role": "dependency",
            "note": "upstream HEAD on 2026-11-14; the commit on the car is unknown"}


def with_repos(data, index=1, repos=None):
    return with_robot(data, index, repos=copy.deepcopy([CAR_REPO, DEP_REPO] if repos is None else repos))


def with_repo_change(data, index=1, repo_index=0, drop=(), **changes):
    """`data` with robot `index` given the two repos, repo `repo_index` changed (keys in `drop` removed)."""
    repos = [CAR_REPO, DEP_REPO]
    changed = {k: v for k, v in {**repos[repo_index], **changes}.items() if k not in drop}
    return with_repos(data, index, [changed if i == repo_index else r for i, r in enumerate(repos)])


REPO_URL_MSG = "url must be"
# B1: the camera and gripper cars' own repos (fleet pins)
CAM_REPO = {"name": "cam-bot-ws", "url": "https://github.com/eshaqam23/cam-bot-ws",
            "commit": "cd2c969fdcf5681ac9a054eee7369573d340f2c6", "role": "car"}
GRIPPER_REPO = {"name": "gripper-bot-ws", "url": "https://github.com/eshaqam23/gripper-bot-ws",
                "commit": "e40d9d0c0740d3399efe3558bf38aa9ab7d83354", "role": "car"}
SIM_REPO = {"name": "synapse", "url": "https://github.com/Corebrum/corebrum-synapse",
            "commit": "6f7b7840e2b3345f66412a0fb800f294cb94667c", "role": "car", "path": "ros2_ws/src/synapse_sim",
            "note": "the simulation package of Corebrum Synapse ($SYNAPSE); only this subtree is the robot's code"}
REPO_COMMIT_MSG = "commit must be"
REPO_NAME_MSG = "name must be"

REPOS_REJECTED = [
    pytest.param(lambda: with_robot(laptop_fleet(), 1, repos={"lid-bot-ws": CAR_REPO}), "repos must be a list",
                 id="repos_mapping"),
    pytest.param(lambda: with_robot(laptop_fleet(), 1, repos=None), "repos must be a list", id="repos_null"),
    pytest.param(lambda: with_repos(laptop_fleet(), 1, ["lid-bot-ws"]), "must be a mapping", id="repo_not_mapping"),
    pytest.param(lambda: with_repo_change(laptop_fleet(), drop=("url",)), "missing key 'url'", id="repo_no_url"),
    pytest.param(lambda: with_repo_change(laptop_fleet(), drop=("commit",)), "missing key 'commit'",
                 id="repo_no_commit"),
    pytest.param(lambda: with_repo_change(laptop_fleet(), drop=("name",)), "missing key 'name'", id="repo_no_name"),
    pytest.param(lambda: with_repo_change(laptop_fleet(), drop=("role",)), "missing key 'role'", id="repo_no_role"),
    pytest.param(lambda: with_repo_change(laptop_fleet(), branch="main"), "unknown key 'branch'",
                 id="repo_unknown_key"),
    pytest.param(lambda: with_repo_change(laptop_fleet(), path="../outside"), "path must be", id="repo_path_dotdot"),
    pytest.param(lambda: with_repo_change(laptop_fleet(), path="/abs/dir"), "path must be", id="repo_path_absolute"),
    pytest.param(lambda: with_repo_change(laptop_fleet(), path="a//b"), "path must be", id="repo_path_empty_part"),
    pytest.param(lambda: with_repo_change(laptop_fleet(), path=r"a\b"), "path must be", id="repo_path_backslash"),
    pytest.param(lambda: with_repo_change(laptop_fleet(), path=""), "path must be", id="repo_path_empty"),
    pytest.param(lambda: with_repo_change(laptop_fleet(), path=5), "path must be", id="repo_path_not_text"),
    pytest.param(lambda: with_repo_change(laptop_fleet(), url="http://github.com/eshaqam23/lid-bot-ws"),
                 REPO_URL_MSG, id="url_http"),
    pytest.param(lambda: with_repo_change(laptop_fleet(), url="git@github.com:eshaqam23/lid-bot-ws.git"),
                 REPO_URL_MSG, id="url_ssh"),
    pytest.param(lambda: with_repo_change(laptop_fleet(), url="file:///tmp/lid-bot-ws"), REPO_URL_MSG,
                 id="url_file"),
    pytest.param(lambda: with_repo_change(laptop_fleet(), url="https://user:secret@github.com/eshaqam23/lid-bot-ws"),
                 REPO_URL_MSG, id="url_credentials"),
    pytest.param(lambda: with_repo_change(laptop_fleet(), url="https://github.com/eshaqam23/lid bot"), REPO_URL_MSG,
                 id="url_space"),
    pytest.param(lambda: with_repo_change(laptop_fleet(), url="https://github.com/x?ref=main"), REPO_URL_MSG,
                 id="url_query"),
    pytest.param(lambda: with_repo_change(laptop_fleet(), url="https://github.com"), REPO_URL_MSG, id="url_no_path"),
    pytest.param(lambda: with_repo_change(laptop_fleet(), url="https://-oProxyCommand=x/y"), REPO_URL_MSG,
                 id="url_option_host"),
    pytest.param(lambda: with_repo_change(laptop_fleet(), url=None), REPO_URL_MSG, id="url_null"),
    pytest.param(lambda: with_repo_change(laptop_fleet(), commit="87ba556"), REPO_COMMIT_MSG, id="commit_short"),
    pytest.param(lambda: with_repo_change(laptop_fleet(), commit="87BA556EBEEF13A058D1F2F0B5998DE6A105ECE0"),
                 REPO_COMMIT_MSG, id="commit_uppercase"),
    pytest.param(lambda: with_repo_change(laptop_fleet(), commit="87ba556ebeef13a058d1f2f0b5998de6a105ece0a"),
                 REPO_COMMIT_MSG, id="commit_41_hex"),
    pytest.param(lambda: with_repo_change(laptop_fleet(), commit="87ba556ebeef13a058d1f2f0b5998de6a105ecez"),
                 REPO_COMMIT_MSG, id="commit_not_hex"),
    pytest.param(lambda: with_repo_change(laptop_fleet(), commit="main"), REPO_COMMIT_MSG, id="commit_branch_name"),
    pytest.param(lambda: with_repo_change(laptop_fleet(), commit=870), REPO_COMMIT_MSG, id="commit_int"),
    pytest.param(lambda: with_repo_change(laptop_fleet(), repo_index=1, name="lid-bot-ws"), "duplicate repo name",
                 id="duplicate_name"),
    pytest.param(lambda: with_repo_change(laptop_fleet(), name="../evil"), REPO_NAME_MSG, id="name_traversal"),
    pytest.param(lambda: with_repo_change(laptop_fleet(), name=".."), REPO_NAME_MSG, id="name_dotdot"),
    pytest.param(lambda: with_repo_change(laptop_fleet(), name="a/b"), REPO_NAME_MSG, id="name_slash"),
    pytest.param(lambda: with_repo_change(laptop_fleet(), name="-rf"), REPO_NAME_MSG, id="name_option"),
    pytest.param(lambda: with_repo_change(laptop_fleet(), name=""), REPO_NAME_MSG, id="name_empty"),
    pytest.param(lambda: with_repo_change(laptop_fleet(), role="firmware"), "role must be", id="role_unknown"),
    pytest.param(lambda: with_repo_change(laptop_fleet(), role=None), "role must be", id="role_null"),
    pytest.param(lambda: with_repo_change(laptop_fleet(), repo_index=1, note=""), "note must be", id="note_empty"),
    pytest.param(lambda: with_repo_change(laptop_fleet(), repo_index=1, note=["x"]), "note must be", id="note_list"),
    pytest.param(lambda: with_repo_change(desktop_fleet(), url="ssh://github.com/x/y"), REPO_URL_MSG,
                 id="desktop_url_ssh"),
]


@pytest.mark.parametrize("build, expect", REPOS_REJECTED)
def test_repos_rejected(build, expect):
    data = build()
    profile = data["profile"]
    assert_rejected_verbose(fleet.validate_fleet(data, profile), expect)


def test_pair_rejects_repos_on_one_profile_only():
    laptop = with_repos(laptop_fleet())
    assert fleet.validate_fleet(laptop, "laptop") == []
    problems = fleet.validate_pair(laptop, desktop_fleet())
    assert_rejected_verbose(problems, "repos differ")
    assert_rejected(problems, "lidar_01")


def test_pair_rejects_repos_with_different_commit():
    other = "0" * 40
    desktop = with_repo_change(desktop_fleet(), commit=other)
    assert fleet.validate_fleet(desktop, "desktop") == []
    problems = fleet.validate_pair(with_repos(laptop_fleet()), desktop)
    assert_rejected_verbose(problems, "repos differ")
    assert_rejected(problems, other)


def test_pair_rejects_repos_in_different_order():
    desktop = with_repos(desktop_fleet(), repos=[DEP_REPO, CAR_REPO])
    assert_rejected(fleet.validate_pair(with_repos(laptop_fleet()), desktop), "repos differ")


def test_cli_lint_fails_on_bad_repo_commit(tmp_path):
    root = make_root(tmp_path, copy_real=True)
    path = root / "fleet.desktop.yaml"
    text = path.read_text()
    assert CAR_REPO["commit"] in text
    path.write_text(text.replace(CAR_REPO["commit"], CAR_REPO["commit"][:7], 1))
    result = run_cli("--root", str(root), "lint", env=base_env())
    print(result.stdout)
    assert result.returncode == 1
    assert any("fleet.desktop.yaml" in line and REPO_COMMIT_MSG in line for line in result.stdout.splitlines())
    assert any("repos differ" in line for line in result.stdout.splitlines())


def test_robot_repos_refuses_unknown_robot_and_invalid_fleet():
    with pytest.raises(fleet.FleetError, match="unknown robot"):
        fleet.robot_repos(with_repos(laptop_fleet()), "laptop", "tank_07")
    with pytest.raises(fleet.FleetError, match="does not validate"):
        fleet.robot_repos(with_repo_change(laptop_fleet(), commit="main"), "laptop", "lidar_01")


# ---------------------------------------------------------------- repos: acceptance


def test_repos_accepted_on_both_profiles_and_empty_list_allowed():
    assert fleet.validate_fleet(with_repos(laptop_fleet()), "laptop") == []
    assert fleet.validate_fleet(with_repo_change(laptop_fleet(), path="ros2_ws/src/synapse_sim"), "laptop") == []
    assert fleet.validate_fleet(with_repos(desktop_fleet()), "desktop") == []
    assert fleet.validate_fleet(with_repos(laptop_fleet(), 0, []), "laptop") == []
    assert fleet.validate_pair(with_repos(laptop_fleet()), with_repos(desktop_fleet())) == []


def test_robot_repos_returns_new_dicts_and_empty_when_absent():
    data = with_repos(laptop_fleet())
    before = copy.deepcopy(data)
    repos = fleet.robot_repos(data, "laptop", "lidar_01")
    assert repos == [CAR_REPO, DEP_REPO]
    repos[0]["commit"] = "changed"
    assert data == before
    assert fleet.robot_repos(data, "laptop", "camera_01") == []


@pytest.mark.parametrize("path", [REAL_LAPTOP, REAL_DESKTOP], ids=["laptop", "desktop"])
def test_real_files_list_the_car_repos(path):
    data = fleet.load_fleet(path)
    repos = {r["id"]: r["repos"] for r in data["robots"]}
    assert repos == {"camera_01": [CAM_REPO], "lidar_01": [CAR_REPO, DEP_REPO], "gripper_01": [GRIPPER_REPO],
                     "sim_amr_01": [SIM_REPO]}
    sim = next(r for r in data["robots"] if r["id"] == "sim_amr_01")
    assert (sim["sim"], sim["emulated"], sim["domain_id"], sim["rosbridge_port"]) == (True, False, 50, 9094)


# ---------------------------------------------------------------- a simulated robot (Phase A5): sim: true

SIM = {"id": "sim_amr_01", "domain_id": 50, "rosbridge_port": 9094, "emulated": False, "sim": True}


def with_sim(data, **changes):
    """`data` plus the sim robot (laptop: ip 127.0.0.1; desktop: a placeholder)."""
    out = copy.deepcopy(data)
    extra = {"ip": "127.0.0.1"} if data["profile"] == "laptop" else {"ip": None, "placeholder": True}
    out["robots"].append({**SIM, **extra, **changes})
    return out


SIM_REJECTED = [
    pytest.param(lambda: with_sim(laptop_fleet(), sim="yes"), "laptop", "sim must be a boolean", id="sim_not_bool"),
    pytest.param(lambda: with_sim(laptop_fleet(), emulated=True), "laptop", "a sim robot must be emulated: false",
                 id="sim_and_emulated"),
    pytest.param(lambda: with_robot(laptop_fleet(), 0, sim=True), "laptop", "a sim robot must be emulated: false",
                 id="emulated_car_marked_sim"),
    pytest.param(lambda: with_sim(laptop_fleet(), rosbridge_port=9093), "laptop", "rosbridge_port 9093",
                 id="sim_on_a_car_port"),
    pytest.param(lambda: with_sim(laptop_fleet(), sim=False), "laptop", "emulated: true", id="laptop_real_robot"),
    pytest.param(lambda: with_sim(laptop_fleet(), ip="192.168.50.20"), "laptop", "127.0.0.1", id="sim_laptop_lan_ip"),
    pytest.param(lambda: with_sim(desktop_fleet(), emulated=True), "desktop", "emulated: false",
                 id="desktop_sim_emulated"),
]


@pytest.mark.parametrize("build, profile, expect", SIM_REJECTED)
def test_sim_robot_rejected(build, profile, expect):
    assert_rejected(fleet.validate_fleet(build(), profile), expect)


def test_sim_robot_accepted_on_both_profiles_and_is_not_an_emulated_car():
    lap, desk = with_sim(laptop_fleet()), with_sim(desktop_fleet())
    assert fleet.validate_fleet(lap, "laptop") == []
    assert fleet.validate_fleet(desk, "desktop") == []
    assert fleet.validate_pair(lap, desk) == []
    assert [c["id"] for c in fleet.emulated_cars(lap)] == ["camera_01", "lidar_01", "gripper_01"]


def test_pair_rejects_sim_on_one_profile_only():
    desk = with_sim(desktop_fleet())
    desk["robots"][-1].pop("sim")
    assert_rejected(fleet.validate_pair(with_sim(laptop_fleet()), desk), "sim differs")


def test_evidence_of_refuses_a_sim_robot_and_names_the_others():
    lap = with_sim(laptop_fleet())
    assert fleet.evidence_of(lap["robots"][0]) == "emulated"
    assert fleet.evidence_of(desktop_fleet()["robots"][0]) == "observed"
    with pytest.raises(fleet.FleetError, match="sim robot"):
        fleet.evidence_of(lap["robots"][-1])


# ---------------------------------------------------- car_rmw (A9: the RMW of every process that talks to a car)


def test_car_rmw_is_refused_on_the_laptop():
    problems = fleet.validate_fleet(with_top(laptop_fleet(), car_rmw="rmw_cyclonedds_cpp"), "laptop")
    assert_rejected(problems, "car_rmw is a desktop key")
    assert any("ros_local_env.sh" in p for p in problems), problems


@pytest.mark.parametrize("value", ["rmw_zenoh_cpp", "cyclonedds", "", 5, True, ["rmw_fastrtps_cpp"]])
def test_desktop_car_rmw_must_be_a_dds_rmw_that_takes_static_peers(value):
    problems = fleet.validate_fleet(with_top(desktop_fleet(), car_rmw=value), "desktop")
    assert len(problems) == 1 and "car_rmw must be null (unset) or one of" in problems[0], problems


@pytest.mark.parametrize("value", [None, *fleet.CAR_RMWS])
def test_desktop_car_rmw_unset_or_a_dds_rmw_validates(value):
    assert fleet.validate_fleet(with_top(desktop_fleet(), car_rmw=value), "desktop") == []


def test_car_rmw_absent_validates_and_counts_as_unset():
    assert "car_rmw" not in desktop_fleet()
    assert fleet.validate_fleet(desktop_fleet(), "desktop") == []
    with pytest.raises(fleet.FleetError, match="car_rmw is unset"):
        fleet.car_rmw(desktop_fleet(filled=True), "desktop")


def test_car_rmw_refused_while_unset_on_the_laptop_or_invalid_then_given():
    with pytest.raises(fleet.FleetError, match="car_rmw is unset in fleet.desktop.yaml"):
        fleet.car_rmw(with_top(desktop_fleet(filled=True), car_rmw=None), "desktop")
    with pytest.raises(fleet.FleetError, match="ros_local_env.sh"):
        fleet.car_rmw(laptop_fleet(), "laptop")
    with pytest.raises(fleet.FleetError, match="does not validate"):
        fleet.car_rmw(with_top(desktop_fleet(), car_rmw="rmw_zenoh_cpp"), "desktop")
    given = with_top(desktop_fleet(filled=True), car_rmw="rmw_fastrtps_cpp")
    assert fleet.car_rmw(given, "desktop") == "rmw_fastrtps_cpp"


def test_the_real_desktop_fleet_sets_car_rmw_to_the_cars_fast_dds():
    """B1: S4's Hive workers reached all three cars on Fast DDS; B1 listed each car's topics through it."""
    data = fleet.load_fleet(REAL_DESKTOP)
    assert fleet.car_rmw(data, "desktop") == "rmw_fastrtps_cpp"
    assert "car_rmw" not in fleet.load_fleet(REAL_LAPTOP)


def test_main_car_rmw_refuses_unset_and_the_laptop_then_prints(tmp_path, capsys):
    root = make_root(tmp_path, laptop=laptop_fleet(), desktop=desktop_fleet(filled=True))
    assert fleet.main(["--root", str(root), "car-rmw"], environ={"HIVE_FLEET": "desktop"}) == 1
    refused = capsys.readouterr()
    assert refused.out == "" and "car_rmw is unset" in refused.err
    assert fleet.main(["--root", str(root), "car-rmw"], environ={"HIVE_FLEET": "laptop"}) == 1
    refused = capsys.readouterr()
    assert refused.out == "" and "ros_local_env.sh" in refused.err
    given = with_top(desktop_fleet(filled=True), car_rmw="rmw_cyclonedds_cpp")
    (root / "fleet.desktop.yaml").write_text(yaml.safe_dump(given, sort_keys=False))
    assert fleet.main(["--root", str(root), "car-rmw"], environ={"HIVE_FLEET": "desktop"}) == 0
    assert capsys.readouterr().out == "rmw_cyclonedds_cpp\n"
