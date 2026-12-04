"""scripts/ros_env.sh <robot_id> (A9): the ROS environment of every script that talks to a car's ROS domain.

laptop: scripts/ros_local_env.sh exactly, plus the robot's domain; desktop: the fleet's car_rmw (refused while unset),
LOCALHOST discovery + ROS_STATIC_PEERS=<car ip>, no loopback pin. Bad cases first: an unset car_rmw, a placeholder
robot, an unknown robot, no argument; each refusal leaves the caller's shell as it was. Then the two profiles'
environments, the env(1) arguments of the executed form, and the scripts that must go through it."""
import os
import re
import subprocess
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parents[2]
SCRIPTS = REPO / "scripts"
ROS_ENV_SH = SCRIPTS / "ros_env.sh"
ROS_LOCAL_ENV_SH = SCRIPTS / "ros_local_env.sh"
JAZZY = Path("/opt/ros/jazzy/setup.bash")
NAMES = ("RMW_IMPLEMENTATION", "ROS_DOMAIN_ID", "ROS_AUTOMATIC_DISCOVERY_RANGE", "ROS_STATIC_PEERS",
         "ROS_LOCALHOST_ONLY", "CYCLONEDDS_URI", "FASTRTPS_DEFAULT_PROFILES_FILE")
# What a caller's shell may carry in: every value ros_env.sh must replace or clear.
STALE = {"RMW_IMPLEMENTATION": "stale_rmw", "ROS_DOMAIN_ID": "5", "ROS_STATIC_PEERS": "10.9.9.9",
         "ROS_LOCALHOST_ONLY": "1", "CYCLONEDDS_URI": "stale_uri", "FASTRTPS_DEFAULT_PROFILES_FILE": "/stale.xml"}
CARS = [("camera_01", 91, 9091), ("lidar_01", 92, 9092), ("gripper_01", 93, 9093)]
# The scripts that talk to a car's ROS domain; each takes that environment from scripts/ros_env.sh.
CAR_DOMAIN_SCRIPTS = ("car_stack_up.sh", "car_bridges_up.sh", "nav_up.sh", "sim_up.sh", "emulators_up.sh",
                      "a6_cancel_probe.sh", "a6_selfcheck.sh", "a7_selfcheck.sh")
# A ROS_DOMAIN_ID assignment (plain, exported or a command's prefix) whose value is not the Hive domain.
BY_HAND_DOMAIN_RE = re.compile(r'(?:^|[\s;(&|])(?:export\s+)?ROS_DOMAIN_ID=(?!"?\$\{?HIVE_DOMAIN)')

needs_ros = pytest.mark.skipif(not JAZZY.is_file(), reason="needs /opt/ros/jazzy")


def fleet_doc(profile, filled=False, car_rmw="absent"):
    robots = []
    for n, (rid, dom, port) in enumerate(CARS):
        robot = {"id": rid, "domain_id": dom, "rosbridge_port": port}
        if profile == "laptop":
            robot.update(ip="127.0.0.1", emulated=True)
        else:
            robot.update(ip=f"192.168.50.{11 + n}" if filled else None, emulated=False, placeholder=not filled)
        robots.append(robot)
    doc = {"schema": "hive.fleet.v1", "profile": profile, "hive_domain_id": 77, "emulator_control_domain_id": 99,
           "robots": robots}
    return doc if car_rmw == "absent" else {**doc, "car_rmw": car_rmw}


def root_with(tmp_path, filled=False, car_rmw="absent"):
    """A fleet root of a test (HIVE_FLEET_ROOT): the laptop fleet and a desktop fleet as asked."""
    root = tmp_path / "root"
    root.mkdir()
    (root / "fleet.laptop.yaml").write_text(yaml.safe_dump(fleet_doc("laptop"), sort_keys=False))
    (root / "fleet.desktop.yaml").write_text(yaml.safe_dump(fleet_doc("desktop", filled, car_rmw), sort_keys=False))
    return root


def env_of(profile, root=None):
    """A clean environment carrying every stale value; root None = the repo's own fleet files."""
    env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": os.environ.get("HOME", "/tmp"),
           "LANG": "C.UTF-8", "HIVE_FLEET": profile, **STALE}
    return {**env, "HIVE_FLEET_ROOT": str(root)} if root else env


PRE = 'exports_before="$(export -p)"; flags_before="$-"\n'
REPORT = r"""
printf 'rc=%s\n' "$rc"
for v in RMW_IMPLEMENTATION ROS_DOMAIN_ID ROS_AUTOMATIC_DISCOVERY_RANGE ROS_STATIC_PEERS ROS_LOCALHOST_ONLY \
         CYCLONEDDS_URI FASTRTPS_DEFAULT_PROFILES_FILE; do
  if printenv "$v" >/dev/null; then printf 'env %s=%s\n' "$v" "$(printenv "$v")"; fi
done
if [ "$exports_before" = "$(export -p)" ]; then echo 'exports unchanged'; else echo 'exports changed'; fi
if [ "$flags_before" = "$-" ]; then echo 'flags unchanged'; else echo "flags changed: $flags_before -> $-"; fi
if declare -F | grep -q ' __hive_'; then echo 'function leaked'; else echo 'no function leaked'; fi
if [ -n "$(compgen -v __hive_)" ]; then echo 'variable leaked'; else echo 'no variable leaked'; fi
case ":${AMENT_PREFIX_PATH-}:" in *:/opt/ros/jazzy:*) echo 'ros base sourced' ;; *) echo 'no ros base' ;; esac
echo alive
"""


def run_bash(script, env):
    """Run script in a clean bash; $1 inside it is the path of ros_env.sh."""
    return subprocess.run(["bash", "--noprofile", "--norc", "-c", script, "bash", str(ROS_ENV_SH)],
                          env=env, capture_output=True, text=True, timeout=120)


def source_it(env, robot="lidar_01", prelude=""):
    """(the report lines, {name: value} of the exported NAMES) after `source ros_env.sh <robot>`."""
    result = run_bash(prelude + PRE + f'rc=0; source "$1" {robot} || rc=$?\n' + REPORT, env)
    values = dict(m.groups() for m in (re.fullmatch(r"env (\w+)=(.*)", line) for line in result.stdout.splitlines())
                  if m)
    return result, result.stdout.splitlines(), values


def assert_refused_unchanged(result, lines, values, rc="rc=1"):
    assert rc in lines, (result.stdout, result.stderr)
    assert values == STALE  # nothing replaced, nothing cleared, nothing added
    for said in ("exports unchanged", "no ros base", "no function leaked", "no variable leaked", "alive"):
        assert said in lines, (said, result.stdout)


# ------------------------------------------------------------------------------------------------ refusals


def test_the_real_desktop_fleet_refuses_its_placeholder_robot():
    # B1: the real desktop fleet sets car_rmw and fills its three cars; sim_amr_01 is still a placeholder
    result, lines, values = source_it(env_of("desktop"), robot="sim_amr_01")
    assert_refused_unchanged(result, lines, values)
    assert "placeholder" in result.stderr and "car_rmw is unset" not in result.stderr


def test_filled_desktop_robots_are_still_refused_while_car_rmw_is_unset(tmp_path):
    result, lines, values = source_it(env_of("desktop", root_with(tmp_path, filled=True, car_rmw=None)))
    assert_refused_unchanged(result, lines, values)
    assert "car_rmw is unset" in result.stderr


def test_a_placeholder_robot_is_refused_before_the_ros_base_changes(tmp_path):
    result, lines, values = source_it(env_of("desktop", root_with(tmp_path, car_rmw="rmw_fastrtps_cpp")))
    assert_refused_unchanged(result, lines, values)
    assert "placeholder" in result.stderr


def test_an_unknown_robot_is_refused():
    result, lines, values = source_it(env_of("laptop"), robot="tank_07")
    assert_refused_unchanged(result, lines, values)
    assert "unknown robot" in result.stderr


def test_no_robot_id_is_a_usage_error_sourced_and_executed():
    result = run_bash(PRE + 'f="$1"; set --; rc=0; source "$f" || rc=$?\n' + REPORT, env_of("laptop"))
    assert "rc=2" in result.stdout.splitlines() and "exports unchanged" in result.stdout.splitlines()
    assert "usage" in result.stderr
    executed = subprocess.run(["bash", str(ROS_ENV_SH)], env=env_of("laptop"), capture_output=True, text=True,
                              timeout=60)
    assert executed.returncode == 2 and executed.stdout == "" and "usage" in executed.stderr


def test_a_refusal_keeps_the_callers_set_eu_and_shell(tmp_path):
    result, lines, values = source_it(env_of("desktop", root_with(tmp_path, filled=True, car_rmw=None)),
                                      prelude="set -eu\n")
    assert_refused_unchanged(result, lines, values)
    assert "flags unchanged" in lines and "car_rmw is unset" in result.stderr


def test_an_executed_refusal_prints_nothing(tmp_path):
    env = env_of("desktop", root_with(tmp_path, filled=True, car_rmw=None))
    result = subprocess.run([str(ROS_ENV_SH), "lidar_01"], env=env, capture_output=True, text=True, timeout=60)
    assert result.returncode == 1 and result.stdout == ""
    assert "car_rmw is unset" in result.stderr


# ---------------------------------------------------------------------------------------- the environments


@needs_ros
def test_desktop_is_the_car_rmw_localhost_and_the_cars_ip_without_a_loopback_pin(tmp_path):
    env = env_of("desktop", root_with(tmp_path, filled=True, car_rmw="rmw_fastrtps_cpp"))
    result, lines, values = source_it(env, prelude="set -eu\n")
    assert "rc=0" in lines, result.stderr
    assert values == {"RMW_IMPLEMENTATION": "rmw_fastrtps_cpp", "ROS_DOMAIN_ID": "92",
                      "ROS_AUTOMATIC_DISCOVERY_RANGE": "LOCALHOST", "ROS_STATIC_PEERS": "192.168.50.12"}
    for said in ("ros base sourced", "flags unchanged", "no function leaked", "no variable leaked", "alive"):
        assert said in lines, (said, result.stdout)
    assert "ros_env: HIVE_FLEET=desktop robot=lidar_01 RMW_IMPLEMENTATION=rmw_fastrtps_cpp" in result.stderr
    assert "no loopback pin" in result.stderr


def ros_local_env_values():
    """The NAMES exactly as `source scripts/ros_local_env.sh` leaves them, from the same stale start."""
    script = f'source "{ROS_LOCAL_ENV_SH}"\n' + "".join(
        f'printenv {name} >/dev/null && printf "%s=%s\\n" {name} "$(printenv {name})"\n' for name in NAMES)
    out = subprocess.run(["bash", "--noprofile", "--norc", "-c", script], env=env_of("laptop"), capture_output=True,
                         text=True, timeout=60).stdout
    return dict(line.split("=", 1) for line in out.splitlines())


@needs_ros
def test_laptop_is_ros_local_env_exactly_plus_the_robots_domain():
    expected = {**ros_local_env_values(), "ROS_DOMAIN_ID": "43"}
    assert expected["RMW_IMPLEMENTATION"] == "rmw_cyclonedds_cpp" and 'address="127.0.0.1"' in expected[
        "CYCLONEDDS_URI"]
    result, lines, values = source_it(env_of("laptop"))
    assert "rc=0" in lines, result.stderr
    assert values == expected
    assert "ros base sourced" in lines and "no function leaked" in lines
    assert "ros_env: HIVE_FLEET=laptop robot=lidar_01 RMW_IMPLEMENTATION=rmw_cyclonedds_cpp" in result.stderr


def executed(env, robot="lidar_01"):
    result = subprocess.run([str(ROS_ENV_SH), robot], env=env, capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr
    return result.stdout.splitlines()


def through_env(env, robot="lidar_01"):
    """The NAMES as a command started with `env <the printed arguments>` sees them."""
    script = ('out="$(bash "$1" ' + robot + ')" || exit 9\nmapfile -t args <<<"$out"\n'
              'env "${args[@]}" bash --noprofile --norc -c \'for v in ' + " ".join(NAMES) + '; do '
              'if printenv "$v" >/dev/null; then printf "%s=%s\\n" "$v" "$(printenv "$v")"; fi; done\'\n')
    result = run_bash(script, env)
    assert result.returncode == 0, result.stderr
    return dict(line.split("=", 1) for line in result.stdout.splitlines())


@needs_ros
@pytest.mark.parametrize("profile", ["laptop", "desktop"])
def test_executed_it_prints_env_arguments_unsets_first_that_give_the_sourced_environment(tmp_path, profile):
    env = env_of(profile, root_with(tmp_path, filled=True, car_rmw="rmw_cyclonedds_cpp")
                 if profile == "desktop" else None)
    lines = executed(env)
    kinds = ["unset" if line.startswith("--unset=") else "set" for line in lines]
    assert kinds == sorted(kinds, key=lambda kind: kind != "unset"), lines  # env(1) takes no option after NAME=value
    named = [line[len("--unset="):] if line.startswith("--unset=") else line.split("=", 1)[0] for line in lines]
    assert sorted(named) == sorted(NAMES), lines  # every managed name, once
    _, _, sourced = source_it(env)
    assert through_env(env) == sourced
    if profile == "desktop":
        assert "--unset=CYCLONEDDS_URI" in lines and "ROS_STATIC_PEERS=192.168.50.12" in lines
    else:
        assert "--unset=ROS_STATIC_PEERS" in lines and sourced["CYCLONEDDS_URI"] == ros_local_env_values()[
            "CYCLONEDDS_URI"]


# ---------------------------------------------------------------------------------------- who goes through it


def code_lines(path):
    """(line number, text) of the lines of a shell script that are not comments."""
    return [(n, line) for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
            if line.strip() and not line.lstrip().startswith("#")]


def test_only_ros_env_uses_fleet_env_and_no_script_reads_a_cars_domain_itself():
    offenders = [f"{path.name}:{n}: {line.strip()}" for path in sorted(SCRIPTS.glob("*.sh"))
                 if path.name not in ("ros_env.sh", "fleet_env.sh") for n, line in code_lines(path)
                 if "fleet_env.sh" in line or re.search(r'fleet\.py"? env\b', line)]
    assert offenders == []


@pytest.mark.parametrize("name", CAR_DOMAIN_SCRIPTS)
def test_every_car_domain_script_goes_through_ros_env(name):
    lines = code_lines(SCRIPTS / name)
    assert any("ros_env.sh" in line for _, line in lines), f"{name} does not use scripts/ros_env.sh"
    by_hand = [f"{n}: {line.strip()}" for n, line in lines if BY_HAND_DOMAIN_RE.search(line)]
    assert by_hand == [], f"{name} sets a ROS domain that is not the Hive domain by hand"


ROSBRIDGE_START = "ros2 launch rosbridge_server rosbridge_websocket_launch.xml"
VENV_FIRST = 'PATH="$ROOT/.venv/bin:$PATH"'


def test_every_rosbridge_start_runs_the_venvs_python3():
    """rosbridge_websocket and rosapi_node start with #!/usr/bin/env python3: every script that starts a rosbridge puts
    the repo's .venv first on PATH, on the launch line or on a line before it, as fleet_up.sh does (A12.2: a python3
    without tornado first on the desktop's PATH kept the bridge down)."""
    starters, offenders = [], []
    for path in sorted(SCRIPTS.glob("*.sh")):
        lines = code_lines(path)
        for i, (n, line) in enumerate(lines):
            if ROSBRIDGE_START in line:
                starters.append(path.name)
                if not any(VENV_FIRST in text for _, text in lines[:i + 1]):
                    offenders.append(f"{path.name}:{n}: {line.strip()}")
    assert sorted(set(starters)) == ["a6_cancel_probe.sh", "car_bridges_up.sh", "emulators_up.sh", "fleet_up.sh",
                                     "sim_up.sh"]
    assert offenders == []


@pytest.mark.parametrize("line, by_hand", [
    ('oncar() { ROS_DOMAIN_ID="$CAR_DOMAIN" "$@"; }', True),
    ('export ROS_DOMAIN_ID="$DOMAIN"', True),
    ('  ROS_DOMAIN_ID="$domain" setsid ros2 launch x', True),
    ('ROS_DOMAIN_ID=$HIVE_DOMAIN "$PY" skill_goal.py', False),
    ("CAR_DOMAIN=\"$(sed -n 's/^ROS_DOMAIN_ID=//p' <<<\"$car_env\")\"", False),
])
def test_the_by_hand_domain_pattern(line, by_hand):
    assert bool(BY_HAND_DOMAIN_RE.search(line)) is by_hand
