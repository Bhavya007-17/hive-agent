#!/usr/bin/env python3
"""Fleet profile validator and resolver (stdlib + PyYAML only).

The fleet files at the repo root describe the robots of one machine profile:

    fleet.laptop.yaml    laptop:  WSL2, the cars are local emulators on 127.0.0.1
    fleet.desktop.yaml   desktop: native Ubuntu, the real cars on the network

The active profile comes from HIVE_FLEET (environment), else from the HIVE_FLEET= line in the
repo's .env. It is never guessed from the machine.

A robot may name its camera stream with camera_topic + camera_type (both or neither);
emulated_cars() hands the laptop's emulated cars to scripts/emulator_config.py.
A robot with sim: true (Phase A5) is a simulated robot (Gazebo, scripts/sim_up.sh): emulated: false on both
profiles, rosbridge port 9094, allowed on the laptop; it is neither emulated nor observed (evidence_of refuses it).

A robot lists the code repos of its car in `repos` (Phase A3): [{name, url, commit, role, note?}], [] when none
is known. url is https, commit is the full 40-hex pin, role is car | dependency; names are unique per robot and
safe as a directory name (knowledge/fetch.py clones into knowledge/cache/<robot_id>/<name>). Both profiles must
list the same repos (validate_pair). robot_repos() hands one robot's repos to knowledge/fetch.py and body.py.

car_rmw (Phase A9, desktop only, optional): the RMW_IMPLEMENTATION of every process on the desktop that talks to
a car (scripts/ros_env.sh), one of CAR_RMWS; null or absent = unset, and car_rmw() refuses it while unset
(Phase D0 measures the cars' RMW). The laptop's RMW is scripts/ros_local_env.sh's, so the key is refused there.

    python3 scripts/fleet.py profile           print the active profile
    python3 scripts/fleet.py lint              validate both fleet files and the pair
    python3 scripts/fleet.py env <robot_id>    print eval-safe export lines for one robot
    python3 scripts/fleet.py car-rmw           print the desktop's car-facing RMW (refused while unset)

Common option: --root <dir> (default: the repo root) holds the fleet files and .env.
Exit status: 0 ok, 1 refused / invalid, 2 usage error.
"""
import argparse
import ipaddress
import os
import re
import sys
from pathlib import Path

from strict_yaml import StrictYamlError, load_yaml_strict

SCHEMA = "hive.fleet.v1"
PROFILES = ("laptop", "desktop")
HIVE_DOMAIN_ID = 77
EMULATOR_CONTROL_DOMAIN_ID = 99
DOMAIN_ID_MIN, DOMAIN_ID_MAX = 0, 101
ROSBRIDGE_PORT_MIN, ROSBRIDGE_PORT_MAX = 9091, 9093
SIM_ROSBRIDGE_PORT = 9094
LAPTOP_IP = "127.0.0.1"

TOP_KEYS = ("schema", "profile", "hive_domain_id", "emulator_control_domain_id", "robots")
TOP_OPTIONAL_KEYS = ("car_rmw",)
# The RMWs the desktop's car-facing processes may use: DDS ones, which honour ROS_AUTOMATIC_DISCOVERY_RANGE and
# ROS_STATIC_PEERS (scripts/ros_env.sh). rmw_zenoh_cpp discovers through its router instead: not offered.
CAR_RMWS = ("rmw_cyclonedds_cpp", "rmw_fastrtps_cpp", "rmw_fastrtps_dynamic_cpp")
ROBOT_REQUIRED_KEYS = ("id", "ip", "domain_id", "rosbridge_port", "emulated")
ROBOT_OPTIONAL_KEYS = ("placeholder", "sim", "camera_topic", "camera_type", "repos")
ROBOT_ID_PATTERN = r"[a-z][a-z0-9_]*"
_ROBOT_ID_RE = re.compile(ROBOT_ID_PATTERN)
REPO_REQUIRED_KEYS = ("name", "url", "commit", "role")
REPO_OPTIONAL_KEYS = ("path", "note")
REPO_ROLES = ("car", "dependency")
REPO_NAME_PATTERN = r"[A-Za-z0-9][A-Za-z0-9._-]*"
_REPO_NAME_RE = re.compile(REPO_NAME_PATTERN)
REPO_COMMIT_PATTERN = r"[0-9a-f]{40}"
_REPO_COMMIT_RE = re.compile(REPO_COMMIT_PATTERN)
# https://<host>/<path>: a DNS host (no user:password@, no port games, no leading '-'), a path of safe characters,
# no query or fragment.
REPO_URL_PATTERN = r"https://[A-Za-z0-9](?:[A-Za-z0-9.-]*[A-Za-z0-9])?(?:/[A-Za-z0-9._~-]+)+/?"
_REPO_URL_RE = re.compile(REPO_URL_PATTERN)
CAMERA_TOPIC_PATTERN = r"/[A-Za-z0-9_]+(/[A-Za-z0-9_]+)*"
_CAMERA_TOPIC_RE = re.compile(CAMERA_TOPIC_PATTERN)
CAMERA_TYPE = "sensor_msgs/msg/Image"
# Values printed for eval are ints, canonical IPv4 or fixed literals; this re-checks them.
_SHELL_SAFE_RE = re.compile(r"[A-Za-z0-9.]+")

DEFAULT_ROOT = Path(__file__).resolve().parent.parent


class FleetError(Exception):
    """A fleet file, profile or robot request that must be refused."""


# ------------------------------------------------------------------------------- loading


def load_fleet(path):
    """Parse one fleet file with the strict loader (duplicate keys refused). Raises FleetError."""
    try:
        return load_yaml_strict(path)
    except StrictYamlError as exc:
        raise FleetError(str(exc)) from exc


# ---------------------------------------------------------------------------- validation


def _is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _type_name(value):
    return "null" if value is None else type(value).__name__


def _robot_label(index, robot):
    rid = robot.get("id")
    if isinstance(rid, str) and _ROBOT_ID_RE.fullmatch(rid):
        return f"robots[{index}] ({rid})"
    return f"robots[{index}]"


def _desktop_ip_problem(ip):
    """None when `ip` is a usable real-car IPv4 address, else the problem."""
    if ip is None:
        return "ip is null but placeholder is not true; fill the car's IPv4 address or set placeholder: true"
    if not isinstance(ip, str):
        return f"ip must be an IPv4 address string, got {_type_name(ip)} {ip!r}"
    try:
        addr = ipaddress.IPv4Address(ip)
    except ValueError:
        return f"ip {ip!r} is not a valid IPv4 address"
    if str(addr) != ip:
        return f"ip {ip!r} is not in canonical dotted-quad form ({addr})"
    if addr.is_loopback:
        return f"ip {ip} is loopback; desktop robots are real cars on the network"
    if addr.is_unspecified or addr.is_multicast or addr.is_reserved:
        return f"ip {ip} cannot be a car's address (unspecified, multicast or reserved)"
    return None


def _camera_problems(where, robot):
    """Problems with the optional camera_topic / camera_type pair of one robot."""
    present = [k for k in ("camera_topic", "camera_type") if k in robot]
    if not present:
        return []
    if len(present) == 1:
        return [f"{where}: camera_topic and camera_type go together: give both or neither (only {present[0]} given)"]
    problems = []
    topic, ctype = robot["camera_topic"], robot["camera_type"]
    if not (isinstance(topic, str) and _CAMERA_TOPIC_RE.fullmatch(topic)):
        problems.append(
            f"{where}: camera_topic must be an absolute ROS topic name matching ^{CAMERA_TOPIC_PATTERN}$, got {topic!r}"
        )
    if ctype != CAMERA_TYPE:
        problems.append(
            f"{where}: camera_type must be exactly {CAMERA_TYPE!r}, the only type the emulator renders today; "
            f"got {ctype!r}"
        )
    return problems


def _repo_problems(where, index, repo):
    """Problems with one entry of a robot's `repos` list."""
    at = f"{where}: repos[{index}]"
    if not isinstance(repo, dict):
        return [f"{at} must be a mapping, got {_type_name(repo)} {repo!r}"]
    allowed = REPO_REQUIRED_KEYS + REPO_OPTIONAL_KEYS
    problems = [f"{at}: unknown key {k!r}" for k in sorted(set(repo) - set(allowed), key=str)]
    problems += [f"{at}: missing key {k!r}" for k in REPO_REQUIRED_KEYS if k not in repo]
    name, url, commit, role = (repo.get(k) for k in REPO_REQUIRED_KEYS)
    if "name" in repo and not (isinstance(name, str) and _REPO_NAME_RE.fullmatch(name)):
        problems.append(f"{at}: name must be a string matching ^{REPO_NAME_PATTERN}$ (a directory name), got {name!r}")
    if "url" in repo and not (isinstance(url, str) and _REPO_URL_RE.fullmatch(url)):
        problems.append(f"{at}: url must be an https URL https://<host>/<path> without credentials, query or "
                        f"fragment, got {url!r}")
    if "commit" in repo and not (isinstance(commit, str) and _REPO_COMMIT_RE.fullmatch(commit)):
        problems.append(f"{at}: commit must be the full 40-digit lowercase hex commit, got {commit!r}")
    if "role" in repo and role not in REPO_ROLES:
        problems.append(f"{at}: role must be one of {', '.join(REPO_ROLES)}, got {role!r}")
    if "note" in repo and not (isinstance(repo["note"], str) and repo["note"].strip()):
        problems.append(f"{at}: note must be a non-empty string, got {repo['note']!r}")
    if "path" in repo and not _is_repo_subdir(repo["path"]):
        problems.append(f"{at}: path must be a repo-relative posix directory (the robot's code is that subtree) "
                        f"without empty, '.' or '..' parts, got {repo['path']!r}")
    return problems


def _is_repo_subdir(path):
    return (isinstance(path, str) and "\\" not in path and not path.startswith("/")
            and all(part not in ("", ".", "..") for part in path.split("/")))


def _repos_problems(where, repos):
    """Problems with a robot's `repos` value: a list of repo mappings with unique names."""
    if not isinstance(repos, list):
        return [f"{where}: repos must be a list ([] when no repo is known), got {_type_name(repos)} {repos!r}"]
    problems, seen = [], {}
    for index, repo in enumerate(repos):
        problems += _repo_problems(where, index, repo)
        name = repo.get("name") if isinstance(repo, dict) else None
        if isinstance(name, str):
            if name in seen:
                problems.append(f"{where}: repos[{index}]: duplicate repo name {name!r} (also repos[{seen[name]}])")
            else:
                seen[name] = index
    return problems


def _validate_robot(index, robot, profile):
    """Problems of one robot mapping that do not depend on the other robots."""
    where = _robot_label(index, robot)
    problems = []
    allowed = ROBOT_REQUIRED_KEYS + ROBOT_OPTIONAL_KEYS
    problems += [f"{where}: unknown key {k!r}" for k in sorted(set(robot) - set(allowed), key=str)]
    problems += [f"{where}: missing key {k!r}" for k in ROBOT_REQUIRED_KEYS if k not in robot]

    rid = robot.get("id")
    if "id" in robot and not (isinstance(rid, str) and _ROBOT_ID_RE.fullmatch(rid)):
        problems.append(f"{where}: id must be a non-empty string matching ^{ROBOT_ID_PATTERN}$, got {rid!r}")

    if "domain_id" in robot:
        dom = robot["domain_id"]
        if not _is_int(dom):
            problems.append(f"{where}: domain_id must be an integer, got {_type_name(dom)} {dom!r}")
        elif not DOMAIN_ID_MIN <= dom <= DOMAIN_ID_MAX:
            problems.append(f"{where}: domain_id {dom} is out of range {DOMAIN_ID_MIN}..{DOMAIN_ID_MAX}")
        elif dom == HIVE_DOMAIN_ID:
            problems.append(f"{where}: domain_id {dom} is reserved for the Hive domain")
        elif dom == EMULATOR_CONTROL_DOMAIN_ID:
            problems.append(f"{where}: domain_id {dom} is reserved for emulator control")

    sim = robot.get("sim", False)
    if not isinstance(sim, bool):
        problems.append(f"{where}: sim must be a boolean, got {_type_name(sim)} {sim!r}")
    if "rosbridge_port" in robot:
        port = robot["rosbridge_port"]
        if not _is_int(port):
            problems.append(f"{where}: rosbridge_port must be an integer, got {_type_name(port)} {port!r}")
        elif sim is True and port != SIM_ROSBRIDGE_PORT:
            problems.append(f"{where}: rosbridge_port {port}: a sim robot uses port {SIM_ROSBRIDGE_PORT}")
        elif sim is not True and not ROSBRIDGE_PORT_MIN <= port <= ROSBRIDGE_PORT_MAX:
            problems.append(
                f"{where}: rosbridge_port {port} is out of range {ROSBRIDGE_PORT_MIN}..{ROSBRIDGE_PORT_MAX}"
            )

    emulated = robot.get("emulated")
    if "emulated" in robot and not isinstance(emulated, bool):
        problems.append(f"{where}: emulated must be a boolean, got {_type_name(emulated)} {emulated!r}")
    if sim is True and emulated is not False:
        problems.append(f"{where}: a sim robot must be emulated: false (it is simulated, not emulated)")

    placeholder = robot.get("placeholder", False)
    placeholder_ok = isinstance(placeholder, bool)
    if not placeholder_ok:
        problems.append(f"{where}: placeholder must be a boolean, got {_type_name(placeholder)} {placeholder!r}")
    problems += _camera_problems(where, robot)
    if "repos" in robot:
        problems += _repos_problems(where, robot["repos"])

    if profile == "laptop":
        if emulated is False and sim is not True:
            problems.append(f"{where}: laptop robots must be emulated: true (or sim: true)")
        if "ip" in robot and not (isinstance(robot["ip"], str) and robot["ip"] == LAPTOP_IP):
            problems.append(f"{where}: laptop robots must have ip {LAPTOP_IP}, got {robot['ip']!r}")
        if placeholder is True:
            problems.append(f"{where}: placeholder is only allowed in the desktop profile")
    else:
        if emulated is True:
            problems.append(f"{where}: desktop robots must be emulated: false")
        if placeholder_ok and "ip" in robot:
            ip = robot["ip"]
            if placeholder:
                if ip is not None:
                    problems.append(
                        f"{where}: a placeholder robot must have ip: null, got {ip!r}; "
                        "set placeholder: false once ip and domain_id are the real car's"
                    )
            else:
                ip_problem = _desktop_ip_problem(ip)
                if ip_problem:
                    problems.append(f"{where}: {ip_problem}")
    return problems


def _uniqueness_problems(robots):
    """Duplicate id / domain_id / rosbridge_port across robots (only well-typed values)."""
    problems = []
    first_seen = {"id": {}, "domain_id": {}, "rosbridge_port": {}}
    for index, robot in enumerate(robots):
        if not isinstance(robot, dict):
            continue
        where = _robot_label(index, robot)
        for key, seen in first_seen.items():
            value = robot.get(key)
            usable = isinstance(value, str) if key == "id" else _is_int(value)
            if not usable:
                continue
            if value in seen:
                problems.append(f"{where}: duplicate {key} {value!r} (also robots[{seen[value]}])")
            else:
                seen[value] = index
    return problems


def validate_fleet(data, profile):
    """List of human-readable problems with one fleet file's data; empty when valid."""
    if profile not in PROFILES:
        raise ValueError(f"profile must be one of {PROFILES}, got {profile!r}")
    if not isinstance(data, dict):
        return [f"top level must be a mapping, got {_type_name(data)}"]

    problems = [f"unknown key {k!r} at top level" for k in sorted(set(data) - set(TOP_KEYS + TOP_OPTIONAL_KEYS),
                                                                   key=str)]
    problems += [f"missing key {k!r} at top level" for k in TOP_KEYS if k not in data]
    if "car_rmw" in data:
        problems += _car_rmw_problems(data["car_rmw"], profile)

    if "schema" in data and data["schema"] != SCHEMA:
        problems.append(f"schema must be {SCHEMA!r}, got {data['schema']!r}")
    if "profile" in data and data["profile"] != profile:
        problems.append(f"profile must be {profile!r} in fleet.{profile}.yaml, got {data['profile']!r}")
    fixed = (("hive_domain_id", HIVE_DOMAIN_ID), ("emulator_control_domain_id", EMULATOR_CONTROL_DOMAIN_ID))
    for key, expected in fixed:
        if key in data and not (_is_int(data[key]) and data[key] == expected):
            problems.append(f"{key} must be the integer {expected}, got {data[key]!r}")

    if "robots" in data:
        robots = data["robots"]
        if not isinstance(robots, list) or not robots:
            problems.append(f"robots must be a non-empty list, got {robots!r}")
        else:
            for index, robot in enumerate(robots):
                if isinstance(robot, dict):
                    problems += _validate_robot(index, robot, profile)
                else:
                    problems.append(f"robots[{index}] must be a mapping, got {_type_name(robot)} {robot!r}")
            problems += _uniqueness_problems(robots)
    return problems


def _car_rmw_problems(value, profile):
    if profile == "laptop":
        return ["car_rmw is a desktop key (the laptop's RMW is scripts/ros_local_env.sh's)"]
    if value is None or (isinstance(value, str) and value in CAR_RMWS):
        return []
    return [f"car_rmw must be null (unset) or one of {', '.join(CAR_RMWS)} (a DDS RMW that takes "
            f"ROS_STATIC_PEERS), got {value!r}"]


def car_rmw(data, profile):
    """The RMW_IMPLEMENTATION of the desktop's car-facing processes (scripts/ros_env.sh). Raises FleetError on the
    laptop, for a fleet that does not validate, and while car_rmw is unset (Phase D0 measures it)."""
    if profile == "laptop":
        raise FleetError("the laptop has no car_rmw: its RMW is scripts/ros_local_env.sh's")
    problems = validate_fleet(data, profile)
    if problems:
        raise FleetError(f"fleet.{profile}.yaml does not validate ({len(problems)} problems): " + "; ".join(problems))
    value = data.get("car_rmw")
    if value is None:
        raise FleetError("refused: car_rmw is unset in fleet.desktop.yaml (Phase D0 measures the cars' RMW, then "
                         f"sets it to one of {', '.join(CAR_RMWS)})")
    return value


def _robots_by_id(data):
    robots = data.get("robots") if isinstance(data, dict) else None
    if not isinstance(robots, list):
        return {}
    return {r["id"]: r for r in robots if isinstance(r, dict) and isinstance(r.get("id"), str)}


def validate_pair(laptop, desktop):
    """Problems where the two profiles disagree on robot ids, domain ids or rosbridge ports."""
    lap, desk = _robots_by_id(laptop), _robots_by_id(desktop)
    only_laptop, only_desktop = sorted(set(lap) - set(desk)), sorted(set(desk) - set(lap))
    problems = [f"robot {r!r} is in fleet.laptop.yaml but not in fleet.desktop.yaml" for r in only_laptop]
    problems += [f"robot {r!r} is in fleet.desktop.yaml but not in fleet.laptop.yaml" for r in only_desktop]
    for rid in sorted(set(lap) & set(desk)):
        for key in ("domain_id", "rosbridge_port"):
            a, b = lap[rid].get(key), desk[rid].get(key)
            if (type(a), a) != (type(b), b):
                problems.append(f"robot {rid!r}: {key} differs (laptop {a!r}, desktop {b!r})")
        a, b = lap[rid].get("sim", False), desk[rid].get("sim", False)
        if (type(a), a) != (type(b), b):
            problems.append(f"robot {rid!r}: sim differs (laptop {a!r}, desktop {b!r})")
        missing = "<no repos key>"
        a, b = lap[rid].get("repos", missing), desk[rid].get("repos", missing)
        if a != b:
            problems.append(f"robot {rid!r}: repos differ (laptop {a!r}, desktop {b!r}); both profiles index the same "
                            "car code")
    return problems


# ----------------------------------------------------------------------------- resolving


def _env_file_value(env_file, key):
    """The value of `key` from a KEY=value .env file, None when absent. Never returns other keys."""
    env_file = Path(env_file)
    if not env_file.is_file():
        return None
    try:
        text = env_file.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise FleetError(f"cannot read {env_file}: {exc}") from exc
    values = []
    for raw in text.splitlines():
        line = raw.strip()
        if line.startswith("export "):
            line = line[len("export "):].lstrip()
        name, sep, value = line.partition("=")
        if line.startswith("#") or not sep or name.strip() != key:
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        values.append(value)
    if len(set(values)) > 1:
        raise FleetError(f"{env_file} has conflicting {key}= lines: {', '.join(repr(v) for v in values)}")
    return values[-1] if values else None


def resolve_profile(environ, env_file):
    """'laptop' or 'desktop' from HIVE_FLEET, else from the .env file. Raises FleetError."""
    value = environ.get("HIVE_FLEET", "")
    source = "HIVE_FLEET (environment)"
    if value == "":
        value = _env_file_value(env_file, "HIVE_FLEET")
        source = f"HIVE_FLEET in {env_file}"
        if value is None:
            raise FleetError(
                f"HIVE_FLEET is not set and {env_file} has no HIVE_FLEET= line; "
                "set HIVE_FLEET=laptop or HIVE_FLEET=desktop (the profile is never guessed)"
            )
    if value not in PROFILES:
        raise FleetError(f"{source} is {value!r}; it must be exactly 'laptop' or 'desktop'")
    return value


def robot_env(data, profile, robot_id):
    """The ROS environment for one robot of a validated fleet. Raises FleetError."""
    problems = validate_fleet(data, profile)
    if problems:
        raise FleetError(f"fleet.{profile}.yaml does not validate ({len(problems)} problems): " + "; ".join(problems))
    robot = next((r for r in data["robots"] if r["id"] == robot_id), None)
    if robot is None:
        known = ", ".join(r["id"] for r in data["robots"])
        raise FleetError(f"unknown robot id {robot_id!r} in fleet.{profile}.yaml (known: {known})")
    if profile == "desktop" and robot.get("placeholder", False):
        raise FleetError(
            f"refused: {robot_id} is a placeholder, fill fleet.desktop.yaml "
            "(real ip and domain_id, then placeholder: false)"
        )
    env = {"ROS_DOMAIN_ID": str(robot["domain_id"]), "ROS_AUTOMATIC_DISCOVERY_RANGE": "LOCALHOST"}
    if profile == "desktop":
        return {**env, "ROS_STATIC_PEERS": str(ipaddress.IPv4Address(robot["ip"]))}
    return env


def robot_repos(data, profile, robot_id):
    """New dicts of one robot's `repos` in a validated fleet ([] when the robot lists none). Raises FleetError."""
    problems = validate_fleet(data, profile)
    if problems:
        raise FleetError(f"fleet.{profile}.yaml does not validate ({len(problems)} problems): " + "; ".join(problems))
    robot = next((r for r in data["robots"] if r["id"] == robot_id), None)
    if robot is None:
        known = ", ".join(r["id"] for r in data["robots"])
        raise FleetError(f"unknown robot id {robot_id!r} in fleet.{profile}.yaml (known: {known})")
    return [dict(repo) for repo in robot.get("repos", [])]


def emulated_cars(data):
    """One new dict per robot of a validated laptop fleet: what the emulator needs to start each car.

    Keys: id, domain_id, rosbridge_port, camera_topic and camera_type (None when the robot gives none).
    Only robots with emulated: true (a sim robot is started by scripts/sim_up.sh, not by the emulator).
    Raises FleetError for any other profile or a fleet that does not validate.
    """
    profile = data.get("profile") if isinstance(data, dict) else None
    if profile != "laptop":
        raise FleetError(f"emulated cars are defined only by the laptop fleet (profile 'laptop'), got {profile!r}")
    problems = validate_fleet(data, "laptop")
    if problems:
        raise FleetError(f"fleet.laptop.yaml does not validate ({len(problems)} problems): " + "; ".join(problems))
    return [
        {
            "id": robot["id"],
            "domain_id": robot["domain_id"],
            "rosbridge_port": robot["rosbridge_port"],
            "camera_topic": robot.get("camera_topic"),
            "camera_type": robot.get("camera_type"),
        }
        for robot in data["robots"] if robot["emulated"]
    ]


def evidence_of(robot):
    """The evidence class of what is read live from a validated fleet robot: emulated (the laptop emulator) or
    observed (a real car). Raises FleetError for a sim robot: its graph is neither."""
    if robot.get("sim", False):
        raise FleetError(f"{robot['id']} is a sim robot: what it publishes is neither emulated nor observed evidence")
    return "emulated" if robot["emulated"] else "observed"


def env_lines(env):
    """Shell lines for `eval`; without ROS_STATIC_PEERS they unset any stale value."""
    peers = ["ROS_STATIC_PEERS"] if "ROS_STATIC_PEERS" in env else []
    names = ["ROS_DOMAIN_ID", "ROS_AUTOMATIC_DISCOVERY_RANGE"] + peers
    for name in names:
        if not _SHELL_SAFE_RE.fullmatch(env[name]):
            raise FleetError(f"refusing to print unsafe value for {name}: {env[name]!r}")
    lines = [f"export {name}={env[name]}" for name in names]
    return lines if "ROS_STATIC_PEERS" in env else lines + ["unset ROS_STATIC_PEERS"]


# ----------------------------------------------------------------------------------- CLI


def lint(root):
    """(output lines, problem count) for both fleet files and the pair check."""
    out, count, loaded = [], 0, {}
    for profile in PROFILES:
        name = f"fleet.{profile}.yaml"
        try:
            data = load_fleet(Path(root) / name)
        except FleetError as exc:
            out.append(f"FAIL  {name}: {exc}")
            count += 1
            continue
        loaded[profile] = data
        problems = validate_fleet(data, profile)
        out += [f"FAIL  {name}: {p}" for p in problems]
        count += len(problems)
    desktop_robots = _robots_by_id(loaded.get("desktop"))
    for rid, robot in desktop_robots.items():
        if robot.get("placeholder") is True and _ROBOT_ID_RE.fullmatch(rid):
            out.append(f"note  fleet.desktop.yaml: {rid} is a placeholder (ip/domain not filled)")
    if len(loaded) == len(PROFILES):
        pair = validate_pair(loaded["laptop"], loaded["desktop"])
        out += [f"FAIL  fleet.laptop.yaml <-> fleet.desktop.yaml: {p}" for p in pair]
        count += len(pair)
    out.append("FLEET LINT: OK" if count == 0 else f"FLEET LINT: FAIL ({count} problems)")
    return out, count


def _parser():
    root_help = "directory holding fleet.*.yaml and .env (default: the repo root)"
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--root", default=argparse.SUPPRESS, help=root_help)
    parser = argparse.ArgumentParser(prog="fleet.py", description="HIVE fleet profile validator and resolver.")
    parser.add_argument("--root", default=str(DEFAULT_ROOT), help=root_help)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("profile", parents=[common], help="print the active profile name")
    sub.add_parser("lint", parents=[common], help="validate both fleet files and the pair check")
    env = sub.add_parser("env", parents=[common], help="print eval-safe export lines for one robot")
    env.add_argument("robot_id")
    sub.add_parser("car-rmw", parents=[common], help="print the desktop's car-facing RMW (refused while unset)")
    return parser


def main(argv=None, environ=None):
    args = _parser().parse_args(argv)
    environ = os.environ if environ is None else environ
    root = Path(args.root)
    try:
        if args.command == "lint":
            lines, count = lint(root)
            print("\n".join(lines))
            return 0 if count == 0 else 1
        profile = resolve_profile(environ, root / ".env")
        if args.command == "profile":
            print(profile)
            return 0
        data = load_fleet(root / f"fleet.{profile}.yaml")
        if args.command == "car-rmw":
            output = car_rmw(data, profile) + "\n"
        else:
            output = "\n".join(env_lines(robot_env(data, profile, args.robot_id))) + "\n"
    except FleetError as exc:
        print(f"fleet.py: {exc}", file=sys.stderr)
        return 1
    sys.stdout.write(output)  # only after everything succeeded: nothing on stdout on error
    return 0


if __name__ == "__main__":
    sys.exit(main())
