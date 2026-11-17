#!/usr/bin/env python3
"""Phase A1 car parameters: guard caps, one car's resolved parameters, the guard params file (stdlib + PyYAML).

hive_car_stack/config/guard_caps.yaml (schema hive.guard-caps.v1) holds each robot's kind and speed caps: a
policy of ours, not a property of the car. Everything else comes from the validated sources: the fleet file of
the profile through scripts/fleet.py and robots/ through scripts/body.py. resolve() is the one place where a
car's A1 parameters are put together (schema hive.car-params.v1); guard_params() turns them into COMMON
contract G2. Nothing is defaulted: a missing value is refused, an unknown deadband floor is an explicit null.

    python3 scripts/car_params.py lint                                     guard_caps.yaml vs the active fleet
    python3 scripts/car_params.py resolve <robot_id>                       the car's parameters as JSON
    python3 scripts/car_params.py guard <robot_id> [--no-floor] [--out FILE]   the guard params file (G2)

Common option: --root <dir> (default: the repo root). The profile comes from HIVE_FLEET, else from .env.
Exit status: 0 ok, 1 refused / invalid, 2 usage error.
"""
import argparse
import json
import math
import os
import sys
from pathlib import Path

import body
import fleet
from strict_yaml import StrictYamlError, load_yaml_strict

CAPS_SCHEMA = "hive.guard-caps.v1"
PARAMS_SCHEMA = "hive.car-params.v1"
GUARD_SCHEMA = "hive.guard-params.v1"
CAPS_FILE = "hive_car_stack/config/guard_caps.yaml"
CAPS_TOP_KEYS = ("schema", "robots")
CAPS_ROBOT_KEYS = ("kind", "v_max_mps", "w_max_radps")
CAP_UNITS = (("v_max_mps", "m/s"), ("w_max_radps", "rad/s"))
KINDS = ("amr", "arm", "drone", "rover")  # Synapse's documented robot kinds (core/src/config.ts:206-216)
TWIST = "geometry_msgs/msg/Twist"
FLOOR_FACT = "deadband.wheel_start_mps"
UNKNOWN = {"value": None, "evidence": "unknown"}
# (feature, topic key, body facts of its topic and type); the feature names are Synapse's frozen vocabulary.
STREAMS = (
    ("base", "cmd_vel", "drive.cmd_topic", "drive.cmd_type"),
    ("lidar", "lidar", "lidar.topic", "lidar.type"),
    ("camera", "camera", "camera.topic", "camera.type"),
    ("gripper", "gripper", "gripper.topic", "gripper.type"),
)
FEATURE_ORDER = ("base", "camera", "lidar", "gripper")


class CarParamsError(Exception):
    """Car parameters that must be refused; the message says what to fix."""


def _type_name(value):
    return "null" if value is None else type(value).__name__


def _positive(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value > 0


def _got(value):
    return "got null" if value is None else f"got {_type_name(value)} {value!r}"


# ------------------------------------------------------------------------------- caps file


def load_caps(root):
    """The parsed guard caps file under root (not validated). Raises CarParamsError."""
    try:
        return load_yaml_strict(Path(root) / CAPS_FILE)
    except StrictYamlError as exc:
        raise CarParamsError(str(exc)) from exc


def _entry_problems(robot_id, entry):
    where = f"robots.{robot_id}"
    if not isinstance(entry, dict):
        return [f"{where} must be a mapping with {', '.join(CAPS_ROBOT_KEYS)}, {_got(entry)}"]
    problems = [f"{where}: unknown key {k!r} (allowed: {', '.join(CAPS_ROBOT_KEYS)})"
                for k in sorted(set(entry) - set(CAPS_ROBOT_KEYS), key=str)]
    problems += [f"{where}: missing key {k!r} (there are no defaults)" for k in CAPS_ROBOT_KEYS if k not in entry]
    if "kind" in entry and entry["kind"] not in KINDS:
        problems.append(f"{where}.kind must be one of {', '.join(KINDS)}, {_got(entry['kind'])}")
    problems += [f"{where}.{key} must be a finite number > 0 ({unit}), {_got(entry[key])}"
                 for key, unit in CAP_UNITS if key in entry and not _positive(entry[key])]
    return problems


def validate_caps(data, robot_ids, profile):
    """Problems of the caps file against the robot ids of fleet.<profile>.yaml; empty when valid."""
    if not isinstance(data, dict):
        return [f"top level must be a mapping, {_got(data)}"]
    problems = [f"unknown key {k!r} at top level" for k in sorted(set(data) - set(CAPS_TOP_KEYS), key=str)]
    problems += [f"missing key {k!r} at top level" for k in CAPS_TOP_KEYS if k not in data]
    if "schema" in data and data["schema"] != CAPS_SCHEMA:
        problems.append(f"schema must be {CAPS_SCHEMA!r}, {_got(data['schema'])}")
    robots = data.get("robots")
    if "robots" not in data:
        return problems
    if not isinstance(robots, dict) or not robots:
        shape = ", ".join(CAPS_ROBOT_KEYS)
        return problems + [f"robots must be a non-empty mapping of robot id -> {{{shape}}}, {_got(robots)}"]
    problems += [f"robots: robot {rid!r} of fleet.{profile}.yaml has no caps; add it (there are no defaults)"
                 for rid in robot_ids if rid not in robots]
    problems += [f"robots: robot {rid!r} is not in fleet.{profile}.yaml; remove it"
                 for rid in robots if rid not in robot_ids]
    return problems + [p for rid, entry in robots.items() if rid in robot_ids for p in _entry_problems(rid, entry)]


# --------------------------------------------------------------------------------- fleet


def _fleet(root, profile):
    """(fleet data, problems) of fleet.<profile>.yaml under root."""
    try:
        data = fleet.load_fleet(Path(root) / f"fleet.{profile}.yaml")
    except fleet.FleetError as exc:
        return None, [str(exc)]
    return data, fleet.validate_fleet(data, profile)


def lint(root, profile):
    """(output lines, problem count): the caps file against the robots of the validated fleet.<profile>.yaml."""
    data, fleet_problems = _fleet(root, profile)
    if fleet_problems:
        found = [(f"fleet.{profile}.yaml", p) for p in fleet_problems]
    else:
        try:
            ids = [robot["id"] for robot in data["robots"]]
            found = [(CAPS_FILE, p) for p in validate_caps(load_caps(root), ids, profile)]
        except CarParamsError as exc:
            found = [(CAPS_FILE, str(exc))]
    lines = [f"FAIL  {label}: {problem}" for label, problem in found]
    lines.append("GUARD CAPS LINT: OK" if not found else f"GUARD CAPS LINT: FAIL ({len(found)} problems)")
    return lines, len(found)


# ------------------------------------------------------------------------------ resolving


def _fleet_robot(root, robot_id, profile):
    """The fleet entry of one robot; fleet.robot_env refuses invalid fleets, unknown ids and placeholders."""
    data, problems = _fleet(root, profile)
    if data is None:
        raise CarParamsError(problems[0])
    try:
        fleet.robot_env(data, profile, robot_id)
    except fleet.FleetError as exc:
        raise CarParamsError(str(exc)) from exc
    return data, next(robot for robot in data["robots"] if robot["id"] == robot_id)


def _caps(root, fleet_data, robot_id, profile):
    caps = load_caps(root)
    problems = validate_caps(caps, [robot["id"] for robot in fleet_data["robots"]], profile)
    if problems:
        raise CarParamsError(f"{CAPS_FILE} does not validate ({len(problems)} problems): " + "; ".join(problems))
    return caps["robots"][robot_id]


def _value(facts, key):
    fact = facts.get(key)
    return fact.get("value") if isinstance(fact, dict) else None


def _streams(robot_id, fleet_robot, facts, profile):
    """(topics, types) of the car's streams; the fleet's camera_topic / camera_type win over the body.

    Same rule as scripts/emulator_config.py: a fleet camera key for a car without camera facts is refused.
    """
    topics = {key: _value(facts, topic) for _, key, topic, _ in STREAMS}
    types = {key: _value(facts, mtype) for _, key, _, mtype in STREAMS}
    camera = fleet_robot.get("camera_topic")
    if camera is None:
        return topics, types
    if not any(key.startswith("camera.") for key in facts):
        raise CarParamsError(f"{robot_id}: fleet.{profile}.yaml gives camera_topic {camera!r} but "
                             f"robots/{robot_id}.yaml has no camera facts")
    return {**topics, "camera": camera}, {**types, "camera": fleet_robot["camera_type"]}


def _wheel_base(robot_id, facts):
    fact = facts.get("drive.wheel_base_m") or UNKNOWN
    if fact["value"] is None:
        raise CarParamsError(f"{robot_id}: drive.wheel_base_m is unknown (evidence {fact['evidence']}); the cmd "
                             f"guard cannot run without it: fill it in robots/{robot_id}.yaml")
    return {"value": fact["value"], "evidence": fact["evidence"]}


def _floor(robot_id, facts):
    """The per-wheel deadband floor from the body fact when it carries a value, else an explicit unknown."""
    fact = facts.get(FLOOR_FACT)
    value = fact.get("value") if isinstance(fact, dict) else None
    if value is None:
        return dict(UNKNOWN)
    if not _positive(value):
        raise CarParamsError(f"{robot_id}: {FLOOR_FACT} must be a finite number > 0 (m/s), {_got(value)}")
    return {"value": value, "evidence": fact["evidence"]}


def resolve(root, robot_id, profile):
    """The A1 parameters of one car (schema hive.car-params.v1) as a new dict. Raises CarParamsError."""
    root = Path(root)
    fleet_data, robot = _fleet_robot(root, robot_id, profile)
    caps = _caps(root, fleet_data, robot_id, profile)
    try:
        facts = body.resolve(root / "robots", robot_id, profile)
    except body.BodyError as exc:
        raise CarParamsError(str(exc)) from exc
    topics, types = _streams(robot_id, robot, facts, profile)
    present = {feature for feature, key, _, _ in STREAMS if topics[key] is not None}
    return {
        "schema": PARAMS_SCHEMA,
        "robot_id": robot_id,
        "profile": profile,
        "emulated": robot["emulated"],
        "kind": caps["kind"],
        "domain_id": robot["domain_id"],
        "rosbridge_url": f"ws://127.0.0.1:{robot['rosbridge_port']}",
        "features": [feature for feature in FEATURE_ORDER if feature in present],
        "topics": topics,
        "types": types,
        "caps": {key: float(caps[key]) for key, _ in CAP_UNITS},
        "wheel_base_m": _wheel_base(robot_id, facts),
        "wheel_start_mps": _floor(robot_id, facts),
    }


# --------------------------------------------------------------------------- guard params


def _floor_problems(floor, v_max, w_max, base):
    """Contract G2 consistency: the floor inside the speed cap, a pure spin at the floor inside the turn cap."""
    if floor is None:
        return []
    problems = []
    if floor > v_max:
        problems.append(f"wheel_start_mps {floor} is above v_max_mps {v_max}: a wheel at the floor would break the "
                        "speed cap; lower the floor or raise v_max_mps")
    spin = 2 * floor / base
    if spin > w_max:
        problems.append(f"a pure spin at the floor turns at 2 * {floor} / {base} = {spin:.4g} rad/s, above "
                        f"w_max_radps {w_max}; lower the floor or raise w_max_radps")
    return problems


def guard_params(params, no_floor=False):
    """The guard params document (COMMON contract G2) of resolved car parameters. Raises CarParamsError.

    no_floor forces wheel_start_mps to null (deadband commissioning runs the guard without a floor).
    """
    rid = params["robot_id"]
    if params["topics"]["cmd_vel"] is None:
        raise CarParamsError(f"{rid}: the car has no base (drive.cmd_topic unknown); there is no command topic "
                             "to guard")
    if params["types"]["cmd_vel"] != TWIST:
        raise CarParamsError(f"{rid}: drive.cmd_type is {params['types']['cmd_vel']!r}; the cmd guard publishes "
                             f"{TWIST} only")
    caps, base = params["caps"], params["wheel_base_m"]["value"]
    floor = None if no_floor else params["wheel_start_mps"]["value"]
    problems = _floor_problems(floor, caps["v_max_mps"], caps["w_max_radps"], base)
    if problems:
        raise CarParamsError(f"{rid}: guard params refused: " + "; ".join(problems))
    return {
        "schema": GUARD_SCHEMA,
        "robot_id": rid,
        "cmd_vel_topic": params["topics"]["cmd_vel"],
        "v_max_mps": caps["v_max_mps"],
        "w_max_radps": caps["w_max_radps"],
        "wheel_base_m": base,
        "wheel_start_mps": floor,
    }


# ----------------------------------------------------------------------------------- CLI


def _parser():
    root_help = "directory holding fleet.*.yaml, robots/, hive_car_stack/config/ and .env (default: the repo root)"
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--root", default=argparse.SUPPRESS, help=root_help)
    parser = argparse.ArgumentParser(prog="car_params.py", description="HIVE Phase A1 car parameters.")
    parser.add_argument("--root", default=str(fleet.DEFAULT_ROOT), help=root_help)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("lint", parents=[common], help="validate guard_caps.yaml against the active fleet")
    resolve_cmd = sub.add_parser("resolve", parents=[common], help="print one car's parameters as JSON")
    resolve_cmd.add_argument("robot_id")
    guard_cmd = sub.add_parser("guard", parents=[common], help="print or write the guard params file (G2)")
    guard_cmd.add_argument("robot_id")
    guard_cmd.add_argument("--no-floor", action="store_true", help="write wheel_start_mps: null (no deadband floor)")
    guard_cmd.add_argument("--out", help="write the JSON to this file instead of stdout")
    return parser


def main(argv=None, environ=None):
    args = _parser().parse_args(argv)
    environ = os.environ if environ is None else environ
    root = Path(args.root)
    try:
        profile = fleet.resolve_profile(environ, root / ".env")
        if args.command == "lint":
            lines, count = lint(root, profile)
            print("\n".join(lines))
            return 0 if count == 0 else 1
        params = resolve(root, args.robot_id, profile)
        doc = params if args.command == "resolve" else guard_params(params, no_floor=args.no_floor)
    except (fleet.FleetError, CarParamsError) as exc:
        print(f"car_params.py: {exc}", file=sys.stderr)
        return 1
    text = json.dumps(doc, indent=2, allow_nan=False) + "\n"
    out = getattr(args, "out", None)
    if out is None:
        sys.stdout.write(text)
        return 0
    try:
        Path(out).write_text(text, encoding="utf-8")
    except OSError as exc:
        print(f"car_params.py: cannot write {out}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
