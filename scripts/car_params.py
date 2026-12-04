#!/usr/bin/env python3
"""Phase A1 car parameters: guard caps, one car's resolved parameters, the guard params file (PyYAML + pydantic).

Each robot's kind and speed caps are in its body file robots/<id>.yaml (agenticros.kind and safety.*, schema
hive.body.v1): the caps are a policy of ours, not a property of the car. Everything comes from the validated
sources: the fleet file of the profile through scripts/fleet.py and the overlaid body through scripts/body.py
(hive_agent.body). resolve() is the one place where a car's A1 parameters are put together (schema
hive.car-params.v1); guard_params() turns them into COMMON contract G2. Nothing is defaulted: a missing value is
refused, an unknown deadband floor is an explicit null.

    python3 scripts/car_params.py lint                                     the bodies of the active fleet's robots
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

import arena
import body
import fleet

PARAMS_SCHEMA = "hive.car-params.v1"
GUARD_SCHEMA = "hive.guard-params.v1"
CAP_KEYS = ("v_max_mps", "w_max_radps")
TWIST = "geometry_msgs/msg/Twist"
FLOOR_FACT = "deadband.wheel_start_mps"
FLOOR_CLASSES = ("self_measured", "emulated")  # B0: the evidence classes the guard's floor is read from
UNKNOWN = {"value": None, "evidence": "unknown"}
# (feature, topic key, body facts of its topic and type); the feature names are Synapse's frozen vocabulary.
STREAMS = (
    ("base", "cmd_vel", "drive.cmd_topic", "drive.cmd_type"),
    ("lidar", "lidar", "lidar.topic", "lidar.type"),
    ("camera", "camera", "camera.topic", "camera.type"),
    ("gripper", "gripper", "gripper.topic", "gripper.type"),
)
FEATURE_ORDER = ("base", "camera", "lidar", "gripper")
# the localization methods whose pose is in the arena-frame map (A6 slam; A10 tracked: the observer's map)
MAP_LOCALIZATIONS = ("slam", "tracked")


class CarParamsError(Exception):
    """Car parameters that must be refused; the message says what to fix."""


def _type_name(value):
    return "null" if value is None else type(value).__name__


def _positive(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value > 0


def _got(value):
    return "got null" if value is None else f"got {_type_name(value)} {value!r}"


# --------------------------------------------------------------------------------- fleet


def _fleet(root, profile):
    """(fleet data, problems) of fleet.<profile>.yaml under root."""
    try:
        data = fleet.load_fleet(Path(root) / f"fleet.{profile}.yaml")
    except fleet.FleetError as exc:
        return None, [str(exc)]
    return data, fleet.validate_fleet(data, profile)


def _body_problems(root, robot_id, profile):
    """(label, problem) pairs of loading one robot's body on the profile; its safety and kind are part of it."""
    try:
        body.load(Path(root) / "robots", robot_id, profile)
    except body.BodyError as exc:
        pairs = exc.problems or ((body.file_name(robot_id, "body"), str(exc)),)
        return [(f"robots/{label}", problem) for label, problem in pairs]
    return []


def lint(root, profile):
    """(output lines, problem count): the body (its safety caps and agenticros kind among the rest) of every robot
    of the validated fleet.<profile>.yaml, loaded on that profile."""
    data, fleet_problems = _fleet(root, profile)
    if fleet_problems:
        found = [(f"fleet.{profile}.yaml", p) for p in fleet_problems]
    else:
        found = [pair for robot in data["robots"] for pair in _body_problems(root, robot["id"], profile)]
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
    """The per-wheel deadband floor, else an explicit unknown. B0 (rules v2.0): the floor reads the body fact only
    when a robot's sensor measured it (self_measured, robots/<id>.self.yaml) or, on the laptop, when it is the
    emulator's stand-in (emulated; the desktop never loads one). Any other class (an operator's measured answer, a
    declared or inferred value) runs the guard with no floor, as before a floor was known; the note says why."""
    fact = facts.get(FLOOR_FACT)
    value = fact.get("value") if isinstance(fact, dict) else None
    if value is None:
        return dict(UNKNOWN)
    if fact["evidence"] not in FLOOR_CLASSES:
        return {**UNKNOWN, "note": f"{FLOOR_FACT} is {fact['evidence']} ({value}); the guard's floor takes a "
                                   "self_measured value only (B0; an emulated one on the laptop): no floor"}
    if not _positive(value):
        raise CarParamsError(f"{robot_id}: {FLOOR_FACT} must be a finite number > 0 (m/s), {_got(value)}")
    return {"value": value, "evidence": fact["evidence"]}


def _workspace(root, robot_id, profile, method):
    """A6: the goal fence of a robot with localization slam = the boundary of arena/arena.<profile>.yaml, in the
    arena frame (the nav stack starts SLAM at the car's arena start pose, so map frame = arena frame). A10: a
    tracked robot's map frame is its observer's, so the same fence."""
    path = Path(root) / "arena" / f"arena.{profile}.yaml"
    try:
        data = arena.load_arena(path)
    except arena.ArenaError as exc:
        raise CarParamsError(f"{robot_id}: localization {method} needs the arena boundary: {exc}") from exc
    bound = data.get("boundary") if isinstance(data, dict) else None
    keys = ("x_min", "x_max", "y_min", "y_max")
    if not (isinstance(bound, dict) and all(_finite(bound.get(k)) for k in keys)
            and bound["x_min"] < bound["x_max"] and bound["y_min"] < bound["y_max"]):
        raise CarParamsError(f"{robot_id}: localization {method} needs a boundary with finite x_min < x_max and "
                             f"y_min < y_max in {path.name}, got {bound!r}")
    return {"x_min": float(bound["x_min"]), "x_max": float(bound["x_max"]), "y_min": float(bound["y_min"]),
            "y_max": float(bound["y_max"]), "frame": "map", "source": f"arena/{path.name} boundary"}


def _finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def resolve(root, robot_id, profile, *, fence=True):
    """The A1 parameters of one car (schema hive.car-params.v1) as a new dict. Raises CarParamsError.

    workspace is the goal fence of a slam car (the arena boundary), None for any other car. fence=False leaves it
    None for a slam car too: the guard and the deadband tools need no fence, and a car whose profile has no arena
    file yet (the desktop before its arena is measured) must still get its guard."""
    root = Path(root)
    _, robot = _fleet_robot(root, robot_id, profile)
    try:
        loaded = body.load(root / "robots", robot_id, profile)
    except body.BodyError as exc:
        raise CarParamsError(str(exc)) from exc
    facts = body.resolved_facts(loaded)
    topics, types = _streams(robot_id, robot, facts, profile)
    present = {feature for feature, key, _, _ in STREAMS if topics[key] is not None}
    localization = loaded.model.localization.method
    return {
        "schema": PARAMS_SCHEMA,
        "robot_id": robot_id,
        "profile": profile,
        "emulated": robot["emulated"],
        "kind": loaded.kind,
        "domain_id": robot["domain_id"],
        "rosbridge_url": f"ws://127.0.0.1:{robot['rosbridge_port']}",
        "features": [feature for feature in FEATURE_ORDER if feature in present],
        "topics": topics,
        "types": types,
        "caps": {key: float(loaded.safety[key]) for key in CAP_KEYS},
        "wheel_base_m": _wheel_base(robot_id, facts),
        "wheel_start_mps": _floor(robot_id, facts),
        "localization": localization,
        "primitives": list(loaded.primitives),  # B3: gen_agenticros_config allows hive-rc's behavior with it
        "workspace": (_workspace(root, robot_id, profile, localization)
                      if fence and localization in MAP_LOCALIZATIONS else None),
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
    root_help = "directory holding fleet.*.yaml, robots/ and .env (default: the repo root)"
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--root", default=argparse.SUPPRESS, help=root_help)
    parser = argparse.ArgumentParser(prog="car_params.py", description="HIVE Phase A1 car parameters.")
    parser.add_argument("--root", default=str(fleet.DEFAULT_ROOT), help=root_help)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("lint", parents=[common], help="validate the bodies (caps, kind) of the active fleet's robots")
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
        params = resolve(root, args.robot_id, profile, fence=args.command == "resolve")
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
