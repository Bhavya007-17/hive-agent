#!/usr/bin/env python3
"""Emulator config builder: one JSON-able dict for hive_car_emulator (COMMON contract 1; stdlib + PyYAML).

Always built from the laptop profile's files, because the emulated cars are defined there:
fleet.laptop.yaml (cars, domains, rosbridge ports, camera keys), arena/arena.laptop.yaml and each car's
robots/ files resolved for the emulator (emulated overlay applied). Every problem is collected and
reported; nothing is filled in. Citations are verified by `body.py lint`, not here.

    python3 scripts/emulator_config.py [--root DIR] [--out FILE]    JSON to stdout or to FILE

Exit status: 0 ok, 1 refused / invalid (problems on stderr), 2 usage error.
"""
import argparse
import json
import sys
from pathlib import Path

import arena
import body
import fleet

SCHEMA = "hive.emulator-config.v1"
PROFILE = "laptop"
FLEET_CAMERA_KEYS = (("camera_topic", "camera.topic"), ("camera_type", "camera.type"))


class ConfigError(Exception):
    """The emulator config cannot be built; .problems lists every reason."""

    def __init__(self, problems):
        super().__init__(f"emulator config refused ({len(problems)} problems): " + "; ".join(problems))
        self.problems = tuple(problems)


def _fleet(root):
    """(fleet data or None, emulated cars, problems)."""
    try:
        data = fleet.load_fleet(root / "fleet.laptop.yaml")
        return data, fleet.emulated_cars(data), []
    except fleet.FleetError as exc:
        return None, [], [f"fleet.laptop.yaml: {exc}"]


def _arena(root):
    """(validated arena data or None, problems)."""
    try:
        data = arena.load_arena(root / "arena" / "arena.laptop.yaml")
    except arena.ArenaError as exc:
        return None, [f"arena/arena.laptop.yaml: {exc}"]
    problems = arena.validate_arena(data, PROFILE, arena.fleet_robot_ids(root, PROFILE))
    return (None if problems else data), [f"arena/arena.laptop.yaml: {p}" for p in problems]


def _with_fleet_camera(car, facts):
    """(facts, problems): a fleet camera key that differs from the body replaces it, labelled emulated."""
    if car["camera_topic"] is None:
        return facts, []
    if not any(key.startswith("camera.") for key in facts):
        return facts, [f"{car['id']}: fleet.laptop.yaml gives camera_topic {car['camera_topic']!r} but "
                       f"robots/{car['id']}.yaml has no camera facts"]
    overrides = {
        key: {"value": car[fleet_key], "evidence": "emulated", "source": None,
              "note": f"ASSUMED: fleet.laptop.yaml {fleet_key} overrides the body file"}
        for fleet_key, key in FLEET_CAMERA_KEYS
        if facts.get(key, {}).get("value") != car[fleet_key]
    }
    return {**facts, **overrides}, []


def _missing(car_id, facts, keys):
    return [f"{car_id}: {key} has no value (evidence {facts.get(key, {}).get('evidence', 'absent')}); "
            "the emulator needs it" for key in keys if facts.get(key, {}).get("value") is None]


def _completeness_problems(car_id, facts):
    """Every drive / body key needs a value; so does every key of a sensor group whose topic is set."""
    problems = _missing(car_id, facts, body.group_keys("drive"))
    for group in body.SENSOR_GROUPS:
        if facts.get(f"{group}.topic", {}).get("value") is not None:
            problems += _missing(car_id, facts, body.group_keys(group))
    return problems


def _car(root, car):
    """(car entry, problems) of one emulated car."""
    try:
        facts = body.resolve(root / "robots", car["id"], PROFILE, for_emulator=True)
    except body.BodyError as exc:
        return None, [f"{car['id']}: {exc}"]
    facts, problems = _with_fleet_camera(car, facts)
    entry = {"id": car["id"], "domain_id": car["domain_id"], "rosbridge_port": car["rosbridge_port"], "facts": facts}
    return entry, problems + _completeness_problems(car["id"], facts)


def _start_pose_problems(arena_data, car_ids):
    poses = set(arena_data["start_poses"])
    missing = [f"arena/arena.laptop.yaml: start_poses has no pose for {rid!r} (fleet.laptop.yaml lists it)"
               for rid in car_ids if rid not in poses]
    return missing + [f"arena/arena.laptop.yaml: start_poses names {rid!r}, which is not in fleet.laptop.yaml"
                      for rid in sorted(poses - set(car_ids))]


def build(root):
    """The emulator config dict (COMMON contract 1) from the laptop files under root. Raises ConfigError."""
    root = Path(root)
    fleet_data, cars, problems = _fleet(root)
    arena_data, arena_problems = _arena(root)
    results = [_car(root, car) for car in cars]
    problems = problems + arena_problems + [p for _, car_problems in results for p in car_problems]
    if fleet_data is not None and arena_data is not None:
        problems += _start_pose_problems(arena_data, [car["id"] for car in cars])
    if problems:
        raise ConfigError(problems)
    return {
        "schema": SCHEMA,
        "profile": PROFILE,
        "control_domain_id": fleet_data["emulator_control_domain_id"],
        "arena": arena_data,
        "cars": [entry for entry, _ in results],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(prog="emulator_config.py", description="Build the HIVE emulator config.")
    parser.add_argument("--root", default=str(fleet.DEFAULT_ROOT),
                        help="directory holding fleet.laptop.yaml, arena/ and robots/ (default: the repo root)")
    parser.add_argument("--out", help="write the JSON to this file instead of stdout")
    args = parser.parse_args(argv)
    try:
        text = json.dumps(build(args.root), indent=2, allow_nan=False) + "\n"
    except ConfigError as exc:
        print("\n".join(f"emulator_config.py: {p}" for p in exc.problems), file=sys.stderr)
        return 1
    if args.out is None:
        sys.stdout.write(text)
        return 0
    try:
        Path(args.out).write_text(text, encoding="utf-8")
    except OSError as exc:
        print(f"emulator_config.py: cannot write {args.out}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
