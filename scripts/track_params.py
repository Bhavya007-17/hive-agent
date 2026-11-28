#!/usr/bin/env python3
"""HIVE Phase A10: the peer localizer's parameters (hive.track-params.v1) for one tracked car and its observer.

The tracked car (localization tracked, robots/<id>.yaml localization.observer) has no sensors of its own: the
observer (localization slam, parked and localized on its own map) tracks it in its lidar scans and
hive_car_stack.peer_localizer turns that track into the tracked car's pose, localization state and TF in its own
domain (docs/TRACKING.md). This module gathers what the localizer reads, each body number with its evidence class:

    tracked     id, domain, the /cmd_vel its guard writes (the EKF's input), its TF base frame
    observer    id, domain, scan topic, lidar frame, base frame (the localizer stamps it into the nav map)
    boxes       both footprints (body.length_m / body.width_m): the tracked box sizes the cluster gate; unknown ->
                refused not_ready (the desktop until measured in Phase D)
    tracking    the observer's lidar.rate_hz and lidar.noise_sigma_m, and arena perception.navigate_to_tracked
                (coast_scans, sigma_max_m, confirm drive); the static subtraction constants below
    boundary    the arena boundary (car_params workspace: a tracked car's map frame is its observer's)
    topics      what the localizer reads and publishes

    python3 scripts/track_params.py check <tracked> --observer <observer>     print the document
    python3 scripts/track_params.py build <tracked> --observer <observer> --out DIR   write DIR/track-params.json
    python3 scripts/track_params.py start <location_id> --initial X,Y,YAW    check the operator's start (track_up.sh)

The profile comes from HIVE_FLEET (or .env). Exit status: 0 ok, 1 refused, 2 usage error.
"""
import argparse
import json
import math
import os
import sys
from pathlib import Path

import arena
import body
import car_params
import fleet

_AGENT_PACKAGE = str(Path(__file__).resolve().parent.parent / "hive_agent")
if _AGENT_PACKAGE not in sys.path:  # the agent package is used from the checkout, not installed
    sys.path.insert(0, _AGENT_PACKAGE)
from hive_agent.teach import model as agent_sections  # noqa: E402

_CAR_STACK = str(Path(__file__).resolve().parent.parent / "hive_car_stack")
if _CAR_STACK not in sys.path:  # the localizer's own parser of --initial, from the checkout
    sys.path.insert(0, _CAR_STACK)
from hive_car_stack.peer_localizer import parse_initial  # noqa: E402

SCHEMA = "hive.track-params.v1"  # hive_car_stack.localizer_core.SCHEMA
# static subtraction (track_core.StaticMap): a scan point within CLEARANCE_M of an occupied map cell is the map's;
# the tracked car's own cells are cleared CLEAR_MARGIN_M around its footprint at the operator's initial pose
CLEARANCE_M = 0.10
CLEAR_MARGIN_M = 0.10
FRESH_S = 1.0  # the observer's localization / guard state counts while it is at most this old (both come at 2 Hz)
TOPICS = {
    "pose": "/hive/robot_pose",                 # tracked domain, PoseStamped per update
    "state": "/hive/localization_state",        # both domains: read on the observer, published on the tracked
    "track_state": "/hive/track_state",         # tracked domain, hive.track-state.v1 (no pose)
    "guard_state": "/hive/guard_state",         # observer domain: its guard must be idle
    "lease": "/hive/observer_lease",            # observer domain, String JSON {tracked, epoch, since} at 2 Hz
    "map": "/map",                              # observer domain, snapshot at start
    "nav_in": "/hive/track/cmd_vel_nav",        # tracked domain: the tracked Nav2's output
    "nav_out": "/hive/cmd_vel_nav",             # tracked domain: the guard's nav input, forwarded only while ok
    "odom": "/odom",
}


class TrackParamsError(Exception):
    """Parameters the localizer must refuse; the message says what to fix."""


def _number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _fact(facts, key, robot_id, need="a number > 0", check=lambda v: _number(v) and v > 0):
    fact = facts.get(key)
    value = fact.get("value") if isinstance(fact, dict) else None
    if value is None:
        cls = fact.get("evidence") if isinstance(fact, dict) else "absent"
        raise TrackParamsError(f"{robot_id}: {key} is unknown (evidence {cls}); not_ready: the tracker needs it: "
                               f"measure it into robots/{robot_id}.measured.yaml")
    if not check(value):
        raise TrackParamsError(f"{robot_id}: {key} must be {need}, got {value!r}")
    return {"value": value, "evidence": fact["evidence"]}


def _frame(facts, key, robot_id):
    return _fact(facts, key, robot_id, "a frame name", lambda v: isinstance(v, str) and bool(v) and "/" not in v)


def _load(root, robot_id, profile):
    try:
        return body.load(Path(root) / "robots", robot_id, profile)
    except body.BodyError as exc:
        raise TrackParamsError(str(exc)) from exc


def policy(root, profile):
    """The arena's perception.navigate_to_tracked (teach.model.NavigateToTrackedParams); nav_params.py reads it
    too. Raises TrackParamsError."""
    path = Path(root) / "arena" / f"arena.{profile}.yaml"
    try:
        data = arena.load_arena(path)
        section = (data or {}).get("perception")
        if section is None:
            raise TrackParamsError(f"{path.name} has no perception section")
        found = agent_sections.parse_perception(section).navigate_to_tracked
    except arena.ArenaError as exc:
        raise TrackParamsError(f"{path.name}: {exc}") from exc
    except agent_sections.ArenaDataError as exc:
        raise TrackParamsError(f"{path.name} perception: {exc}") from exc
    if found is None:
        raise TrackParamsError(f"{path.name} has no perception.navigate_to_tracked: not_ready")
    return found


def build(root, tracked_id, observer_id, profile):
    """The hive.track-params.v1 document as a new dict. Raises TrackParamsError."""
    tracked = _load(root, tracked_id, profile)
    if tracked.localization != "tracked":
        raise TrackParamsError(f"{tracked_id}: localization.method is {tracked.localization!r}; the peer localizer "
                               "is for a body with localization tracked")
    if tracked.observer != observer_id:
        raise TrackParamsError(f"{tracked_id}: its observer is {tracked.observer} (robots/{tracked_id}.yaml "
                               f"localization.observer), not {observer_id}")
    observer = _load(root, observer_id, profile)
    if observer.localization != "slam":
        raise TrackParamsError(f"{observer_id}: localization.method is {observer.localization!r}; an observer must "
                               "localize on its own map (slam)")
    tf, of = body.resolved_facts(tracked), body.resolved_facts(observer)
    got = {
        f"{tracked_id}.body.length_m": _fact(tf, "body.length_m", tracked_id),
        f"{tracked_id}.body.width_m": _fact(tf, "body.width_m", tracked_id),
        f"{tracked_id}.frames.base": _frame(tf, "frames.base", tracked_id),
        f"{observer_id}.body.length_m": _fact(of, "body.length_m", observer_id),
        f"{observer_id}.body.width_m": _fact(of, "body.width_m", observer_id),
        f"{observer_id}.frames.base": _frame(of, "frames.base", observer_id),
        f"{observer_id}.lidar.frame_id": _frame(of, "lidar.frame_id", observer_id),
        f"{observer_id}.lidar.rate_hz": _fact(of, "lidar.rate_hz", observer_id),
        f"{observer_id}.lidar.noise_sigma_m": _fact(of, "lidar.noise_sigma_m", observer_id),
    }
    nav_policy = policy(root, profile)
    try:
        tp = car_params.resolve(root, tracked_id, profile)
        op = car_params.resolve(root, observer_id, profile)
    except car_params.CarParamsError as exc:
        raise TrackParamsError(str(exc)) from exc
    if "base" not in tp["features"]:
        raise TrackParamsError(f"{tracked_id}: the tracked car needs a base (features {tp['features']})")
    if "lidar" not in op["features"]:
        raise TrackParamsError(f"{observer_id}: an observer needs a lidar (features {op['features']})")
    if tp["domain_id"] == op["domain_id"]:
        raise TrackParamsError(f"{tracked_id} and {observer_id} share ROS domain {tp['domain_id']}: the localizer "
                               "publishes the tracked car's /hive/localization_state, which would be the observer's")

    def v(key):
        return got[key]["value"]

    ws = tp["workspace"]
    return {
        "schema": SCHEMA,
        "profile": profile,
        "tracked": {"id": tracked_id, "domain_id": tp["domain_id"], "cmd_vel_topic": tp["topics"]["cmd_vel"],
                    "base_frame": v(f"{tracked_id}.frames.base")},
        "observer": {"id": observer_id, "domain_id": op["domain_id"], "scan_topic": op["topics"]["lidar"],
                     "lidar_frame": v(f"{observer_id}.lidar.frame_id"),
                     "base_frame": v(f"{observer_id}.frames.base")},
        "tracked_box": {"length_m": v(f"{tracked_id}.body.length_m"), "width_m": v(f"{tracked_id}.body.width_m")},
        "observer_box": {"length_m": v(f"{observer_id}.body.length_m"),
                         "width_m": v(f"{observer_id}.body.width_m")},
        "boundary": {k: ws[k] for k in ("x_min", "y_min", "x_max", "y_max")},
        "boundary_source": ws["source"],
        "tracking": {
            "scan_rate_hz": v(f"{observer_id}.lidar.rate_hz"),
            "noise_sigma_m": v(f"{observer_id}.lidar.noise_sigma_m"),
            "coast_scans": nav_policy.coast_scans,
            "sigma_max_m": nav_policy.sigma_max_m,
            "confirm_v_mps": nav_policy.confirm_v_mps,
            "confirm_s": nav_policy.confirm_s,
            "clearance_m": CLEARANCE_M,
            "clear_margin_m": CLEAR_MARGIN_M,
            "fresh_s": FRESH_S,
        },
        "topics": dict(TOPICS),
        "inputs": got,
    }


def start(root, profile, at, initial_text):
    """The operator's start of a track (scripts/track_up.sh --at --initial, evidence operator): the location is a
    zone of the arena and the initial pose lies inside it. Raises TrackParamsError."""
    try:
        initial = parse_initial(initial_text)
    except ValueError as exc:
        raise TrackParamsError(str(exc)) from exc
    path = Path(root) / "arena" / f"arena.{profile}.yaml"
    try:
        zones = {z["id"]: z["rect"] for z in (arena.load_arena(path) or {}).get("zones") or []}
    except (arena.ArenaError, KeyError, TypeError) as exc:
        raise TrackParamsError(f"{path.name}: no zones to check --at against: {exc}") from exc
    if at not in zones:
        raise TrackParamsError(f"--at {at!r} is not a zone of {path.name} (zones: {', '.join(sorted(zones))})")
    x0, y0, x1, y1 = zones[at]
    if not (x0 <= initial[0] <= x1 and y0 <= initial[1] <= y1):
        raise TrackParamsError(f"--initial {initial[0]:g},{initial[1]:g} is not inside {at} {zones[at]}: the "
                               "operator's pose and location disagree")
    return {"at": at, "initial": list(initial), "evidence": "operator"}


def write(out, doc):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "track-params.json").write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")


def _parser():
    parser = argparse.ArgumentParser(prog="track_params.py", description="HIVE Phase A10 peer localizer parameters.")
    parser.add_argument("--root", default=str(fleet.DEFAULT_ROOT))
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("start", help="check the operator's --at and --initial; print x,y,yaw")
    p.add_argument("at")
    p.add_argument("--initial", required=True)
    for name, text in (("build", "write DIR/track-params.json"), ("check", "print hive.track-params.v1")):
        p = sub.add_parser(name, help=text)
        p.add_argument("tracked_id")
        p.add_argument("--observer", required=True)
        if name == "build":
            p.add_argument("--out", required=True)
    return parser


def main(argv=None, environ=None):
    args = _parser().parse_args(argv)
    environ = os.environ if environ is None else environ
    root = Path(args.root)
    try:
        profile = fleet.resolve_profile(environ, root / ".env")
        if args.command == "start":
            x, y, yaw = start(root, profile, args.at, args.initial)["initial"]
            print(f"{x!r},{y!r},{yaw!r}")
            return 0
        doc = build(root, args.tracked_id, args.observer, profile)
    except (fleet.FleetError, TrackParamsError) as exc:
        print(f"track_params.py: REFUSED: {exc}", file=sys.stderr)
        return 1
    if args.command == "check":
        print(json.dumps(doc, indent=2))
        return 0
    write(args.out, doc)
    print(f"track_params.py: {args.tracked_id} observed by {args.observer} ({profile}): wrote "
          f"{Path(args.out) / 'track-params.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
