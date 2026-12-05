#!/usr/bin/env python3
"""One generated AgenticROS (Corebrum Synapse) config per car, from scripts/car_params.py (stdlib + PyYAML).

agenticros/configs/<profile>/<robot_id>.json decides what that car's MCP server can do (COMMON contract C1):
the car's rosbridge; the cmd guard's direct input /hive/cmd_vel_in as the cmd_vel binding AND as
teleop.cmdVelTopic, the fallback topic of Synapse's own Twist publishers (find_object, follow-me), so that no
value points at the car's command topic; the hive-rc skill package; one capability allowlist that leaves out
the builtins that publish on their own (drive_base, publish_topic) or need what the cars lack. Every config
passes config_problems() (the gate) before it is printed or written. Files are written only by this script:
sorted keys, 2-space indent, trailing newline, no timestamp, absolute path or host name, so regeneration is
byte-identical.

A11: agenticros/configs/<profile>/<robot_id>.peer.json is the read-only config of a robot that another robot's body
names in verification_sources (the instance's PeerSensing session reads it for that body). Its profile features are
the sensors read, never base: Synapse publishes a zero Twist on its own (disconnect, reconnect, shutdown) only for a
robot it counts as a mobile base (core/src/safety.ts:267-273, :321-380). Its allowlist is PEER_CAPABILITIES, two
Synapse builtins, and it loads no skill package. Every peer config passes peer_config_problems() (its gate).

    python3 scripts/gen_agenticros_config.py [--profile P]                      write the profile's configs
    python3 scripts/gen_agenticros_config.py --check [--profile P]              compare them with the files on disk
    python3 scripts/gen_agenticros_config.py --stdout <robot_id> [--profile P]  print one config

The profile is --profile (laptop | desktop), else HIVE_FLEET, else .env. Common option: --root <dir> (default:
the repo root). A placeholder robot is refused (a write exits 1); --check reports it as skipped.
Exit status: 0 ok, 1 refused / differs, 2 usage error.
"""
import argparse
import difflib
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import body
import car_params
import fleet

CONFIG_DIR = "agenticros/configs"
SKILL_PATH = "agenticros/skills/hive-rc"  # a package directory: the loader reads <entry>/package.json
GUARD_DIRECT_TOPIC = "/hive/cmd_vel_in"  # contract G1: the guard's AgenticROS input
PROFILE_SCHEMA = "synapse.profile.v1"
ALLOWLIST = ("gripper_set", "list_topics", "subscribe_once", "take_snapshot", "timed_move")
# A6: hive-rc's Nav2 / slam_toolbox capabilities, allowed only for a body with localization slam; such a robot's
# safety carries workspaceLimits = the arena boundary (Synapse rejects a nav goal outside it before Nav2 sees it,
# core/src/external-capability.ts:191-199).
NAV_CAPABILITIES = ("nav_goal", "path_check", "save_map")
# A10: the nav capabilities of each map localization method (hive_agent body schema binding_of): a tracked body
# drives Nav2 on its observer's map, fenced the same way, and has no map of its own to save.
NAV_BY_METHOD = {"slam": NAV_CAPABILITIES, "tracked": ("nav_goal", "path_check")}
# B3: hive-rc's behaviour capability (turn / drive in the behaviour node, closed-loop on visual odometry), allowed only
# for a body that lists the behavior primitive (hive_agent body schema: it needs drive + camera + depth).
BEHAVIOR_CAPABILITIES = ("behavior",)
# Builtins kept off the allowlist (core/src/capabilities.ts:101-222): drive_base publishes the literal /cmd_vel
# (core/src/mission-bindings.ts:34-47), publish_topic publishes anywhere; the others need depth or Nav2 or keep
# places under $HOME.
EXCLUDED_BUILTINS = ("drive_base", "publish_topic", "navigate_to_place", "measure_depth", "save_place", "list_places")
SENSOR_BINDINGS = (("camera", "camera.rgb"), ("lidar", "lidar"))  # (feature, Synapse v1 binding key)
RECONNECT_INTERVAL_MS = 3000
# A11: the peer config of a verification source (hive_agent.act.agenticros.PEER_CAPABILITIES, cross-checked in
# scripts/tests): the builtins behind ros2_camera_snapshot and ros2_subscribe_once (core/src/capabilities.ts:118,
# :175), the only features it may have, and its file name suffix.
PEER_CAPABILITIES = ("subscribe_once", "take_snapshot")
PEER_FEATURES = ("camera", "lidar")
PEER_SUFFIX = ".peer.json"


class ConfigError(Exception):
    """A config that must not be generated, or a profile that cannot be; the message says why."""


@dataclass(frozen=True)
class Outcome:
    """The generation of one robot's config (or, with peer_for, of its peer config): its text, or why it was
    refused."""

    robot_id: str
    text: str | None
    refusal: str | None
    placeholder: bool  # refused because the fleet file still has a placeholder for the robot
    peer_for: tuple[str, ...] = ()  # A11: the robots whose verification_sources name this one

    @property
    def filename(self):
        return f"{self.robot_id}{PEER_SUFFIX}" if self.peer_for else f"{self.robot_id}.json"

    @property
    def label(self):
        return f"{self.robot_id} (peer of {', '.join(self.peer_for)})" if self.peer_for else self.robot_id


# ------------------------------------------------------------------------------- the gate


def _strings(value, path="$"):
    """(JSON path, text) of every string value of a JSON document; mapping keys are not values."""
    if isinstance(value, str):
        return [(path, value)]
    if isinstance(value, dict):
        return [pair for key, item in value.items() for pair in _strings(item, f"{path}.{key}")]
    if isinstance(value, list):
        return [pair for index, item in enumerate(value) for pair in _strings(item, f"{path}[{index}]")]
    return []


def _synapse_topic(text):
    """A string as Synapse normalizes a topic name (core/src/topic-utils.ts:21-24): no outer slashes, then one."""
    inner = text.strip().strip("/")
    return f"/{inner}" if inner else "/"


def _command_topic_reason(text, command):
    """Why a string value would reach a car command topic in Synapse, or None when it cannot."""
    topic = _synapse_topic(text)
    if command is not None and topic == _synapse_topic(command):
        return f"is the car's command topic {command!r} once normalized as Synapse does (core/src/topic-utils.ts:21-24)"
    if topic.rsplit("/", 1)[-1].lower() == "cmd_vel":
        return ("ends in the segment cmd_vel (any case): Synapse takes it for a command topic "
                "(core/src/cmd-vel-twist.ts:8-11) and ros2_publish rewrites /<ns>/cmd_vel (tools.ts:1374-1380)")
    return None


def _mapping(value, key):
    item = value.get(key) if isinstance(value, dict) else None
    return item if isinstance(item, dict) else {}


def allowlist_for(params):
    """The capability allowlist of one car: ALLOWLIST, plus its localization method's NAV_BY_METHOD entry, plus (B3)
    BEHAVIOR_CAPABILITIES when its body lists the behavior primitive."""
    behavior = BEHAVIOR_CAPABILITIES if "behavior" in params.get("primitives", ()) else ()
    return sorted(ALLOWLIST + NAV_BY_METHOD.get(params.get("localization"), ()) + behavior)


def fence_for(params):
    """Synapse workspaceLimits of a slam or tracked car (its resolved arena boundary), None for any other car. Such a
    car without a resolved fence (car_params.resolve(..., fence=False)) is refused: nav capabilities never go out
    unfenced."""
    ws, method = params.get("workspace"), params.get("localization")
    if method not in NAV_BY_METHOD:
        return None
    if ws is None:
        raise ConfigError(f"{params.get('robot_id')}: localization {method} without a resolved workspace (the arena "
                          "boundary): the nav capabilities would go out without a goal fence")
    return {"xMax": ws["x_max"], "xMin": ws["x_min"], "yMax": ws["y_max"], "yMin": ws["y_min"]}


def _fence_problems(robot, params):
    fence = _mapping(robot, "safety").get("workspaceLimits")
    want = fence_for(params)
    if want is None:
        return [] if fence is None else [
            "robots[0].safety.workspaceLimits only on a robot with localization slam or tracked"]
    if fence != want:
        return [f"robots[0].safety.workspaceLimits must be the arena boundary {want} (map frame = arena frame), "
                f"got {fence!r}"]
    return []


def _robot_problems(robots, params):
    if not (isinstance(robots, list) and len(robots) == 1 and isinstance(robots[0], dict)):
        shape = f"{len(robots)} entries" if isinstance(robots, list) else type(robots).__name__
        return [f"robots must hold exactly one robot (this car), got {shape}"]
    robot = robots[0]
    binding = _mapping(_mapping(robot, "profile"), "bindings").get("cmd_vel")
    problems = [] if binding == GUARD_DIRECT_TOPIC else [
        f"robots[0].profile.bindings.cmd_vel must be the guard's direct input {GUARD_DIRECT_TOPIC!r}, got {binding!r}"]
    allow = robot.get("capabilities")
    if not (isinstance(allow, list) and all(isinstance(cap, str) for cap in allow)):
        return problems + ["robots[0].capabilities must be a list (the allowlist); without one Synapse advertises "
                           "every capability, drive_base included"]
    problems += [f"robots[0].capabilities must not list {cap} (left out on purpose, see EXCLUDED_BUILTINS)"
                 for cap in EXCLUDED_BUILTINS if cap in allow]
    if sorted(allow) != allowlist_for(params):
        problems.append(f"robots[0].capabilities must be {allowlist_for(params)}, got {allow}")
    return problems + _fence_problems(robot, params)


def config_problems(config, params):
    """Why a config could let a command go around the cmd guard; empty when it cannot (the gate).

    Walks the whole document: no string value may be, once normalized as Synapse does, the car's command topic, nor
    end in the segment cmd_vel in any case. teleop.cmdVelTopic and the cmd_vel binding must be the guard's direct
    input, and the allowlist must be ALLOWLIST.
    """
    return _topic_problems(config, params) + _robot_problems(_robots(config), params)


def _robots(config):
    return config.get("robots") if isinstance(config, dict) else None


def _topic_problems(config, params):
    command = params["topics"]["cmd_vel"]
    reasons = [(path, text, _command_topic_reason(text, command)) for path, text in _strings(config)]
    problems = [f"{path} {text!r} {reason}" for path, text, reason in reasons if reason is not None]
    fallback = _mapping(config, "teleop").get("cmdVelTopic")
    if not (isinstance(fallback, str) and fallback.strip()):
        problems.append("teleop.cmdVelTopic is missing or empty: find_object and follow-me then publish to the "
                        "literal /cmd_vel")
    elif fallback != GUARD_DIRECT_TOPIC:
        problems.append(f"teleop.cmdVelTopic must be the guard's direct input {GUARD_DIRECT_TOPIC!r}, "
                        f"got {fallback!r}")
    return problems


def _peer_robot_problems(robots, params):
    if not (isinstance(robots, list) and len(robots) == 1 and isinstance(robots[0], dict)):
        shape = f"{len(robots)} entries" if isinstance(robots, list) else type(robots).__name__
        return [f"robots must hold exactly one robot (the verification source), got {shape}"]
    robot, rid = robots[0], params["robot_id"]
    problems = [] if robot.get("id") == rid else [f"robots[0].id must be {rid!r}, got {robot.get('id')!r}"]
    if robot.get("namespace") != "":
        problems.append(f"robots[0].namespace must be '', got {robot.get('namespace')!r}")
    profile = robot.get("profile")
    features = profile.get("features") if isinstance(profile, dict) else None
    if not isinstance(profile, dict):
        problems.append("robots[0].profile is missing: without one Synapse counts the robot as a mobile base "
                        "(core/src/safety.ts:267-273) and publishes a zero Twist on its cmd_vel on disconnect")
    elif isinstance(features, list) and "base" in features:
        problems.append("robots[0].profile.features must not hold base: Synapse publishes a zero Twist for a base "
                        "on disconnect, reconnect and shutdown (core/src/safety.ts:321-380)")
    elif not (isinstance(features, list) and features and set(features) <= set(PEER_FEATURES)):
        problems.append(f"robots[0].profile.features must be sensors only, a non-empty subset of "
                        f"{list(PEER_FEATURES)}, got {features!r}")
    binding = _mapping(_mapping(robot, "profile"), "bindings").get("cmd_vel")
    if binding != GUARD_DIRECT_TOPIC:
        problems.append(f"robots[0].profile.bindings.cmd_vel must be the guard's direct input {GUARD_DIRECT_TOPIC!r}, "
                        f"got {binding!r}")
    allow = robot.get("capabilities")
    if not (isinstance(allow, list) and all(isinstance(cap, str) for cap in allow)):
        problems.append("robots[0].capabilities must be a list (the allowlist); without one Synapse advertises "
                        "every capability, drive_base included")
    elif allow != list(PEER_CAPABILITIES):
        problems.append(f"robots[0].capabilities must be {list(PEER_CAPABILITIES)}, got {allow}")
    if _mapping(robot, "safety").get("workspaceLimits") is not None:
        problems.append("robots[0].safety.workspaceLimits only on a robot with localization slam or tracked: a peer "
                        "config has no nav capability")
    return problems


def peer_config_problems(config, params):
    """Why a peer config could move the source robot or read more than its sensors; empty when it cannot (its gate).

    The command-topic walk and teleop rule of config_problems(), plus: one robot (params' robot_id, no namespace)
    whose profile features are sensors only (no base), the guard's direct input as cmd_vel binding, the allowlist
    exactly PEER_CAPABILITIES, no goal fence, and no skill package."""
    paths = config.get("skillPaths") if isinstance(config, dict) else None
    problems = [] if paths == [] else [
        f"skillPaths must be empty (a peer config loads no skill package: its reads are builtins), got {paths!r}"]
    return _topic_problems(config, params) + problems + _peer_robot_problems(_robots(config), params)


# ------------------------------------------------------------------------------ generating


def build_config(params):
    """The Synapse config of one car (a new dict) from its car_params.resolve() document. Raises ConfigError."""
    rid, features, topics = params["robot_id"], params["features"], params["topics"]
    camera = topics["camera"] if "camera" in features else ""
    bindings = {"cmd_vel": GUARD_DIRECT_TOPIC,
                **{key: topics[feature] for feature, key in SENSOR_BINDINGS if feature in features}}
    safety = {"maxAngularVelocity": params["caps"]["w_max_radps"], "maxLinearVelocity": params["caps"]["v_max_mps"]}
    fence = fence_for(params)
    robot_safety = dict(safety) if fence is None else {**safety, "workspaceLimits": fence}
    config = {
        "robot": {"cameraTopic": camera, "name": rid, "namespace": ""},
        "robots": [{
            "cameraTopic": camera,
            "capabilities": allowlist_for(params),
            "default": True,
            "id": rid,
            "kind": params["kind"],
            "name": rid,
            "namespace": "",
            "profile": {"bindings": bindings, "features": list(features), "schema": PROFILE_SCHEMA},
            "safety": robot_safety,
        }],
        "rosbridge": {"reconnect": True, "reconnectInterval": RECONNECT_INTERVAL_MS, "url": params["rosbridge_url"]},
        "safety": dict(safety),
        "skillPaths": [SKILL_PATH],
        "teleop": {"cmdVelTopic": GUARD_DIRECT_TOPIC},
        "transport": {"mode": "rosbridge"},
    }
    problems = config_problems(config, params)
    if problems:
        raise ConfigError(f"{rid}: config refused ({len(problems)} problems): " + "; ".join(problems))
    return config


def build_peer_config(params, sensors):
    """The read-only config of a verification source (a new dict) from its car_params.resolve() document and the
    sensor kinds read from it. Raises ConfigError (a sensor the robot lacks, or a refused config)."""
    rid, topics = params["robot_id"], params["topics"]
    missing = [sensor for sensor in sensors if sensor not in params["features"]]
    if missing or not sensors:
        lacks = " or ".join(missing) if missing else "any sensor"
        raise ConfigError(f"{rid}: a verification source for {', '.join(sensors) or 'nothing'}, but it has no {lacks}")
    features = [feature for feature in car_params.FEATURE_ORDER if feature in sensors]
    camera = topics["camera"] if "camera" in features else ""
    bindings = {"cmd_vel": GUARD_DIRECT_TOPIC,
                **{key: topics[feature] for feature, key in SENSOR_BINDINGS if feature in features}}
    safety = {"maxAngularVelocity": params["caps"]["w_max_radps"], "maxLinearVelocity": params["caps"]["v_max_mps"]}
    config = {
        "robot": {"cameraTopic": camera, "name": rid, "namespace": ""},
        "robots": [{
            "cameraTopic": camera,
            "capabilities": list(PEER_CAPABILITIES),
            "default": True,
            "id": rid,
            "kind": params["kind"],
            "name": rid,
            "namespace": "",
            "profile": {"bindings": bindings, "features": features, "schema": PROFILE_SCHEMA},
            "safety": dict(safety),
        }],
        "rosbridge": {"reconnect": True, "reconnectInterval": RECONNECT_INTERVAL_MS, "url": params["rosbridge_url"]},
        "safety": dict(safety),
        "skillPaths": [],
        "teleop": {"cmdVelTopic": GUARD_DIRECT_TOPIC},
        "transport": {"mode": "rosbridge"},
    }
    problems = peer_config_problems(config, params)
    if problems:
        raise ConfigError(f"{rid}: peer config refused ({len(problems)} problems): " + "; ".join(problems))
    return config


def render(config):
    """The file text of a config: sorted keys, 2-space indent, trailing newline."""
    return json.dumps(config, indent=2, sort_keys=True, allow_nan=False) + "\n"


def _fleet_robots(root, profile):
    try:
        data = fleet.load_fleet(Path(root) / f"fleet.{profile}.yaml")
    except fleet.FleetError as exc:
        raise ConfigError(str(exc)) from exc
    problems = fleet.validate_fleet(data, profile)
    if problems:
        raise ConfigError(f"fleet.{profile}.yaml does not validate ({len(problems)} problems): " + "; ".join(problems))
    return data["robots"]


def _outcome(root, profile, robot):
    rid = robot["id"]
    try:
        return Outcome(rid, render(build_config(car_params.resolve(root, rid, profile))), None, False)
    except (car_params.CarParamsError, ConfigError) as exc:
        return Outcome(rid, None, str(exc), robot.get("placeholder") is True)


def _peer_requests(root, profile, outcomes):
    """{source id: (sensor kinds, reader ids)} from the verification_sources of every robot whose own config
    generates (a robot that cannot run asks for no peer), sources sorted, readers in fleet order."""
    requests = {}
    for outcome in (o for o in outcomes if o.text is not None):
        for source, sensor in body.load(Path(root) / "robots", outcome.robot_id, profile).verification_sources:
            sensors, readers = requests.get(source, ((), ()))
            requests[source] = (tuple(sorted({*sensors, sensor})),
                                readers if outcome.robot_id in readers else (*readers, outcome.robot_id))
    return dict(sorted(requests.items()))


def _peer_outcome(root, profile, robots, source, sensors, readers):
    try:
        if source not in robots:
            raise ConfigError(f"{source} is a verification source of {', '.join(readers)} but no robot of "
                              f"fleet.{profile}.yaml")
        params = car_params.resolve(root, source, profile, fence=False)  # a peer has no nav capability to fence
        return Outcome(source, render(build_peer_config(params, sensors)), None, False, readers)
    except (car_params.CarParamsError, ConfigError) as exc:
        return Outcome(source, None, str(exc), robots.get(source, {}).get("placeholder") is True, readers)


def generate(root, profile):
    """One Outcome per robot of the validated fleet.<profile>.yaml, in file order, then one per verification source
    (A11 peer configs), sorted. Raises ConfigError."""
    robots = _fleet_robots(root, profile)
    outcomes = [_outcome(root, profile, robot) for robot in robots]
    by_id = {robot["id"]: robot for robot in robots}
    return outcomes + [_peer_outcome(root, profile, by_id, source, sensors, readers)
                       for source, (sensors, readers) in _peer_requests(root, profile, outcomes).items()]


def one_config(root, profile, robot_id):
    """The config text of one robot. Raises ConfigError or car_params.CarParamsError."""
    _fleet_robots(root, profile)
    return render(build_config(car_params.resolve(root, robot_id, profile)))


# --------------------------------------------------------------------------- files on disk


def _profile_dir(root, profile):
    return Path(root) / CONFIG_DIR / profile


def _rel(profile, name):
    return f"{CONFIG_DIR}/{profile}/{name}"


def _check_one(outcome, directory, profile):
    """(lines, problem count) of one robot's file against its generated text."""
    rel, path = _rel(profile, outcome.filename), directory / outcome.filename
    if outcome.text is None:
        lines = [f"skipped: {outcome.refusal}" if outcome.placeholder
                 else f"FAIL  {outcome.label} cannot be generated: {outcome.refusal}"]
        stale = [f"FAIL  stale: {rel} exists but {outcome.label} cannot be generated; delete it"] \
            if path.exists() else []
        return lines + stale, (0 if outcome.placeholder else 1) + len(stale)
    if not path.is_file():
        return [f"FAIL  missing: {rel} (run scripts/gen_agenticros_config.py --profile {profile})"], 1
    disk = path.read_bytes().decode("utf-8", errors="replace")
    if disk == outcome.text:
        return [f"ok    {rel}"], 0
    diff = difflib.unified_diff(disk.splitlines(), outcome.text.splitlines(), fromfile=f"{rel} (on disk)",
                                tofile=f"{rel} (generated)", lineterm="")
    return [f"FAIL  differs: {rel} (hand-edited? regenerate it)", *diff], 1


def check(root, profile, robots=None):
    """(output lines, problem count): the generated configs of a profile against its directory on disk. robots (ids):
    only those robots' configs, and no stray-file check (the whole fleet's); a robot the fleet lacks is a problem."""
    outcomes = generate(root, profile)
    unknown = []
    if robots:
        known = {outcome.robot_id for outcome in outcomes}
        unknown = [f"FAIL  unknown: {rid}: not a robot of fleet.{profile}.yaml" for rid in robots if rid not in known]
        outcomes = [outcome for outcome in outcomes if outcome.robot_id in robots]
    directory = _profile_dir(root, profile)
    results = [_check_one(outcome, directory, profile) for outcome in outcomes]
    lines = [line for out, _ in results for line in out]
    names = {outcome.filename for outcome in outcomes}
    stray = [f"FAIL  stray: {_rel(profile, p.name)}: no robot of fleet.{profile}.yaml generates it; delete it"
             for p in sorted(directory.iterdir()) if p.name not in names] if directory.is_dir() and not robots else []
    stray += unknown
    problems = sum(count for _, count in results) + len(stray)
    checked = sum(1 for outcome in outcomes if outcome.text is not None)
    skipped = sum(1 for outcome in outcomes if outcome.text is None and outcome.placeholder)
    counts = f"{checked} checked, {skipped} skipped"
    verdict = f"CONFIG CHECK: OK ({counts})" if not problems else f"CONFIG CHECK: FAIL ({problems} problems; {counts})"
    return lines + stray + [verdict], problems


def write(root, profile):
    """Write the configs that generate; (stdout lines, stderr lines). Nothing is deleted."""
    outcomes = generate(root, profile)
    directory = _profile_dir(root, profile)
    out = []
    for outcome in (o for o in outcomes if o.text is not None):
        path, rel = directory / outcome.filename, _rel(profile, outcome.filename)
        if path.is_file() and path.read_bytes() == outcome.text.encode("utf-8"):
            out.append(f"unchanged: {rel}")
            continue
        directory.mkdir(parents=True, exist_ok=True)
        path.write_text(outcome.text, encoding="utf-8", newline="\n")
        out.append(f"wrote: {rel}")
    err = [f"{o.label} not generated: {o.refusal}" for o in outcomes if o.text is None]
    names = {o.filename for o in outcomes if o.text is not None}
    if directory.is_dir():
        err += [f"stray: {_rel(profile, p.name)}: not generated for fleet.{profile}.yaml; delete it"
                for p in sorted(directory.iterdir()) if p.name not in names]
    return out, err


# ----------------------------------------------------------------------------------- CLI


def _parser():
    parser = argparse.ArgumentParser(prog="gen_agenticros_config.py",
                                     description="Generate the per-car AgenticROS (Synapse) configs.")
    parser.add_argument("--root", default=str(fleet.DEFAULT_ROOT),
                        help="directory holding fleet.*.yaml, robots/ and agenticros/ "
                             "(default: the repo root)")
    parser.add_argument("--profile", choices=fleet.PROFILES, help="the profile (default: HIVE_FLEET, else .env)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="compare the generated configs with the files on disk")
    mode.add_argument("--stdout", metavar="ROBOT_ID", help="print the config of one robot instead of writing")
    parser.add_argument("--robot", action="append", metavar="ROBOT_ID",
                        help="with --check: check only this robot's configs (repeat it); fleet_up.sh --robot passes "
                             "the robots it starts")
    return parser


def main(argv=None, environ=None):
    args = _parser().parse_args(argv)
    environ = os.environ if environ is None else environ
    root = Path(args.root)
    try:
        profile = args.profile or fleet.resolve_profile(environ, root / ".env")
        if args.stdout:
            sys.stdout.write(one_config(root, profile, args.stdout))
            return 0
        if args.check:
            lines, problems = check(root, profile, args.robot)
            print("\n".join(lines))
            return 1 if problems else 0
        out, err = write(root, profile)
    except (fleet.FleetError, car_params.CarParamsError, ConfigError) as exc:
        print(f"gen_agenticros_config.py: {exc}", file=sys.stderr)
        return 1
    if out:
        print("\n".join(out))
    if err:
        print("\n".join(err), file=sys.stderr)
    return 1 if err else 0


if __name__ == "__main__":
    sys.exit(main())
