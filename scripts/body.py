#!/usr/bin/env python3
"""Robot body files: car facts with evidence classes, overlays, resolution and citations (PyYAML + pydantic).

robots/ holds up to three files per robot; hive_agent/hive_agent/body (schema.py, loader.py) has their format, the
strict pydantic schema hive.body.v1, and the loader the agent uses:

    <id>.yaml             hive.body.v1            the grouped body: sources, identity, morphology, sensors,
                                                  actuators, primitives, skills, safety, agenticros, ...; facts of
                                                  class declared / inferred / unknown
    <id>.measured.yaml    hive.body-measured.v1   flat fact keys, classes measured / observed; win over the body,
                                                  on the desktop profile only (B1: the real car's values)
    <id>.emulated.yaml    hive.body-emulated.v1   flat fact keys, class emulated (ASSUMED); fill only unknown facts,
                                                  and only on the laptop profile or for the emulator
    <id>.self.yaml        hive.body-self.v1       B0: flat fact keys, class self_measured, written only by
                                                  calibration code for one profile (gitignored); physical response
                                                  values only; win over every other file on that profile

A fact is {value, evidence: {class, source?, contains?, note?}}. This module keeps the flat view the scripts use:
resolve() gives fact key -> {value, evidence (the class), source, note}. Fact keys and their types are COMMON
contract 2 (FACT_TYPES), plus the deadband.* group, the results of the deadband commissioning
(scripts/measure_deadband.py) which the cmd guard's per-wheel floor comes from, and frames.base / places.parked_at.
The emulator is never handed those (resolve(for_emulator=True) leaves them out): it has its own motor model and
start poses. Unknown never defaults to a number: an unknown fact has value null and stays null unless a measured
or emulated value fills it.
A declared fact cites `<source>:<path>:<line>[-<line>]` and quotes text (`contains`) that must occur in
those lines; lint checks it in a read-only checkout (only `git -C <root> rev-parse HEAD` is run there).

    python3 scripts/body.py lint [--root DIR] [--source NAME=PATH]...      validate robots/, verify citations
    python3 scripts/body.py resolve <robot_id> [--root DIR] [--for-emulator]   resolved facts as JSON

Exit status: 0 ok, 1 refused / invalid, 2 usage error.
"""
import argparse
import copy
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import fleet
from strict_yaml import StrictYamlError, load_yaml_strict

_AGENT_PACKAGE = str(Path(__file__).resolve().parent.parent / "hive_agent")
if _AGENT_PACKAGE not in sys.path:  # the agent package is used from the checkout, not installed
    sys.path.insert(0, _AGENT_PACKAGE)
from hive_agent import body as agent_body  # noqa: E402
from hive_agent.body import schema  # noqa: E402

KINDS = ("body", "measured", "emulated", "self")
SCHEMAS = {"body": schema.SCHEMA, "measured": schema.MEASURED_SCHEMA, "emulated": schema.EMULATED_SCHEMA,
           "self": schema.SELF_SCHEMA}
SUFFIXES = {"body": ".yaml", "measured": ".measured.yaml", "emulated": ".emulated.yaml", "self": ".self.yaml"}
LABELS = dict(schema.FILE_LABELS)

# COMMON contract 2, in the order of the body schema's models (= the order of the body files and of the emulator
# config). Units are in the key names. test_body.py checks it against hive_agent.body.schema.FACT_TYPES.
FACT_TYPES = {
    "drive.cmd_topic": "str", "drive.cmd_type": "str", "drive.cmd_qos_depth": "int", "drive.bridge_node": "str",
    "drive.debug_topics": "list[str]", "drive.wheel_base_m": "float", "drive.pwm_full_scale_mps": "float",
    "drive.pwm_max": "int", "drive.holds_last_command": "bool", "drive.pwm_start": "int", "drive.pwm_dead": "int",
    "drive.top_speed_mps": "float", "drive.left_gain": "float", "drive.right_gain": "float",
    "drive.motor_time_constant_s": "float",
    "body.length_m": "float", "body.width_m": "float", "body.height_m": "float", "body.color_rgb": "rgb",
    "lidar.topic": "str", "lidar.type": "str", "lidar.qos_depth": "int", "lidar.node": "str", "lidar.frame_id": "str",
    "lidar.services": "list[str]", "lidar.invalid_is_inf": "bool", "lidar.beams": "int",
    "lidar.angle_min_rad": "float", "lidar.angle_max_rad": "float", "lidar.range_min_m": "float",
    "lidar.range_max_m": "float", "lidar.intensity_valid": "float", "lidar.rate_hz": "float",
    "lidar.sample_rate_hz": "float", "lidar.min_detect_m": "float", "lidar.noise_sigma_m": "float",
    "lidar.dropout_prob": "float", "lidar.mount_x_m": "float", "lidar.mount_y_m": "float",
    "lidar.mount_yaw_rad": "float",
    "camera.topic": "str", "camera.type": "str", "camera.node": "str", "camera.frame_id": "str",
    "camera.qos_depth": "int", "camera.width": "int", "camera.height": "int", "camera.encoding": "str",
    "camera.rate_hz": "float", "camera.hfov_deg": "float", "camera.mount_x_m": "float", "camera.mount_z_m": "float",
    "camera.pitch_down_deg": "float", "camera.roll_deg": "float", "camera.noise_sigma": "float",
    "depth.topic": "str", "depth.type": "str", "depth.node": "str", "depth.frame_id": "str", "depth.qos_depth": "int",
    "depth.width": "int", "depth.height": "int", "depth.encoding": "str", "depth.rate_hz": "float",
    "depth.hfov_deg": "float", "depth.info_topic": "str", "depth.registered_topic": "str",
    "depth.registered_info_topic": "str",
    "gripper.topic": "str", "gripper.type": "str", "gripper.open_value": "bool", "gripper.position_topic": "str",
    "gripper.position_type": "str", "gripper.node": "str",
    "gripper.qos_depth": "int", "gripper.starts_open": "bool", "gripper.actuation_s": "float",
    "gripper.jaw_x_min_m": "float", "gripper.jaw_x_max_m": "float", "gripper.jaw_half_width_m": "float",
    "deadband.v_start_mps": "float", "deadband.w_start_radps": "float", "deadband.wheel_start_mps": "float",
    "response.v_sign": "int", "response.w_sign": "int", "response.v_lo_cmd_mps": "float",
    "response.v_lo_gain": "float", "response.v_hi_cmd_mps": "float", "response.v_hi_gain": "float",
    "response.w_lo_cmd_radps": "float", "response.w_lo_gain": "float", "response.w_hi_cmd_radps": "float",
    "response.w_hi_gain": "float", "response.v_coast_s": "float", "response.w_coast_s": "float",
    "frames.base": "str",
    "places.parked_at": "str",
}
SENSOR_GROUPS = ("lidar", "camera", "depth", "gripper")
# Groups resolve(for_emulator=True) leaves out: commissioning results (written from emulator truth, never read by
# it), the base frame and the place a car is parked at (the emulator has its own start poses).
EMULATOR_EXCLUDED_GROUPS = ("deadband", "response", "frames", "places")  # B3: + the drive's response

# Sanity of resolved facts (hive_agent.body.schema), checked only where the values are present.
POSITIVE_FACTS = schema.POSITIVE_FACTS
NON_NEGATIVE_FACTS = schema.NON_NEGATIVE_FACTS
ORDERED_FACTS = schema.ORDERED_FACTS

SOURCE_NAME_PATTERN = schema.SOURCE_NAME_PATTERN
_SOURCE_NAME_RE = re.compile(SOURCE_NAME_PATTERN)
_HEAD_RE = re.compile(r"[0-9a-f]{40}|[0-9a-f]{64}")
_ROBOT_ID_RE = re.compile(fleet.ROBOT_ID_PATTERN)
# The key prefix of a sensor's or actuator's facts, by its kind (the schema fixes an item's id to it).
_KIND_PREFIX = {"lidar": "lidar", "camera": "camera", "depth": "depth", "differential_drive": "drive",
                "gripper": "gripper"}
_ITEM_FIELDS = ("id", "kind", "deadband", "response")  # fields of an item that are not its facts

parse_citation = schema.parse_citation


class BodyError(Exception):
    """A body file or overlay that cannot be loaded, validated or resolved; problems: (label, problem) pairs when
    the loader gave them (the label is a file name of robots/ or '<id> (resolved)' / '<id> (desktop)')."""

    def __init__(self, message, problems=()):
        super().__init__(message)
        self.problems = tuple(problems)


def fact_group(key):
    """'drive' for drive.* and body.* keys, else the key's prefix (lidar, camera, gripper, deadband, response,
    frames, places)."""
    prefix = key.split(".", 1)[0]
    return "drive" if prefix in ("drive", "body") else prefix


def group_keys(group):
    return tuple(key for key in FACT_TYPES if fact_group(key) == group)


def file_name(robot_id, kind):
    return f"{robot_id}{SUFFIXES[kind]}"


# ------------------------------------------------------------------------------- loading


def _load(robots_dir, robot_id, kind):
    if not (isinstance(robot_id, str) and _ROBOT_ID_RE.fullmatch(robot_id)):
        raise BodyError(f"robot id must match ^{fleet.ROBOT_ID_PATTERN}$, got {robot_id!r}")
    path = Path(robots_dir) / file_name(robot_id, kind)
    if kind != "body" and not path.exists():
        return None
    try:
        data = load_yaml_strict(path)
    except StrictYamlError as exc:
        raise BodyError(str(exc)) from exc
    if kind != "body" and data is None:
        raise BodyError(f"{path.name} is empty; fill it or delete it (an absent overlay means none)")
    return data


def load_body(robots_dir, robot_id):
    """The parsed <robot_id>.yaml (not validated). Raises BodyError when missing or not YAML."""
    return _load(robots_dir, robot_id, "body")


def load_measured(robots_dir, robot_id):
    """The parsed <robot_id>.measured.yaml, None when the file does not exist. Raises BodyError."""
    return _load(robots_dir, robot_id, "measured")


def load_emulated(robots_dir, robot_id):
    """The parsed <robot_id>.emulated.yaml, None when the file does not exist. Raises BodyError."""
    return _load(robots_dir, robot_id, "emulated")


def load_self(robots_dir, robot_id):
    """B0: the parsed <robot_id>.self.yaml, None when the file does not exist. Raises BodyError."""
    return _load(robots_dir, robot_id, "self")


def _evidence(fact):
    evidence = fact.get("evidence") if isinstance(fact, dict) else None
    return evidence if isinstance(evidence, dict) else {}


def _is_text(value):
    return isinstance(value, str) and value.strip() != ""


def file_facts(data):
    """Fact key -> the fact as written ({value, evidence: {...}}) of a parsed body file or overlay.

    Not validated, and tolerant of a malformed file: what is not a mapping (or a list of items) is skipped."""
    if not isinstance(data, dict):
        return {}
    if isinstance(data.get("facts"), dict):
        return dict(data["facts"])

    def group(prefix, mapping, skip=()):
        items = mapping.items() if isinstance(mapping, dict) else ()
        return {f"{prefix}.{field}": fact for field, fact in items if field not in skip}

    found = group("body", data.get("body"))
    for part in ("sensors", "actuators"):
        items = data.get(part) if isinstance(data.get(part), list) else []
        for item in (item for item in items if isinstance(item, dict)):
            prefix = _KIND_PREFIX.get(item.get("kind"), item.get("id"))
            if isinstance(prefix, str):
                found = {**found, **group(prefix, item, _ITEM_FIELDS), **group("deadband", item.get("deadband")),
                         **group("response", item.get("response"))}
    return {**found, **group("frames", data.get("frames")), **group("places", data.get("places"))}


# ---------------------------------------------------------------------------- validation


def _validate(data, robot_id, kind):
    return schema.validate_file(data, kind, robot_id)[1]


def validate_body(data, robot_id):
    """Problems with one <robot_id>.yaml body file; empty when valid."""
    return _validate(data, robot_id, "body")


def validate_measured(data, robot_id):
    """Problems with one <robot_id>.measured.yaml overlay; empty when valid."""
    return _validate(data, robot_id, "measured")


def validate_emulated(data, robot_id):
    """Problems with one <robot_id>.emulated.yaml overlay; empty when valid."""
    return _validate(data, robot_id, "emulated")


def validate_self(data, robot_id):
    """B0: problems with one <robot_id>.self.yaml overlay; empty when valid."""
    return _validate(data, robot_id, "self")


VALIDATORS = {"body": validate_body, "measured": validate_measured, "emulated": validate_emulated,
              "self": validate_self}


def validate_shadowing(body, measured, emulated):
    """Problems where valid files would let an emulated value replace a known (declared, inferred) one of the body
    file; the same rule as the loader's. B1: the measured overlay is the desktop's, never applied with the emulated
    one, so its values (measured is accepted for the call's shape) shadow nothing."""
    del measured
    if emulated is None:
        return []
    robot_id = (body.get("identity") or {}).get("robot_id")
    known = {key: (_evidence(fact).get("class"), file_name(robot_id, "body"))
             for key, fact in file_facts(body).items() if _evidence(fact).get("class") != "unknown"}
    return [
        f"fact {key!r}: the emulated overlay may only fill a fact that is unknown, but it is "
        f"{known[key][0]} in {known[key][1]}"
        for key in file_facts(emulated)
        if key in known
    ]


def validate_resolved(facts):
    """Sanity problems of resolved facts (key -> {value, ...}); facts without a value are not checked."""
    return schema.sanity_problems({key: fact.get("value") if isinstance(fact, dict) else None
                                   for key, fact in facts.items()})


# ----------------------------------------------------------------------------- resolving


def _resolved_fact(fact):
    evidence = _evidence(fact)
    return {"value": copy.deepcopy(fact["value"]), "evidence": evidence.get("class"),
            "source": evidence.get("source"), "note": evidence.get("note")}


def merge_facts(body, measured=None, emulated=None):
    """Flat facts of valid parsed files, in file order: measured wins over the body, emulated fills unknown facts.

    resolve() does not use it: it loads through hive_agent.body, which also checks shadowing, sanity and bindings."""
    resolved = {key: _resolved_fact(fact) for key, fact in file_facts(body).items()}
    if measured is not None:
        resolved = {**resolved, **{key: _resolved_fact(fact) for key, fact in file_facts(measured).items()}}
    if emulated is not None:
        fills = {
            key: _resolved_fact(fact)
            for key, fact in file_facts(emulated).items()
            if resolved.get(key, {"evidence": "unknown"})["evidence"] == "unknown"
        }
        resolved = {**resolved, **fills}
    return resolved


def _refusal(robot_id, exc):
    if not exc.problems:
        return BodyError(str(exc))
    joined = "; ".join(f"{label}: {problem}" for label, problem in exc.problems)
    return BodyError(f"robot {robot_id!r} does not resolve ({len(exc.problems)} problems): {joined}", exc.problems)


def load(robots_dir, robot_id, profile, for_emulator=False):
    """The hive_agent.body LoadedBody of one robot. Raises BodyError (ValueError for an unknown profile).

    for_emulator loads it as on the laptop (the emulated overlay applied) whatever the profile, and never with the
    self-measured overlay (B3): the emulator's world is its emulated truth, and a calibration that measured the
    emulator must not become the emulator (its motor lag, its camera's height and pitch) on the next start."""
    if profile not in fleet.PROFILES:
        raise ValueError(f"profile must be one of {fleet.PROFILES}, got {profile!r}")
    try:
        return agent_body.load_body(robots_dir, robot_id, "laptop" if for_emulator else profile,
                                    with_self=not for_emulator)
    except agent_body.BodyLoadError as exc:
        raise _refusal(robot_id, exc) from exc


def resolved_facts(loaded, for_emulator=False):
    """Fact key -> {value, evidence (the class), source, note} of a LoadedBody, in registry order (a new dict).

    for_emulator leaves out the groups the emulator is never handed (EMULATOR_EXCLUDED_GROUPS)."""
    return {
        key: {"value": copy.deepcopy(fact.value), "evidence": fact.evidence_class, "source": fact.evidence.source,
              "note": fact.evidence.note}
        for key, fact in loaded.facts.items()
        if not (for_emulator and fact_group(key) in EMULATOR_EXCLUDED_GROUPS)
    }


def resolve(robots_dir, robot_id, profile, for_emulator=False):
    """Resolved facts key -> {value, evidence, source, note} of one robot. Raises BodyError.

    Loaded through hive_agent.body: the measured overlay wins over the body file; on the laptop the emulated
    overlay fills unknown facts; on the desktop it is never applied (opened only to refuse a body that would need
    an emulated value). B0: the self-measured overlay of the active profile wins over all of them. for_emulator gives the facts the emulator is built from: loaded as on the laptop on any
    profile, without the deadband, frames and places groups (EMULATOR_EXCLUDED_GROUPS).
    """
    return resolved_facts(load(robots_dir, robot_id, profile, for_emulator=for_emulator), for_emulator=for_emulator)


# ----------------------------------------------------------------------------- citations


def default_source_roots(root, environ, robot_id):
    """Checkout path of each source one robot's body may cite: the read-only clones knowledge/fetch.py makes of the
    robot's fleet repos (knowledge/cache/<robot_id>/<name>, names from fleet.laptop.yaml `repos`; both profiles list
    the same repos), and Hive ($HIVE, else ~/hive_ws/src/hive). A fleet file that cannot be read or does not
    validate gives no repo checkout (lint reports the fleet file itself)."""
    try:
        repos = fleet.robot_repos(fleet.load_fleet(Path(root) / "fleet.laptop.yaml"), "laptop", robot_id)
    except fleet.FleetError:
        repos = []
    cache = Path(root) / "knowledge" / "cache" / robot_id
    hive = environ.get("HIVE") or "~/hive_ws/src/hive"
    return {**{repo["name"]: cache / repo["name"] for repo in repos}, "hive": Path(hive).expanduser()}


def git_head(root):
    """The commit HEAD of a checkout names, from `git -C <root> rev-parse HEAD` only. Raises BodyError."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}  # GIT_DIR etc. would redirect git
    try:
        result = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=30, env=env
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise BodyError(f"cannot read HEAD of {root}: {exc}") from exc
    head = result.stdout.strip()
    if result.returncode != 0 or not _HEAD_RE.fullmatch(head):
        detail = " ".join(result.stderr.split()) or f"unexpected output {head!r}"
        raise BodyError(f"cannot read HEAD of {root}: {detail}")
    return head


def _same_commit(recorded, head):
    common = min(len(recorded), len(head))
    return common >= 7 and recorded[:common].lower() == head[:common].lower()


def _checkout_problem(name, entry, root):
    """None when source `name` has a checkout at its recorded commit, else the problem."""
    if not (isinstance(entry, dict) and isinstance(entry.get("commit"), str)):
        return f"source {name!r} is not listed in sources with a commit"
    if root is None:
        return f"source {name!r}: no checkout path given (pass --source {name}=PATH)"
    if not Path(root).is_dir():
        return f"source {name!r}: checkout not found at {root}"
    try:
        head = git_head(root)
    except BodyError as exc:
        return f"source {name!r}: {exc}"
    if not _same_commit(entry["commit"], head):
        return (
            f"source {name!r}: HEAD {head} of {root} does not match the recorded commit {entry['commit']!r} "
            "(compared on their common prefix of at least 7 hex digits)"
        )
    return None


def _checkout_lines(root, rel_path):
    """The lines of a file inside a checkout, numbered like an editor (split on newlines). Raises BodyError."""
    root = Path(root).resolve()
    path = (root / rel_path).resolve()
    if not path.is_relative_to(root):
        raise BodyError("the path leaves the checkout")
    if not path.is_file():
        raise BodyError("file not found in the checkout")
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise BodyError(f"cannot read the file: {exc}") from exc
    lines = text.split("\n")
    return lines[:-1] if text.endswith("\n") else lines


def _citation_problem(key, evidence, root):
    _, rel_path, start, end = parse_citation(evidence["source"])
    where = f"fact {key!r}: {evidence['source']}"
    try:
        lines = _checkout_lines(root, rel_path)
    except BodyError as exc:
        return f"{where}: {exc}"
    if end > len(lines):
        return f"{where}: lines {start}-{end} do not exist ({len(lines)} lines in the file)"
    if evidence["contains"] not in "\n".join(lines[start - 1:end]):
        return f"{where}: contains {evidence['contains']!r} does not occur in the cited lines"
    return None


def verify_citations(body, source_roots):
    """Problems with the declared facts' citations against checkouts; empty when every one verifies.

    Per source: the checkout exists and its HEAD matches the recorded commit (reported once per source).
    Per fact: the file and the line range exist and `contains` occurs in those lines. Facts whose
    citation is malformed are left to validate_body.
    """
    sources = body.get("sources") if isinstance(body, dict) and isinstance(body.get("sources"), dict) else {}
    checkouts, problems = {}, []
    for key, fact in file_facts(body).items():
        evidence = _evidence(fact)
        cited = evidence.get("class") == "declared" and _is_text(evidence.get("contains"))
        parsed = parse_citation(evidence.get("source")) if cited else None
        if parsed is None:
            continue
        name = parsed[0]
        if name not in checkouts:
            checkouts[name] = _checkout_problem(name, sources.get(name), source_roots.get(name))
            problems += [checkouts[name]] if checkouts[name] else []
        problem = None if checkouts[name] else _citation_problem(key, evidence, source_roots[name])
        problems += [problem] if problem else []
    return problems


# ----------------------------------------------------------------------------------- CLI


def _classify(name):
    """(robot_id, kind) of a robots/ file name, None when it is not a body or overlay file name."""
    for kind in ("measured", "emulated", "self", "body"):
        if name.endswith(SUFFIXES[kind]):
            stem = name[: -len(SUFFIXES[kind])]
            return (stem, kind) if _ROBOT_ID_RE.fullmatch(stem) else None
    return None


def _load_problems(robots_dir, robot_id):
    """(label, problem) pairs of loading one robot's valid files on every profile, each pair once."""
    found = []
    for profile in agent_body.PROFILES:
        try:
            agent_body.load_body(robots_dir, robot_id, profile)
        except agent_body.BodyLoadError as exc:
            found += [(f"robots/{label}", p) for label, p in exc.problems or [(file_name(robot_id, "body"), str(exc))]]
    return list(dict.fromkeys(found))


def _lint_robot(robots_dir, robot_id, kinds, source_roots):
    """(label, problem) pairs of one robot's files."""
    if "body" not in kinds:
        body_file = file_name(robot_id, "body")
        return [(f"robots/{file_name(robot_id, k)}", f"overlay without body file robots/{body_file}") for k in kinds]
    loaded, problems = {}, []
    for kind in (k for k in KINDS if k in kinds):
        label = f"robots/{file_name(robot_id, kind)}"
        try:
            data = _load(robots_dir, robot_id, kind)
        except BodyError as exc:
            problems.append((label, str(exc)))
            continue
        file_problems = VALIDATORS[kind](data, robot_id)
        problems += [(label, p) for p in file_problems]
        loaded = loaded if file_problems else {**loaded, kind: data}
    if "body" in loaded:
        label = f"robots/{file_name(robot_id, 'body')}"
        problems += [(label, p) for p in verify_citations(loaded["body"], source_roots)]
    if set(loaded) == set(kinds):
        problems += _load_problems(robots_dir, robot_id)
    return problems


def _fleet_set_problems(root, body_ids):
    """(label, problem) pairs where the body files and the robots of fleet.laptop.yaml differ."""
    try:
        data = fleet.load_fleet(Path(root) / "fleet.laptop.yaml")
    except fleet.FleetError as exc:
        return [("fleet.laptop.yaml", str(exc))]
    invalid = fleet.validate_fleet(data, "laptop")
    if invalid:
        return [("fleet.laptop.yaml", p) for p in invalid]
    fleet_ids = {robot["id"] for robot in data["robots"]}
    missing = [(f"robots/{rid}.yaml", f"missing; fleet.laptop.yaml lists robot {rid!r}")
               for rid in sorted(fleet_ids - body_ids)]
    extra = [(f"robots/{rid}.yaml", f"robot {rid!r} is not in fleet.laptop.yaml")
             for rid in sorted(body_ids - fleet_ids)]
    return missing + extra


def lint(root, source_roots):
    """(output lines, problem count) for every file in <root>/robots, its citations, its loading on both profiles
    and the fleet's robot ids. source_roots(robot_id) gives the checkout of each source that robot may cite."""
    robots_dir = Path(root) / "robots"
    found, problems = {}, []
    for path in sorted(robots_dir.glob("*.yaml")):
        classified = _classify(path.name)
        if classified is None:
            problems.append((f"robots/{path.name}", "file name must be <robot_id>.yaml, <robot_id>.measured.yaml, "
                             "<robot_id>.emulated.yaml or <robot_id>.self.yaml with robot_id matching "
                             f"^{fleet.ROBOT_ID_PATTERN}$"))
        else:
            robot_id, kind = classified
            found = {**found, robot_id: found.get(robot_id, ()) + (kind,)}
    for robot_id in sorted(found):
        problems += _lint_robot(robots_dir, robot_id, found[robot_id], source_roots(robot_id))
    problems += _fleet_set_problems(root, {rid for rid, kinds in found.items() if "body" in kinds})
    out = [f"FAIL  {label}: {problem}" for label, problem in problems]
    out.append("BODY LINT: OK" if not problems else f"BODY LINT: FAIL ({len(problems)} problems)")
    return out, len(problems)


def _source_arg(text):
    name, sep, path = text.partition("=")
    if not (sep and _SOURCE_NAME_RE.fullmatch(name) and path):
        raise argparse.ArgumentTypeError(f"expected NAME=PATH, got {text!r}")
    return name, Path(path)


def _parser():
    root_help = "directory holding robots/, fleet.laptop.yaml and .env (default: the repo root)"
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--root", default=argparse.SUPPRESS, help=root_help)
    parser = argparse.ArgumentParser(prog="body.py", description="HIVE robot body files: lint and resolve.")
    parser.add_argument("--root", default=str(fleet.DEFAULT_ROOT), help=root_help)
    sub = parser.add_subparsers(dest="command", required=True)
    lint_cmd = sub.add_parser("lint", parents=[common], help="validate robots/ and verify every citation")
    lint_cmd.add_argument("--source", action="append", type=_source_arg, default=[], metavar="NAME=PATH",
                          help="checkout of a source (default: knowledge/cache/<robot_id>/<name> for the robot's "
                               "fleet repos, hive: $HIVE or ~/hive_ws/src/hive)")
    resolve_cmd = sub.add_parser("resolve", parents=[common], help="print the resolved facts of one robot as JSON")
    resolve_cmd.add_argument("robot_id")
    resolve_cmd.add_argument("--for-emulator", action="store_true",
                             help="the emulator's facts: the emulated overlay on any profile, no deadband.*, "
                                  "frames.* or places.* facts")
    return parser


def main(argv=None, environ=None):
    args = _parser().parse_args(argv)
    environ = os.environ if environ is None else environ
    root = Path(args.root)
    if args.command == "lint":
        given = dict(args.source)
        lines, count = lint(root, lambda robot_id: {**default_source_roots(root, environ, robot_id), **given})
        print("\n".join(lines))
        return 0 if count == 0 else 1
    try:
        profile = fleet.resolve_profile(environ, root / ".env")
        facts = resolve(root / "robots", args.robot_id, profile, for_emulator=args.for_emulator)
    except (fleet.FleetError, BodyError) as exc:
        print(f"body.py: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(facts, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
