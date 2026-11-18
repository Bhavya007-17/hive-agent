#!/usr/bin/env python3
"""Robot body files: car facts with evidence classes, overlays, resolution and citations (stdlib + PyYAML).

robots/ holds up to three files per robot:

    <id>.yaml             hive.body.v1            declared / inferred / unknown facts and the sources they cite
    <id>.measured.yaml    hive.body-measured.v1   measured facts (a commissioning run); win over the body file
    <id>.emulated.yaml    hive.body-emulated.v1   emulated facts (ASSUMED); fill only unknown or absent keys,
                                                  and only on the laptop profile or for the emulator

Fact keys and their types are COMMON contract 2 (FACT_TYPES), plus the deadband.* group: the results of the
deadband commissioning (scripts/measure_deadband.py), which the cmd guard's per-wheel floor comes from. They are
a group of their own, not drive.*, so that the emulator config never requires them and the emulator, which has
its own motor model, never reads a floor. Unknown never defaults to a number: an unknown fact has value null and
stays null unless a measured or emulated value fills it.
A declared fact cites `<source>:<path>:<line>[-<line>]` and quotes text (`contains`) that must occur in
those lines; lint checks it in a read-only checkout (only `git -C <root> rev-parse HEAD` is run there).

    python3 scripts/body.py lint [--root DIR] [--source NAME=PATH]...      validate robots/, verify citations
    python3 scripts/body.py resolve <robot_id> [--root DIR] [--for-emulator]   resolved facts as JSON

Exit status: 0 ok, 1 refused / invalid, 2 usage error.
"""
import argparse
import copy
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path, PurePosixPath

import fleet
from strict_yaml import StrictYamlError, load_yaml_strict

KINDS = ("body", "measured", "emulated")
SCHEMAS = {"body": "hive.body.v1", "measured": "hive.body-measured.v1", "emulated": "hive.body-emulated.v1"}
SUFFIXES = {"body": ".yaml", "measured": ".measured.yaml", "emulated": ".emulated.yaml"}
LABELS = {"body": "a body file", "measured": "a measured overlay", "emulated": "an emulated overlay"}
TOP_KEYS = {
    "body": ("schema", "robot_id", "sources", "facts"),
    "measured": ("schema", "robot_id", "facts"),
    "emulated": ("schema", "robot_id", "facts"),
}
ALLOWED_EVIDENCE = {"body": ("declared", "inferred", "unknown"), "measured": ("measured",), "emulated": ("emulated",)}
FACT_FIELDS = ("value", "evidence", "source", "contains", "note")
SOURCE_FIELDS, SOURCE_OPTIONAL_FIELDS = ("url", "commit"), ("note",)
# Fields a fact of each evidence class may not carry (declared needs source + contains, see _field_problems).
_FORBIDDEN_FIELDS = {
    "declared": (),
    "inferred": ("source", "contains"),
    "unknown": ("source", "contains"),
    "measured": ("contains",),
    "emulated": ("source", "contains"),
}

# COMMON contract 2, in its order. Units are in the key names.
FACT_TYPES = {
    "drive.cmd_topic": "str", "drive.cmd_type": "str", "drive.cmd_qos_depth": "int", "drive.bridge_node": "str",
    "drive.debug_topics": "list[str]", "drive.wheel_base_m": "float", "drive.pwm_full_scale_mps": "float",
    "drive.pwm_max": "int", "drive.holds_last_command": "bool", "drive.pwm_start": "int", "drive.pwm_dead": "int",
    "drive.top_speed_mps": "float", "drive.left_gain": "float", "drive.right_gain": "float",
    "drive.motor_time_constant_s": "float",
    "body.length_m": "float", "body.width_m": "float", "body.height_m": "float", "body.color_rgb": "rgb",
    "lidar.topic": "str", "lidar.type": "str", "lidar.node": "str", "lidar.frame_id": "str", "lidar.qos_depth": "int",
    "lidar.services": "list[str]", "lidar.beams": "int", "lidar.angle_min_rad": "float",
    "lidar.angle_max_rad": "float", "lidar.range_min_m": "float", "lidar.range_max_m": "float",
    "lidar.invalid_is_inf": "bool", "lidar.intensity_valid": "float", "lidar.rate_hz": "float",
    "lidar.sample_rate_hz": "float", "lidar.min_detect_m": "float", "lidar.noise_sigma_m": "float",
    "lidar.dropout_prob": "float", "lidar.mount_x_m": "float", "lidar.mount_y_m": "float",
    "lidar.mount_yaw_rad": "float",
    "camera.topic": "str", "camera.type": "str", "camera.node": "str", "camera.frame_id": "str",
    "camera.qos_depth": "int", "camera.width": "int", "camera.height": "int", "camera.encoding": "str",
    "camera.rate_hz": "float", "camera.hfov_deg": "float", "camera.mount_x_m": "float", "camera.mount_z_m": "float",
    "camera.pitch_down_deg": "float", "camera.noise_sigma": "float",
    "gripper.topic": "str", "gripper.type": "str", "gripper.node": "str", "gripper.qos_depth": "int",
    "gripper.open_value": "bool", "gripper.starts_open": "bool", "gripper.actuation_s": "float",
    "gripper.jaw_x_min_m": "float", "gripper.jaw_x_max_m": "float", "gripper.jaw_half_width_m": "float",
    "deadband.v_start_mps": "float", "deadband.w_start_radps": "float", "deadband.wheel_start_mps": "float",
}
SENSOR_GROUPS = ("lidar", "camera", "gripper")
# Groups resolve(for_emulator=True) leaves out: commissioning results, written from emulator truth, never read by it.
EMULATOR_EXCLUDED_GROUPS = ("deadband",)

# Sanity of resolved facts, checked only where the values are present.
POSITIVE_FACTS = (
    "drive.cmd_qos_depth", "drive.wheel_base_m", "drive.pwm_full_scale_mps", "drive.pwm_max", "drive.top_speed_mps",
    "drive.left_gain", "drive.right_gain", "body.length_m", "body.width_m", "body.height_m", "lidar.qos_depth",
    "lidar.range_max_m", "lidar.rate_hz", "lidar.sample_rate_hz", "camera.qos_depth", "camera.width",
    "camera.height", "camera.rate_hz", "camera.mount_z_m", "gripper.qos_depth", "gripper.jaw_half_width_m",
    "deadband.v_start_mps", "deadband.w_start_radps", "deadband.wheel_start_mps",
)
NON_NEGATIVE_FACTS = (
    "drive.motor_time_constant_s", "lidar.range_min_m", "lidar.intensity_valid", "lidar.min_detect_m",
    "lidar.noise_sigma_m", "camera.noise_sigma", "gripper.actuation_s",
)
ORDERED_FACTS = (
    ("drive.pwm_dead", "drive.pwm_start", "<="),
    ("drive.pwm_start", "drive.pwm_max", "<="),
    ("drive.pwm_dead", "drive.pwm_max", "<"),
    ("lidar.range_min_m", "lidar.range_max_m", "<"),
    ("lidar.angle_min_rad", "lidar.angle_max_rad", "<"),
    ("gripper.jaw_x_min_m", "gripper.jaw_x_max_m", "<"),
)

SOURCE_NAME_PATTERN = r"[A-Za-z0-9][A-Za-z0-9_.-]*"
_SOURCE_NAME_RE = re.compile(SOURCE_NAME_PATTERN)
_CITATION_RE = re.compile(
    rf"(?P<name>{SOURCE_NAME_PATTERN}):(?P<path>[^:\s]+):(?P<start>[1-9][0-9]*)(?:-(?P<end>[1-9][0-9]*))?"
)
_COMMIT_RE = re.compile(r"[0-9a-f]{7,40}")
_HEAD_RE = re.compile(r"[0-9a-f]{40}|[0-9a-f]{64}")
_ROBOT_ID_RE = re.compile(fleet.ROBOT_ID_PATTERN)


class BodyError(Exception):
    """A body file or overlay that cannot be loaded, validated or resolved."""


def fact_group(key):
    """'drive' for drive.* and body.* keys, else the key's prefix (lidar, camera, gripper, deadband)."""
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


# ---------------------------------------------------------------------------- validation


def _is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value):
    return (_is_int(value) or isinstance(value, float)) and math.isfinite(value)


def _is_text(value):
    return isinstance(value, str) and value.strip() != ""


def _type_name(value):
    return "null" if value is None else type(value).__name__


_TYPE_CHECKS = {
    "int": _is_int,
    "float": _is_number,
    "bool": lambda v: isinstance(v, bool),
    "str": _is_text,
    "rgb": lambda v: isinstance(v, list) and len(v) == 3 and all(_is_int(c) and 0 <= c <= 255 for c in v),
    "list[str]": lambda v: isinstance(v, list) and all(_is_text(item) for item in v),
}
_TYPE_DESCRIPTIONS = {
    "int": "an integer",
    "float": "a finite number",
    "bool": "a boolean (true / false)",
    "str": "a non-empty string",
    "rgb": "a list of 3 integers 0..255",
    "list[str]": "a list of non-empty strings",
}


def parse_citation(text):
    """(source_name, path, first_line, last_line) of a declared fact's source, None when malformed."""
    match = _CITATION_RE.fullmatch(text) if isinstance(text, str) else None
    if match is None:
        return None
    start = int(match["start"])
    return match["name"], match["path"], start, int(match["end"]) if match["end"] else start


def _citation_problems(where, text, source_names):
    parsed = parse_citation(text)
    if parsed is None:
        return [
            f"{where}: source must look like <source_name>:<path>:<line> or <source_name>:<path>:<line>-<line>, "
            f"got {text!r}"
        ]
    name, path, start, end = parsed
    problems = []
    if name not in source_names:
        known = ", ".join(sorted(source_names)) or "none"
        problems.append(f"{where}: source name {name!r} is not a key of sources ({known})")
    if PurePosixPath(path).is_absolute() or ".." in PurePosixPath(path).parts:
        problems.append(f"{where}: source path {path!r} must be relative to the checkout, without '..'")
    if end < start:
        problems.append(f"{where}: source line range {start}-{end} is reversed")
    return problems


def _value_problems(where, key, value, evidence):
    if evidence == "unknown":
        if value is None:
            return []
        return [f"{where}: value must be null for evidence unknown (unknown never defaults to a number), got {value!r}"]
    if value is None:
        return [f"{where}: value must not be null for evidence {evidence}; use evidence: unknown when it is not known"]
    tag = FACT_TYPES[key]
    if _TYPE_CHECKS[tag](value):
        return []
    return [f"{where}: value must be {_TYPE_DESCRIPTIONS[tag]}, got {_type_name(value)} {value!r}"]


def _field_problems(where, fact, evidence, source_names):
    """source / contains / note rules of one evidence class."""
    problems = [
        f"{where}: {field} is not allowed with evidence {evidence}; remove it"
        for field in _FORBIDDEN_FIELDS[evidence]
        if field in fact
    ]
    if evidence == "declared":
        if "source" in fact:
            problems += _citation_problems(where, fact["source"], source_names)
        else:
            problems.append(f"{where}: declared facts need source '<source_name>:<path>:<line>[-<line>]'")
        if not _is_text(fact.get("contains")):
            problems.append(f"{where}: declared facts need contains: non-empty text that occurs in the cited lines")
    if evidence == "measured" and not _is_text(fact.get("source")):
        problems.append(f"{where}: measured facts need source: the commissioning run the value came from")
    note = fact.get("note")
    if evidence == "inferred" and not _is_text(note):
        problems.append(f"{where}: inferred facts need a note saying what the value is inferred from")
    elif evidence == "emulated" and not (_is_text(note) and note.startswith("ASSUMED")):
        problems.append(
            f"{where}: emulated facts need a note starting with 'ASSUMED' that says what the value stands for"
        )
    elif "note" in fact and not _is_text(note):
        problems.append(f"{where}: note must be a non-empty string, got {note!r}")
    return problems


def _fact_problems(key, fact, kind, source_names):
    where = f"fact {key!r}"
    if key not in FACT_TYPES:
        return [f"{where}: not a registered fact key (COMMON contract 2); check the spelling"]
    if not isinstance(fact, dict):
        return [f"{where}: must be a mapping with value and evidence, got {_type_name(fact)} {fact!r}"]
    allowed = ", ".join(FACT_FIELDS)
    unknown_keys = sorted(set(fact) - set(FACT_FIELDS), key=str)
    problems = [f"{where}: unknown key {k!r} (allowed: {allowed})" for k in unknown_keys]
    problems += [f"{where}: missing key {k!r}" for k in ("value", "evidence") if k not in fact]
    if "evidence" not in fact:
        return problems
    evidence = fact["evidence"]
    if evidence not in ALLOWED_EVIDENCE[kind]:
        allowed_evidence = ", ".join(ALLOWED_EVIDENCE[kind])
        refusal = f"{where}: evidence {evidence!r} is not allowed in {LABELS[kind]} (allowed: {allowed_evidence})"
        return problems + [refusal]
    if "value" in fact:
        problems += _value_problems(where, key, fact["value"], evidence)
    return problems + _field_problems(where, fact, evidence, source_names)


def _sources_problems(sources):
    if not isinstance(sources, dict):
        return [f"sources must be a mapping of source name -> {{url, commit}}, got {_type_name(sources)}"]
    problems = []
    for name, entry in sources.items():
        where = f"sources[{name!r}]"
        if not (isinstance(name, str) and _SOURCE_NAME_RE.fullmatch(name)):
            problems.append(f"sources: source name {name!r} must match ^{SOURCE_NAME_PATTERN}$")
        elif not isinstance(entry, dict):
            problems.append(f"{where} must be a mapping with url and commit, got {_type_name(entry)}")
        else:
            problems += _source_entry_problems(where, entry)
    return problems


def _source_entry_problems(where, entry):
    allowed = SOURCE_FIELDS + SOURCE_OPTIONAL_FIELDS
    problems = [f"{where}: unknown key {k!r}" for k in sorted(set(entry) - set(allowed), key=str)]
    problems += [f"{where}: missing key {k!r}" for k in SOURCE_FIELDS if k not in entry]
    url, commit = entry.get("url"), entry.get("commit")
    if "url" in entry and not (isinstance(url, str) and url.startswith("https://") and len(url) > len("https://")):
        problems.append(f"{where}: url must be an https:// URL string, got {url!r}")
    if "commit" in entry and not (isinstance(commit, str) and _COMMIT_RE.fullmatch(commit)):
        problems.append(
            f"{where}: commit must be a git commit hash of 7 to 40 lowercase hex digits (quote it in YAML), "
            f"got {commit!r}"
        )
    if "note" in entry and not _is_text(entry["note"]):
        problems.append(f"{where}: note must be a non-empty string, got {entry['note']!r}")
    return problems


def _source_names(sources):
    if not isinstance(sources, dict):
        return set()
    return {name for name in sources if isinstance(name, str) and _SOURCE_NAME_RE.fullmatch(name)}


def _validate(data, robot_id, kind):
    if not isinstance(data, dict):
        return [f"top level must be a mapping, got {_type_name(data)}"]
    top = TOP_KEYS[kind]
    problems = [f"unknown key {k!r} at top level" for k in sorted(set(data) - set(top), key=str)]
    problems += [f"missing key {k!r} at top level" for k in top if k not in data]
    if "schema" in data and data["schema"] != SCHEMAS[kind]:
        problems.append(f"schema must be {SCHEMAS[kind]!r} in {LABELS[kind]}, got {data['schema']!r}")
    if "robot_id" in data and data["robot_id"] != robot_id:
        problems.append(f"robot_id must equal the file name stem {robot_id!r}, got {data['robot_id']!r}")
    sources = data.get("sources") if kind == "body" else None
    if kind == "body" and "sources" in data:
        problems += _sources_problems(sources)
    if "facts" in data:
        facts = data["facts"]
        if not isinstance(facts, dict) or not facts:
            problems.append(f"facts must be a non-empty mapping of fact key -> {{value, evidence, ...}}, got {facts!r}")
        else:
            names = _source_names(sources)
            problems += [p for key, fact in facts.items() for p in _fact_problems(key, fact, kind, names)]
    return problems


def validate_body(data, robot_id):
    """Problems with one <robot_id>.yaml body file; empty when valid."""
    return _validate(data, robot_id, "body")


def validate_measured(data, robot_id):
    """Problems with one <robot_id>.measured.yaml overlay; empty when valid."""
    return _validate(data, robot_id, "measured")


def validate_emulated(data, robot_id):
    """Problems with one <robot_id>.emulated.yaml overlay; empty when valid."""
    return _validate(data, robot_id, "emulated")


VALIDATORS = {"body": validate_body, "measured": validate_measured, "emulated": validate_emulated}


def validate_shadowing(body, measured, emulated):
    """Problems where valid files would let an emulated value replace a declared, inferred or measured one."""
    if emulated is None:
        return []
    robot_id = body["robot_id"]
    known = {
        key: (fact["evidence"], file_name(robot_id, "body"))
        for key, fact in body["facts"].items()
        if fact["evidence"] != "unknown"
    }
    if measured is not None:
        known = {**known, **{key: ("measured", file_name(robot_id, "measured")) for key in measured["facts"]}}
    return [
        f"fact {key!r}: the emulated overlay may only fill a key that is unknown or absent, "
        f"but it is {known[key][0]} in {known[key][1]}"
        for key in emulated["facts"]
        if key in known
    ]


def _number(facts, key):
    fact = facts.get(key)
    value = fact.get("value") if isinstance(fact, dict) else None
    return value if _is_number(value) else None


def validate_resolved(facts):
    """Sanity problems of resolved facts (key -> {value, ...}); facts without a value are not checked."""
    problems = [f"fact {k!r}: value must be > 0, got {_number(facts, k)!r}"
                for k in POSITIVE_FACTS if _number(facts, k) is not None and _number(facts, k) <= 0]
    problems += [f"fact {k!r}: value must be >= 0, got {_number(facts, k)!r}"
                 for k in NON_NEGATIVE_FACTS if _number(facts, k) is not None and _number(facts, k) < 0]
    for low, high, op in ORDERED_FACTS:
        a, b = _number(facts, low), _number(facts, high)
        if a is not None and b is not None and not (a <= b if op == "<=" else a < b):
            problems.append(f"{low} ({a!r}) must be {op} {high} ({b!r})")
    beams, dropout, hfov = (_number(facts, k) for k in ("lidar.beams", "lidar.dropout_prob", "camera.hfov_deg"))
    if beams is not None and beams < 2:
        problems.append(f"fact 'lidar.beams': value must be >= 2, got {beams!r}")
    if dropout is not None and not 0 <= dropout <= 1:
        problems.append(f"fact 'lidar.dropout_prob': value must be a probability in [0, 1], got {dropout!r}")
    if hfov is not None and not 0 < hfov < 180:
        problems.append(f"fact 'camera.hfov_deg': value must be in (0, 180) degrees for a pinhole camera, got {hfov!r}")
    return problems


# ----------------------------------------------------------------------------- resolving


def _resolved_fact(fact):
    return {
        "value": copy.deepcopy(fact["value"]),
        "evidence": fact["evidence"],
        "source": fact.get("source"),
        "note": fact.get("note"),
    }


def merge_facts(body, measured=None, emulated=None):
    """Resolved facts of valid files: measured wins over the body, emulated fills unknown or absent keys."""
    resolved = {key: _resolved_fact(fact) for key, fact in body["facts"].items()}
    if measured is not None:
        resolved = {**resolved, **{key: _resolved_fact(fact) for key, fact in measured["facts"].items()}}
    if emulated is not None:
        fills = {
            key: _resolved_fact(fact)
            for key, fact in emulated["facts"].items()
            if resolved.get(key, {"evidence": "unknown"})["evidence"] == "unknown"
        }
        resolved = {**resolved, **fills}
    return resolved


def _cross_problems(robot_id, files):
    """(label, problem) pairs that need all of one robot's valid files: shadowing, then resolved sanity."""
    body, measured, emulated = (files.get(kind) for kind in KINDS)
    problems = [(file_name(robot_id, "emulated"), p) for p in validate_shadowing(body, measured, emulated)]
    resolved = merge_facts(body, measured, emulated)
    return problems + [(f"{robot_id} (resolved)", p) for p in validate_resolved(resolved)]


def resolve(robots_dir, robot_id, profile, for_emulator=False):
    """Resolved facts key -> {value, evidence, source, note} of one robot. Raises BodyError.

    The measured overlay wins over the body file. The emulated overlay fills unknown or absent keys and is
    read only when profile is 'laptop' or for_emulator is true; on the desktop it is never opened.
    for_emulator gives the facts the emulator is built from: every file is validated as always, but the
    deadband group (EMULATOR_EXCLUDED_GROUPS) is left out, so the emulator is never handed a floor.
    """
    if profile not in fleet.PROFILES:
        raise ValueError(f"profile must be one of {fleet.PROFILES}, got {profile!r}")
    use_emulated = profile == "laptop" or for_emulator
    files = {
        "body": load_body(robots_dir, robot_id),
        "measured": load_measured(robots_dir, robot_id),
        "emulated": load_emulated(robots_dir, robot_id) if use_emulated else None,
    }
    problems = [
        (file_name(robot_id, kind), p) for kind, data in files.items() if data is not None
        for p in VALIDATORS[kind](data, robot_id)
    ]
    problems = problems or _cross_problems(robot_id, files)
    if problems:
        joined = "; ".join(f"{label}: {p}" for label, p in problems)
        raise BodyError(f"robot {robot_id!r} does not resolve ({len(problems)} problems): {joined}")
    facts = merge_facts(files["body"], files["measured"], files["emulated"])
    if not for_emulator:
        return facts
    return {key: fact for key, fact in facts.items() if fact_group(key) not in EMULATOR_EXCLUDED_GROUPS}


# ----------------------------------------------------------------------------- citations


def default_source_roots(root, environ):
    """Checkout path of each known source: the read-only clones in knowledge/cache, and Hive."""
    cache = Path(root) / "knowledge" / "cache"
    hive = environ.get("HIVE") or "~/hive_ws/src/hive"
    return {"lid-bot-ws": cache / "lid-bot-ws", "sllidar_ros2": cache / "sllidar_ros2", "hive": Path(hive).expanduser()}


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


def _citation_problem(key, fact, root):
    _, rel_path, start, end = parse_citation(fact["source"])
    where = f"fact {key!r}: {fact['source']}"
    try:
        lines = _checkout_lines(root, rel_path)
    except BodyError as exc:
        return f"{where}: {exc}"
    if end > len(lines):
        return f"{where}: lines {start}-{end} do not exist ({len(lines)} lines in the file)"
    if fact["contains"] not in "\n".join(lines[start - 1:end]):
        return f"{where}: contains {fact['contains']!r} does not occur in the cited lines"
    return None


def verify_citations(body, source_roots):
    """Problems with the declared facts' citations against checkouts; empty when every one verifies.

    Per source: the checkout exists and its HEAD matches the recorded commit (reported once per source).
    Per fact: the file and the line range exist and `contains` occurs in those lines. Facts whose
    citation is malformed are left to validate_body.
    """
    sources = body.get("sources") if isinstance(body.get("sources"), dict) else {}
    facts = body.get("facts") if isinstance(body.get("facts"), dict) else {}
    checkouts, problems = {}, []
    for key, fact in facts.items():
        cited = isinstance(fact, dict) and fact.get("evidence") == "declared" and _is_text(fact.get("contains"))
        parsed = parse_citation(fact.get("source")) if cited else None
        if parsed is None:
            continue
        name = parsed[0]
        if name not in checkouts:
            checkouts[name] = _checkout_problem(name, sources.get(name), source_roots.get(name))
            problems += [checkouts[name]] if checkouts[name] else []
        problem = None if checkouts[name] else _citation_problem(key, fact, source_roots[name])
        problems += [problem] if problem else []
    return problems


# ----------------------------------------------------------------------------------- CLI


def _classify(name):
    """(robot_id, kind) of a robots/ file name, None when it is not a body or overlay file name."""
    for kind in ("measured", "emulated", "body"):
        if name.endswith(SUFFIXES[kind]):
            stem = name[: -len(SUFFIXES[kind])]
            return (stem, kind) if _ROBOT_ID_RE.fullmatch(stem) else None
    return None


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
        problems += [(f"robots/{label}", p) for label, p in _cross_problems(robot_id, loaded)]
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
    """(output lines, problem count) for every file in <root>/robots, its citations and the fleet's robot ids."""
    robots_dir = Path(root) / "robots"
    found, problems = {}, []
    for path in sorted(robots_dir.glob("*.yaml")):
        classified = _classify(path.name)
        if classified is None:
            problems.append((f"robots/{path.name}", "file name must be <robot_id>.yaml, <robot_id>.measured.yaml or "
                             f"<robot_id>.emulated.yaml with robot_id matching ^{fleet.ROBOT_ID_PATTERN}$"))
        else:
            robot_id, kind = classified
            found = {**found, robot_id: found.get(robot_id, ()) + (kind,)}
    for robot_id in sorted(found):
        problems += _lint_robot(robots_dir, robot_id, found[robot_id], source_roots)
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
                          help="checkout of a source (default: knowledge/cache/<name>, "
                               "hive: $HIVE or ~/hive_ws/src/hive)")
    resolve_cmd = sub.add_parser("resolve", parents=[common], help="print the resolved facts of one robot as JSON")
    resolve_cmd.add_argument("robot_id")
    resolve_cmd.add_argument("--for-emulator", action="store_true",
                             help="the emulator's facts: the emulated overlay on any profile, no deadband.* facts")
    return parser


def main(argv=None, environ=None):
    args = _parser().parse_args(argv)
    environ = os.environ if environ is None else environ
    root = Path(args.root)
    if args.command == "lint":
        lines, count = lint(root, {**default_source_roots(root, environ), **dict(args.source)})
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
