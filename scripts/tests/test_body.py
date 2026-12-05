"""Tests for scripts/body.py: robot body files with evidence classes, overlays, resolve and citations.

Falsification first: every rule has a deliberately bad file that must be REJECTED, built in memory or
in tmp_path; the real robots/ files are only accepted after the rejections (tests at the end). The
real files' citation check needs the read-only source checkouts, which are not in git: those tests
skip with the missing paths as the reason. Citation tests on temp checkouts replace body.git_head, so
no git repository is created; git_head itself is tested read-only on this repo.
The files are hive.body.v1 (grouped, nested evidence; hive_agent.body has the schema and the loader); body.py
keeps its flat view: resolve() gives key -> {value, evidence (the class), source, note}.
"""
import copy
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

import body
import car_params
import emulator_config
import fleet
from hive_agent.body import LoadedBody
from hive_agent.body import schema as agent_schema

REPO = Path(__file__).resolve().parents[2]
BODY_PY = REPO / "scripts" / "body.py"
REAL_ROBOTS = REPO / "robots"
ROBOT_IDS = ("camera_01", "lidar_01", "gripper_01")
DEADBAND = ("deadband.v_start_mps", "deadband.w_start_radps", "deadband.wheel_start_mps")
RESPONSE = tuple(f"response.{f}" for f in ("v_sign", "w_sign", "v_lo_cmd_mps", "v_lo_gain", "v_hi_cmd_mps", "v_hi_gain",
                                           "w_lo_cmd_radps", "w_lo_gain", "w_hi_cmd_radps", "w_hi_gain", "v_coast_s",
                                           "w_coast_s"))  # B3
FLOOR = "deadband.wheel_start_mps"
COMMIT = "87ba556ebeef13a058d1f2f0b5998de6a105ece0"
OTHER_COMMIT = "34300099fadfc772965962dec837bf436706188f"
SOURCE_TEXT = (
    "class Bridge:\n"
    "    def __init__(self):\n"
    "        wheel_base = 0.2032 # 8 inches\n"
    "        self.topic = 'cmd_vel'\n"
    "        depth = 10"
)

WHEEL = "drive.wheel_base_m"  # declared in body_data()
TOPIC = "drive.cmd_topic"  # declared, with a note
QOS = "drive.cmd_qos_depth"  # inferred
PWM_START = "drive.pwm_start"  # unknown in the body, emulated in the overlay
LEFT = "drive.left_gain"  # unknown in the body, measured in the overlay

DRIVE_FIELDS = (
    "cmd_topic", "cmd_type", "cmd_qos_depth", "bridge_node", "debug_topics", "wheel_base_m", "pwm_full_scale_mps",
    "pwm_max", "holds_last_command", "pwm_start", "pwm_dead", "top_speed_mps", "left_gain", "right_gain",
    "motor_time_constant_s",
)
LIDAR_FIELDS = (
    "topic", "type", "qos_depth", "node", "frame_id", "services", "invalid_is_inf", "beams", "angle_min_rad",
    "angle_max_rad", "range_min_m", "range_max_m", "intensity_valid", "rate_hz", "sample_rate_hz", "min_detect_m",
    "noise_sigma_m", "dropout_prob", "mount_x_m", "mount_y_m", "mount_yaw_rad",
)


# ---------------------------------------------------------------- in-memory builders


def declared(value, source, contains, **extra):
    return {"value": value, "evidence": {"class": "declared", "source": source, "contains": contains, **extra}}


def inferred(value, note="same bridge as lidar_01 (test)"):
    return {"value": value, "evidence": {"class": "inferred", "note": note}}


def unknown(**extra):
    return {"value": None, "evidence": {"class": "unknown", **extra}}


def measured(value, source="runs/commissioning/2026-12-01/lidar_01.json"):
    return {"value": value, "evidence": {"class": "measured", "source": source}}


def emulated(value, note="ASSUMED: test value"):
    return {"value": value, "evidence": {"class": "emulated", "note": note}}


def body_data(robot_id="lidar_01"):
    drive = {"id": "drive", "kind": "differential_drive", **{f: unknown() for f in DRIVE_FIELDS},
             "deadband": {key.split(".", 1)[1]: unknown() for key in DEADBAND},
             "response": {key.split(".", 1)[1]: unknown() for key in RESPONSE}}
    drive.update({
        "wheel_base_m": declared(0.2032, "repo:src/bridge.py:3", "wheel_base = 0.2032"),
        "cmd_topic": declared("/cmd_vel", "repo:src/bridge.py:3-4", "'cmd_vel'", note="relative name cmd_vel"),
        "cmd_qos_depth": inferred(10),
        "pwm_max": inferred(255),
        "holds_last_command": inferred(True),
        "debug_topics": unknown(note="not known for this car"),
    })
    return {
        "schema": "hive.body.v1",
        "sources": {"repo": {"url": "https://example.invalid/repo", "commit": COMMIT}},
        "identity": {"robot_id": robot_id, "name": "test car"},
        "morphology": "wheeled_ground",
        "body": {f: unknown() for f in ("length_m", "width_m", "height_m", "color_rgb")},
        "sensors": [{"id": "lidar", "kind": "lidar", **{f: unknown() for f in LIDAR_FIELDS}}],
        "actuators": [drive],
        "primitives": ["read", "check_fresh", "wait"],
        "skills": {"scan_route": {"requires": ["read", "check_fresh", TOPIC]}},
        "localization": {"method": "none"},
        "frames": {"base": unknown()},
        "safety": {"v_max_mps": 0.3, "w_max_radps": 2.0, "note": "policy of ours (test)"},
        "places": {"parked_at": unknown()},
        "agenticros": {"kind": "rover", "capabilities": ["gripper_set", "list_topics", "subscribe_once",
                                                         "take_snapshot", "timed_move"]},
    }


def measured_data(robot_id="lidar_01"):
    return {"schema": "hive.body-measured.v1", "robot_id": robot_id, "facts": {LEFT: measured(0.96)}}


def self_measured(value, data="runs/calib/test/floor.jsonl"):
    """B0: a value measured by a robot's own (or a peer's) sensor; only robots/<id>.self.yaml holds the class."""
    return {"value": value, "evidence": {"class": "self_measured", "method": "test sweep", "data": data,
                                         "date": "2026-12-03T12:00:00Z", "by": "lidar_01"}}


def self_data(robot_id="lidar_01", profile="laptop", facts=None):
    return {"schema": "hive.body-self.v1", "robot_id": robot_id, "profile": profile,
            "facts": {FLOOR: self_measured(0.12)} if facts is None else facts}


def emulated_data(robot_id="lidar_01"):
    return {
        "schema": "hive.body-emulated.v1",
        "robot_id": robot_id,
        "facts": {
            PWM_START: emulated(60),
            "drive.pwm_dead": emulated(40),
            "drive.debug_topics": emulated([]),
            "body.color_rgb": emulated([50, 55, 90]),
            "lidar.dropout_prob": emulated(0.01),
            "drive.right_gain": emulated(0.98),
        },
    }


def with_top(data, **changes):
    return {**copy.deepcopy(data), **changes}


def without_top(data, key):
    return {k: v for k, v in copy.deepcopy(data).items() if k != key}


def _path(data, key):
    """Where fact `key` lives: ("facts", key) in an overlay, its group field in a body file."""
    if "facts" in data:
        return ("facts", key)
    prefix, field = key.split(".", 1)
    if prefix in ("body", "frames", "places"):
        return (prefix, field)
    item_id = "drive" if prefix == "deadband" else prefix
    for group in ("sensors", "actuators"):
        for index, item in enumerate(data[group]):
            if item["id"] == item_id:
                return (group, index, "deadband", field) if prefix == "deadband" else (group, index, field)
    raise KeyError(key)


def get_fact(data, key):
    node = data
    for part in _path(data, key):
        node = node[part]
    return node


def with_fact(data, key, fact):
    out = copy.deepcopy(data)
    *parents, last = _path(out, key)
    node = out
    for part in parents:
        node = node[part]
    node[last] = copy.deepcopy(fact)
    return out


def edit_fact(data, key, **changes):
    """value= the value, evidence= the class, source/contains/note= evidence fields, anything else the fact's own."""
    fact = copy.deepcopy(get_fact(data, key))
    for name, value in changes.items():
        if name == "value":
            fact["value"] = value
        elif name == "evidence":
            fact["evidence"]["class"] = value
        elif name in ("source", "contains", "note"):
            fact["evidence"][name] = value
        else:
            fact[name] = value
    return with_fact(data, key, fact)


def drop_field(data, key, field):
    fact = copy.deepcopy(get_fact(data, key))
    if field in ("value", "evidence"):
        del fact[field]
    else:
        del fact["evidence"][field]
    return with_fact(data, key, fact)


def source_entry(**changes):
    return {"repo": {"url": "https://example.invalid/repo", "commit": COMMIT, **changes}}


def resolved_facts(values):
    return {k: {"value": v, "evidence": "emulated", "source": None, "note": "ASSUMED: test"} for k, v in values.items()}


def assert_rejected(problems, expect):
    print("REJECTED: " + " | ".join(problems))
    assert problems, "bad file was ACCEPTED"
    assert any(expect in p for p in problems), f"no problem mentions {expect!r}: {problems}"


# ---------------------------------------------------------------- validate_body: rejections

BODY_REJECTED = [
    # top level
    pytest.param(lambda: with_top(body_data(), extra=1), "unknown key 'extra' at top level", id="unknown_top_key"),
    pytest.param(lambda: without_top(body_data(), "sources"), "missing key 'sources'", id="missing_sources"),
    pytest.param(lambda: without_top(body_data(), "actuators"), "missing key 'actuators'", id="missing_actuators"),
    pytest.param(lambda: without_top(body_data(), "schema"), "missing key 'schema'", id="missing_schema"),
    pytest.param(lambda: with_top(body_data(), schema="hive.body.v2"), "schema must be 'hive.body.v1'",
                 id="wrong_schema"),
    pytest.param(lambda: with_top(body_data(), schema="hive.body-emulated.v1"), "schema must be", id="overlay_schema"),
    pytest.param(lambda: with_top(body_data(), identity={"robot_id": "camera_01", "name": "x"}), "robot_id must equal",
                 id="robot_id_not_stem"),
    pytest.param(lambda: with_top(body_data(), identity={"robot_id": None, "name": "x"}), "robot_id must equal",
                 id="robot_id_null"),
    pytest.param(lambda: ["schema", "robot_id"], "top level must be a mapping", id="top_level_list"),
    pytest.param(lambda: None, "top level must be a mapping", id="empty_file"),
    pytest.param(lambda: with_top(body_data(), facts={WHEEL: inferred(0.2)}), "unknown key 'facts' at top level",
                 id="flat_facts_refused"),
    pytest.param(lambda: with_top(body_data(), sensors={}), "sensors must be a list", id="sensors_mapping"),
    # sources
    pytest.param(lambda: with_top(body_data(), sources=["repo"]), "sources must be a mapping", id="sources_list"),
    pytest.param(
        lambda: with_top(body_data(), sources={"repo": "https://example.invalid/repo"}),
        "sources.repo must be a mapping", id="source_entry_string",
    ),
    pytest.param(
        lambda: with_top(body_data(), sources={"repo": {"url": "https://example.invalid/repo"}}),
        "missing key 'commit'", id="source_without_commit",
    ),
    pytest.param(lambda: with_top(body_data(), sources=source_entry(branch="main")), "unknown key 'branch'",
                 id="source_unknown_key"),
    pytest.param(lambda: with_top(body_data(), sources=source_entry(commit="87ba55")), "commit must be",
                 id="commit_six_digits"),
    pytest.param(lambda: with_top(body_data(), sources=source_entry(commit="87ba556z")), "commit must be",
                 id="commit_not_hex"),
    pytest.param(lambda: with_top(body_data(), sources=source_entry(commit=8765432)), "commit must be",
                 id="commit_unquoted_digits"),
    pytest.param(lambda: with_top(body_data(), sources=source_entry(url="git@github.com:x/y.git")), "url must be",
                 id="url_not_https"),
    pytest.param(lambda: with_top(body_data(), sources=source_entry(note=" ")), "note must be", id="source_note_blank"),
    pytest.param(lambda: with_top(body_data(), sources={"my repo": source_entry()["repo"]}), "source name",
                 id="source_name_space"),
    # fact keys and fields
    pytest.param(lambda: with_fact(body_data(), "drive.wheelbase_m", inferred(0.2)), "not a registered fact key",
                 id="fact_key_typo"),
    pytest.param(lambda: with_top(body_data(), sensors=[{"id": "odom", "kind": "odom", "topic": unknown()}]),
                 "kind 'odom' is not one of", id="fact_key_unregistered_group"),
    pytest.param(lambda: with_fact(body_data(), WHEEL, 0.2032), "must be a mapping with value and evidence",
                 id="fact_bare_value"),
    pytest.param(lambda: edit_fact(body_data(), WHEEL, unit="m"), "unknown key 'unit'", id="fact_unknown_field"),
    pytest.param(lambda: drop_field(body_data(), PWM_START, "value"), "missing key 'value'", id="fact_without_value"),
    pytest.param(lambda: drop_field(body_data(), WHEEL, "evidence"), "missing key 'evidence'", id="fact_no_evidence"),
    pytest.param(lambda: edit_fact(body_data(), QOS, evidence="measured", source="runs/x"),
                 "not allowed in a body file", id="measured_in_body"),
    pytest.param(lambda: edit_fact(body_data(), QOS, evidence="emulated", note="ASSUMED: x"),
                 "not allowed in a body file", id="emulated_in_body"),
    pytest.param(lambda: edit_fact(body_data(), QOS, evidence="observed"), "not allowed in a body file",
                 id="observed_in_body"),
    pytest.param(lambda: edit_fact(body_data(), QOS, evidence="guessed"), "not allowed in a body file",
                 id="evidence_invented"),
    pytest.param(lambda: edit_fact(body_data(), QOS, evidence=None), "not allowed in a body file", id="evidence_null"),
    # value types
    pytest.param(lambda: edit_fact(body_data(), "drive.pwm_max", value=True), "must be an integer",
                 id="int_given_bool"),
    pytest.param(lambda: edit_fact(body_data(), "drive.pwm_max", value=255.0), "must be an integer",
                 id="int_given_float"),
    pytest.param(lambda: edit_fact(body_data(), "drive.pwm_max", value="255"), "must be an integer",
                 id="int_given_string"),
    pytest.param(lambda: edit_fact(body_data(), WHEEL, value=True), "must be a finite number", id="float_given_bool"),
    pytest.param(lambda: edit_fact(body_data(), WHEEL, value="0.2032"), "must be a finite number",
                 id="float_given_string"),
    pytest.param(lambda: edit_fact(body_data(), WHEEL, value=math.nan), "must be a finite number", id="float_nan"),
    pytest.param(lambda: edit_fact(body_data(), WHEEL, value=math.inf), "must be a finite number", id="float_inf"),
    pytest.param(lambda: edit_fact(body_data(), "drive.holds_last_command", value=1), "must be a boolean",
                 id="bool_given_int"),
    pytest.param(lambda: edit_fact(body_data(), "drive.holds_last_command", value="true"), "must be a boolean",
                 id="bool_given_string"),
    pytest.param(lambda: edit_fact(body_data(), TOPIC, value=""), "must be a non-empty string", id="str_empty"),
    pytest.param(lambda: edit_fact(body_data(), TOPIC, value=7), "must be a non-empty string", id="str_given_int"),
    pytest.param(lambda: with_fact(body_data(), "body.color_rgb", inferred([60, 60])), "3 integers 0..255",
                 id="rgb_two_items"),
    pytest.param(lambda: with_fact(body_data(), "body.color_rgb", inferred([60, 256, 60])), "3 integers 0..255",
                 id="rgb_above_255"),
    pytest.param(lambda: with_fact(body_data(), "body.color_rgb", inferred([60, -1, 60])), "3 integers 0..255",
                 id="rgb_negative"),
    pytest.param(lambda: with_fact(body_data(), "body.color_rgb", inferred([60.0, 60, 60])), "3 integers 0..255",
                 id="rgb_float_item"),
    pytest.param(lambda: with_fact(body_data(), "body.color_rgb", inferred([True, 60, 60])), "3 integers 0..255",
                 id="rgb_bool_item"),
    pytest.param(lambda: with_fact(body_data(), "body.color_rgb", inferred("60,60,65")), "3 integers 0..255",
                 id="rgb_string"),
    pytest.param(lambda: with_fact(body_data(), "drive.debug_topics", inferred("/ros_data")),
                 "list of non-empty strings", id="list_given_string"),
    pytest.param(lambda: with_fact(body_data(), "drive.debug_topics", inferred(["/ros_data", 5])),
                 "list of non-empty strings", id="list_item_int"),
    pytest.param(lambda: with_fact(body_data(), "drive.debug_topics", inferred([""])), "list of non-empty strings",
                 id="list_item_empty"),
    # declared
    pytest.param(lambda: edit_fact(body_data(), WHEEL, value=None), "must not be null", id="declared_null"),
    pytest.param(lambda: drop_field(body_data(), WHEEL, "source"), "declared facts need source",
                 id="declared_without_source"),
    pytest.param(lambda: edit_fact(body_data(), WHEEL, source="other:src/bridge.py:3"), "not a key of sources",
                 id="declared_source_not_in_sources"),
    pytest.param(lambda: edit_fact(body_data(), WHEEL, source="repo:src/bridge.py"), "source must look like",
                 id="declared_source_without_line"),
    pytest.param(lambda: edit_fact(body_data(), WHEEL, source="repo:src/bridge.py:0"), "source must look like",
                 id="declared_source_line_zero"),
    pytest.param(lambda: edit_fact(body_data(), WHEEL, source="repo:src/bridge.py:3-"), "source must look like",
                 id="declared_source_open_range"),
    pytest.param(lambda: edit_fact(body_data(), WHEEL, source="repo:src/bridge.py:5-3"), "reversed",
                 id="declared_source_reversed_range"),
    pytest.param(lambda: edit_fact(body_data(), WHEEL, source="repo:/etc/passwd:1"), "relative",
                 id="declared_source_absolute_path"),
    pytest.param(lambda: edit_fact(body_data(), WHEEL, source="repo:src/../../x.py:1"), "relative",
                 id="declared_source_dotdot"),
    pytest.param(lambda: edit_fact(body_data(), WHEEL, source=32), "source must be a non-empty string",
                 id="declared_source_int"),
    pytest.param(lambda: drop_field(body_data(), WHEEL, "contains"), "declared facts need contains",
                 id="declared_without_contains"),
    pytest.param(lambda: edit_fact(body_data(), WHEEL, contains="  "), "declared facts need contains",
                 id="declared_contains_blank"),
    pytest.param(lambda: edit_fact(body_data(), WHEEL, contains=0.2032), "contains must be a non-empty string",
                 id="declared_contains_number"),
    pytest.param(lambda: edit_fact(body_data(), TOPIC, note=""), "note must be a non-empty string",
                 id="declared_note_empty"),
    # inferred
    pytest.param(lambda: edit_fact(body_data(), QOS, value=None), "must not be null", id="inferred_null"),
    pytest.param(lambda: drop_field(body_data(), QOS, "note"), "inferred facts need a note",
                 id="inferred_without_note"),
    pytest.param(lambda: edit_fact(body_data(), QOS, note="   "), "inferred facts need a note",
                 id="inferred_note_blank"),
    pytest.param(lambda: edit_fact(body_data(), QOS, note=10), "note must be a non-empty string",
                 id="inferred_note_number"),
    pytest.param(lambda: edit_fact(body_data(), QOS, source="repo:src/bridge.py:5"),
                 "source is not allowed with evidence inferred", id="inferred_with_source"),
    pytest.param(lambda: edit_fact(body_data(), QOS, contains="depth = 10"),
                 "contains is not allowed with evidence inferred", id="inferred_with_contains"),
    # unknown
    pytest.param(lambda: edit_fact(body_data(), PWM_START, value=60), "must be null for evidence unknown",
                 id="unknown_with_value"),
    pytest.param(lambda: edit_fact(body_data(), PWM_START, value=0), "must be null for evidence unknown",
                 id="unknown_with_zero"),
    pytest.param(lambda: edit_fact(body_data(), PWM_START, value=[]), "must be null for evidence unknown",
                 id="unknown_with_empty_list"),
    pytest.param(lambda: edit_fact(body_data(), PWM_START, source="repo:src/bridge.py:3"),
                 "source is not allowed with evidence unknown", id="unknown_with_source"),
    pytest.param(lambda: edit_fact(body_data(), PWM_START, contains="x"),
                 "contains is not allowed with evidence unknown", id="unknown_with_contains"),
    # deadband (commissioning results)
    pytest.param(lambda: with_fact(body_data(), FLOOR, {"value": 0.15, "evidence": {"class": "unknown"}}),
                 "'deadband.wheel_start_mps': value must be null for evidence unknown",
                 id="deadband_floor_unknown_value"),
    pytest.param(lambda: with_fact(body_data(), "deadband.v_start_mps", inferred("0.15")), "must be a finite number",
                 id="deadband_v_start_string"),
    pytest.param(lambda: with_fact(body_data(), "deadband.wheel_start", unknown()), "not a registered fact key",
                 id="deadband_key_typo"),
    # the groups hive.body.v1 adds
    pytest.param(lambda: with_fact(body_data(), "places.parked_at", {"value": "dock", "evidence": {"class": "unknown"}}),
                 "'places.parked_at': value must be null", id="parked_at_unknown_value"),
    pytest.param(lambda: with_top(body_data(), primitives=["read", "teleport"]), "must be one of",
                 id="primitive_not_in_the_closed_list"),
    pytest.param(lambda: with_top(body_data(), skills={"scan": {"requires": ["camera.topic"]}}),
                 "but the body has no camera", id="skill_requires_an_absent_feature"),
]


@pytest.mark.parametrize("build, expect", BODY_REJECTED)
def test_body_rejected(build, expect):
    assert_rejected(body.validate_body(build(), "lidar_01"), expect)


# ---------------------------------------------------------------- overlays: rejections

MEASURED_REJECTED = [
    pytest.param(lambda: with_top(measured_data(), schema="hive.body.v1"), "schema must be 'hive.body-measured.v1'",
                 id="body_schema"),
    pytest.param(lambda: with_top(measured_data(), sources={}), "unknown key 'sources'", id="sources_in_overlay"),
    pytest.param(lambda: with_top(measured_data(), robot_id="gripper_01"), "robot_id must equal",
                 id="robot_id_not_stem"),
    pytest.param(lambda: without_top(measured_data(), "facts"), "missing key 'facts'", id="missing_facts"),
    pytest.param(lambda: with_top(measured_data(), facts={}), "facts must be a non-empty mapping", id="facts_empty"),
    pytest.param(lambda: with_top(measured_data(), facts=[LEFT]), "facts must be a", id="facts_list"),
    pytest.param(lambda: edit_fact(measured_data(), LEFT, evidence="declared"), "not allowed in a measured overlay",
                 id="declared_in_measured"),
    pytest.param(lambda: edit_fact(measured_data(), LEFT, evidence="emulated", note="ASSUMED: x"),
                 "not allowed in a measured overlay", id="emulated_in_measured"),
    pytest.param(lambda: edit_fact(measured_data(), LEFT, value=None), "must not be null", id="measured_null"),
    pytest.param(lambda: drop_field(measured_data(), LEFT, "source"), "measured facts need source",
                 id="measured_without_source"),
    pytest.param(lambda: edit_fact(measured_data(), LEFT, source=" "), "measured facts need source",
                 id="measured_source_blank"),
    pytest.param(lambda: edit_fact(measured_data(), LEFT, contains="0.96"),
                 "contains is not allowed with evidence measured", id="measured_with_contains"),
    pytest.param(lambda: edit_fact(measured_data(), LEFT, value="0.96"), "must be a finite number",
                 id="measured_wrong_type"),
    pytest.param(lambda: with_fact(measured_data(), "drive.leftgain", measured(0.96)), "not a registered fact key",
                 id="measured_key_typo"),
]


@pytest.mark.parametrize("build, expect", MEASURED_REJECTED)
def test_measured_overlay_rejected(build, expect):
    assert_rejected(body.validate_measured(build(), "lidar_01"), expect)


EMULATED_REJECTED = [
    pytest.param(lambda: with_top(emulated_data(), schema="hive.body-measured.v1"),
                 "schema must be 'hive.body-emulated.v1'", id="measured_schema"),
    pytest.param(lambda: with_top(emulated_data(), sources={}), "unknown key 'sources'", id="sources_in_overlay"),
    pytest.param(lambda: with_top(emulated_data(), robot_id="camera_01"), "robot_id must equal",
                 id="robot_id_not_stem"),
    pytest.param(lambda: edit_fact(emulated_data(), PWM_START, evidence="inferred"),
                 "not allowed in an emulated overlay", id="inferred_in_emulated"),
    pytest.param(lambda: edit_fact(emulated_data(), PWM_START, evidence="unknown", value=None),
                 "not allowed in an emulated overlay", id="unknown_in_emulated"),
    pytest.param(lambda: edit_fact(emulated_data(), PWM_START, value=None), "must not be null", id="emulated_null"),
    pytest.param(lambda: drop_field(emulated_data(), PWM_START, "note"), "note starting with 'ASSUMED'",
                 id="emulated_without_note"),
    pytest.param(lambda: edit_fact(emulated_data(), PWM_START, note="assumed: lower case"),
                 "note starting with 'ASSUMED'", id="emulated_note_lower_case"),
    pytest.param(lambda: edit_fact(emulated_data(), PWM_START, note="value is ASSUMED"),
                 "note starting with 'ASSUMED'", id="emulated_note_assumed_not_first"),
    pytest.param(lambda: edit_fact(emulated_data(), PWM_START, source="guess"),
                 "source is not allowed with evidence emulated", id="emulated_with_source"),
    pytest.param(lambda: edit_fact(emulated_data(), PWM_START, contains="60"),
                 "contains is not allowed with evidence emulated", id="emulated_with_contains"),
    pytest.param(lambda: edit_fact(emulated_data(), PWM_START, value=60.5), "must be an integer",
                 id="emulated_wrong_type"),
]


@pytest.mark.parametrize("build, expect", EMULATED_REJECTED)
def test_emulated_overlay_rejected(build, expect):
    assert_rejected(body.validate_emulated(build(), "lidar_01"), expect)


SHADOW_REJECTED = [
    pytest.param(lambda: (body_data(), None, with_fact(emulated_data(), WHEEL, emulated(0.25))), WHEEL, "declared",
                 id="shadows_declared"),
    pytest.param(lambda: (body_data(), None, with_fact(emulated_data(), QOS, emulated(5))), QOS, "inferred",
                 id="shadows_inferred"),
]


@pytest.mark.parametrize("build, key, evidence", SHADOW_REJECTED)
def test_emulated_overlay_shadowing_rejected(build, key, evidence):
    problems = body.validate_shadowing(*build())
    print("REJECTED: " + " | ".join(problems))
    assert len(problems) == 1
    assert repr(key) in problems[0]
    assert evidence in problems[0]


def test_measured_value_never_shadows_an_emulated_one():
    """B1: the measured overlay is the real car's (desktop only) and is never applied with the emulated one."""
    assert body.validate_shadowing(body_data(), measured_data(), with_fact(emulated_data(), LEFT, emulated(1.0))) == []


# ---------------------------------------------------------------- sanity of resolved facts: rejections

SANITY_REJECTED = [
    pytest.param({"drive.pwm_dead": 70, PWM_START: 60}, "drive.pwm_dead (70) must be <= drive.pwm_start (60)",
                 id="pwm_dead_above_start"),
    pytest.param({PWM_START: 256, "drive.pwm_max": 255}, "drive.pwm_start (256) must be <= drive.pwm_max (255)",
                 id="pwm_start_above_max"),
    pytest.param({"drive.pwm_dead": 255, "drive.pwm_max": 255}, "drive.pwm_dead (255) must be < drive.pwm_max (255)",
                 id="pwm_dead_equal_max"),
    pytest.param({LEFT: 0.0}, "'drive.left_gain': value must be > 0", id="left_gain_zero"),
    pytest.param({"drive.right_gain": -0.97}, "'drive.right_gain': value must be > 0", id="right_gain_negative"),
    pytest.param({"lidar.beams": 1}, "'lidar.beams': value must be >= 2", id="beams_one"),
    pytest.param({"lidar.dropout_prob": 1.01}, "probability in [0, 1]", id="dropout_above_one"),
    pytest.param({"lidar.dropout_prob": -0.01}, "probability in [0, 1]", id="dropout_negative"),
    pytest.param({"lidar.range_min_m": 12.0, "lidar.range_max_m": 12.0},
                 "lidar.range_min_m (12.0) must be < lidar.range_max_m (12.0)", id="range_min_not_below_max"),
    pytest.param({"lidar.angle_min_rad": 3.14, "lidar.angle_max_rad": -3.14}, "must be < lidar.angle_max_rad",
                 id="angles_swapped"),
    pytest.param({"gripper.jaw_x_min_m": 0.21, "gripper.jaw_x_max_m": 0.13}, "must be < gripper.jaw_x_max_m",
                 id="jaw_swapped"),
    pytest.param({"camera.hfov_deg": 180.0}, "(0, 180)", id="hfov_180"),
    pytest.param({"camera.hfov_deg": 0.0}, "(0, 180)", id="hfov_0"),
    pytest.param({"depth.hfov_deg": 180.0}, "'depth.hfov_deg': value must be in (0, 180)", id="depth_hfov_180"),
    pytest.param({FLOOR: -0.15}, "'deadband.wheel_start_mps': value must be > 0, got -0.15", id="floor_negative"),
    pytest.param({"deadband.w_start_radps": -1.2}, "'deadband.w_start_radps': value must be > 0",
                 id="w_start_negative"),
]


@pytest.mark.parametrize("values, expect", SANITY_REJECTED)
def test_resolved_sanity_rejected(values, expect):
    assert_rejected(body.validate_resolved(resolved_facts(values)), expect)


@pytest.mark.parametrize("key", body.POSITIVE_FACTS)
def test_positive_fact_at_zero_rejected(key):
    value = 0 if body.FACT_TYPES[key] == "int" else 0.0
    assert_rejected(body.validate_resolved(resolved_facts({key: value})), f"{key!r}: value must be > 0")


@pytest.mark.parametrize("key", body.NON_NEGATIVE_FACTS)
def test_non_negative_fact_below_zero_rejected(key):
    assert_rejected(body.validate_resolved(resolved_facts({key: -0.001})), f"{key!r}: value must be >= 0")


# ---------------------------------------------------------------- temp robots/ dirs


def write_yaml(path, data):
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return path


def robots_dir(tmp_path, body_file=None, measured_file=None, emulated_file=None, robot_id="lidar_01"):
    folder = tmp_path / "robots"
    folder.mkdir(exist_ok=True)
    for suffix, data in ((".yaml", body_file), (".measured.yaml", measured_file), (".emulated.yaml", emulated_file)):
        if data is not None:
            write_yaml(folder / f"{robot_id}{suffix}", data)
    return folder


# ---------------------------------------------------------------- loaders and resolve: rejections


def test_load_body_refuses_missing_file(tmp_path):
    with pytest.raises(body.BodyError, match="lidar_01.yaml"):
        body.load_body(tmp_path, "lidar_01")


@pytest.mark.parametrize("robot_id", ["../robots/lidar_01", "Lidar_01", "", "lidar_01.emulated", None])
def test_loaders_refuse_ids_that_are_not_robot_ids(tmp_path, robot_id):
    for loader in (body.load_body, body.load_measured, body.load_emulated):
        with pytest.raises(body.BodyError, match="robot id"):
            loader(tmp_path, robot_id)


def test_load_overlay_refuses_empty_file(tmp_path):
    folder = robots_dir(tmp_path, body_file=body_data())
    (folder / "lidar_01.emulated.yaml").write_text("# nothing yet\n", encoding="utf-8")
    with pytest.raises(body.BodyError, match="empty"):
        body.load_emulated(folder, "lidar_01")


def test_load_body_refuses_duplicate_fact_key(tmp_path):
    folder = robots_dir(tmp_path, body_file=body_data())
    path = folder / "lidar_01.yaml"
    text = path.read_text(encoding="utf-8")
    assert text.count("  pwm_dead:\n") == 1
    path.write_text(text.replace("  pwm_dead:\n", "  pwm_start:\n"), encoding="utf-8")
    with pytest.raises(body.BodyError, match="duplicate key 'pwm_start'"):
        body.load_body(folder, "lidar_01")


def test_resolve_refuses_invalid_body(tmp_path):
    folder = robots_dir(tmp_path, body_file=edit_fact(body_data(), PWM_START, value=60))
    with pytest.raises(body.BodyError, match=r"lidar_01\.yaml: fact 'drive\.pwm_start': value must be null"):
        body.resolve(folder, "lidar_01", "desktop")


@pytest.mark.parametrize("profile", ["desktop", "laptop"])
def test_resolve_refuses_invalid_measured_overlay_on_every_profile(tmp_path, profile):
    folder = robots_dir(tmp_path, body_file=body_data(), measured_file=drop_field(measured_data(), LEFT, "source"))
    with pytest.raises(body.BodyError, match="measured facts need source"):
        body.resolve(folder, "lidar_01", profile)


def test_resolve_refuses_invalid_emulated_overlay_on_laptop(tmp_path):
    folder = robots_dir(tmp_path, body_file=body_data(), emulated_file=drop_field(emulated_data(), PWM_START, "note"))
    with pytest.raises(body.BodyError, match="ASSUMED"):
        body.resolve(folder, "lidar_01", "laptop")


def test_resolve_refuses_emulated_overlay_that_shadows_a_declared_value(tmp_path):
    overlay = with_fact(emulated_data(), WHEEL, emulated(0.25))
    folder = robots_dir(tmp_path, body_file=body_data(), emulated_file=overlay)
    with pytest.raises(body.BodyError, match="'drive.wheel_base_m'.*declared"):
        body.resolve(folder, "lidar_01", "laptop")


def test_resolve_refuses_insane_resolved_facts(tmp_path):
    overlay = with_fact(emulated_data(), "drive.pwm_dead", emulated(70))
    folder = robots_dir(tmp_path, body_file=body_data(), emulated_file=overlay)
    with pytest.raises(body.BodyError, match=r"drive\.pwm_dead \(70\) must be <= drive\.pwm_start \(60\)"):
        body.resolve(folder, "lidar_01", "laptop")


def test_resolve_refuses_missing_body_file(tmp_path):
    folder = robots_dir(tmp_path, emulated_file=emulated_data())
    with pytest.raises(body.BodyError, match="lidar_01.yaml"):
        body.resolve(folder, "lidar_01", "laptop")


def test_resolve_refuses_unknown_profile(tmp_path):
    with pytest.raises(ValueError, match="profile"):
        body.resolve(robots_dir(tmp_path, body_file=body_data()), "lidar_01", "prod")


def test_resolve_refuses_a_primitive_without_its_binding(tmp_path):
    primitives = ["read", "check_fresh", "timed_move"]
    folder = robots_dir(tmp_path, body_file=with_top(body_data(), primitives=primitives))
    with pytest.raises(body.BodyError, match="primitive 'timed_move' has no binding: it needs drive.cmd_type known"):
        body.resolve(folder, "lidar_01", "laptop")


def test_resolve_desktop_refuses_a_body_that_would_need_an_emulated_value(tmp_path):
    base = with_top(body_data(), skills={"scan_route": {"requires": ["read", "lidar.rate_hz"]}})
    overlay = with_fact(emulated_data(), "lidar.rate_hz", emulated(7.2))
    folder = robots_dir(tmp_path, body_file=base, emulated_file=overlay)
    assert body.resolve(folder, "lidar_01", "laptop")["lidar.rate_hz"]["evidence"] == "emulated"
    with pytest.raises(body.BodyError, match="would need an emulated value: lidar.rate_hz"):
        body.resolve(folder, "lidar_01", "desktop")
    assert body.resolve(folder, "lidar_01", "desktop", for_emulator=True)["lidar.rate_hz"]["value"] == 7.2


# ---------------------------------------------------------------- resolve: precedence (after the rejections)


def test_load_overlays_absent_are_none(tmp_path):
    folder = robots_dir(tmp_path, body_file=body_data())
    assert body.load_measured(folder, "lidar_01") is None
    assert body.load_emulated(folder, "lidar_01") is None


def test_resolve_desktop_never_reads_the_emulated_overlay(tmp_path):
    folder = robots_dir(tmp_path, body_file=body_data())
    (folder / "lidar_01.emulated.yaml").write_text("this: is: not: yaml: [\n", encoding="utf-8")
    facts = body.resolve(folder, "lidar_01", "desktop")
    assert facts[PWM_START] == {"value": None, "evidence": "unknown", "source": None, "note": None}
    assert facts["drive.right_gain"]["evidence"] == "unknown"
    with pytest.raises(body.BodyError, match="lidar_01.emulated.yaml"):
        body.resolve(folder, "lidar_01", "laptop")
    with pytest.raises(body.BodyError, match="lidar_01.emulated.yaml"):
        body.resolve(folder, "lidar_01", "desktop", for_emulator=True)


def test_resolve_laptop_lets_emulated_fill_only_unknown_keys(tmp_path):
    folder = robots_dir(tmp_path, body_file=body_data(), emulated_file=emulated_data())
    facts = body.resolve(folder, "lidar_01", "laptop")
    assert facts[PWM_START] == {"value": 60, "evidence": "emulated", "source": None, "note": "ASSUMED: test value"}
    assert facts["drive.right_gain"]["value"] == 0.98
    assert facts["drive.debug_topics"] == {"value": [], "evidence": "emulated", "source": None,
                                           "note": "ASSUMED: test value"}
    assert facts[WHEEL] == {"value": 0.2032, "evidence": "declared", "source": "repo:src/bridge.py:3", "note": None}
    assert facts[TOPIC]["note"] == "relative name cmd_vel"
    assert facts[QOS] == {"value": 10, "evidence": "inferred", "source": None, "note": "same bridge as lidar_01 (test)"}
    assert facts[LEFT]["evidence"] == "unknown"


def test_resolve_gives_every_fact_of_the_body_in_registry_order(tmp_path):
    folder = robots_dir(tmp_path, body_file=body_data(), emulated_file=emulated_data())
    facts = body.resolve(folder, "lidar_01", "laptop")
    groups = ("drive", "body", "lidar", "deadband", "response", "frames", "places")
    assert list(facts) == [key for key in body.FACT_TYPES if key.split(".", 1)[0] in groups]
    assert all(list(fact) == ["value", "evidence", "source", "note"] for fact in facts.values())


def test_resolve_for_emulator_leaves_out_deadband_frames_and_places(tmp_path):
    folder = robots_dir(tmp_path, body_file=body_data(), emulated_file=emulated_data())
    facts = body.resolve(folder, "lidar_01", "laptop", for_emulator=True)
    assert {key.split(".", 1)[0] for key in facts} == {"drive", "body", "lidar"}
    assert body.EMULATOR_EXCLUDED_GROUPS == ("deadband", "response", "frames", "places")


def test_resolve_for_emulator_applies_the_emulated_overlay_on_desktop(tmp_path):
    folder = robots_dir(tmp_path, body_file=body_data(), emulated_file=emulated_data())
    assert body.resolve(folder, "lidar_01", "desktop", for_emulator=True)[PWM_START]["value"] == 60


def test_resolve_measured_wins_over_the_body_on_the_desktop_only(tmp_path):
    """B1: measured / observed values are the real car's; the laptop's car is the emulator (body + emulated)."""
    overlay = with_fact(measured_data(), WHEEL, measured(0.205))
    folder = robots_dir(tmp_path, body_file=body_data(), measured_file=overlay, emulated_file=emulated_data())
    desktop = body.resolve(folder, "lidar_01", "desktop")
    assert desktop[WHEEL] == {"value": 0.205, "evidence": "measured",
                              "source": "runs/commissioning/2026-12-01/lidar_01.json", "note": None}
    assert desktop[LEFT]["value"] == 0.96
    for laptop in (body.resolve(folder, "lidar_01", "laptop"), body.resolve(folder, "lidar_01", "desktop",
                                                                            for_emulator=True)):
        assert laptop[WHEEL]["value"] == 0.2032 and laptop[WHEEL]["evidence"] == "declared"
        assert laptop[LEFT] == {"value": None, "evidence": "unknown", "source": None, "note": None}
        assert laptop[PWM_START]["evidence"] == "emulated"


def test_resolve_result_is_json_serialisable_and_fresh(tmp_path):
    folder = robots_dir(tmp_path, body_file=body_data(), emulated_file=emulated_data())
    first = body.resolve(folder, "lidar_01", "laptop")
    text = json.dumps(first, allow_nan=False)
    first[PWM_START]["value"] = 0
    first["drive.debug_topics"]["value"].append("/x")
    assert json.loads(text) == body.resolve(folder, "lidar_01", "laptop")


def test_load_gives_the_agent_loaded_body(tmp_path):
    folder = robots_dir(tmp_path, body_file=body_data(), emulated_file=emulated_data())
    loaded = body.load(folder, "lidar_01", "laptop")
    assert isinstance(loaded, LoadedBody) and loaded.kind == "rover" and loaded.safety["v_max_mps"] == 0.3
    assert body.resolved_facts(loaded) == body.resolve(folder, "lidar_01", "laptop")
    assert body.load(folder, "lidar_01", "desktop", for_emulator=True).profile == "laptop"


def test_merge_facts_is_pure():
    base, overlay = body_data(), emulated_data()
    before = (copy.deepcopy(base), copy.deepcopy(overlay))
    merged = body.merge_facts(base, None, overlay)
    assert (base, overlay) == before
    assert merged[PWM_START]["value"] == 60 and merged[WHEEL]["evidence"] == "declared"


def test_resolved_sanity_skips_unknown_values_and_accepts_edges():
    facts = {**resolved_facts({"drive.pwm_dead": 40, "drive.pwm_max": 255, "lidar.dropout_prob": 1.0,
                               "lidar.beams": 2, "drive.motor_time_constant_s": 0.0}),
             PWM_START: {"value": None, "evidence": "unknown", "source": None, "note": None}}
    assert body.validate_resolved(facts) == []
    assert body.validate_resolved(resolved_facts({"drive.pwm_dead": 60, PWM_START: 60, "drive.pwm_max": 255})) == []


def minimal_body():
    """No source and nothing declared: a body of unknowns."""
    data = with_top(body_data(), sources={}, skills={})
    for key in (WHEEL, TOPIC):
        data = with_fact(data, key, unknown())
    return data


def test_validators_accept_the_builders():
    """The bases the bad cases are mutated from are valid, so each rejection is the mutation's."""
    assert body.validate_body(body_data(), "lidar_01") == []
    assert body.validate_measured(measured_data(), "lidar_01") == []
    assert body.validate_emulated(emulated_data(), "lidar_01") == []
    assert body.validate_shadowing(body_data(), measured_data(), emulated_data()) == []
    assert body.validate_body(minimal_body(), "lidar_01") == []


def test_registry_matches_common_contract_2():
    # 19 drive/body + 21 lidar + 15 camera (B3: + roll_deg) + 13 depth (B1: 11; B2: + 2 registered_*) + 12 gripper
    # + 3 deadband + 12 response (B3) + 2
    assert len(body.FACT_TYPES) == 97
    assert {body.fact_group(k) for k in body.FACT_TYPES} == {"drive", "lidar", "camera", "depth", "gripper",
                                                             "deadband", "response", "frames", "places"}
    assert body.group_keys("drive")[-4:] == ("body.length_m", "body.width_m", "body.height_m", "body.color_rgb")
    assert body.FACT_TYPES["body.color_rgb"] == "rgb"
    assert body.FACT_TYPES["lidar.services"] == "list[str]"
    assert body.FACT_TYPES["frames.base"] == body.FACT_TYPES["places.parked_at"] == "str"
    assert set(body.POSITIVE_FACTS + body.NON_NEGATIVE_FACTS) <= set(body.FACT_TYPES)


def test_registry_equals_the_agent_schema_in_keys_order_and_types():
    """scripts/body.py FACT_TYPES is written out; the agent schema derives its keys from the models."""
    assert list(body.FACT_TYPES.items()) == list(agent_schema.FACT_TYPES.items())


def test_deadband_facts_are_a_positive_float_group_of_their_own():
    assert body.group_keys("deadband") == DEADBAND
    assert all(body.FACT_TYPES[key] == "float" and key in body.POSITIVE_FACTS for key in DEADBAND)
    assert not set(DEADBAND) & set(body.group_keys("drive"))  # the emulator config requires every drive.* key
    assert "deadband" not in body.SENSOR_GROUPS
    assert car_params.FLOOR_FACT in DEADBAND


# ---------------------------------------------------------------- verify_citations: rejections


@pytest.fixture
def checkout(tmp_path, monkeypatch):
    """A source checkout in tmp_path whose HEAD reads as COMMIT (body.git_head is replaced)."""
    root = tmp_path / "checkout"
    (root / "src").mkdir(parents=True)
    (root / "src" / "bridge.py").write_text(SOURCE_TEXT, encoding="utf-8")
    monkeypatch.setattr(body, "git_head", lambda path: COMMIT)
    return root


CITATION_REJECTED = [
    pytest.param(lambda root: (edit_fact(body_data(), WHEEL, source="repo:src/missing.py:3"), {"repo": root}),
                 "file not found", id="file_missing"),
    pytest.param(lambda root: (edit_fact(body_data(), WHEEL, source="repo:src/bridge.py:6"), {"repo": root}),
                 "do not exist", id="line_past_end"),
    pytest.param(lambda root: (edit_fact(body_data(), WHEEL, source="repo:src/bridge.py:4-9"), {"repo": root}),
                 "do not exist", id="range_past_end"),
    pytest.param(lambda root: (edit_fact(body_data(), WHEEL, source="repo:src/bridge.py:4"), {"repo": root}),
                 "does not occur in the cited lines", id="contains_on_another_line"),
    pytest.param(lambda root: (edit_fact(body_data(), WHEEL, contains="wheel_base = 0.2033"), {"repo": root}),
                 "does not occur in the cited lines", id="contains_wrong_value"),
    pytest.param(lambda root: (body_data(), {}), "no checkout path", id="checkout_not_configured"),
    pytest.param(lambda root: (body_data(), {"repo": root / "absent"}), "checkout not found", id="checkout_missing"),
    pytest.param(lambda root: (with_top(body_data(), sources=source_entry(commit=OTHER_COMMIT)), {"repo": root}),
                 "does not match the recorded commit", id="commit_mismatch"),
    pytest.param(lambda root: (with_top(body_data(), sources=source_entry(commit=COMMIT[:6])), {"repo": root}),
                 "does not match the recorded commit", id="commit_prefix_too_short"),
    pytest.param(lambda root: (edit_fact(body_data(), WHEEL, source="nowhere:src/bridge.py:3"), {"repo": root}),
                 "not listed in sources", id="source_name_not_listed"),
    pytest.param(lambda root: (with_fact(body_data(), "lidar.topic", declared("/scan", "repo:src/bridge.py:4",
                                                                              "'scan'")), {"repo": root}),
                 "fact 'lidar.topic'", id="sensor_fact_checked_too"),
]


@pytest.mark.parametrize("build, expect", CITATION_REJECTED)
def test_citation_rejected(checkout, build, expect):
    data, roots = build(checkout)
    assert_rejected(body.verify_citations(data, roots), expect)


def test_citation_unreadable_head_rejected(checkout, monkeypatch):
    def broken_head(path):
        raise body.BodyError(f"cannot read HEAD of {path}: not a git repository")

    monkeypatch.setattr(body, "git_head", broken_head)
    assert_rejected(body.verify_citations(body_data(), {"repo": checkout}), "cannot read HEAD")


def test_citation_through_symlink_out_of_the_checkout_rejected(checkout, tmp_path):
    outside = tmp_path / "outside.py"
    outside.write_text("        wheel_base = 0.2032 # 8 inches\n", encoding="utf-8")
    (checkout / "src" / "link.py").symlink_to(outside)
    data = edit_fact(body_data(), WHEEL, source="repo:src/link.py:1")
    assert_rejected(body.verify_citations(data, {"repo": checkout}), "leaves the checkout")


def test_citation_non_utf8_file_rejected(checkout):
    (checkout / "src" / "latin1.py").write_bytes(b"wheel_base = 0.2032 # caf\xe9\n")
    data = edit_fact(body_data(), WHEEL, source="repo:src/latin1.py:1")
    assert_rejected(body.verify_citations(data, {"repo": checkout}), "cannot read")


def test_citation_checkout_problem_is_reported_once_per_source(checkout):
    problems = body.verify_citations(body_data(), {"repo": checkout / "absent"})
    print("REJECTED: " + " | ".join(problems))
    assert len(problems) == 1


# ---------------------------------------------------------------- verify_citations: acceptance


def test_citations_accept_exact_lines_multiline_contains_and_last_line_without_newline(checkout):
    assert body.verify_citations(body_data(), {"repo": checkout}) == []
    multiline = edit_fact(body_data(), TOPIC, contains="# 8 inches\n        self.topic = 'cmd_vel'")
    assert body.verify_citations(multiline, {"repo": checkout}) == []
    last_line = edit_fact(body_data(), WHEEL, source="repo:src/bridge.py:5", contains="depth = 10")
    assert body.verify_citations(last_line, {"repo": checkout}) == []


def test_citations_accept_a_seven_digit_recorded_commit(checkout):
    data = with_top(body_data(), sources=source_entry(commit=COMMIT[:7]))
    assert body.verify_citations(data, {"repo": checkout}) == []


def test_git_head_reads_this_repo_read_only():
    head = body.git_head(REPO)
    assert len(head) == 40 and set(head) <= set("0123456789abcdef")


def test_git_head_ignores_git_variables_from_the_environment(monkeypatch, tmp_path):
    expected = body.git_head(REPO)
    monkeypatch.setenv("GIT_DIR", str(tmp_path))
    assert body.git_head(REPO) == expected


@pytest.mark.parametrize("make", [lambda tmp: tmp, lambda tmp: tmp / "absent"], ids=["not_a_repo", "missing_dir"])
def test_git_head_refuses_a_directory_that_is_not_a_checkout(tmp_path, make):
    with pytest.raises(body.BodyError, match="cannot read HEAD"):
        body.git_head(make(tmp_path))


def test_default_source_roots(tmp_path, monkeypatch):
    # Phase A3: each robot's repos (fleet.laptop.yaml `repos`) are cloned into knowledge/cache/<robot_id>/<name>.
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    repos = [{"name": "lid-bot-ws", "url": "https://github.com/eshaqam23/lid-bot-ws", "commit": "a" * 40,
              "role": "car"},
             {"name": "sllidar_ros2", "url": "https://github.com/Slamtec/sllidar_ros2", "commit": "b" * 40,
              "role": "dependency"}]
    data = laptop_fleet(["lidar_01", "camera_01"])
    data["robots"][0]["repos"] = repos
    write_yaml(tmp_path / "fleet.laptop.yaml", data)
    cache = tmp_path / "knowledge" / "cache" / "lidar_01"
    assert body.default_source_roots(tmp_path, {"HIVE": "/opt/hive"}, "lidar_01") == {
        "lid-bot-ws": cache / "lid-bot-ws",
        "sllidar_ros2": cache / "sllidar_ros2",
        "hive": Path("/opt/hive"),
    }
    assert body.default_source_roots(tmp_path, {"HIVE": "/opt/hive"}, "camera_01") == {"hive": Path("/opt/hive")}
    home_hive = tmp_path / "home" / "hive_ws" / "src" / "hive"
    assert body.default_source_roots(tmp_path, {}, "lidar_01")["hive"] == home_hive
    assert body.default_source_roots(tmp_path, {"HIVE": ""}, "lidar_01")["hive"] == home_hive
    # A fleet file that cannot be read or does not validate names no repo checkout (lint reports the fleet itself).
    (tmp_path / "fleet.laptop.yaml").write_text("robots: [\n", encoding="utf-8")
    assert body.default_source_roots(tmp_path, {"HIVE": "/opt/hive"}, "lidar_01") == {"hive": Path("/opt/hive")}


# ---------------------------------------------------------------- lint (temp roots)


def laptop_fleet(ids):
    robots = [
        {"id": rid, "ip": "127.0.0.1", "domain_id": 91 + n, "rosbridge_port": 9091 + n, "emulated": True}
        for n, rid in enumerate(ids)
    ]
    return {"schema": "hive.fleet.v1", "profile": "laptop", "hive_domain_id": 77, "emulator_control_domain_id": 99,
            "robots": robots}


def good_files():
    return {"lidar_01.yaml": body_data(), "lidar_01.emulated.yaml": emulated_data()}


def make_root(tmp_path, files, fleet_ids=("lidar_01",)):
    root = tmp_path / "root"
    (root / "robots").mkdir(parents=True)
    for name, data in files.items():
        target = root / "robots" / name
        if isinstance(data, str):
            target.write_text(data, encoding="utf-8")
        else:
            write_yaml(target, data)
    if fleet_ids is not None:
        write_yaml(root / "fleet.laptop.yaml", laptop_fleet(fleet_ids))
    return root


NEEDS_EMULATED = with_top(body_data(), skills={"scan_route": {"requires": ["read", "lidar.rate_hz"]}})

LINT_REJECTED = [
    pytest.param(lambda: {**good_files(), "lidar_01.yaml": with_top(body_data(), extra=1)}, ("lidar_01",),
                 "FAIL  robots/lidar_01.yaml: unknown key 'extra' at top level", id="invalid_body"),
    pytest.param(lambda: {**good_files(), "lidar_01.yaml": "schema: hive.body.v1\nschema: hive.body.v1\n"},
                 ("lidar_01",), "FAIL  robots/lidar_01.yaml: invalid YAML in lidar_01.yaml: duplicate key 'schema'",
                 id="duplicate_key"),
    pytest.param(lambda: {**good_files(), "lidar_01.yaml": edit_fact(body_data(), WHEEL, contains="wheel_base = 1")},
                 ("lidar_01",), "does not occur in the cited lines", id="citation_fails"),
    pytest.param(lambda: {**good_files(), "lidar_01.measured.yaml": drop_field(measured_data(), LEFT, "source")},
                 ("lidar_01",), "FAIL  robots/lidar_01.measured.yaml: fact 'drive.left_gain'", id="invalid_measured"),
    pytest.param(lambda: {**good_files(), "lidar_01.emulated.yaml": with_fact(emulated_data(), WHEEL, emulated(0.3))},
                 ("lidar_01",), "FAIL  robots/lidar_01.emulated.yaml: fact 'drive.wheel_base_m'", id="shadowing"),
    pytest.param(lambda: {**good_files(),
                          "lidar_01.emulated.yaml": with_fact(emulated_data(), "drive.pwm_dead", emulated(70))},
                 ("lidar_01",), "FAIL  robots/lidar_01 (resolved): drive.pwm_dead (70) must be <= drive.pwm_start (60)",
                 id="insane_resolved"),
    pytest.param(lambda: {**good_files(), "tank_07.emulated.yaml": emulated_data("tank_07")}, ("lidar_01",),
                 "FAIL  robots/tank_07.emulated.yaml: overlay without body file robots/tank_07.yaml",
                 id="overlay_without_body"),
    pytest.param(lambda: {**good_files(), "camera_01.yaml": body_data("camera_01")}, ("lidar_01",),
                 "FAIL  robots/camera_01.yaml: robot 'camera_01' is not in fleet.laptop.yaml", id="body_not_in_fleet"),
    pytest.param(good_files, ("lidar_01", "camera_01"),
                 "FAIL  robots/camera_01.yaml: missing; fleet.laptop.yaml lists robot 'camera_01'",
                 id="fleet_robot_without_body"),
    pytest.param(lambda: {**good_files(), "lidar_01.backup.yaml": body_data()}, ("lidar_01",),
                 "FAIL  robots/lidar_01.backup.yaml: file name must be", id="unexpected_file_name"),
    pytest.param(lambda: {**good_files(), "lidar_01.self.yaml": self_data(facts={"lidar.topic": self_measured("/scan")})},
                 ("lidar_01",), "FAIL  robots/lidar_01.self.yaml: fact 'lidar.topic': not a physical response value",
                 id="b0_self_overlay_topic"),
    pytest.param(lambda: {**good_files(), "lidar_01.self.yaml": self_data(profile="lab")}, ("lidar_01",),
                 "FAIL  robots/lidar_01.self.yaml: profile must be one of", id="b0_self_overlay_profile"),
    pytest.param(good_files, None, "FAIL  fleet.laptop.yaml: cannot read", id="fleet_file_missing"),
    pytest.param(lambda: {**good_files(), "lidar_01.yaml": with_fact(body_data(), FLOOR, {"value": 0.15, "evidence":
                                                                                      {"class": "unknown"}})},
                 ("lidar_01",), "FAIL  robots/lidar_01.yaml: fact 'deadband.wheel_start_mps': value must be null for "
                 "evidence unknown", id="body_floor_value_with_evidence_unknown"),
    pytest.param(lambda: {**good_files(), "lidar_01.emulated.yaml": with_fact(emulated_data(), FLOOR, emulated(-0.15))},
                 ("lidar_01",), "FAIL  robots/lidar_01 (resolved): fact 'deadband.wheel_start_mps': value must be > 0, "
                 "got -0.15", id="emulated_floor_negative"),
    pytest.param(lambda: {**good_files(),
                          "lidar_01.yaml": with_top(body_data(), primitives=["read", "check_fresh", "nav_goal"])},
                 ("lidar_01",), "FAIL  robots/lidar_01 (resolved): primitive 'nav_goal' has no binding: it needs "
                 "nav_goal in agenticros.capabilities, localization.method slam", id="primitive_without_binding"),
    pytest.param(lambda: {"lidar_01.yaml": NEEDS_EMULATED,
                          "lidar_01.emulated.yaml": with_fact(emulated_data(), "lidar.rate_hz", emulated(7.2))},
                 ("lidar_01",), "FAIL  robots/lidar_01 (desktop): the desktop never takes an emulated value",
                 id="desktop_would_need_an_emulated_value"),
]


@pytest.mark.parametrize("files, fleet_ids, expect", LINT_REJECTED)
def test_lint_rejected(tmp_path, checkout, capsys, files, fleet_ids, expect):
    root = make_root(tmp_path, files(), fleet_ids)
    rc = body.main(["lint", "--root", str(root), "--source", f"repo={checkout}"], environ={})
    lines = capsys.readouterr().out.splitlines()
    print("\n".join(lines))
    assert rc == 1
    assert any(expect in line for line in lines), lines
    assert lines[-1].startswith("BODY LINT: FAIL (")
    assert lines[-1] == f"BODY LINT: FAIL ({sum(1 for line in lines if line.startswith('FAIL  '))} problems)"
    assert len(lines) == len(set(lines)), "a problem is reported once"


def test_cli_lint_missing_checkout_is_a_fail_not_a_skip(tmp_path):
    data = with_top(body_data(), sources={"lid-bot-ws": source_entry()["repo"]})
    data = edit_fact(data, WHEEL, source="lid-bot-ws:src/bridge.py:3")
    data = edit_fact(data, TOPIC, source="lid-bot-ws:src/bridge.py:3-4")
    root = make_root(tmp_path, {"lidar_01.yaml": data})
    # Phase A3: the default checkout of a robot's repo is knowledge/cache/<robot_id>/<name>, named by its fleet repos.
    fleet_data = laptop_fleet(["lidar_01"])
    fleet_data["robots"][0]["repos"] = [{"name": "lid-bot-ws", "url": "https://example.invalid/repo",
                                         "commit": COMMIT, "role": "car"}]
    write_yaml(root / "fleet.laptop.yaml", fleet_data)
    result = subprocess.run([sys.executable, str(BODY_PY), "lint", "--root", str(root)],
                            capture_output=True, text=True, timeout=60)
    print(result.stdout)
    assert result.returncode == 1
    assert "FAIL  robots/lidar_01.yaml: source 'lid-bot-ws': checkout not found" in result.stdout
    assert result.stdout.splitlines()[-1] == "BODY LINT: FAIL (1 problems)"


@pytest.mark.parametrize(
    "args", [[], ["lint", "--source", "no-equals-sign"], ["resolve"], ["lint", "--source", "=path"]],
    ids=["no_command", "source_without_equals", "resolve_without_id", "source_without_name"],
)
def test_cli_usage_errors_exit_2(args):
    result = subprocess.run([sys.executable, str(BODY_PY), *args], capture_output=True, text=True, timeout=60)
    assert result.returncode == 2, result.stderr
    assert result.stdout == ""


RESOLVE_REFUSED = [
    pytest.param(["resolve", "tank_07"], {"HIVE_FLEET": "laptop"}, "tank_07.yaml", id="unknown_robot"),
    pytest.param(["resolve", "lidar_01"], {}, "HIVE_FLEET", id="profile_unset"),
    pytest.param(["resolve", "lidar_01"], {"HIVE_FLEET": "prod"}, "prod", id="profile_invalid"),
    pytest.param(["resolve", "../robots/lidar_01"], {"HIVE_FLEET": "laptop"}, "robot id", id="path_like_id"),
]


@pytest.mark.parametrize("args, environ, expect", RESOLVE_REFUSED)
def test_cli_resolve_refused(tmp_path, capsys, args, environ, expect):
    root = make_root(tmp_path, good_files())
    assert body.main([*args, "--root", str(root)], environ=environ) == 1
    out = capsys.readouterr()
    print(f"REJECTED: {out.err.strip()}")
    assert out.out == ""
    assert expect in out.err


def test_cli_resolve_refuses_invalid_files(tmp_path, capsys):
    root = make_root(tmp_path, {"lidar_01.yaml": edit_fact(body_data(), PWM_START, value=60)})
    assert body.main(["resolve", "lidar_01", "--root", str(root)], environ={"HIVE_FLEET": "desktop"}) == 1
    out = capsys.readouterr()
    assert out.out == ""
    assert "value must be null" in out.err


# ---------------------------------------------------------------- lint / resolve CLI: acceptance


def test_lint_accepts_a_valid_temp_root(tmp_path, checkout, capsys):
    files = {**good_files(), "lidar_01.measured.yaml": measured_data(), "camera_01.yaml": body_data("camera_01")}
    root = make_root(tmp_path, files, fleet_ids=("lidar_01", "camera_01"))
    assert body.main(["lint", "--root", str(root), "--source", f"repo={checkout}"], environ={}) == 0
    assert capsys.readouterr().out.splitlines() == ["BODY LINT: OK"]


def test_b0_lint_and_resolve_take_a_valid_self_overlay(tmp_path, checkout, capsys):
    """B0: robots/<id>.self.yaml (calibration code's overlay) is a known file kind: validated, loaded, applied on its
    own profile only, where its self_measured values win."""
    assert body._classify("lidar_01.self.yaml") == ("lidar_01", "self")
    assert body._classify("lidar_01.selfie.yaml") is None
    root = make_root(tmp_path, {**good_files(), "lidar_01.self.yaml": self_data()})
    assert body.main(["lint", "--root", str(root), "--source", f"repo={checkout}"], environ={}) == 0
    assert capsys.readouterr().out.splitlines() == ["BODY LINT: OK"]
    assert body.load_self(root / "robots", "lidar_01")["profile"] == "laptop"
    assert body.load_self(make_root(tmp_path / "none", good_files()) / "robots", "lidar_01") is None
    laptop = body.resolve(root / "robots", "lidar_01", "laptop")
    assert (laptop[FLOOR]["value"], laptop[FLOOR]["evidence"]) == (0.12, "self_measured")
    assert body.resolve(root / "robots", "lidar_01", "desktop")[FLOOR]["evidence"] == "unknown"


def test_cli_resolve_prints_the_facts_of_the_active_profile(tmp_path, capsys):
    root = make_root(tmp_path, good_files())
    assert body.main(["resolve", "lidar_01", "--root", str(root)], environ={"HIVE_FLEET": "desktop"}) == 0
    assert json.loads(capsys.readouterr().out)[PWM_START]["evidence"] == "unknown"
    assert body.main(["resolve", "lidar_01", "--root", str(root)], environ={"HIVE_FLEET": "laptop"}) == 0
    assert json.loads(capsys.readouterr().out)[PWM_START] == {"value": 60, "evidence": "emulated", "source": None,
                                                             "note": "ASSUMED: test value"}
    args = ["resolve", "lidar_01", "--root", str(root), "--for-emulator"]
    assert body.main(args, environ={"HIVE_FLEET": "desktop"}) == 0
    assert json.loads(capsys.readouterr().out)[PWM_START]["value"] == 60


def test_cli_resolve_reads_the_profile_from_dotenv(tmp_path):
    root = make_root(tmp_path, good_files())
    (root / ".env").write_text("HIVE_FLEET=laptop\n", encoding="utf-8")
    env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": os.environ.get("HOME", "/tmp"), "LANG": "C.UTF-8"}
    result = subprocess.run([sys.executable, str(BODY_PY), "resolve", "lidar_01", "--root", str(root)],
                            env=env, capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)[PWM_START]["value"] == 60


# ---------------------------------------------------------------- deadband facts: emulator config and car params


def copied_root(tmp_path):
    """A copy of the laptop files that emulator_config and car_params read, with no deadband value anywhere: the
    overlays lose their deadband facts (a commissioning run may have written them); the body files keep their
    unknown ones (hive.body.v1 lists every fact of the drive's deadband group)."""
    root = tmp_path / "copied"
    shutil.copytree(REAL_ROBOTS, root / "robots")
    shutil.copytree(REPO / "arena", root / "arena")
    shutil.copy(REPO / "fleet.laptop.yaml", root / "fleet.laptop.yaml")
    for path in (root / "robots").glob("*.emulated.yaml"):
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        write_yaml(path, {**data, "facts": {k: v for k, v in data["facts"].items() if k not in DEADBAND}})
    return root


def edit_overlay(root, robot_id, change):
    path = root / "robots" / f"{robot_id}.emulated.yaml"
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    write_yaml(path, {**data, "facts": change(data["facts"])})


def test_emulator_config_completeness_check_refuses_an_unknown_drive_fact(tmp_path):
    """Positive control: the check that leaves the deadband facts alone is active for drive.* keys."""
    root = copied_root(tmp_path)
    edit_overlay(root, "lidar_01", lambda facts: {k: v for k, v in facts.items() if k != PWM_START})
    with pytest.raises(emulator_config.ConfigError, match=r"lidar_01: drive\.pwm_start has no value") as info:
        emulator_config.build(root)
    print(f"REJECTED: {info.value}")
    assert "deadband" not in str(info.value)


def test_resolve_for_emulator_still_validates_the_deadband_facts(tmp_path):
    root = copied_root(tmp_path)
    edit_overlay(root, "lidar_01", lambda facts: {**facts, FLOOR: emulated(-0.15)})
    with pytest.raises(body.BodyError, match=r"'deadband\.wheel_start_mps': value must be > 0, got -0\.15"):
        body.resolve(root / "robots", "lidar_01", "laptop", for_emulator=True)
    with pytest.raises(emulator_config.ConfigError, match=r"value must be > 0, got -0\.15"):
        emulator_config.build(root)


def test_emulator_config_builds_with_the_deadband_facts_unknown_and_is_never_handed_them(tmp_path):
    root = copied_root(tmp_path)
    assert all(body.resolve(root / "robots", rid, "laptop")[FLOOR]["evidence"] == "unknown" for rid in ROBOT_IDS)
    config = emulator_config.build(root)
    assert [car["id"] for car in config["cars"]] == list(ROBOT_IDS)
    assert all(not set(DEADBAND) & set(car["facts"]) for car in config["cars"])


def test_emulator_config_does_not_ask_for_the_deadband_frames_or_places_facts(tmp_path):
    config = emulator_config.build(copied_root(tmp_path))
    for car in config["cars"]:
        assert not any(key.split(".", 1)[0] in ("deadband", "frames", "places") for key in car["facts"])


def test_emulator_config_leaves_out_a_commissioned_floor(tmp_path):
    root = copied_root(tmp_path)
    edit_overlay(root, "lidar_01", lambda facts: {**facts, FLOOR: emulated(0.15)})
    assert body.resolve(root / "robots", "lidar_01", "laptop")[FLOOR]["value"] == 0.15
    assert FLOOR not in body.resolve(root / "robots", "lidar_01", "laptop", for_emulator=True)
    lidar = next(car for car in emulator_config.build(root)["cars"] if car["id"] == "lidar_01")
    assert not set(DEADBAND) & set(lidar["facts"])


def test_the_emulator_package_never_names_a_deadband_fact():
    sources = sorted((REPO / "hive_car_emulator" / "hive_car_emulator").glob("*.py"))
    assert sources
    assert [path.name for path in sources if "deadband." in path.read_text(encoding="utf-8")] == []


def test_car_params_finds_the_floor_fact_unknown_then_reads_its_value(tmp_path):
    root = copied_root(tmp_path)
    for robot_id in ROBOT_IDS:
        assert body.resolve(root / "robots", robot_id, "laptop")[FLOOR]["evidence"] == "unknown"
        assert car_params.resolve(root, robot_id, "laptop")["wheel_start_mps"] == {"value": None, "evidence": "unknown"}
    edit_overlay(root, "lidar_01", lambda facts: {**facts, FLOOR: emulated(0.15)})
    assert car_params.resolve(root, "lidar_01", "laptop")["wheel_start_mps"] == {"value": 0.15, "evidence": "emulated"}


# ---------------------------------------------------------------- the real robots/ files (after the rejections)

DRIVE_BODY_UNKNOWN = (
    "drive.pwm_start", "drive.pwm_dead", "drive.top_speed_mps", "drive.left_gain", "drive.right_gain",
    "drive.motor_time_constant_s", "body.color_rgb",
)
# B3 2026-12-04: the footprints inferred from the user's final-design URDFs (hive_description/urdf/)
URDF_BODY = {
    "camera_01": {"body.length_m": ("inferred", 0.2104), "body.width_m": ("inferred", 0.167),
                  "body.height_m": ("inferred", 0.0855)},
    "lidar_01": {"body.length_m": ("inferred", 0.2635), "body.width_m": ("inferred", 0.167),
                 "body.height_m": ("inferred", 0.0955)},
    "gripper_01": {"body.length_m": ("inferred", 0.2785), "body.width_m": ("inferred", 0.167),
                   "body.height_m": ("inferred", 0.0855)},
}
TWIST = {"drive.cmd_topic": "/cmd_vel", "drive.cmd_type": "geometry_msgs/msg/Twist"}
# B1: read in each car's own repo (cam-bot-ws, gripper-bot-ws), the same bridge as lid-bot-ws's
CAR_BRIDGE_DECLARED = {
    **TWIST, "drive.bridge_node": "motor_commands", "drive.cmd_qos_depth": 10, "drive.wheel_base_m": 0.2032,
    "drive.pwm_full_scale_mps": 0.5, "drive.pwm_max": 255,
}
DEPTH_UNKNOWN = tuple(k for k in body.FACT_TYPES if k.startswith("depth."))  # B1: observed on the desktop only
NEW_GROUPS_UNKNOWN = ("frames.base", "places.parked_at")  # hive.body.v1: unknown in every body file (but lidar_01's
NAV_ROBOTS = ("lidar_01",)  # frames.base, A6; gripper_01's, A10) | A6: localization slam and the nav capabilities
TRACKED_ROBOTS = {"gripper_01": "lidar_01"}  # A10: localization tracked, observer; nav_goal and path_check

# TASK_config.md section 4: robot -> {key: (evidence, value)} for every fact of the body file.
SPEC_BODY = {
    "lidar_01": {
        **{k: ("declared", v) for k, v in {
            **TWIST, "drive.bridge_node": "motor_commands", "drive.cmd_qos_depth": 10,
            "drive.debug_topics": ["/ros_data", "/esp_data"], "drive.wheel_base_m": 0.2032,
            "drive.pwm_full_scale_mps": 0.5, "drive.pwm_max": 255,
            "lidar.topic": "/scan", "lidar.type": "sensor_msgs/msg/LaserScan", "lidar.qos_depth": 10,
            "lidar.node": "sllidar_node", "lidar.frame_id": "laser", "lidar.services": ["/start_motor", "/stop_motor"],
        }.items()},
        **{k: ("inferred", v) for k, v in {
            # A3: both rest on a code fact that is itself inferred (an absence / a branch), not on a literal
            "drive.holds_last_command": True, "lidar.invalid_is_inf": True,
            "lidar.beams": 360, "lidar.angle_min_rad": -math.pi, "lidar.angle_max_rad": math.pi,
            "lidar.range_max_m": 12.0, "lidar.range_min_m": 0.15, "lidar.intensity_valid": 47.0,
            # A6: a frame of ours (the agent machine's nav stack publishes it), not of the car
            "frames.base": "base_footprint",
        }.items()},
        **{k: ("unknown", None) for k in DRIVE_BODY_UNKNOWN + DEADBAND + RESPONSE + ("places.parked_at",) + (
            "lidar.rate_hz", "lidar.sample_rate_hz", "lidar.min_detect_m", "lidar.noise_sigma_m", "lidar.dropout_prob",
            "lidar.mount_x_m", "lidar.mount_y_m", "lidar.mount_yaw_rad",
        )},
    },
    "camera_01": {
        **{k: ("declared", v) for k, v in {
            **CAR_BRIDGE_DECLARED, "camera.topic": "/camera/camera/color/image_raw",
            "camera.type": "sensor_msgs/msg/Image"}.items()},
        "drive.holds_last_command": ("inferred", True),
        **{k: ("unknown", None) for k in ("drive.debug_topics",) + DRIVE_BODY_UNKNOWN + DEADBAND + RESPONSE
           + NEW_GROUPS_UNKNOWN + (
            "camera.node", "camera.frame_id", "camera.qos_depth", "camera.width", "camera.height", "camera.encoding",
            "camera.rate_hz", "camera.hfov_deg", "camera.mount_x_m", "camera.mount_z_m", "camera.pitch_down_deg",
            "camera.roll_deg", "camera.noise_sigma",
        ) + DEPTH_UNKNOWN},
    },
    "gripper_01": {
        **{k: ("declared", v) for k, v in {
            **CAR_BRIDGE_DECLARED, "gripper.topic": "/gripper_open", "gripper.type": "std_msgs/msg/Bool",
            "gripper.open_value": True, "gripper.position_topic": "/gripper/position",
            "gripper.position_type": "std_msgs/msg/Float32", "gripper.qos_depth": 10}.items()},
        "drive.holds_last_command": ("inferred", True),
        "frames.base": ("inferred", "base_footprint"),  # A10: a frame of ours (the peer localizer publishes it)
        **{k: ("unknown", None) for k in ("drive.debug_topics",) + DRIVE_BODY_UNKNOWN + DEADBAND + RESPONSE
           + ("places.parked_at",) + (
            "gripper.node", "gripper.starts_open", "gripper.actuation_s", "gripper.jaw_x_min_m",
            "gripper.jaw_x_max_m", "gripper.jaw_half_width_m",
        )},
    },
}

# The phase text (A2): what each body offers and its skills' requirements. A4: the camera skills run check_fresh
# first. rate_hz (the freshness bound) is not a requirement: on the desktop only the emulated overlay knows it, and
# a desktop body needing an emulated value does not load; the skill precheck rejects not_ready while it is unknown.
SPEC_BODY = {rid: {**spec, **URDF_BODY.get(rid, {})} for rid, spec in SPEC_BODY.items()}

SPEC_GROUPS = {
    "camera_01": (["camera", "depth"], ["drive"],
                  ["read", "check_fresh", "snapshot", "timed_move", "stop", "wait", "behavior"],  # B3: + behavior
                  {"capture_image": ["check_fresh", "snapshot", "camera.topic", "camera.type"],
                   "inspect_area": ["check_fresh", "snapshot", "camera.topic", "camera.type"],
                   # A13: the camera car turns and drives on a fresh sighting of its target
                   "search_object": ["read", "check_fresh", "snapshot", "timed_move", "stop", "wait",
                                     "camera.topic", "camera.type"],
                   "approach_object": ["read", "check_fresh", "snapshot", "timed_move", "stop", "wait",
                                       "camera.topic", "camera.type"]}),
    # A6: the nav primitives; navigate_to does not list the footprint or the mount (only the emulated overlay knows
    # them on the laptop): scripts/nav_params.py refuses to start the nav stack while one is unknown
    "lidar_01": (["lidar"], ["drive"],
                 ["read", "check_fresh", "timed_move", "stop", "wait", "nav_goal", "path_check", "save_map"],
                 {"scan_route": ["read", "check_fresh", "lidar.topic", "lidar.type"],
                  "navigate_to": ["check_fresh", "read", "nav_goal", "path_check", "stop", "frames.base"],
                  "map_area": ["check_fresh", "read", "nav_goal", "path_check", "save_map", "timed_move", "stop",
                               "frames.base", "lidar.range_max_m"]}),
    # A10: tracked by lidar_01: nav_goal and path_check (no save_map); navigate_to starts with a confirm_track
    # timed_move; the footprint is not a requires (the localizer and nav_params refuse while it is unknown)
    "gripper_01": ([], ["drive", "gripper"],
                   ["read", "check_fresh", "timed_move", "stop", "gripper_set", "wait", "nav_goal", "path_check"],
                   {"pick_object": ["gripper_set", "timed_move", "gripper.topic", "gripper.type", "gripper.open_value"],
                    "place_object": ["gripper_set", "gripper.topic", "gripper.type", "gripper.open_value"],
                    "navigate_to": ["check_fresh", "read", "nav_goal", "path_check", "timed_move", "stop",
                                    "frames.base"]}),
}


def drive_overlay(pwm_start, pwm_dead, top, left, right, tau, rgb):
    # B3: no footprint here any more: the body files carry the URDFs' (an overlay may only fill an unknown fact)
    return {
        "drive.pwm_start": pwm_start, "drive.pwm_dead": pwm_dead, "drive.top_speed_mps": top, "drive.left_gain": left,
        "drive.right_gain": right, "drive.motor_time_constant_s": tau, "body.color_rgb": rgb,
    }


# TASK_config.md section 4, "Emulated overlays": robot -> {key: value}.
SPEC_EMULATED = {
    "camera_01": {
        **drive_overlay(62, 38, 0.46, 0.97, 1.0, 0.15, [60, 60, 65]), "drive.debug_topics": [],
        "camera.node": "camera_node", "camera.frame_id": "camera", "camera.qos_depth": 10, "camera.width": 640,
        "camera.height": 480, "camera.encoding": "rgb8", "camera.rate_hz": 5.0, "camera.hfov_deg": 69.0,
        "camera.mount_x_m": 0.10, "camera.mount_z_m": 0.12, "camera.pitch_down_deg": 12.0, "camera.roll_deg": 0.0,
        "camera.noise_sigma": 2.0,
        # B2: the render's own depth buffer, registered to the colour image by construction
        "depth.topic": "/camera/camera/depth/image_rect_raw", "depth.type": "sensor_msgs/msg/Image",
        "depth.node": "camera_node", "depth.frame_id": "camera", "depth.qos_depth": 10, "depth.width": 640,
        "depth.height": 480, "depth.encoding": "16UC1", "depth.rate_hz": 5.0, "depth.hfov_deg": 69.0,
        "depth.info_topic": "/camera/camera/depth/camera_info",
        "depth.registered_topic": "/camera/camera/depth/image_rect_raw",
        "depth.registered_info_topic": "/camera/camera/depth/camera_info",
    },
    "lidar_01": {
        **drive_overlay(60, 40, 0.45, 1.0, 0.98, 0.15, [50, 55, 90]),
        "lidar.rate_hz": 7.2, "lidar.sample_rate_hz": 2000.0, "lidar.min_detect_m": 0.15, "lidar.noise_sigma_m": 0.015,
        "lidar.dropout_prob": 0.01, "lidar.mount_x_m": 0.0, "lidar.mount_y_m": 0.0, "lidar.mount_yaw_rad": math.pi,
    },
    "gripper_01": {
        **drive_overlay(58, 36, 0.44, 1.0, 0.97, 0.18, [90, 50, 50]), "drive.debug_topics": [],
        "gripper.node": "gripper_node", "gripper.starts_open": True,  # B1: gripper.qos_depth is declared
        "gripper.actuation_s": 0.4, "gripper.jaw_x_min_m": 0.13, "gripper.jaw_x_max_m": 0.21,
        "gripper.jaw_half_width_m": 0.045,
    },
}
# The phase text (A2): where each emulated car starts, a Hive location id (arena/arena.laptop.yaml start_poses).
PARKED_AT = {"camera_01": "camera_post", "lidar_01": "lidar_post", "gripper_01": "dropoff_zone"}

# Phase A1 deadband commissioning (scripts/measure_deadband.py, answers from emulator truth): the block at the end of
# every emulated overlay. The same on every emulated car, and what the emulator's motor model gives for the sweep.
COMMISSIONED = {"deadband.v_start_mps": 0.15, "deadband.w_start_radps": 1.2, "deadband.wheel_start_mps": 0.15}

SPEC_SOURCES = {"lidar_01": {"lid-bot-ws", "sllidar_ros2"}, "camera_01": {"hive", "cam-bot-ws"},
                "gripper_01": {"hive", "gripper-bot-ws"}}


def require_checkouts(robot_ids=ROBOT_IDS):
    missing = [f"{name} ({path})" for rid in robot_ids
               for name, path in body.default_source_roots(REPO, os.environ, rid).items() if not Path(path).is_dir()]
    if missing:
        pytest.skip("source checkouts absent (they are not in git): " + ", ".join(missing))


@pytest.mark.parametrize("robot_id", ROBOT_IDS)
def test_real_body_and_overlay_validate(robot_id):
    assert body.validate_body(body.load_body(REAL_ROBOTS, robot_id), robot_id) == []
    assert body.validate_emulated(body.load_emulated(REAL_ROBOTS, robot_id), robot_id) == []
    # B1: what the real car showed on its graph (class observed, desktop only)
    measured = body.load_measured(REAL_ROBOTS, robot_id)
    assert body.validate_measured(measured, robot_id) == []
    assert {f["evidence"]["class"] for f in measured["facts"].values()} == {"observed"}
    assert all(f["evidence"]["source"].startswith(f"knowledge/observed/{robot_id}.json")
               or f["evidence"]["source"].startswith(f"{robot_id} /") for f in measured["facts"].values())


@pytest.mark.parametrize("robot_id", ROBOT_IDS)
def test_real_body_file_has_exactly_the_specified_evidence_and_values(robot_id):
    facts = body.file_facts(body.load_body(REAL_ROBOTS, robot_id))
    assert {k: (f["evidence"]["class"], f["value"]) for k, f in facts.items()} == SPEC_BODY[robot_id]


@pytest.mark.parametrize("robot_id", ROBOT_IDS)
def test_real_body_file_has_the_specified_groups(robot_id):
    data = body.load_body(REAL_ROBOTS, robot_id)
    sensors, actuators, primitives, skills = SPEC_GROUPS[robot_id]
    assert [s["id"] for s in data["sensors"]] == sensors and [a["id"] for a in data["actuators"]] == actuators
    assert data["primitives"] == primitives
    assert {name: skill["requires"] for name, skill in data["skills"].items()} == skills
    nav, tracked = robot_id in NAV_ROBOTS, robot_id in TRACKED_ROBOTS
    assert data["morphology"] == "wheeled_ground"
    assert data["localization"]["method"] == ("slam" if nav else "tracked" if tracked else "none")
    assert data["localization"].get("observer") == TRACKED_ROBOTS.get(robot_id)
    assert data["identity"]["robot_id"] == robot_id
    assert data["agenticros"] == {"kind": "rover", "capabilities": sorted(
        ["gripper_set", "list_topics", "subscribe_once", "take_snapshot", "timed_move"]
        + (["nav_goal", "path_check", "save_map"] if nav else ["nav_goal", "path_check"] if tracked else [])
        + (["behavior"] if "behavior" in data["primitives"] else []))}
    assert {k: v for k, v in data["safety"].items() if k != "note"} == {"v_max_mps": 0.30, "w_max_radps": 2.5}
    assert "policy of ours" in data["safety"]["note"] and "not a car property" in data["safety"]["note"]


@pytest.mark.parametrize("robot_id", ROBOT_IDS)
def test_real_emulated_overlay_has_exactly_the_specified_values(robot_id):
    facts = body.load_emulated(REAL_ROBOTS, robot_id)["facts"]
    assert {k: f["value"] for k, f in facts.items()} == {**SPEC_EMULATED[robot_id], **COMMISSIONED,
                                                         "places.parked_at": PARKED_AT[robot_id]}
    notes = {k: f["evidence"]["note"] for k, f in facts.items()}
    assert all(note.startswith("ASSUMED") and len(note) > len("ASSUMED: ") for note in notes.values())
    assert all("scripts/measure_deadband.py" in notes[key] for key in COMMISSIONED)
    assert notes["places.parked_at"] == (f"ASSUMED: the emulator starts the car at arena/arena.laptop.yaml "
                                         f"start_poses.{robot_id}, inside zone {PARKED_AT[robot_id]}")


@pytest.mark.parametrize("robot_id", ROBOT_IDS)
def test_real_body_sources_are_the_specified_checkouts(robot_id):
    sources = body.load_body(REAL_ROBOTS, robot_id)["sources"]
    assert set(sources) == SPEC_SOURCES[robot_id]
    expected = {"lid-bot-ws": "87ba556ebeef13a058d1f2f0b5998de6a105ece0",
                "sllidar_ros2": "34300099fadfc772965962dec837bf436706188f",
                "hive": "b46e3252734c9b892b7fb4a040e640fbb18435e2",  # A9: Hive feature/agent-integration
                "cam-bot-ws": "cd2c969fdcf5681ac9a054eee7369573d340f2c6",  # B1: the fleet pins
                "gripper-bot-ws": "e40d9d0c0740d3399efe3558bf38aa9ab7d83354"}
    assert all(sources[name]["commit"].startswith(expected[name]) for name in sources)


def test_real_notes_record_the_open_conflicts():
    lidar = body.load_body(REAL_ROBOTS, "lidar_01")
    assert "upstream HEAD on 2026-11-14; the commit checked out on the car is unknown" in (
        lidar["sources"]["sllidar_ros2"]["note"])
    assert "CONFLICT" in body.file_facts(lidar)["lidar.range_min_m"]["evidence"]["note"]
    assert "start_rc.launch.py:38" in json.dumps(lidar)
    gripper = body.file_facts(body.load_body(REAL_ROBOTS, "gripper_01"))
    # A9: at Hive b46e325 the preset and the backend agree on /gripper_open; the note keeps ec1df83's /gripper_command
    assert "/gripper_command" in gripper["gripper.topic"]["evidence"]["note"]
    assert "robot_link.py:95-102" in gripper["gripper.topic"]["evidence"]["note"]
    position = gripper["gripper.position_topic"]["evidence"]["note"]
    assert "units, range and the car's response are unknown" in position and "Phase D0" in position
    assert "no agent skill or primitive uses it" in position
    camera = body.file_facts(body.load_body(REAL_ROBOTS, "camera_01"))["camera.topic"]["evidence"]
    assert camera["source"] == "hive:src/fleet/presets.jsx:28"
    assert "ec1df83" in camera["note"] and "/camera/raw" in camera["note"] and "B1 observed" in camera["note"]


def test_real_body_files_match_the_laptop_fleet_ids():
    robots = fleet.load_fleet(REPO / "fleet.laptop.yaml")["robots"]
    ids = {robot["id"] for robot in robots}
    emulated = {robot["id"] for robot in robots if robot["emulated"]}  # a sim robot has no emulator overlay
    assert emulated and emulated != ids
    assert {p.name for p in REAL_ROBOTS.glob("*.yaml")} - {f"{rid}.self.yaml" for rid in ids} == (
        {f"{rid}.yaml" for rid in ids} | {f"{rid}.emulated.yaml" for rid in emulated}
        | {f"{rid}.measured.yaml" for rid in emulated})  # B1: the real cars' observed facts


@pytest.mark.parametrize("robot_id", ROBOT_IDS)
def test_real_desktop_deadband_facts_are_unknown(robot_id):
    facts = body.resolve(REAL_ROBOTS, robot_id, "desktop")
    assert all(facts[key] == {"value": None, "evidence": "unknown", "source": None, "note": None} for key in DEADBAND)
    assert facts["places.parked_at"]["value"] is None


def test_real_observed_facts_apply_on_the_desktop_only():
    """B1: the depth stream and the car's own range_min are the real car's. B2: the laptop's depth is the emulator's
    (emulated evidence, registered by construction), never the desktop's observed values."""
    desktop, laptop = (body.resolve(REAL_ROBOTS, "camera_01", p) for p in ("desktop", "laptop"))
    assert desktop["depth.topic"]["value"] == "/camera/camera/depth/image_rect_raw"
    assert desktop["depth.topic"]["evidence"] == desktop["camera.hfov_deg"]["evidence"] == "observed"
    assert desktop["depth.registered_topic"]["value"] == "/camera/camera/aligned_depth_to_color/image_raw"
    assert desktop["depth.registered_info_topic"]["evidence"] == "observed"
    assert desktop["camera.width"]["value"] == 424 and laptop["camera.width"]["value"] == 640
    assert all(laptop[key]["evidence"] == "emulated" for key in DEPTH_UNKNOWN)
    assert laptop["depth.registered_topic"]["value"] == laptop["depth.topic"]["value"]
    lidar_desktop, lidar_laptop = (body.resolve(REAL_ROBOTS, "lidar_01", p) for p in ("desktop", "laptop"))
    assert lidar_desktop["lidar.range_min_m"]["value"] == 0.05 and lidar_laptop["lidar.range_min_m"]["value"] == 0.15
    gripper = body.resolve(REAL_ROBOTS, "gripper_01", "desktop")
    assert gripper["gripper.node"]["value"] == "/motor_commands"
    assert gripper["drive.debug_topics"]["value"] == ["/ros_data", "/esp_data"]


def test_real_resolve_desktop_keeps_unknowns_and_laptop_fills_them():
    desktop = body.resolve(REAL_ROBOTS, "lidar_01", "desktop")
    laptop = body.resolve(REAL_ROBOTS, "lidar_01", "laptop")
    assert desktop[PWM_START] == {"value": None, "evidence": "unknown", "source": None, "note": None}
    assert laptop[PWM_START]["value"] == 60 and laptop[PWM_START]["evidence"] == "emulated"
    assert laptop["places.parked_at"]["value"] == "lidar_post"
    for facts in (desktop, laptop):
        assert facts[WHEEL]["value"] == 0.2032
        assert facts[WHEEL]["evidence"] == "declared"
        assert facts[WHEEL]["source"] == "lid-bot-ws:src/esp_bridge/esp_bridge/motor_commands.py:32"


@pytest.mark.parametrize("robot_id", ROBOT_IDS)
def test_real_citations_verify_against_the_checkouts(robot_id):
    require_checkouts([robot_id])
    roots = body.default_source_roots(REPO, os.environ, robot_id)
    assert body.verify_citations(body.load_body(REAL_ROBOTS, robot_id), roots) == []


def test_real_cli_lint_ok():
    require_checkouts()
    env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": os.environ.get("HOME", "/tmp"), "LANG": "C.UTF-8"}
    if os.environ.get("HIVE"):
        env["HIVE"] = os.environ["HIVE"]
    result = subprocess.run([sys.executable, str(BODY_PY), "lint"], env=env, capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.splitlines() == ["BODY LINT: OK"]
