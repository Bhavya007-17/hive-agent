"""Tests for hive_agent.body.schema: the strict hive.body.v1 file format and its overlays.

Falsification first: every rule has a deliberately bad file that must be REJECTED, built in memory from the
valid builders in body_builders.py (one mutation each); the builders themselves are accepted only after the
rejections. The registry tests pin the fact keys, their order and their types against literal lists.
"""
import math

import pytest

from body_builders import (
    ALL_KEYS, CAPABILITIES, ROBOT, body, camera, declared, depth, drive, drop_field, edit_fact, emulated, gripper,
    inferred,
    lidar, measured, observed, overlay, policy, self_measured, self_overlay, unknown, with_fact, with_in, with_top,
    without_fact, without_top,
)
from hive_agent.body import schema


def with_gripper():
    """The builder body with a gripper beside its drive (valid: test_gripper_position_facts_load)."""
    return with_top(body(), actuators=[drive(), gripper()])


def problems_of(data, kind="body", robot_id=ROBOT):
    model, problems = schema.validate_file(data, kind, robot_id)
    assert (model is None) == bool(problems), "a model must come back exactly when there are no problems"
    return problems


def assert_rejected(problems, expect):
    print("REJECTED: " + " | ".join(problems))
    assert problems, "bad file was ACCEPTED"
    assert any(expect in p for p in problems), f"no problem mentions {expect!r}: {problems}"


WHEEL = "drive.wheel_base_m"  # declared in body()
TOPIC = "drive.cmd_topic"  # declared, with a note
QOS = "drive.cmd_qos_depth"  # inferred
PWM_START = "drive.pwm_start"  # unknown
TOP_KEYS = ("schema", "sources", "identity", "morphology", "body", "sensors", "actuators", "primitives", "skills",
            "localization", "frames", "safety", "places", "agenticros")


# ---------------------------------------------------------------- the top level and its groups: rejections

TOP_REJECTED = [
    pytest.param(lambda: with_top(body(), extra=1), "unknown key 'extra' at top level", id="unknown_top_key"),
    pytest.param(lambda: with_top(body(), robot_id=ROBOT), "unknown key 'robot_id' at top level",
                 id="flat_format_robot_id"),
    pytest.param(lambda: with_top(body(), facts={}), "unknown key 'facts' at top level", id="flat_format_facts"),
    pytest.param(lambda: with_top(body(), schema="hive.body.v2"), "schema must be 'hive.body.v1'", id="wrong_schema"),
    pytest.param(lambda: with_top(body(), schema="hive.body-emulated.v1"), "schema must be", id="overlay_schema"),
    pytest.param(lambda: ["schema", "sources"], "top level must be a mapping, got list", id="top_level_list"),
    pytest.param(lambda: None, "top level must be a mapping, got null", id="empty_file"),
    # identity
    pytest.param(lambda: with_in(body(), "identity", robot_id="rover_b"), "robot_id must equal the file name stem",
                 id="robot_id_not_stem"),
    pytest.param(lambda: with_in(body(), "identity", robot_id=None), "robot_id must equal", id="robot_id_null"),
    pytest.param(lambda: with_in(body(), "identity", name=" "), "identity.name must be a non-empty string",
                 id="name_blank"),
    pytest.param(lambda: with_in(body(), "identity", serial="x"), "identity: unknown key 'serial'",
                 id="identity_unknown_key"),
    # morphology
    pytest.param(lambda: with_top(body(), morphology="legged"), "morphology must be", id="morphology_invented"),
    pytest.param(lambda: with_top(body(), actuators=[], primitives=["read", "wait"], skills={}),
                 "morphology wheeled_ground needs a drive actuator", id="wheeled_without_drive"),
    # body group
    pytest.param(lambda: without_fact(body(), "body.color_rgb"), "fact 'body.color_rgb': missing", id="body_fact_missing"),
    pytest.param(lambda: with_fact(body(), "body.mass_kg", unknown()), "fact 'body.mass_kg': not a registered fact key",
                 id="body_fact_unregistered"),
    pytest.param(lambda: with_top(body(), body=[]), "body must be a mapping, got list", id="body_group_list"),
    # sensors
    pytest.param(lambda: with_top(body(), sensors={}), "sensors must be a list, got dict", id="sensors_mapping"),
    pytest.param(lambda: with_top(body(), sensors=[{**camera(), "id": "odom", "kind": "odom"}]),
                 "kind 'odom' is not one of", id="sensor_kind_invented"),
    pytest.param(lambda: with_top(body(), sensors=[{k: v for k, v in camera().items() if k != "kind"}]),
                 "missing key 'kind'", id="sensor_without_kind"),
    pytest.param(lambda: with_top(body(), sensors=[{**camera(), "id": "front"}]), "sensors[0].id must be 'camera'",
                 id="sensor_id_not_kind"),
    pytest.param(lambda: with_top(body(), sensors=[camera(), camera()]), "sensor kind camera is listed twice",
                 id="sensor_twice"),
    pytest.param(lambda: without_fact(body(), "camera.hfov_deg"), "fact 'camera.hfov_deg': missing",
                 id="sensor_fact_missing"),
    # A9: a gripper names its position interface or says it is unknown; a missing key is not an unknown
    pytest.param(lambda: without_fact(with_gripper(), "gripper.position_topic"),
                 "fact 'gripper.position_topic': missing", id="gripper_position_topic_missing"),
    pytest.param(lambda: without_fact(with_gripper(), "gripper.position_type"),
                 "fact 'gripper.position_type': missing", id="gripper_position_type_missing"),
    pytest.param(lambda: with_fact(body(), "camera.zoom", unknown()), "fact 'camera.zoom': not a registered fact key",
                 id="sensor_fact_unregistered"),
    pytest.param(lambda: with_top(body(), sensors=["camera"]), "sensors[0] must be a mapping", id="sensor_string"),
    # actuators
    pytest.param(lambda: with_top(body(), actuators=[{**drive(), "id": "wheels"}]), "actuators[0].id must be 'drive'",
                 id="drive_id"),
    pytest.param(lambda: with_top(body(), actuators=[drive(), drive()]), "actuator kind differential_drive is listed twice",
                 id="drive_twice"),
    pytest.param(lambda: with_top(body(), actuators=[{**drive(), "kind": "ackermann"}]), "kind 'ackermann' is not one of",
                 id="actuator_kind_invented"),
    pytest.param(lambda: with_top(body(), actuators=[{k: v for k, v in drive().items() if k != "deadband"}]),
                 "actuators[0]: missing key 'deadband'", id="drive_without_deadband"),
    pytest.param(lambda: with_fact(body(), "deadband.wheel_start", unknown()),
                 "fact 'deadband.wheel_start': not a registered fact key", id="deadband_key_typo"),
    pytest.param(lambda: with_fact(body(), "drive.wheelbase_m", inferred(0.2)),
                 "fact 'drive.wheelbase_m': not a registered fact key", id="drive_key_typo"),
    # primitives (closed list)
    pytest.param(lambda: with_top(body(), primitives=["read", "teleport"]), "primitives[1] must be one of",
                 id="primitive_invented"),
    pytest.param(lambda: with_top(body(), primitives=["read", "read", "snapshot", "timed_move", "stop"]),
                 "primitive read is listed twice", id="primitive_twice"),
    pytest.param(lambda: with_top(body(), primitives="read"), "primitives must be a list", id="primitives_string"),
    # skills
    pytest.param(lambda: with_top(body(), skills={"fly": {"requires": ["takeoff"]}}),
                 "skill fly requires 'takeoff', which is neither a primitive nor a fact key", id="requires_invented"),
    pytest.param(lambda: with_top(body(), skills={"grab": {"requires": ["gripper_set"]}}),
                 "skill grab requires primitive gripper_set, which primitives does not list", id="requires_unlisted"),
    pytest.param(lambda: with_top(body(), skills={"scan": {"requires": ["lidar.topic"]}}),
                 "skill scan requires lidar.topic, but the body has no lidar", id="requires_absent_feature"),
    pytest.param(lambda: with_top(body(), skills={"Scan Route": {"requires": ["read"]}}), "skill name 'Scan Route'",
                 id="skill_name"),
    pytest.param(lambda: with_top(body(), skills={"scan": {"requires": "read"}}), "skills.scan.requires must be a list",
                 id="requires_string"),
    pytest.param(lambda: with_top(body(), skills={"scan": {"requires": ["read", "read"]}}), "lists 'read' twice",
                 id="requires_twice"),
    pytest.param(lambda: with_top(body(), skills={"scan": {"requires": ["read"], "timeout_s": 5}}),
                 "skills.scan: unknown key 'timeout_s'", id="skill_unknown_key"),
    # localization, frames, places
    pytest.param(lambda: with_top(body(), localization={"method": "amcl"}),
                 "localization.method must be one of 'none', 'slam' or 'tracked', got 'amcl'",
                 id="localization_unknown_method"),
    pytest.param(lambda: with_top(body(), localization={"method": "none", "map": "x"}),
                 "localization: unknown key 'map'", id="localization_unknown_key"),
    # A10: a tracked body names its observer; nobody else does
    pytest.param(lambda: with_top(body(), localization={"method": "tracked"}),
                 "localization: method tracked needs observer", id="tracked_without_observer"),
    pytest.param(lambda: with_top(body(), localization={"method": "slam", "observer": "lidar_x"}),
                 "localization: observer is for method tracked only, got method slam", id="observer_on_slam"),
    pytest.param(lambda: with_top(body(), localization={"method": "none", "observer": "lidar_x"}),
                 "localization: observer is for method tracked only, got method none", id="observer_on_none"),
    pytest.param(lambda: with_top(body(), localization={"method": "tracked", "observer": "Lidar-X"}),
                 "localization.observer must match ^[a-z][a-z0-9_]*$, got 'Lidar-X'", id="observer_not_an_id"),
    pytest.param(lambda: with_top(body(), localization={"method": "tracked", "observer": ""}),
                 "localization.observer must match", id="observer_empty"),
    pytest.param(lambda: with_top(body(), localization={"method": "tracked", "observer": ROBOT}),
                 f"localization.observer {ROBOT!r} is this robot: a body cannot track itself",
                 id="observer_is_itself"),
    pytest.param(lambda: with_top(body(), frames={}), "fact 'frames.base': missing", id="frames_base_missing"),
    pytest.param(lambda: with_top(body(), frames={"base": "base_link"}), "fact 'frames.base': must be a mapping",
                 id="frames_base_bare"),
    pytest.param(lambda: with_top(body(), places={}), "fact 'places.parked_at': missing", id="parked_at_missing"),
    # safety: plain numbers, a policy of ours
    pytest.param(lambda: with_in(body(), "safety", v_max_mps=0.0), "safety.v_max_mps must be a finite number > 0",
                 id="v_zero"),
    pytest.param(lambda: with_in(body(), "safety", w_max_radps=-1.0), "safety.w_max_radps must be a finite number > 0",
                 id="w_negative"),
    pytest.param(lambda: with_in(body(), "safety", v_max_mps=math.inf), "v_max_mps must be a finite number > 0",
                 id="v_infinite"),
    pytest.param(lambda: with_in(body(), "safety", w_max_radps=math.nan), "w_max_radps must be a finite number > 0",
                 id="w_nan"),
    pytest.param(lambda: with_in(body(), "safety", v_max_mps="0.3"), "got str '0.3'", id="v_string"),
    pytest.param(lambda: with_in(body(), "safety", v_max_mps=True), "got bool True", id="v_bool"),
    pytest.param(lambda: with_in(body(), "safety", w_max_radps=None), "got null", id="w_null"),
    pytest.param(lambda: with_in(body(), "safety", v_max_mps=declared(0.3)), "got dict", id="v_as_fact"),
    pytest.param(lambda: with_top(body(), safety={"v_max_mps": 0.3, "w_max_radps": 2.0}), "safety: missing key 'note'",
                 id="safety_without_note"),
    pytest.param(lambda: with_in(body(), "safety", a_max_mps2=1.0), "safety: unknown key 'a_max_mps2'",
                 id="safety_unknown_key"),
    # agenticros
    pytest.param(lambda: with_in(body(), "agenticros", kind="tank"), "agenticros.kind must be", id="kind_invented"),
    pytest.param(lambda: with_in(body(), "agenticros", capabilities=CAPABILITIES + ["drive_base"]),
                 "agenticros.capabilities[5] must be one of", id="capability_drive_base"),
    pytest.param(lambda: with_in(body(), "agenticros", capabilities=["timed_move", "timed_move"]),
                 "capability timed_move is listed twice", id="capability_twice"),
    pytest.param(lambda: with_top(body(), agenticros={"capabilities": CAPABILITIES}), "agenticros: missing key 'kind'",
                 id="agenticros_without_kind"),
] + [pytest.param(lambda key=key: without_top(body(), key), f"missing key '{key}' at top level", id=f"missing_{key}")
     for key in TOP_KEYS]


@pytest.mark.parametrize("build, expect", TOP_REJECTED)
def test_body_top_level_and_groups_rejected(build, expect):
    assert_rejected(problems_of(build()), expect)


SOURCES_REJECTED = [
    pytest.param(["repo"], "sources must be a mapping", id="sources_list"),
    pytest.param({"repo": "https://example.invalid/repo"}, "sources.repo must be a mapping", id="entry_string"),
    pytest.param({"repo": {"url": "https://example.invalid/repo"}}, "sources.repo: missing key 'commit'",
                 id="without_commit"),
    pytest.param({"repo": {"url": "https://example.invalid/repo", "commit": "87ba556", "branch": "main"}},
                 "sources.repo: unknown key 'branch'", id="unknown_key"),
    pytest.param({"repo": {"url": "https://example.invalid/repo", "commit": "87ba55"}}, "commit must be",
                 id="commit_six_digits"),
    pytest.param({"repo": {"url": "https://example.invalid/repo", "commit": "87ba556z"}}, "commit must be",
                 id="commit_not_hex"),
    pytest.param({"repo": {"url": "https://example.invalid/repo", "commit": 8765432}}, "commit must be",
                 id="commit_unquoted_digits"),
    pytest.param({"repo": {"url": "git@github.com:x/y.git", "commit": "87ba556"}}, "url must be", id="url_not_https"),
    pytest.param({"repo": {"url": "https://", "commit": "87ba556"}}, "url must be", id="url_bare_scheme"),
    pytest.param({"repo": {"url": "https://example.invalid/repo", "commit": "87ba556", "note": " "}}, "note must be",
                 id="note_blank"),
    pytest.param({"my repo": {"url": "https://example.invalid/repo", "commit": "87ba556"}}, "source name 'my repo'",
                 id="name_with_space"),
]


@pytest.mark.parametrize("sources, expect", SOURCES_REJECTED)
def test_sources_rejected(sources, expect):
    assert_rejected(problems_of(with_top(body(), sources=sources)), expect)


# ---------------------------------------------------------------- facts: evidence classes and value types

FACT_REJECTED = [
    pytest.param(lambda: with_fact(body(), WHEEL, 0.2032), "must be a mapping with value and evidence",
                 id="fact_bare_value"),
    pytest.param(lambda: edit_fact(body(), WHEEL, unit="m"), "unknown key 'unit' (allowed: value, evidence)",
                 id="fact_unknown_field"),
    pytest.param(lambda: drop_field(body(), PWM_START, "value"), "fact 'drive.pwm_start': missing key 'value'",
                 id="fact_without_value"),
    pytest.param(lambda: drop_field(body(), WHEEL, "evidence"), "missing key 'evidence'", id="fact_without_evidence"),
    pytest.param(lambda: with_fact(body(), WHEEL, {"value": 0.2032, "evidence": "declared"}),
                 "evidence must be a mapping", id="flat_evidence_string"),
    pytest.param(lambda: with_fact(body(), PWM_START, {"value": None, "evidence": {}}), "missing key 'class' in evidence",
                 id="evidence_without_class"),
    pytest.param(lambda: edit_fact(body(), PWM_START, origin="x"), "unknown key 'origin' (allowed: value, evidence)",
                 id="fact_field_beside_evidence"),
    pytest.param(lambda: with_fact(body(), PWM_START, {"value": None, "evidence": {"class": "unknown", "why": "x"}}),
                 "unknown key 'why' in evidence", id="evidence_unknown_field"),
    # classes the body file may not hold
    pytest.param(lambda: edit_fact(body(), QOS, evidence="measured", source="runs/x", note=None),
                 "evidence 'measured' is not allowed in a body file", id="measured_in_body"),
    pytest.param(lambda: edit_fact(body(), QOS, evidence="emulated", note="ASSUMED: x"),
                 "evidence 'emulated' is not allowed in a body file", id="emulated_in_body"),
    pytest.param(lambda: edit_fact(body(), QOS, evidence="observed", source="runs/x"),
                 "evidence 'observed' is not allowed in a body file", id="observed_in_body"),
    pytest.param(lambda: edit_fact(body(), QOS, evidence="guessed"), "evidence 'guessed' is not allowed",
                 id="class_invented"),
    pytest.param(lambda: edit_fact(body(), QOS, evidence=None), "evidence None is not allowed", id="class_null"),
    # value types (scripts/body.py FACT_TYPES rules)
    pytest.param(lambda: edit_fact(body(), "drive.pwm_max", value=True), "must be an integer", id="int_given_bool"),
    pytest.param(lambda: edit_fact(body(), "drive.pwm_max", value=255.0), "must be an integer", id="int_given_float"),
    pytest.param(lambda: edit_fact(body(), "drive.pwm_max", value="255"), "must be an integer", id="int_given_string"),
    pytest.param(lambda: edit_fact(body(), WHEEL, value=True), "must be a finite number", id="float_given_bool"),
    pytest.param(lambda: edit_fact(body(), WHEEL, value="0.2032"), "must be a finite number", id="float_given_string"),
    pytest.param(lambda: edit_fact(body(), WHEEL, value=math.nan), "must be a finite number", id="float_nan"),
    pytest.param(lambda: edit_fact(body(), WHEEL, value=-math.inf), "must be a finite number", id="float_inf"),
    pytest.param(lambda: edit_fact(body(), "drive.holds_last_command", value=1), "must be a boolean",
                 id="bool_given_int"),
    pytest.param(lambda: edit_fact(body(), "drive.holds_last_command", value="true"), "must be a boolean",
                 id="bool_given_string"),
    pytest.param(lambda: edit_fact(body(), TOPIC, value=""), "must be a non-empty string", id="str_empty"),
    pytest.param(lambda: edit_fact(body(), TOPIC, value="  "), "must be a non-empty string", id="str_blank"),
    pytest.param(lambda: edit_fact(body(), TOPIC, value=7), "must be a non-empty string", id="str_given_int"),
    pytest.param(lambda: with_fact(body(), "body.color_rgb", inferred([60, 60])), "3 integers 0..255",
                 id="rgb_two_items"),
    pytest.param(lambda: with_fact(body(), "body.color_rgb", inferred([60, 256, 60])), "3 integers 0..255",
                 id="rgb_above_255"),
    pytest.param(lambda: with_fact(body(), "body.color_rgb", inferred([60, -1, 60])), "3 integers 0..255",
                 id="rgb_negative"),
    pytest.param(lambda: with_fact(body(), "body.color_rgb", inferred([60.0, 60, 60])), "3 integers 0..255",
                 id="rgb_float_item"),
    pytest.param(lambda: with_fact(body(), "body.color_rgb", inferred([True, 60, 60])), "3 integers 0..255",
                 id="rgb_bool_item"),
    pytest.param(lambda: with_fact(body(), "body.color_rgb", inferred("60,60,65")), "3 integers 0..255",
                 id="rgb_string"),
    pytest.param(lambda: with_fact(body(), "drive.debug_topics", inferred("/ros_data")), "list of non-empty strings",
                 id="list_given_string"),
    pytest.param(lambda: with_fact(body(), "drive.debug_topics", inferred(["/ros_data", 5])),
                 "list of non-empty strings", id="list_item_int"),
    pytest.param(lambda: with_fact(body(), "drive.debug_topics", inferred([""])), "list of non-empty strings",
                 id="list_item_empty"),
    pytest.param(lambda: with_fact(body(), "frames.base", inferred(5)), "'frames.base': value must be a non-empty string",
                 id="frames_base_int"),
    # declared
    pytest.param(lambda: edit_fact(body(), WHEEL, value=None), "must not be null", id="declared_null"),
    pytest.param(lambda: drop_field(body(), WHEEL, "source"), "declared facts need source", id="declared_without_source"),
    pytest.param(lambda: edit_fact(body(), WHEEL, source="other:src/bridge.py:3"),
                 "fact 'drive.wheel_base_m': source name 'other' is not a key of sources", id="declared_unknown_source"),
    pytest.param(lambda: edit_fact(body(), WHEEL, source="repo:src/bridge.py"), "source must look like",
                 id="declared_source_without_line"),
    pytest.param(lambda: edit_fact(body(), WHEEL, source="repo:src/bridge.py:0"), "source must look like",
                 id="declared_source_line_zero"),
    pytest.param(lambda: edit_fact(body(), WHEEL, source="repo:src/bridge.py:3-"), "source must look like",
                 id="declared_source_open_range"),
    pytest.param(lambda: edit_fact(body(), WHEEL, source="repo:src/bridge.py:5-3"), "reversed",
                 id="declared_source_reversed_range"),
    pytest.param(lambda: edit_fact(body(), WHEEL, source="repo:/etc/passwd:1"), "relative",
                 id="declared_source_absolute_path"),
    pytest.param(lambda: edit_fact(body(), WHEEL, source="repo:src/../../x.py:1"), "relative",
                 id="declared_source_dotdot"),
    pytest.param(lambda: edit_fact(body(), WHEEL, source=32), "source must be a non-empty string, got int 32",
                 id="declared_source_int"),
    pytest.param(lambda: drop_field(body(), WHEEL, "contains"), "declared facts need contains",
                 id="declared_without_contains"),
    pytest.param(lambda: edit_fact(body(), WHEEL, contains="  "), "declared facts need contains",
                 id="declared_contains_blank"),
    pytest.param(lambda: edit_fact(body(), WHEEL, contains=0.2032), "contains must be a non-empty string",
                 id="declared_contains_number"),
    pytest.param(lambda: edit_fact(body(), TOPIC, note=""), "note must be a non-empty string", id="declared_note_empty"),
    pytest.param(lambda: edit_fact(body(), TOPIC, note=None), "note must be a non-empty string, got None",
                 id="declared_note_null"),
    # inferred
    pytest.param(lambda: edit_fact(body(), QOS, value=None), "must not be null", id="inferred_null"),
    pytest.param(lambda: drop_field(body(), QOS, "note"), "inferred facts need a note", id="inferred_without_note"),
    pytest.param(lambda: edit_fact(body(), QOS, note="   "), "inferred facts need a note", id="inferred_note_blank"),
    pytest.param(lambda: edit_fact(body(), QOS, note=10), "note must be a non-empty string", id="inferred_note_number"),
    pytest.param(lambda: edit_fact(body(), QOS, source="repo:src/bridge.py:5"),
                 "source is not allowed with evidence inferred", id="inferred_with_source"),
    pytest.param(lambda: edit_fact(body(), QOS, contains="depth = 10"), "contains is not allowed with evidence inferred",
                 id="inferred_with_contains"),
    # unknown
    pytest.param(lambda: edit_fact(body(), PWM_START, value=60), "must be null for evidence unknown",
                 id="unknown_with_value"),
    pytest.param(lambda: edit_fact(body(), PWM_START, value=0), "must be null for evidence unknown",
                 id="unknown_with_zero"),
    pytest.param(lambda: edit_fact(body(), PWM_START, value=[]), "must be null for evidence unknown",
                 id="unknown_with_empty_list"),
    pytest.param(lambda: edit_fact(body(), PWM_START, source="repo:src/bridge.py:3"),
                 "source is not allowed with evidence unknown", id="unknown_with_source"),
    pytest.param(lambda: edit_fact(body(), PWM_START, source=None), "source is not allowed with evidence unknown",
                 id="unknown_with_null_source"),
    pytest.param(lambda: edit_fact(body(), PWM_START, contains="x"), "contains is not allowed with evidence unknown",
                 id="unknown_with_contains"),
    pytest.param(lambda: with_fact(body(), "deadband.wheel_start_mps", {"value": 0.15, "evidence": {"class": "unknown"}}),
                 "'deadband.wheel_start_mps': value must be null for evidence unknown", id="deadband_unknown_value"),
    pytest.param(lambda: with_fact(body(), "places.parked_at", {"value": "dock", "evidence": {"class": "unknown"}}),
                 "'places.parked_at': value must be null", id="parked_at_unknown_value"),
]


@pytest.mark.parametrize("build, expect", FACT_REJECTED)
def test_body_fact_rejected(build, expect):
    assert_rejected(problems_of(build()), expect)


LEFT = "drive.left_gain"


def measured_file():
    return overlay("measured", {LEFT: measured(0.96), "camera.hfov_deg": observed(69.0)})


def emulated_file():
    return overlay("emulated", {PWM_START: emulated(60), "body.color_rgb": emulated([50, 55, 90]),
                                "places.parked_at": emulated("dock")})


def with_overlay_fact(data, key, fact):
    return {**data, "facts": {**data["facts"], key: fact}}


def edit_overlay_fact(data, key, **changes):
    fact = {"value": data["facts"][key]["value"], "evidence": dict(data["facts"][key]["evidence"])}
    for name, value in changes.items():
        if name == "value":
            fact["value"] = value
        elif name == "evidence":
            fact["evidence"]["class"] = value
        else:
            fact["evidence"][name] = value
    return with_overlay_fact(data, key, fact)


def drop_overlay_field(data, key, field):
    evidence = {k: v for k, v in data["facts"][key]["evidence"].items() if k != field}
    return with_overlay_fact(data, key, {**data["facts"][key], "evidence": evidence})


OVERLAY_REJECTED = [
    # measured
    pytest.param("measured", lambda: with_top(measured_file(), schema="hive.body.v1"),
                 "schema must be 'hive.body-measured.v1'", id="measured_body_schema"),
    pytest.param("measured", lambda: with_top(measured_file(), sources={}), "unknown key 'sources' at top level",
                 id="measured_sources"),
    pytest.param("measured", lambda: with_top(measured_file(), robot_id="rover_b"), "robot_id must equal",
                 id="measured_robot_id"),
    pytest.param("measured", lambda: without_top(measured_file(), "facts"), "missing key 'facts'",
                 id="measured_without_facts"),
    pytest.param("measured", lambda: with_top(measured_file(), facts={}), "facts must be a non-empty mapping",
                 id="measured_facts_empty"),
    pytest.param("measured", lambda: with_top(measured_file(), facts=[LEFT]), "facts must be a mapping",
                 id="measured_facts_list"),
    pytest.param("measured", lambda: edit_overlay_fact(measured_file(), LEFT, evidence="declared", contains="x"),
                 "evidence 'declared' is not allowed in a measured overlay", id="declared_in_measured"),
    pytest.param("measured", lambda: edit_overlay_fact(measured_file(), LEFT, evidence="emulated", note="ASSUMED: x"),
                 "not allowed in a measured overlay", id="emulated_in_measured"),
    pytest.param("measured", lambda: edit_overlay_fact(measured_file(), LEFT, evidence="inferred", note="x"),
                 "not allowed in a measured overlay", id="inferred_in_measured"),
    pytest.param("measured", lambda: edit_overlay_fact(measured_file(), LEFT, value=None), "must not be null",
                 id="measured_null"),
    pytest.param("measured", lambda: drop_overlay_field(measured_file(), LEFT, "source"), "measured facts need source",
                 id="measured_without_source"),
    pytest.param("measured", lambda: edit_overlay_fact(measured_file(), LEFT, source=" "), "measured facts need source",
                 id="measured_source_blank"),
    pytest.param("measured", lambda: edit_overlay_fact(measured_file(), LEFT, contains="0.96"),
                 "contains is not allowed with evidence measured", id="measured_with_contains"),
    pytest.param("measured", lambda: drop_overlay_field(measured_file(), "camera.hfov_deg", "source"),
                 "observed facts need source", id="observed_without_source"),
    pytest.param("measured", lambda: edit_overlay_fact(measured_file(), "camera.hfov_deg", contains="69"),
                 "contains is not allowed with evidence observed", id="observed_with_contains"),
    pytest.param("measured", lambda: edit_overlay_fact(measured_file(), LEFT, value="0.96"), "must be a finite number",
                 id="measured_wrong_type"),
    pytest.param("measured", lambda: with_overlay_fact(measured_file(), "drive.leftgain", measured(0.96)),
                 "fact 'drive.leftgain': not a registered fact key", id="measured_key_typo"),
    pytest.param("measured", lambda: with_overlay_fact(measured_file(), LEFT, None),
                 "fact 'drive.left_gain': must be a mapping with value and evidence, got null", id="measured_fact_null"),
    # emulated
    pytest.param("emulated", lambda: with_top(emulated_file(), schema="hive.body-measured.v1"),
                 "schema must be 'hive.body-emulated.v1'", id="emulated_measured_schema"),
    pytest.param("emulated", lambda: with_top(emulated_file(), robot_id="rover_b"), "robot_id must equal",
                 id="emulated_robot_id"),
    pytest.param("emulated", lambda: edit_overlay_fact(emulated_file(), PWM_START, evidence="inferred"),
                 "not allowed in an emulated overlay", id="inferred_in_emulated"),
    pytest.param("emulated", lambda: with_overlay_fact(emulated_file(), PWM_START, unknown()),
                 "not allowed in an emulated overlay", id="unknown_in_emulated"),
    pytest.param("emulated", lambda: edit_overlay_fact(emulated_file(), PWM_START, value=None), "must not be null",
                 id="emulated_null"),
    pytest.param("emulated", lambda: drop_overlay_field(emulated_file(), PWM_START, "note"),
                 "note starting with 'ASSUMED'", id="emulated_without_note"),
    pytest.param("emulated", lambda: edit_overlay_fact(emulated_file(), PWM_START, note="assumed: lower case"),
                 "note starting with 'ASSUMED'", id="emulated_note_lower_case"),
    pytest.param("emulated", lambda: edit_overlay_fact(emulated_file(), PWM_START, note="value is ASSUMED"),
                 "note starting with 'ASSUMED'", id="emulated_note_assumed_not_first"),
    pytest.param("emulated", lambda: edit_overlay_fact(emulated_file(), PWM_START, source="guess"),
                 "source is not allowed with evidence emulated", id="emulated_with_source"),
    pytest.param("emulated", lambda: edit_overlay_fact(emulated_file(), PWM_START, contains="60"),
                 "contains is not allowed with evidence emulated", id="emulated_with_contains"),
    pytest.param("emulated", lambda: edit_overlay_fact(emulated_file(), PWM_START, value=60.5), "must be an integer",
                 id="emulated_wrong_type"),
]


@pytest.mark.parametrize("kind, build, expect", OVERLAY_REJECTED)
def test_overlay_rejected(kind, build, expect):
    assert_rejected(problems_of(build(), kind), expect)


def test_validate_file_refuses_an_unknown_file_kind():
    with pytest.raises(ValueError, match="file kind"):
        schema.validate_file(body(), "observed")


# ---------------------------------------------------------------- B0: self_measured and policy (rules v2.0)

FLOOR = "deadband.wheel_start_mps"
GAIN = "drive.left_gain"


def self_file():
    return self_overlay({FLOOR: self_measured(0.12), GAIN: self_measured(0.97)})


B0_FACT_REJECTED = [
    # a value with no class at all
    pytest.param(lambda: with_fact(body(), WHEEL, {"value": 0.2032, "evidence": {"source": "repo:src/bridge.py:3"}}),
                 "missing key 'class' in evidence", id="value_without_class"),
    # self_measured lives only in robots/<id>.self.yaml
    pytest.param(lambda: with_fact(body(), GAIN, self_measured(0.97)),
                 "evidence 'self_measured' is not allowed in a body file", id="self_measured_in_body"),
    # policy: a number of arena/policy.yaml, named by its key
    pytest.param(lambda: with_fact(body(), "drive.top_speed_mps", {"value": 0.3, "evidence": {"class": "policy"}}),
                 "policy facts need key", id="policy_without_key"),
    pytest.param(lambda: with_fact(body(), "drive.top_speed_mps", policy(0.3, key=" ")), "policy facts need key",
                 id="policy_key_blank"),
    pytest.param(lambda: with_fact(body(), "drive.top_speed_mps", policy(0.3, key="radius")),
                 "key must be a dotted key of arena/policy.yaml", id="policy_key_not_dotted"),
    pytest.param(lambda: with_fact(body(), "drive.top_speed_mps", policy(0.3, key="Mission.Radius")),
                 "key must be a dotted key of arena/policy.yaml", id="policy_key_upper_case"),
    pytest.param(lambda: with_fact(body(), "drive.top_speed_mps", policy(None)), "must not be null",
                 id="policy_null"),
    pytest.param(lambda: with_fact(body(), TOPIC, policy("/cmd_vel")), "a policy value is a number",
                 id="policy_topic"),
    pytest.param(lambda: with_fact(body(), "drive.holds_last_command", policy(True)), "a policy value is a number",
                 id="policy_bool_fact"),
    pytest.param(lambda: with_fact(body(), "drive.top_speed_mps", policy(0.3, source="arena/policy.yaml:3")),
                 "source is not allowed with evidence policy", id="policy_with_source"),
    pytest.param(lambda: with_fact(body(), "drive.top_speed_mps", policy(0.3, by=ROBOT)),
                 "by is not allowed with evidence policy", id="policy_with_by"),
    # the new evidence fields stay out of the old classes
    pytest.param(lambda: edit_fact(body(), WHEEL, by=ROBOT), "by is not allowed with evidence declared",
                 id="declared_with_by"),
    pytest.param(lambda: edit_fact(body(), QOS, method="sweep"), "method is not allowed with evidence inferred",
                 id="inferred_with_method"),
    pytest.param(lambda: with_fact(body(), PWM_START, unknown(data="runs/calib/x.json")),
                 "data is not allowed with evidence unknown", id="unknown_with_data"),
    pytest.param(lambda: with_fact(body(), PWM_START, unknown(key="mission.radius_m")),
                 "key is not allowed with evidence unknown", id="unknown_with_key"),
    pytest.param(lambda: with_fact(body(), PWM_START, {"value": None, "evidence": {"class": "unknown", "why": "x"}}),
                 "allowed: class, source, contains, note, method, data, date, by, key", id="evidence_keys_listed"),
]


@pytest.mark.parametrize("build, expect", B0_FACT_REJECTED)
def test_b0_body_fact_rejected(build, expect):
    assert_rejected(problems_of(build()), expect)


B0_SELF_REJECTED = [
    pytest.param(lambda: with_top(self_file(), schema="hive.body-measured.v1"), "schema must be 'hive.body-self.v1'",
                 id="self_wrong_schema"),
    pytest.param(lambda: with_top(self_file(), robot_id="rover_b"), "robot_id must equal", id="self_robot_id"),
    pytest.param(lambda: without_top(self_file(), "profile"), "missing key 'profile'", id="self_without_profile"),
    pytest.param(lambda: with_top(self_file(), profile="lab"), "profile must be one of 'laptop' or 'desktop'",
                 id="self_profile_unknown"),
    pytest.param(lambda: with_top(self_file(), facts={}), "facts must be a non-empty mapping", id="self_facts_empty"),
    # only self_measured in a self-measured overlay
    pytest.param(lambda: with_overlay_fact(self_file(), GAIN, measured(0.97)),
                 "evidence 'measured' is not allowed in a self-measured overlay", id="measured_in_self"),
    pytest.param(lambda: with_overlay_fact(self_file(), GAIN, emulated(0.97)),
                 "evidence 'emulated' is not allowed in a self-measured overlay", id="emulated_in_self"),
    pytest.param(lambda: with_overlay_fact(self_file(), GAIN, declared(0.97)),
                 "evidence 'declared' is not allowed in a self-measured overlay", id="declared_in_self"),
    pytest.param(lambda: with_overlay_fact(self_file(), GAIN, policy(0.97)),
                 "evidence 'policy' is not allowed in a self-measured overlay", id="policy_in_self"),
    # self_measured needs method, data under runs/calib/, date, by
    pytest.param(lambda: drop_overlay_field(self_file(), FLOOR, "data"), "self_measured facts need data",
                 id="self_measured_without_data"),
    pytest.param(lambda: with_overlay_fact(self_file(), FLOOR, self_measured(0.12, data="runs/commissioning/x.json")),
                 "data must be a relative path under runs/calib/", id="self_measured_data_elsewhere"),
    pytest.param(lambda: with_overlay_fact(self_file(), FLOOR, self_measured(0.12, data="/home/x/runs/calib/a.json")),
                 "data must be a relative path under runs/calib/", id="self_measured_data_absolute"),
    pytest.param(lambda: with_overlay_fact(self_file(), FLOOR, self_measured(0.12, data="runs/calib/../secrets.json")),
                 "data must be a relative path under runs/calib/", id="self_measured_data_dotdot"),
    pytest.param(lambda: with_overlay_fact(self_file(), FLOOR, self_measured(0.12, data="runs/calib/")),
                 "data must be a relative path under runs/calib/", id="self_measured_data_the_folder"),
    pytest.param(lambda: drop_overlay_field(self_file(), FLOOR, "method"), "self_measured facts need method",
                 id="self_measured_without_method"),
    pytest.param(lambda: drop_overlay_field(self_file(), FLOOR, "date"), "self_measured facts need date",
                 id="self_measured_without_date"),
    pytest.param(lambda: edit_overlay_fact(self_file(), FLOOR, date="yesterday"),
                 "date must be an ISO 8601 time with a UTC offset", id="self_measured_date_text"),
    pytest.param(lambda: edit_overlay_fact(self_file(), FLOOR, date="2026-12-03T12:00:00"),
                 "date must be an ISO 8601 time with a UTC offset", id="self_measured_date_naive"),
    pytest.param(lambda: drop_overlay_field(self_file(), FLOOR, "by"), "self_measured facts need by",
                 id="self_measured_without_by"),
    pytest.param(lambda: edit_overlay_fact(self_file(), FLOOR, by="Camera 01"), "by must be a robot id",
                 id="self_measured_by_not_an_id"),
    pytest.param(lambda: edit_overlay_fact(self_file(), FLOOR, value=None), "must not be null",
                 id="self_measured_null"),
    pytest.param(lambda: edit_overlay_fact(self_file(), FLOOR, source="runs/calib/a.json"),
                 "source is not allowed with evidence self_measured", id="self_measured_with_source"),
    pytest.param(lambda: with_overlay_fact(self_file(), FLOOR, self_measured(0.12, key="mission.radius_m")),
                 "key is not allowed with evidence self_measured", id="self_measured_with_key"),
    # physical response values only: topics, types, nodes and frames stay declared / observed
    pytest.param(lambda: with_overlay_fact(self_file(), "camera.topic", self_measured("/camera/raw")),
                 "fact 'camera.topic': not a physical response value", id="self_measured_topic"),
    pytest.param(lambda: with_overlay_fact(self_file(), "drive.cmd_type", self_measured("geometry_msgs/msg/Twist")),
                 "fact 'drive.cmd_type': not a physical response value", id="self_measured_type"),
    pytest.param(lambda: with_overlay_fact(self_file(), "frames.base", self_measured("base_link")),
                 "fact 'frames.base': not a physical response value", id="self_measured_frame"),
]


@pytest.mark.parametrize("build, expect", B0_SELF_REJECTED)
def test_b0_self_overlay_rejected(build, expect):
    assert_rejected(problems_of(build(), "self"), expect)


def test_b0_measured_overlay_refuses_the_new_classes_and_fields():
    assert_rejected(problems_of(with_overlay_fact(measured_file(), LEFT, self_measured(0.97)), "measured"),
                    "evidence 'self_measured' is not allowed in a measured overlay")
    assert_rejected(problems_of(edit_overlay_fact(measured_file(), LEFT, method="sweep"), "measured"),
                    "method is not allowed with evidence measured")
    assert_rejected(problems_of(with_overlay_fact(emulated_file(), PWM_START, policy(60)), "emulated"),
                    "evidence 'policy' is not allowed in an emulated overlay")


def test_b0_self_measured_keys_are_physical_response_values():
    keys = schema.SELF_MEASURED_KEYS
    assert set(keys) <= set(schema.fact_keys())
    assert {"deadband.v_start_mps", "deadband.w_start_radps", FLOOR, GAIN, "drive.right_gain",
            "drive.motor_time_constant_s", "body.length_m", "body.width_m", "lidar.mount_x_m", "lidar.mount_yaw_rad",
            "camera.mount_x_m", "camera.mount_z_m", "camera.pitch_down_deg"} <= set(keys)
    assert not [k for k in keys if k.rsplit(".", 1)[1] in ("topic", "type", "node", "frame_id", "services", "base",
                                                             "cmd_topic", "cmd_type", "debug_topics", "encoding")]
    assert all(schema.FACT_TYPES[k] in ("int", "float") for k in keys)


def test_b0_new_classes_are_accepted_where_they_belong():
    """After the rejections: a self-measured overlay of both profiles, a policy fact in a body file."""
    assert problems_of(self_file(), "self") == []
    assert problems_of(with_top(self_file(), profile="desktop"), "self") == []
    assert problems_of(edit_overlay_fact(self_file(), FLOOR, date="2026-12-03T12:00:00Z", by="rover_b",
                                         note="the peer's lidar watched the wheels"), "self") == []
    assert problems_of(with_fact(body(), "drive.top_speed_mps", policy(0.3, key="speed_caps.wheeled_ground.v_max_mps",
                                                                          note="our cap, not the car's"))) == []
    assert problems_of(with_fact(body(), "drive.pwm_max", policy(255, key="a.b"))) == []
    assert set(schema.EVIDENCE_CLASSES) >= {"self_measured", "policy"}


# ---------------------------------------------------------------- acceptance (after the rejections)


def test_builders_are_valid():
    """The bases the bad cases are mutated from are valid, so each rejection is the mutation's."""
    assert problems_of(body()) == []
    assert problems_of(measured_file(), "measured") == []
    assert problems_of(emulated_file(), "emulated") == []
    assert schema.validate_file(body(), "body")[1] == []  # no stem given: not compared


@pytest.mark.parametrize("make", [
    pytest.param(lambda: with_top(body(), sensors=[], primitives=["read", "timed_move", "stop", "wait"], skills={}),
                 id="no_sensor"),
    pytest.param(lambda: with_top(body(), morphology="fixed_manipulator", actuators=[gripper(
        topic=declared("/gripper_open", contains="gripper"), type=declared("std_msgs/msg/Bool", contains="Bool"))],
        primitives=["read", "gripper_set", "wait"], skills={"grip": {"requires": ["gripper_set", "gripper.topic"]}}),
                 id="arm_without_drive"),
    pytest.param(lambda: with_top(body(), sensors=[lidar(), camera()], skills={"look": {"requires": ["lidar.rate_hz"]}}),
                 id="two_sensors"),
    pytest.param(lambda: with_top(body(), skills={"idle": {"requires": []}}), id="skill_without_requirements"),
    pytest.param(lambda: with_top(body(), localization={"method": "none", "note": "no map yet"}),
                 id="localization_note"),
    pytest.param(lambda: with_top(body(), localization={"method": "tracked", "observer": "lidar_x",
                                                         "note": "seen by lidar_x's scans"}), id="tracked"),
    pytest.param(lambda: with_in(body(), "safety", w_max_radps=2), id="integer_cap"),
    pytest.param(lambda: with_top(body(), sources={}, sensors=[], actuators=[drive()], primitives=["wait"], skills={}),
                 id="nothing_declared_no_sources"),
])
def test_other_valid_bodies(make):
    assert problems_of(make()) == []


def test_gripper_position_facts_load():
    """A9: declared like any interface fact, required by nothing (no skill or primitive binding names them)."""
    data = with_top(body(), actuators=[drive(), gripper(
        position_topic=declared("/gripper/position", contains="GRIPPER_POSITION_TOPIC"),
        position_type=declared("std_msgs/msg/Float32", contains="Float32"))])
    assert problems_of(with_gripper()) == [] and problems_of(data) == []
    model, _ = schema.validate_file(data, "body", ROBOT)
    facts = schema.flatten(model)
    assert facts["gripper.position_topic"].value == "/gripper/position"
    assert facts["gripper.position_type"].value == "std_msgs/msg/Float32"
    assert not {"gripper.position_topic", "gripper.position_type"} & set(schema.required_facts(model))


def with_depth(**facts):
    """The builder body with a depth sensor (B1) after its camera."""
    data = body()
    return with_top(data, sensors=data["sensors"] + [depth(**facts)])


@pytest.mark.parametrize("make, expect", [
    pytest.param(lambda: without_fact(with_depth(), "depth.info_topic"), "fact 'depth.info_topic': missing",
                 id="depth_fact_left_out"),
    pytest.param(lambda: with_top(body(), sensors=body()["sensors"] + [{**depth(), "id": "camera"}]), "depth",
                 id="depth_id_not_its_kind"),
])
def test_depth_sensor_rejected(make, expect):
    assert_rejected(problems_of(make()), expect)


@pytest.mark.parametrize("values, expect", [
    pytest.param({"depth.hfov_deg": 190.0}, "fact 'depth.hfov_deg': value must be in (0, 180)", id="hfov_190"),
    pytest.param({"depth.width": 0}, "fact 'depth.width': value must be > 0", id="width_zero"),
    pytest.param({"depth.rate_hz": -15.0}, "fact 'depth.rate_hz': value must be > 0", id="rate_negative"),
])
def test_depth_sanity_rejected(values, expect):
    """B1: checked on resolved values (the loader), like the camera's."""
    assert_rejected(schema.sanity_problems(values), expect)


def test_depth_sensor_loads_and_is_required_by_nothing():
    """B1: the RealSense depth stream is a sensor of its own, kind depth; no skill or primitive binding needs it."""
    data = with_depth(topic=declared("/camera/depth/image_rect_raw", contains="depth"),
                      type=declared("sensor_msgs/msg/Image", contains="Image"), hfov_deg=inferred(89.852))
    assert problems_of(with_depth()) == [] and problems_of(data) == []
    model, _ = schema.validate_file(data, "body", ROBOT)
    facts = schema.flatten(model)
    assert [k for k in facts if k.startswith("depth.")] == [k for k in ALL_KEYS if k.startswith("depth.")]
    assert facts["depth.topic"].value == "/camera/depth/image_rect_raw" and facts["depth.hfov_deg"].value == 89.852
    assert not {k for k in schema.required_facts(model) if k.startswith("depth.")}
    assert schema.feature_of("depth.topic") == "depth"


def test_an_integer_cap_reads_as_a_float():
    model, _ = schema.validate_file(with_in(body(), "safety", w_max_radps=2), "body", ROBOT)
    assert model.safety.w_max_radps == 2.0 and isinstance(model.safety.w_max_radps, float)


def test_fact_keys_are_the_registry_in_its_order():
    assert schema.fact_keys() == ALL_KEYS
    assert len(ALL_KEYS) == 97 and len(set(ALL_KEYS)) == 97  # B1: + 11 depth.*; B2: + 2; B3: + roll_deg, + 12 response.*
    assert tuple(schema.FACT_TYPES) == ALL_KEYS
    assert schema.FACT_TYPES["body.color_rgb"] == "rgb" and schema.FACT_TYPES["lidar.services"] == "list[str]"
    assert schema.FACT_TYPES["frames.base"] == "str" and schema.FACT_TYPES["places.parked_at"] == "str"
    assert schema.FACT_TYPES["drive.pwm_max"] == "int" and schema.FACT_TYPES["gripper.open_value"] == "bool"
    # A9: the Hive backend's /gripper/position interface (std_msgs/msg/Float32), declared beside /gripper_open
    assert schema.FACT_TYPES["gripper.position_topic"] == schema.FACT_TYPES["gripper.position_type"] == "str"
    assert set(schema.FACT_TYPES.values()) == {"int", "float", "str", "bool", "list[str]", "rgb"}


def test_flatten_gives_the_present_features_in_registry_order():
    model, _ = schema.validate_file(with_top(body(), sensors=[lidar(), camera()]), "body", ROBOT)
    facts = schema.flatten(model)
    present = [k for k in ALL_KEYS if k.split(".")[0] in ("drive", "body", "lidar", "camera", "deadband", "response",
                                                           "frames", "places")]
    assert list(facts) == present
    assert not any(k.startswith("gripper.") for k in facts)
    assert facts[WHEEL].value == 0.2032 and facts[WHEEL].evidence_class == "declared" and facts[WHEEL].known
    assert facts[WHEEL].evidence.source == "repo:src/bridge.py:3" and facts[WHEEL].evidence.contains
    assert facts[PWM_START].value is None and not facts[PWM_START].known
    assert facts[TOPIC].evidence.note == "relative name cmd_vel"


def test_primitives_are_a_closed_list_and_every_one_has_a_binding_entry():
    assert schema.PRIMITIVES == ("read", "snapshot", "timed_move", "stop", "gripper_set", "nav_goal", "path_check",
                                 "save_map", "wait", "check_fresh", "behavior")  # B3: + behavior
    assert set(schema.PRIMITIVE_BINDINGS) == set(schema.PRIMITIVES)
    assert [p for p, b in schema.PRIMITIVE_BINDINGS.items() if b is None] == []
    nav = {p: b for p, b in schema.PRIMITIVE_BINDINGS.items() if b.localization is not None}
    assert {p: (b.capability, b.localization) for p, b in nav.items()} == {
        "nav_goal": ("nav_goal", "slam"), "path_check": ("path_check", "slam"), "save_map": ("save_map", "slam")}
    # A10: a tracked body's Nav2 runs on the localizer's pose and a static map: no lidar of its own, no save_map
    tracked = {p: schema.binding_of(p, "tracked") for p in schema.PRIMITIVES}
    assert {p: (b.capability, b.feature, b.facts, b.also) for p, b in tracked.items() if b.localization} == {
        "nav_goal": ("nav_goal", "drive", ("drive.cmd_topic", "drive.cmd_type"), ()),
        "path_check": ("path_check", None, (), ()), "save_map": ("save_map", "lidar", ("lidar.topic", "lidar.type"), ())}
    assert [p for p in schema.PRIMITIVES if tracked[p].localization == "tracked"] == ["nav_goal", "path_check"]
    assert all(schema.binding_of(p, m) is schema.PRIMITIVE_BINDINGS[p] for p in schema.PRIMITIVES
               for m in ("none", "slam"))
    assert schema.LOCALIZATION_METHODS == ("none", "slam", "tracked")
    assert [s[:2] for s in schema.POSE_SENSORS["tracked"]] == [
        ("robot_pose", "pose"), ("localization", "localization"), ("track_state", "track")]
    assert schema.POSE_SENSORS["tracked"][:2] == schema.POSE_SENSORS["slam"]
    assert schema.AGENTICROS_CAPABILITIES == tuple(sorted(CAPABILITIES + ["nav_goal", "path_check", "save_map",
                                                                          "behavior"]))  # B3: + behavior
    assert schema.PRIMITIVE_BINDINGS["behavior"].also == ("camera", "depth")
    assert schema.EVIDENCE_CLASSES == ("declared", "observed", "measured", "inferred", "emulated", "unknown",
                                       "self_measured", "policy")  # B0 added the last two


def test_a_dumped_body_validates_back_to_the_same_model():
    model, _ = schema.validate_file(body(), "body", ROBOT)
    dumped = model.model_dump(by_alias=True, mode="json")
    assert "class" in dumped["actuators"][0]["cmd_topic"]["evidence"]
    assert "source" not in dumped["actuators"][0]["pwm_start"]["evidence"]  # absent stays absent
    again, problems = schema.validate_file(dumped, "body", ROBOT)
    assert problems == [] and again == model


def test_models_are_frozen():
    model, _ = schema.validate_file(body(), "body", ROBOT)
    with pytest.raises(Exception):
        model.safety.v_max_mps = 9.0  # noqa
    with pytest.raises(Exception):
        schema.flatten(model)[WHEEL].value = 1.0  # noqa


# ------------------------------------------------------------ A11: verification sources (peer sensing)

SOURCE = {"robot": "camera_x", "sensor": "camera"}
VERIFICATION_REJECTED = [
    pytest.param([], "verification_sources must not be empty: leave it out", id="empty"),
    pytest.param(None, "verification_sources", id="explicit_null"),
    pytest.param(SOURCE, "verification_sources must be a list", id="not_a_list"),
    pytest.param([{"robot": "camera_x"}], "verification_sources[0]: missing key 'sensor'", id="no_sensor"),
    pytest.param([{"robot": "camera_x", "sensor": "lidar"}], "verification_sources[0].sensor", id="lidar_not_read"),
    pytest.param([{"robot": "Cam-X", "sensor": "camera"}], "verification_sources[0].robot must match",
                 id="robot_not_an_id"),
    pytest.param([{"robot": ROBOT, "sensor": "camera"}],
                 f"verification source {ROBOT!r} is this robot: a body reads its own sensors itself", id="itself"),
    pytest.param([SOURCE, dict(SOURCE)], "verification source camera_x camera is listed twice", id="twice"),
    pytest.param([{**SOURCE, "topic": "/x"}], "verification_sources[0]: unknown key 'topic'", id="unknown_key"),
]


@pytest.mark.parametrize("sources, expect", VERIFICATION_REJECTED)
def test_verification_sources_rejected(sources, expect):
    assert_rejected(problems_of(with_top(body(), verification_sources=sources)), expect)


def test_verification_sources_load_and_are_left_out_of_the_dump_when_absent():
    model, problems = schema.validate_file(with_top(body(), verification_sources=[SOURCE]), "body", ROBOT)
    assert problems == [] and [(s.robot, s.sensor) for s in model.verification_sources] == [("camera_x", "camera")]
    assert model.model_dump(by_alias=True, mode="json")["verification_sources"] == [SOURCE]
    bare, problems = schema.validate_file(body(), "body", ROBOT)
    assert problems == [] and bare.verification_sources is None
    assert "verification_sources" not in bare.model_dump(by_alias=True, mode="json")  # digests of other bodies stay
