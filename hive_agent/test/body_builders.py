"""Builders of hive.body.v1 test bodies and overlays for the hive_agent.body tests (not a test module).

The field lists are written out here, not read from the schema, so a key the schema drops or renames shows
up as a failing test. The robot id is a test id, never a fleet's.
"""
import copy
from pathlib import Path

import yaml

ROBOT = "rover_a"
COMMIT = "87ba556ebeef13a058d1f2f0b5998de6a105ece0"
CAPABILITIES = ["gripper_set", "list_topics", "subscribe_once", "take_snapshot", "timed_move"]

DRIVE_FIELDS = (
    "cmd_topic", "cmd_type", "cmd_qos_depth", "bridge_node", "debug_topics", "wheel_base_m", "pwm_full_scale_mps",
    "pwm_max", "holds_last_command", "pwm_start", "pwm_dead", "top_speed_mps", "left_gain", "right_gain",
    "motor_time_constant_s",
)
BODY_FIELDS = ("length_m", "width_m", "height_m", "color_rgb")
LIDAR_FIELDS = (
    "topic", "type", "qos_depth", "node", "frame_id", "services", "invalid_is_inf", "beams", "angle_min_rad",
    "angle_max_rad", "range_min_m", "range_max_m", "intensity_valid", "rate_hz", "sample_rate_hz", "min_detect_m",
    "noise_sigma_m", "dropout_prob", "mount_x_m", "mount_y_m", "mount_yaw_rad",
)
CAMERA_FIELDS = (
    "topic", "type", "node", "frame_id", "qos_depth", "width", "height", "encoding", "rate_hz", "hfov_deg",
    "mount_x_m", "mount_z_m", "pitch_down_deg", "roll_deg", "noise_sigma",
)
# B1: the depth camera's stream (DepthSensor)
DEPTH_FIELDS = (
    "topic", "type", "node", "frame_id", "qos_depth", "width", "height", "encoding", "rate_hz", "hfov_deg",
    "info_topic", "registered_topic", "registered_info_topic",
)
GRIPPER_FIELDS = (
    "topic", "type", "open_value", "position_topic", "position_type", "node", "qos_depth", "starts_open",
    "actuation_s", "jaw_x_min_m", "jaw_x_max_m", "jaw_half_width_m",
)
DEADBAND_FIELDS = ("v_start_mps", "w_start_radps", "wheel_start_mps")
# B3: the drive's self-measured response group
RESPONSE_FIELDS = ("v_sign", "w_sign", "v_lo_cmd_mps", "v_lo_gain", "v_hi_cmd_mps", "v_hi_gain", "w_lo_cmd_radps",
                   "w_lo_gain", "w_hi_cmd_radps", "w_hi_gain", "v_coast_s", "w_coast_s")
# Every fact key in registry order (scripts/body.py FACT_TYPES plus frames.base and places.parked_at).
ALL_KEYS = (
    tuple(f"drive.{f}" for f in DRIVE_FIELDS) + tuple(f"body.{f}" for f in BODY_FIELDS)
    + tuple(f"lidar.{f}" for f in LIDAR_FIELDS) + tuple(f"camera.{f}" for f in CAMERA_FIELDS)
    + tuple(f"depth.{f}" for f in DEPTH_FIELDS) + tuple(f"gripper.{f}" for f in GRIPPER_FIELDS) + tuple(f"deadband.{f}" for f in DEADBAND_FIELDS)
    + tuple(f"response.{f}" for f in RESPONSE_FIELDS) + ("frames.base", "places.parked_at")
)


# ---------------------------------------------------------------- facts


def declared(value, source="repo:src/bridge.py:3", contains="wheel_base", **extra):
    return {"value": value, "evidence": {"class": "declared", "source": source, "contains": contains, **extra}}


def inferred(value, note="inferred from a sibling robot (test)"):
    return {"value": value, "evidence": {"class": "inferred", "note": note}}


def unknown(**extra):
    return {"value": None, "evidence": {"class": "unknown", **extra}}


def measured(value, source="runs/commissioning/test.json", **extra):
    return {"value": value, "evidence": {"class": "measured", "source": source, **extra}}


def observed(value, source="runs/observed/test.json"):
    return {"value": value, "evidence": {"class": "observed", "source": source}}


def emulated(value, note="ASSUMED: test value"):
    return {"value": value, "evidence": {"class": "emulated", "note": note}}


CALIB_DATA = "runs/calib/test/run.jsonl"  # B0: where a self_measured fact's raw data lives (relative to the root)
CALIB_DATE = "2026-12-03T12:00:00+00:00"


def self_measured(value, method="test sweep", data=CALIB_DATA, date=CALIB_DATE, by=ROBOT, **extra):
    """B0: a value a robot's own (or a peer's) sensor measured; only robots/<id>.self.yaml holds the class."""
    return {"value": value, "evidence": {"class": "self_measured", "method": method, "data": data, "date": date,
                                         "by": by, **extra}}


def policy(value, key="mission.radius_m", **extra):
    """B0: a margin or budget of arena/policy.yaml, named by its dotted key."""
    return {"value": value, "evidence": {"class": "policy", "key": key, **extra}}


# ---------------------------------------------------------------- groups


def _unknowns(fields):
    return {f: unknown() for f in fields}


def drive(**facts):
    item = {"id": "drive", "kind": "differential_drive", **_unknowns(DRIVE_FIELDS),
            "deadband": _unknowns(DEADBAND_FIELDS), "response": _unknowns(RESPONSE_FIELDS)}
    return {**item, **facts}


def lidar(**facts):
    return {"id": "lidar", "kind": "lidar", **_unknowns(LIDAR_FIELDS), **facts}


def camera(**facts):
    return {"id": "camera", "kind": "camera", **_unknowns(CAMERA_FIELDS), **facts}


def depth(**facts):
    return {"id": "depth", "kind": "depth", **_unknowns(DEPTH_FIELDS), **facts}


def gripper(**facts):
    return {"id": "gripper", "kind": "gripper", **_unknowns(GRIPPER_FIELDS), **facts}


def body(**top):
    """A valid camera rover: capture_image is ready, look_wide needs camera.hfov_deg (unknown in the body)."""
    data = {
        "schema": "hive.body.v1",
        "sources": {"repo": {"url": "https://example.invalid/repo", "commit": COMMIT}},
        "identity": {"robot_id": ROBOT, "name": "test rover"},
        "morphology": "wheeled_ground",
        "body": _unknowns(BODY_FIELDS),
        "sensors": [camera(topic=declared("/camera/raw", contains="camera"),
                           type=declared("sensor_msgs/msg/Image", contains="Image"))],
        "actuators": [drive(cmd_topic=declared("/cmd_vel", contains="cmd_vel", note="relative name cmd_vel"),
                            cmd_type=declared("geometry_msgs/msg/Twist", contains="Twist"),
                            wheel_base_m=declared(0.2032, contains="wheel_base = 0.2032"),
                            cmd_qos_depth=inferred(10), pwm_max=inferred(255), holds_last_command=inferred(True))],
        "primitives": ["read", "check_fresh", "snapshot", "timed_move", "stop", "wait"],
        "skills": {
            "capture_image": {"requires": ["snapshot", "camera.topic", "camera.type"]},
            "look_wide": {"requires": ["snapshot", "camera.hfov_deg"]},
        },
        "localization": {"method": "none"},
        "frames": {"base": unknown()},
        "safety": {"v_max_mps": 0.3, "w_max_radps": 2.0, "note": "policy of ours (test)"},
        "places": {"parked_at": unknown()},
        "agenticros": {"kind": "rover", "capabilities": list(CAPABILITIES)},
    }
    return {**data, **copy.deepcopy(top)}


def overlay(kind, facts, robot_id=ROBOT):
    return {"schema": f"hive.body-{kind}.v1", "robot_id": robot_id, "facts": copy.deepcopy(facts)}


def self_overlay(facts, profile="laptop", robot_id=ROBOT):
    """B0: robots/<id>.self.yaml, written by calibration code on one profile's machine."""
    return {"schema": "hive.body-self.v1", "robot_id": robot_id, "profile": profile, "facts": copy.deepcopy(facts)}


# ---------------------------------------------------------------- edits by flat fact key


def fact_path(data, key):
    """Where the fact `key` lives in a parsed body file (a tuple of keys / list indexes)."""
    prefix, field = key.split(".", 1)
    if prefix in ("body", "frames", "places"):
        return (prefix, field)
    if prefix in ("deadband", "response"):
        return ("actuators", _index(data["actuators"], "drive"), prefix, field)
    for group in ("sensors", "actuators"):
        if any(item.get("id") == prefix for item in data[group]):
            return (group, _index(data[group], prefix), field)
    raise KeyError(f"the test body has no {prefix} item")


def _index(items, item_id):
    return next(i for i, item in enumerate(items) if item.get("id") == item_id)


def get_fact(data, key):
    node = data
    for part in fact_path(data, key):
        node = node[part]
    return node


def with_fact(data, key, fact):
    """A deep copy of data with the fact at `key` replaced (or added, e.g. an unregistered field)."""
    out = copy.deepcopy(data)
    *parents, last = fact_path(out, key)
    node = out
    for part in parents:
        node = node[part]
    node[last] = copy.deepcopy(fact)
    return out


def without_fact(data, key):
    out = copy.deepcopy(data)
    *parents, last = fact_path(out, key)
    node = out
    for part in parents:
        node = node[part]
    del node[last]
    return out


_EVIDENCE_FIELDS = ("source", "contains", "note", "method", "data", "date", "by", "key")


def edit_fact(data, key, **changes):
    """value= sets the value, evidence= the class, source/contains/note= evidence fields, anything else a field of
    the fact itself (an unknown key)."""
    fact = copy.deepcopy(get_fact(data, key))
    for name, value in changes.items():
        if name == "value":
            fact["value"] = value
        elif name == "evidence":
            fact["evidence"]["class"] = value
        elif name in _EVIDENCE_FIELDS:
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


def with_top(data, **changes):
    return {**copy.deepcopy(data), **copy.deepcopy(changes)}


def without_top(data, key):
    return {k: v for k, v in copy.deepcopy(data).items() if k != key}


def with_in(data, group, **changes):
    """data with top-level mapping `group` updated by changes."""
    return with_top(data, **{group: {**data[group], **changes}})


# ---------------------------------------------------------------- robots/ dirs


def write_yaml(path, data):
    Path(path).write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return Path(path)


def robots_dir(folder, base=None, measured=None, emulated=None, robot_id=ROBOT, self_file=None):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for suffix, data in ((".yaml", base), (".measured.yaml", measured), (".emulated.yaml", emulated),
                         (".self.yaml", self_file)):
        if data is not None:
            write_yaml(folder / f"{robot_id}{suffix}", data)
    return folder
