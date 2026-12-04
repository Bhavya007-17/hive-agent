"""hive.body.v1: the strict schema of a robot body file and of its two overlays (pydantic v2).

A body file (`robots/<id>.yaml`) groups what a robot is: identity, morphology, the body itself, sensors,
actuators, the primitives it offers, the skills it declares and what each requires, localization, frames, our
safety policy, places, and how its AgenticROS server is configured. Every physical value is a Fact:

    {value: <value or null>, evidence: {class: <evidence class>, source?, contains?, note?}}

Evidence classes (one rule each, see fact_problems):
    declared       read in a pinned source checkout: source `<name>:<path>:<line>[-<line>]` (name a key of sources)
                   and contains (text that occurs in those lines)
    observed       seen on the robot: source (where), no contains
    measured       a commissioning run: source (the run), no contains
    inferred       derived, not read: note (from what), no source / contains
    emulated       ASSUMED for an emulated robot: note starting with "ASSUMED", no source / contains
    unknown        value null, no source / contains; unknown never defaults to a number
    self_measured  B0: measured by the robot's own or a peer's sensor: method, data (a relative path under
                   runs/calib/, the raw data), date (ISO 8601 with a UTC offset) and by (the robot whose sensor
                   measured it); only robots/<id>.self.yaml holds it, and only for SELF_MEASURED_KEYS
    policy         B0: a margin or budget of arena/policy.yaml: key (its dotted key there); numbers only
The fields method, data, date, by belong to self_measured and key to policy; no other class carries them.

Every fact has a stable flat key, the id every consumer uses: the body group gives body.<field>, a sensor or
actuator item gives <item id>.<field>, the drive's nested deadband group gives deadband.<field>, then
frames.<field> and places.<field>. FACT_TYPES lists every key with its value type, in the order of the model
fields. Overlays (`<id>.measured.yaml`, `<id>.emulated.yaml`, B0's `<id>.self.yaml`) hold facts by flat key.

Everything is strict: unknown keys are refused at every level, every fact of a present group must be listed
(unknown is written out, never left out), and value types are checked exactly (an integer is not a bool, a
float is finite). validate_file() returns (model, problems) for any parsed file.
"""
import math
import re
from dataclasses import dataclass
from datetime import datetime
from types import MappingProxyType
from typing import Annotated, Any, ClassVar, Literal, Union

from pydantic import (
    BaseModel, ConfigDict, Field, ValidationError, create_model, field_validator, model_serializer, model_validator,
)

SCHEMA = "hive.body.v1"
MEASURED_SCHEMA = "hive.body-measured.v1"
EMULATED_SCHEMA = "hive.body-emulated.v1"
SELF_SCHEMA = "hive.body-self.v1"

EVIDENCE_CLASSES = ("declared", "observed", "measured", "inferred", "emulated", "unknown", "self_measured", "policy")
FILE_CLASSES = {"body": ("declared", "inferred", "unknown", "policy"), "measured": ("measured", "observed"),
                "emulated": ("emulated",), "self": ("self_measured",)}
FILE_LABELS = {"body": "a body file", "measured": "a measured overlay", "emulated": "an emulated overlay",
               "self": "a self-measured overlay"}
SELF_PROFILES = ("laptop", "desktop")  # the profile a self-measured overlay was measured on (loader.PROFILES)
# B0: the physical response values a robot's own (or a peer's) sensor may measure into <id>.self.yaml, where they
# win over every other class: deadband, gains, coast (the motor time constant), footprint, mounts. Topics, types,
# nodes and frames stay declared / observed only. A key the calibration needs that is not here (a motor sign) is
# added by the phase that measures it.
SELF_MEASURED_KEYS = (
    "deadband.v_start_mps", "deadband.w_start_radps", "deadband.wheel_start_mps",
    "drive.left_gain", "drive.right_gain",
    "drive.motor_time_constant_s",
    "body.length_m", "body.width_m", "body.height_m",
    "lidar.mount_x_m", "lidar.mount_y_m", "lidar.mount_yaw_rad",
    "camera.mount_x_m", "camera.mount_z_m", "camera.pitch_down_deg",
    # B3: scripts/calibrate.py (the camera's roll on the floor, the drive's response group)
    "camera.roll_deg",
    "response.v_sign",
    "response.w_sign",
    "response.v_lo_cmd_mps",
    "response.v_lo_gain",
    "response.v_hi_cmd_mps",
    "response.v_hi_gain",
    "response.w_lo_cmd_radps",
    "response.w_lo_gain",
    "response.w_hi_cmd_radps",
    "response.w_hi_gain",
    "response.v_coast_s",
    "response.w_coast_s",
)
CALIB_DIR = "runs/calib/"  # a self_measured fact's raw data lives under it, relative to the repo root
_POLICY_KEY_RE = re.compile(r"[a-z][a-z0-9_]*(?:\.[a-z][a-z0-9_]*)+")  # hive_agent.policy KEY_PATTERN
MORPHOLOGIES = ("wheeled_ground", "tracked_ground", "multirotor", "fixed_manipulator", "mobile_manipulator")
PRIMITIVES = ("read", "snapshot", "timed_move", "stop", "gripper_set", "nav_goal", "path_check", "save_map", "wait",
              "check_fresh", "behavior")
AGENTICROS_KINDS = ("amr", "arm", "drone", "rover")  # Synapse's robot kinds (core/src/config.ts:206-216)
# The capabilities a generated AgenticROS config may allow (scripts/gen_agenticros_config.py ALLOWLIST).
AGENTICROS_CAPABILITIES = ("behavior", "gripper_set", "list_topics", "nav_goal", "path_check", "save_map",
                           "subscribe_once", "take_snapshot", "timed_move")  # B3: + behavior (hive-rc)
# none: no pose at all; slam: the agent machine's map + pose stack (A6: scan odometry, slam_toolbox, Nav2,
# hive_car_stack pose_publisher) gives /hive/robot_pose and /hive/localization_state in the car's domain;
# tracked (A10): another car's lidar tracks this one (localization.observer names it) and the agent machine's peer
# localizer (hive_car_stack peer_localizer) publishes the same two topics plus /hive/track_state in its domain.
LOCALIZATION_METHODS = ("none", "slam", "tracked")
# A11: the sensor kinds of another robot a peer session (hive_agent.act.agenticros.PeerSensing) reads for a body that
# names them in verification_sources: its camera (the peer tools are ros2_camera_snapshot and ros2_subscribe_once).
VERIFICATION_SENSORS = ("camera",)
# The pseudo-sensors each method gives: (id, kind, topic, type, rate_hz). The topics are the nav stack's
# (scripts/nav_params.py POSE_TOPIC / STATE_TOPIC, cross-checked in scripts/tests); a body sensor id is its kind
# prefix (lidar, camera...), so these ids never collide with one. A tracked robot_pose comes once per measurement
# update (the observer's scan rate, at least 5 Hz while the car is seen): 5.0 is its freshness bound.
_MAP_POSE = (("robot_pose", "pose", "/hive/robot_pose", "geometry_msgs/msg/PoseStamped", 5.0),
             ("localization", "localization", "/hive/localization_state", "std_msgs/msg/String", 5.0))
POSE_SENSORS = MappingProxyType({
    "none": (),
    "slam": _MAP_POSE,
    "tracked": _MAP_POSE + (("track_state", "track", "/hive/track_state", "std_msgs/msg/String", 5.0),),
})

ROBOT_ID_PATTERN = r"[a-z][a-z0-9_]*"
SKILL_NAME_PATTERN = r"[a-z][a-z0-9_]*"
SOURCE_NAME_PATTERN = r"[A-Za-z0-9][A-Za-z0-9_.-]*"
_ROBOT_ID_RE = re.compile(ROBOT_ID_PATTERN)
_SKILL_NAME_RE = re.compile(SKILL_NAME_PATTERN)
_SOURCE_NAME_RE = re.compile(SOURCE_NAME_PATTERN)
_CITATION_RE = re.compile(
    rf"(?P<name>{SOURCE_NAME_PATTERN}):(?P<path>[^:\s]+):(?P<start>[1-9][0-9]*)(?:-(?P<end>[1-9][0-9]*))?"
)
_COMMIT_RE = re.compile(r"[0-9a-f]{7,40}")

# Fields a fact of each evidence class may not carry (declared needs source + contains, see fact_problems).
_SELF_FIELDS = ("method", "data", "date", "by")  # B0: self_measured's own fields
_NEW_FIELDS = _SELF_FIELDS + ("key",)  # B0: the fields no older class carries (key is policy's)
FORBIDDEN_FIELDS = MappingProxyType({
    "declared": _NEW_FIELDS,
    "observed": ("contains",) + _NEW_FIELDS,
    "measured": ("contains",) + _NEW_FIELDS,
    "inferred": ("source", "contains") + _NEW_FIELDS,
    "emulated": ("source", "contains") + _NEW_FIELDS,
    "unknown": ("source", "contains") + _NEW_FIELDS,
    "self_measured": ("source", "contains", "key"),
    "policy": ("source", "contains") + _SELF_FIELDS,
})
EVIDENCE_FIELDS = ("class", "source", "contains", "note") + _NEW_FIELDS


# ------------------------------------------------------------------------------- value checks


def _is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value):
    return _is_int(value) or (isinstance(value, float) and math.isfinite(value))


def _is_text(value):
    return isinstance(value, str) and value.strip() != ""


def _type_name(value):
    return "null" if value is None else type(value).__name__


def _got(value):
    return "got null" if value is None else f"got {_type_name(value)} {value!r}"


TYPE_CHECKS = MappingProxyType({
    "int": _is_int,
    "float": _is_number,
    "bool": lambda v: isinstance(v, bool),
    "str": _is_text,
    "rgb": lambda v: isinstance(v, list) and len(v) == 3 and all(_is_int(c) and 0 <= c <= 255 for c in v),
    "list[str]": lambda v: isinstance(v, list) and all(_is_text(item) for item in v),
})
TYPE_DESCRIPTIONS = MappingProxyType({
    "int": "an integer",
    "float": "a finite number",
    "bool": "a boolean (true / false)",
    "str": "a non-empty string",
    "rgb": "a list of 3 integers 0..255",
    "list[str]": "a list of non-empty strings",
})


def parse_citation(text):
    """(source_name, path, first_line, last_line) of a declared fact's source, None when malformed."""
    match = _CITATION_RE.fullmatch(text) if isinstance(text, str) else None
    if match is None:
        return None
    start = int(match["start"])
    return match["name"], match["path"], start, int(match["end"]) if match["end"] else start


def _citation_problems(text):
    """Format problems of a declared fact's source; whether its name is a key of sources is the body's check."""
    parsed = parse_citation(text)
    if parsed is None:
        return [f"source must look like <source_name>:<path>:<line> or <source_name>:<path>:<line>-<line>, "
                f"got {text!r}"]
    _, path, start, end = parsed
    parts = path.split("/")
    problems = []
    if path.startswith("/") or ".." in parts:
        problems.append(f"source path {path!r} must be relative to the checkout, without '..'")
    if end < start:
        problems.append(f"source line range {start}-{end} is reversed")
    return problems


# ------------------------------------------------------------------------------------- models


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)


class _Sparse(_Model):
    """A model whose optional fields are left out of a dump while unset (an explicit null never validates)."""

    @model_serializer(mode="wrap")
    def _without_unset(self, handler):
        return {key: value for key, value in handler(self).items() if value is not None}


class Evidence(_Sparse):
    """Where a value comes from. `class` is a Python keyword: the attribute is class_ (alias "class")."""

    class_: str = Field(alias="class")
    source: str | None = None
    contains: str | None = None
    note: str | None = None
    method: str | None = None  # B0 self_measured: how it was measured
    data: str | None = None  # B0 self_measured: the raw data, a path under runs/calib/
    date: str | None = None  # B0 self_measured: when, ISO 8601 with a UTC offset
    by: str | None = None  # B0 self_measured: the robot whose sensor measured it
    key: str | None = None  # B0 policy: the dotted key of arena/policy.yaml

    @field_validator("class_", mode="before")
    @classmethod
    def _known_class(cls, value, info):
        context = info.context or {}
        allowed = context.get("classes", EVIDENCE_CLASSES)
        if not isinstance(value, str) or value not in allowed:
            where = f" in {context['label']}" if "label" in context else ""
            raise ValueError(f"evidence {value!r} is not allowed{where} (allowed: {', '.join(allowed)})")
        return value


class Fact(_Model):
    """One physical value and its evidence. TYPE is the value type tag of the subclass (FACT_TYPES)."""

    TYPE: ClassVar[str] = ""
    value: Any
    evidence: Evidence

    @property
    def evidence_class(self):
        return self.evidence.class_

    @property
    def known(self):
        return self.evidence.class_ != "unknown"

    @model_validator(mode="after")
    def _evidence_rules(self):
        problems = fact_problems(self.TYPE, self.value, self.evidence)
        if problems:
            raise ValueError("\n".join(problems))
        return self


def fact_problems(type_tag, value, evidence):
    """The value and evidence rules of one fact (its type tag, its value, its Evidence); empty when it holds."""
    cls_, given = evidence.class_, evidence.model_fields_set
    problems = []
    if cls_ == "unknown":
        if value is not None:
            problems.append(f"value must be null for evidence unknown (unknown never defaults to a number), "
                            f"got {value!r}")
    elif value is None:
        problems.append(f"value must not be null for evidence {cls_}; use evidence class unknown when it is not known")
    elif not TYPE_CHECKS[type_tag](value):
        problems.append(f"value must be {TYPE_DESCRIPTIONS[type_tag]}, got {_type_name(value)} {value!r}")
    problems += [f"{field} is not allowed with evidence {cls_}; remove it"
                 for field in FORBIDDEN_FIELDS[cls_] if field in given]
    if cls_ == "declared":
        if "source" in given and evidence.source is not None:
            problems += _citation_problems(evidence.source)
        else:
            problems.append("declared facts need source '<source_name>:<path>:<line>[-<line>]'")
        if not _is_text(evidence.contains):
            problems.append("declared facts need contains: non-empty text that occurs in the cited lines")
    if cls_ == "measured" and not _is_text(evidence.source):
        problems.append("measured facts need source: the commissioning run the value came from")
    if cls_ == "observed" and not _is_text(evidence.source):
        problems.append("observed facts need source: where on the robot the value was seen")
    if cls_ == "self_measured":
        problems += _self_measured_problems(evidence)
    if cls_ == "policy":
        if not _is_text(evidence.key):
            problems.append("policy facts need key: the dotted key of arena/policy.yaml that holds the value")
        elif not _POLICY_KEY_RE.fullmatch(evidence.key):
            problems.append(f"key must be a dotted key of arena/policy.yaml (group.name), got {evidence.key!r}")
        if type_tag not in ("int", "float"):
            problems.append(f"a policy value is a number (a margin or a budget); this fact is {type_tag}, so it "
                            "cannot be policy")
    note = evidence.note
    if cls_ == "inferred" and not _is_text(note):
        problems.append("inferred facts need a note saying what the value is inferred from")
    elif cls_ == "emulated" and not (_is_text(note) and note.startswith("ASSUMED")):
        problems.append("emulated facts need a note starting with 'ASSUMED' that says what the value stands for")
    elif "note" in given and not _is_text(note):
        problems.append(f"note must be a non-empty string, got {note!r}")
    return problems


def _calib_data_problem(data):
    """None when data is a relative POSIX path of a file or folder under runs/calib/, else the problem."""
    parts = data.split("/")
    if (data.startswith(CALIB_DIR) and len(data) > len(CALIB_DIR) and ".." not in parts and "" not in parts[2:]
            and "\\" not in data):
        return None
    return f"data must be a relative path under {CALIB_DIR} (the raw data of the measurement), got {data!r}"


def _date_problem(date):
    try:
        parsed = datetime.fromisoformat(date)
    except ValueError:
        parsed = None
    if parsed is None or parsed.tzinfo is None:
        return f"date must be an ISO 8601 time with a UTC offset (2026-12-03T12:00:00Z), got {date!r}"
    return None


def _self_measured_problems(evidence):
    """B0: method, data under runs/calib/, date and by, each present and well formed."""
    problems = []
    for field, what in (("method", "how it was measured"), ("data", f"the raw data, a path under {CALIB_DIR}"),
                        ("date", "when, ISO 8601 with a UTC offset"), ("by", "the robot whose sensor measured it")):
        value = getattr(evidence, field)
        if not _is_text(value):
            problems.append(f"self_measured facts need {field}: {what}")
            continue
        problem = {"data": _calib_data_problem, "date": _date_problem}.get(field, lambda _: None)(value)
        if field == "by" and not _ROBOT_ID_RE.fullmatch(value):
            problem = f"by must be a robot id (^{ROBOT_ID_PATTERN}$), got {value!r}"
        problems += [problem] if problem else []
    return problems


class IntFact(Fact):
    TYPE: ClassVar[str] = "int"


class FloatFact(Fact):
    TYPE: ClassVar[str] = "float"


class StrFact(Fact):
    TYPE: ClassVar[str] = "str"


class BoolFact(Fact):
    TYPE: ClassVar[str] = "bool"


class StrListFact(Fact):
    TYPE: ClassVar[str] = "list[str]"


class RgbFact(Fact):
    TYPE: ClassVar[str] = "rgb"


class BodyGroup(_Model):
    length_m: FloatFact
    width_m: FloatFact
    height_m: FloatFact
    color_rgb: RgbFact


class Deadband(_Model):
    """Deadband commissioning results (scripts/measure_deadband.py): the cmd guard's per-wheel floor."""

    v_start_mps: FloatFact
    w_start_radps: FloatFact
    wheel_start_mps: FloatFact


class Response(_Model):
    """B3: the drive's self-measured response (scripts/calibrate.py; values only in robots/<id>.self.yaml).
    v_sign / w_sign: +1 when visual odometry saw a +v command move the robot forward (along the floor track of the
    camera's optical axis) / a +w command turn it counter-clockwise seen from above, -1 when the other way.
    *_lo_* / *_hi_*: two command levels and the gain there (achieved / commanded, rest to rest over one timed step).
    v_coast_s / w_coast_s: the distance / angle the robot still moved after a stop command, divided by the speed it
    had: what a controller that stops on the newest odometry reading must allow for (motor lag, command and
    odometry delays together)."""

    v_sign: IntFact
    w_sign: IntFact
    v_lo_cmd_mps: FloatFact
    v_lo_gain: FloatFact
    v_hi_cmd_mps: FloatFact
    v_hi_gain: FloatFact
    w_lo_cmd_radps: FloatFact
    w_lo_gain: FloatFact
    w_hi_cmd_radps: FloatFact
    w_hi_gain: FloatFact
    v_coast_s: FloatFact
    w_coast_s: FloatFact


class LidarSensor(_Model):
    id: Literal["lidar"]
    kind: Literal["lidar"]
    topic: StrFact
    type: StrFact
    qos_depth: IntFact
    node: StrFact
    frame_id: StrFact
    services: StrListFact
    invalid_is_inf: BoolFact
    beams: IntFact
    angle_min_rad: FloatFact
    angle_max_rad: FloatFact
    range_min_m: FloatFact
    range_max_m: FloatFact
    intensity_valid: FloatFact
    rate_hz: FloatFact
    sample_rate_hz: FloatFact
    min_detect_m: FloatFact
    noise_sigma_m: FloatFact
    dropout_prob: FloatFact
    mount_x_m: FloatFact
    mount_y_m: FloatFact
    mount_yaw_rad: FloatFact


class CameraSensor(_Model):
    id: Literal["camera"]
    kind: Literal["camera"]
    topic: StrFact
    type: StrFact
    node: StrFact
    frame_id: StrFact
    qos_depth: IntFact
    width: IntFact
    height: IntFact
    encoding: StrFact
    rate_hz: FloatFact
    hfov_deg: FloatFact
    mount_x_m: FloatFact
    mount_z_m: FloatFact
    pitch_down_deg: FloatFact
    roll_deg: FloatFact  # B3: the camera's roll about its optical axis, from the floor plane (scripts/calibrate.py)
    noise_sigma: FloatFact


class DepthSensor(_Model):
    """B1: a depth camera's image stream (sensor_msgs/Image, e.g. 16UC1 in mm) and its camera_info. Its pose relative
    to the colour camera is the driver's extrinsics, not a fact here. B2: registered_topic / registered_info_topic
    are the depth stream registered to the colour camera (same frame, size and intrinsics as the colour image; the
    RealSense's aligned_depth_to_color with align_depth.enable set at runtime), the stream perception reads."""

    id: Literal["depth"]
    kind: Literal["depth"]
    topic: StrFact
    type: StrFact
    node: StrFact
    frame_id: StrFact
    qos_depth: IntFact
    width: IntFact
    height: IntFact
    encoding: StrFact
    rate_hz: FloatFact
    hfov_deg: FloatFact
    info_topic: StrFact
    registered_topic: StrFact
    registered_info_topic: StrFact


class DriveActuator(_Model):
    id: Literal["drive"]
    kind: Literal["differential_drive"]
    cmd_topic: StrFact
    cmd_type: StrFact
    cmd_qos_depth: IntFact
    bridge_node: StrFact
    debug_topics: StrListFact
    wheel_base_m: FloatFact
    pwm_full_scale_mps: FloatFact
    pwm_max: IntFact
    holds_last_command: BoolFact
    pwm_start: IntFact
    pwm_dead: IntFact
    top_speed_mps: FloatFact
    left_gain: FloatFact
    right_gain: FloatFact
    motor_time_constant_s: FloatFact
    deadband: Deadband
    response: Response  # B3


class GripperActuator(_Model):
    id: Literal["gripper"]
    kind: Literal["gripper"]
    topic: StrFact
    type: StrFact
    open_value: BoolFact
    position_topic: StrFact  # A9: the Hive backend's second gripper interface; no skill or primitive uses it
    position_type: StrFact
    node: StrFact
    qos_depth: IntFact
    starts_open: BoolFact
    actuation_s: FloatFact
    jaw_x_min_m: FloatFact
    jaw_x_max_m: FloatFact
    jaw_half_width_m: FloatFact


Sensor = Annotated[Union[LidarSensor, CameraSensor, DepthSensor], Field(discriminator="kind")]
Actuator = Annotated[Union[DriveActuator, GripperActuator], Field(discriminator="kind")]
SENSOR_MODELS = (LidarSensor, CameraSensor, DepthSensor)
ACTUATOR_MODELS = (DriveActuator, GripperActuator)


class Frames(_Model):
    base: StrFact


class Places(_Model):
    """parked_at is a Hive location id: where the robot is until localization exists."""

    parked_at: StrFact


def _text(value, what="must be a non-empty string"):
    if not _is_text(value):
        raise ValueError(f"{what}, {_got(value)}")
    return value


def _unique(values, what):
    seen = set()
    for value in values:
        if value in seen:
            raise ValueError(f"{what} {value} is listed twice")
        seen.add(value)
    return values


class Source(_Sparse):
    url: str
    commit: str
    note: str | None = None

    @field_validator("url", mode="before")
    @classmethod
    def _https(cls, value):
        if not (isinstance(value, str) and value.startswith("https://") and len(value) > len("https://")):
            raise ValueError(f"must be an https:// URL string, {_got(value)}")
        return value

    @field_validator("commit", mode="before")
    @classmethod
    def _commit(cls, value):
        if not (isinstance(value, str) and _COMMIT_RE.fullmatch(value)):
            raise ValueError(f"must be a git commit hash of 7 to 40 lowercase hex digits (quote it in YAML), "
                             f"{_got(value)}")
        return value

    @field_validator("note", mode="before")
    @classmethod
    def _note(cls, value):
        return _text(value)


class Identity(_Model):
    robot_id: str
    name: str

    @field_validator("robot_id")
    @classmethod
    def _robot_id(cls, value):
        if not _ROBOT_ID_RE.fullmatch(value):
            raise ValueError(f"must match ^{ROBOT_ID_PATTERN}$, got {value!r}")
        return value

    @field_validator("name", mode="before")
    @classmethod
    def _name(cls, value):
        return _text(value)


class Skill(_Model):
    """requires: primitive names the body lists and fact keys of the body; an unknown fact makes it not ready."""

    requires: list[str]

    @field_validator("requires")
    @classmethod
    def _requires(cls, values):
        seen = set()
        for value in values:
            if value in seen:
                raise ValueError(f"lists {value!r} twice")
            seen.add(value)
        return values


class Localization(_Sparse):
    method: Literal[LOCALIZATION_METHODS]
    observer: str | None = None  # tracked only: the robot_id of the car whose lidar tracks this one
    note: str | None = None

    @field_validator("observer")
    @classmethod
    def _observer(cls, value):
        if not _ROBOT_ID_RE.fullmatch(value):
            raise ValueError(f"must match ^{ROBOT_ID_PATTERN}$, got {value!r}")
        return value

    @field_validator("note", mode="before")
    @classmethod
    def _note(cls, value):
        return _text(value)

    @model_validator(mode="after")
    def _observer_for_tracked(self):
        if self.method == "tracked" and self.observer is None:
            raise ValueError("method tracked needs observer")
        if self.method != "tracked" and self.observer is not None:
            raise ValueError(f"observer is for method tracked only, got method {self.method}")
        return self


def _cap(value, unit):
    if not (_is_number(value) and value > 0):
        raise ValueError(f"must be a finite number > 0 ({unit}), {_got(value)}")
    return value


class Safety(_Model):
    """Our speed caps (a policy, not a car property): plain numbers, read by the cmd guard's params."""

    v_max_mps: float
    w_max_radps: float
    note: str

    @field_validator("v_max_mps", mode="before")
    @classmethod
    def _v(cls, value):
        return _cap(value, "m/s")

    @field_validator("w_max_radps", mode="before")
    @classmethod
    def _w(cls, value):
        return _cap(value, "rad/s")

    @field_validator("note", mode="before")
    @classmethod
    def _note(cls, value):
        return _text(value)


class AgenticRos(_Model):
    kind: Literal[AGENTICROS_KINDS]
    capabilities: list[Literal[AGENTICROS_CAPABILITIES]]

    @field_validator("capabilities")
    @classmethod
    def _unique_capabilities(cls, values):
        return _unique(values, "capability")


class VerificationSource(_Model):
    """A11: another robot's sensor that checks this body's work (a pick or a place) from outside, read-only."""

    robot: str
    sensor: Literal[VERIFICATION_SENSORS]

    @field_validator("robot")
    @classmethod
    def _robot(cls, value):
        if not _ROBOT_ID_RE.fullmatch(value):
            raise ValueError(f"must match ^{ROBOT_ID_PATTERN}$, got {value!r}")
        return value


class Body(_Sparse):
    """One robot body file (hive.body.v1), or a body with its overlays applied. verification_sources (A11) is its
    only optional key, left out of a dump while absent: a body without it keeps its digest."""

    schema_: Literal[SCHEMA] = Field(alias="schema")
    sources: dict[str, Source]
    identity: Identity
    morphology: Literal[MORPHOLOGIES]
    body: BodyGroup
    sensors: list[Sensor]
    actuators: list[Actuator]
    primitives: list[Literal[PRIMITIVES]]
    skills: dict[str, Skill]
    localization: Localization
    frames: Frames
    safety: Safety
    places: Places
    agenticros: AgenticRos
    verification_sources: list[VerificationSource] | None = None

    @field_validator("verification_sources")
    @classmethod
    def _verification_sources(cls, values):
        if values is None:
            raise ValueError("must be a list of {robot, sensor}, not null: leave it out")
        if not values:
            raise ValueError("must not be empty: leave it out")
        return values

    @field_validator("sources")
    @classmethod
    def _source_names(cls, sources):
        for name in sources:
            if not _SOURCE_NAME_RE.fullmatch(name):
                raise ValueError(f"source name {name!r} must match ^{SOURCE_NAME_PATTERN}$")
        return sources

    @field_validator("skills")
    @classmethod
    def _skill_names(cls, skills):
        for name in skills:
            if not _SKILL_NAME_RE.fullmatch(name):
                raise ValueError(f"skill name {name!r} must match ^{SKILL_NAME_PATTERN}$")
        return skills

    @field_validator("primitives")
    @classmethod
    def _unique_primitives(cls, values):
        return _unique(values, "primitive")

    @model_validator(mode="after")
    def _body_rules(self):
        problems = body_problems(self)
        if problems:
            raise ValueError("\n".join(problems))
        return self


def body_problems(body):
    """The rules across groups: kinds unique, morphology, skill requirements, declared sources are listed, a
    tracked body's observer is another robot, a verification source is another robot's and is listed once."""
    problems = []
    if body.localization.observer == body.identity.robot_id:
        problems.append(f"localization.observer {body.localization.observer!r} is this robot: "
                        "a body cannot track itself")
    pairs = [(source.robot, source.sensor) for source in body.verification_sources or ()]
    problems += [f"verification source {robot} {sensor} is listed twice"
                 for robot, sensor in dict.fromkeys(pairs) if pairs.count((robot, sensor)) > 1]
    problems += [f"verification source {robot!r} is this robot: a body reads its own sensors itself"
                 for robot in dict.fromkeys(robot for robot, _ in pairs) if robot == body.identity.robot_id]
    for group, items in (("sensor", body.sensors), ("actuator", body.actuators)):
        kinds = [item.kind for item in items]
        problems += [f"{group} kind {kind} is listed twice (kinds are unique)"
                     for kind in dict.fromkeys(kinds) if kinds.count(kind) > 1]
    present = features(body)
    if body.morphology == "wheeled_ground" and "drive" not in present:
        problems.append("morphology wheeled_ground needs a drive actuator (kind differential_drive)")
    facts = flatten(body)
    for name, skill in body.skills.items():
        for entry in skill.requires:
            if entry in PRIMITIVES:
                if entry not in body.primitives:
                    problems.append(f"skill {name} requires primitive {entry}, which primitives does not list")
            elif entry in FACT_MODELS:
                if entry not in facts:
                    problems.append(f"skill {name} requires {entry}, but the body has no {feature_of(entry)}")
            else:
                problems.append(f"skill {name} requires {entry!r}, which is neither a primitive nor a fact key")
    known = ", ".join(sorted(body.sources)) or "none"
    for key, fact in facts.items():
        parsed = parse_citation(fact.evidence.source) if fact.evidence_class == "declared" else None
        if parsed is not None and parsed[0] not in body.sources:
            problems.append(f"fact {key!r}: source name {parsed[0]!r} is not a key of sources ({known})")
    return problems


# ----------------------------------------------------------------------------- the fact registry

# (key prefix, the model holding the group's facts), in registry order.
_GROUPS = (("drive", DriveActuator), ("body", BodyGroup), ("lidar", LidarSensor), ("camera", CameraSensor),
           ("depth", DepthSensor), ("gripper", GripperActuator), ("deadband", Deadband), ("response", Response),
           ("frames", Frames),
           ("places", Places))
FACT_MODELS = MappingProxyType({
    f"{prefix}.{name}": field.annotation
    for prefix, model in _GROUPS
    for name, field in model.model_fields.items()
    if isinstance(field.annotation, type) and issubclass(field.annotation, Fact)
})
FACT_TYPES = MappingProxyType({key: model.TYPE for key, model in FACT_MODELS.items()})
_ORDER = {key: index for index, key in enumerate(FACT_MODELS)}
# The prefix of an item's keys: its id, fixed per kind (a discriminator tag in a validation error's location).
_ITEM_PREFIX = {"lidar": "lidar", "camera": "camera", "differential_drive": "drive", "gripper": "gripper",
                "depth": "depth"}
_FEATURE_OF_PREFIX = {"drive": "drive", "deadband": "drive", "response": "drive", "lidar": "lidar", "camera": "camera",
                      "gripper": "gripper", "depth": "depth"}


_DRIVE_GROUPS = ("deadband", "response")  # the drive's nested groups: <group>.<field> keys


def fact_keys():
    """Every fact key, in registry order (the order of the model fields)."""
    return tuple(FACT_MODELS)


def _groups(body):
    """{key prefix: the model holding that group's facts} of a body: only the groups it has."""
    groups = {"body": body.body, "frames": body.frames, "places": body.places}
    for item in list(body.sensors) + list(body.actuators):
        groups[item.id] = item
        if isinstance(item, DriveActuator):
            groups["deadband"] = item.deadband
            groups["response"] = item.response
    return groups


def flatten(body):
    """{fact key: Fact} of a body in registry order; keys of groups the body lacks are absent."""
    groups = _groups(body)
    out = {}
    for key in FACT_MODELS:
        prefix, field = key.split(".", 1)
        if prefix in groups:
            out[key] = getattr(groups[prefix], field)
    return out


def features(body):
    """The ids of a body's sensors and actuators."""
    return tuple(item.id for item in list(body.sensors) + list(body.actuators))


def fact_path(body_dump, key):
    """Where fact `key` lives in a body's dump (keys / list indexes), None when the body lacks its group."""
    prefix, field = key.split(".", 1)
    if prefix in ("body", "frames", "places"):
        return (prefix, field)
    nested = prefix in _DRIVE_GROUPS
    item_id = "drive" if nested else prefix
    for group in ("sensors", "actuators"):
        for index, item in enumerate(body_dump[group]):
            if item["id"] == item_id:
                return (group, index, prefix, field) if nested else (group, index, field)
    return None


def feature_of(key):
    """The sensor or actuator id a fact key belongs to, None for the body, frames and places groups."""
    return _FEATURE_OF_PREFIX.get(key.split(".", 1)[0])


# ------------------------------------------------------------------------------------- overlays


class _OverlayFacts(_Model):
    """Base of the overlay facts model: one optional field per fact key (alias = the flat key)."""

    @model_validator(mode="after")
    def _not_empty(self):
        if not self.model_fields_set:
            raise ValueError("must be a non-empty mapping of fact key -> {value, evidence}")
        return self


OverlayFacts = create_model(
    "OverlayFacts", __base__=_OverlayFacts,
    **{key.replace(".", "__"): (model, Field(default=None, alias=key)) for key, model in FACT_MODELS.items()},
)


class MeasuredOverlay(_Model):
    schema_: Literal[MEASURED_SCHEMA] = Field(alias="schema")
    robot_id: str
    facts: OverlayFacts


class EmulatedOverlay(_Model):
    schema_: Literal[EMULATED_SCHEMA] = Field(alias="schema")
    robot_id: str
    facts: OverlayFacts


class SelfOverlay(_Model):
    """B0: robots/<id>.self.yaml, written only by calibration code, on the machine of one profile. profile says
    which: the loader applies it on that profile only (a laptop's self-measurement read emulated sensors)."""

    schema_: Literal[SELF_SCHEMA] = Field(alias="schema")
    robot_id: str
    profile: Literal[SELF_PROFILES]
    # B3: the digest of the body this calibration measured (load_body(..., with_self=False).digest); a calibration
    # from another body_digest is due again (hive_agent.calib.overlay.calibration_due). Absent: due.
    body_digest: str | None = None
    facts: OverlayFacts

    @model_validator(mode="after")
    def _physical_response_values_only(self):
        keys = [OverlayFacts.model_fields[name].alias for name in self.facts.model_fields_set]
        problems = [f"fact {key!r}: not a physical response value; a self-measured overlay holds only "
                    f"{', '.join(SELF_MEASURED_KEYS)} (topics, types, nodes and frames stay declared / observed)"
                    for key in sorted(keys, key=_ORDER.get) if key not in SELF_MEASURED_KEYS]
        if problems:
            raise ValueError("\n".join(problems))
        return self


def overlay_facts(overlay):
    """{fact key: Fact} of an overlay model, in registry order."""
    facts = overlay.facts
    keys = sorted((OverlayFacts.model_fields[name].alias for name in facts.model_fields_set), key=_ORDER.get)
    return {key: getattr(facts, key.replace(".", "__")) for key in keys}


# ------------------------------------------------------------------------------- error messages


def _where(loc):
    """A location as text: sensors[0].topic; discriminator tags of sensors / actuators left out."""
    text = ""
    for index, part in enumerate(loc):
        if isinstance(part, int):
            text += f"[{part}]"
        elif index == 2 and loc[0] in ("sensors", "actuators") and part in _ITEM_PREFIX:
            continue
        else:
            text += f".{part}" if text else str(part)
    return text


def _fact_loc(loc):
    """(fact key, the rest of loc) when loc points into a fact (or a fact field of a group), else None."""
    if len(loc) >= 2 and loc[0] in ("body", "frames", "places", "facts") and isinstance(loc[1], str):
        return (loc[1] if loc[0] == "facts" else f"{loc[0]}.{loc[1]}"), loc[2:]
    if len(loc) >= 4 and loc[0] in ("sensors", "actuators") and isinstance(loc[1], int) and loc[2] in _ITEM_PREFIX:
        field = loc[3]
        if field in _DRIVE_GROUPS and loc[2] == "differential_drive" and len(loc) >= 5:
            return f"{field}.{loc[4]}", loc[5:]
        if field in ("id", "kind") + _DRIVE_GROUPS:
            return None
        return f"{_ITEM_PREFIX[loc[2]]}.{field}", loc[4:]
    return None


def _lines(message):
    return message.removeprefix("Value error, ").split("\n")


def _fact_error(key, rest, error):
    kind, value = error["type"], error.get("input")
    where = f"fact {key!r}"
    if kind == "extra_forbidden":
        if not rest:
            return [f"{where}: not a registered fact key (COMMON contract 2); check the spelling"]
        if rest[0] == "evidence":
            return [f"{where}: unknown key {rest[-1]!r} in evidence (allowed: {', '.join(EVIDENCE_FIELDS)})"]
        return [f"{where}: unknown key {rest[-1]!r} (allowed: value, evidence)"]
    if kind == "missing":
        if not rest:
            return [f"{where}: missing; every fact of a group is listed (an unknown one as "
                    "{value: null, evidence: {class: unknown}})"]
        suffix = " in evidence" if rest[0] == "evidence" and len(rest) > 1 else ""
        return [f"{where}: missing key {rest[-1]!r}{suffix}"]
    if kind in ("model_type", "dict_type", "model_attributes_type"):
        if not rest:
            return [f"{where}: must be a mapping with value and evidence, {_got(value)}"]
        return [f"{where}: {'.'.join(map(str, rest))} must be a mapping, {_got(value)}"]
    if kind == "value_error":
        return [f"{where}: {line}" for line in _lines(error["msg"])]
    if kind == "string_type":
        return [f"{where}: {rest[-1]} must be a non-empty string, {_got(value)}"]
    return [f"{where}: {'.'.join(map(str, rest))}: {error['msg']}"]


def _error(error):
    loc, kind, value = tuple(error["loc"]), error["type"], error.get("input")
    fact = _fact_loc(loc)
    if fact is not None:
        return _fact_error(*fact, error)
    where = _where(loc)
    if not loc:
        if kind in ("model_type", "dict_type", "model_attributes_type"):
            return [f"top level must be a mapping, got {_type_name(value)}"]
        return _lines(error["msg"])
    if kind in ("extra_forbidden", "missing"):
        what = "unknown key" if kind == "extra_forbidden" else "missing key"
        return [f"{what} {loc[-1]!r} at top level"] if len(loc) == 1 else [f"{_where(loc[:-1])}: {what} {loc[-1]!r}"]
    if kind == "literal_error":
        expected = error["ctx"]["expected"]
        choice = "" if expected.count("'") == 2 else "one of "
        return [f"{where} must be {choice}{expected}, got {value!r}"]
    if kind in ("model_type", "dict_type", "model_attributes_type"):
        return [f"{where} must be a mapping, got {_type_name(value)}"]
    if kind == "list_type":
        return [f"{where} must be a list, got {_type_name(value)}"]
    if kind == "union_tag_invalid":
        return [f"{where}: kind {error['ctx']['tag']!r} is not one of {error['ctx']['expected_tags']}"]
    if kind == "union_tag_not_found":
        return [f"{where}: missing key 'kind'"]
    if kind == "string_type":
        return [f"{where} must be a non-empty string, {_got(value)}"]
    if kind == "value_error":
        return [f"{where} {line}" if line.startswith("must ") else f"{where}: {line}" for line in _lines(error["msg"])]
    return [f"{where}: {error['msg']}, {_got(value)}"]


def format_errors(exc):
    """The problems of a pydantic ValidationError as lines in the vocabulary of the body files."""
    return [line for error in exc.errors() for line in _error(error)]


# ------------------------------------------------------------------------------------- validating

_FILE_MODELS = {"body": Body, "measured": MeasuredOverlay, "emulated": EmulatedOverlay, "self": SelfOverlay}


def _stem_problems(data, kind, robot_id):
    if robot_id is None or not isinstance(data, dict):
        return []
    holder = data.get("identity") if kind == "body" else data
    if not isinstance(holder, dict) or "robot_id" not in holder or holder["robot_id"] == robot_id:
        return []
    return [f"robot_id must equal the file name stem {robot_id!r}, got {holder['robot_id']!r}"]


def validate_file(data, kind, robot_id=None):
    """(model, []) of a parsed file of one kind (body, measured, emulated, self), or (None, problems).

    robot_id, when given, is the file name stem the file's robot_id must equal.
    """
    if kind not in _FILE_MODELS:
        raise ValueError(f"file kind must be one of {', '.join(_FILE_MODELS)}, got {kind!r}")
    problems = _stem_problems(data, kind, robot_id)
    context = {"classes": FILE_CLASSES[kind], "label": FILE_LABELS[kind]}
    try:
        model = _FILE_MODELS[kind].model_validate(data, context=context)
    except ValidationError as exc:
        return None, problems + format_errors(exc)
    return (None, problems) if problems else (model, [])


def validate_overlaid(data):
    """(Body, []) of a body dump with overlays applied (every evidence class allowed), or (None, problems)."""
    try:
        return Body.model_validate(data, context={"classes": EVIDENCE_CLASSES}), []
    except ValidationError as exc:
        return None, format_errors(exc)


# ------------------------------------------------------------------------------- sanity of values

POSITIVE_FACTS = (
    "drive.cmd_qos_depth", "drive.wheel_base_m", "drive.pwm_full_scale_mps", "drive.pwm_max", "drive.top_speed_mps",
    "drive.left_gain", "drive.right_gain", "body.length_m", "body.width_m", "body.height_m", "lidar.qos_depth",
    "lidar.range_max_m", "lidar.rate_hz", "lidar.sample_rate_hz", "camera.qos_depth", "camera.width",
    "camera.height", "camera.rate_hz", "camera.mount_z_m", "gripper.qos_depth", "gripper.jaw_half_width_m",
    "deadband.v_start_mps", "deadband.w_start_radps", "deadband.wheel_start_mps",
    "depth.qos_depth", "depth.width", "depth.height", "depth.rate_hz",
    "response.v_lo_cmd_mps", "response.v_lo_gain", "response.v_hi_cmd_mps", "response.v_hi_gain",
    "response.w_lo_cmd_radps", "response.w_lo_gain", "response.w_hi_cmd_radps", "response.w_hi_gain",
)
NON_NEGATIVE_FACTS = (
    "drive.motor_time_constant_s", "lidar.range_min_m", "lidar.intensity_valid", "lidar.min_detect_m",
    "lidar.noise_sigma_m", "camera.noise_sigma", "gripper.actuation_s",
    "response.v_coast_s", "response.w_coast_s",
)
SIGN_FACTS = ("response.v_sign", "response.w_sign")  # B3: +1 or -1
ORDERED_FACTS = (
    ("drive.pwm_dead", "drive.pwm_start", "<="),
    ("drive.pwm_start", "drive.pwm_max", "<="),
    ("drive.pwm_dead", "drive.pwm_max", "<"),
    ("lidar.range_min_m", "lidar.range_max_m", "<"),
    ("lidar.angle_min_rad", "lidar.angle_max_rad", "<"),
    ("gripper.jaw_x_min_m", "gripper.jaw_x_max_m", "<"),
)


def sanity_problems(values):
    """Sanity problems of fact values (key -> value); keys without a numeric value are not checked."""
    def number(key):
        value = values.get(key)
        return value if _is_number(value) else None

    problems = [f"fact {k!r}: value must be > 0, got {number(k)!r}"
                for k in POSITIVE_FACTS if number(k) is not None and number(k) <= 0]
    problems += [f"fact {k!r}: value must be >= 0, got {number(k)!r}"
                 for k in NON_NEGATIVE_FACTS if number(k) is not None and number(k) < 0]
    for low, high, op in ORDERED_FACTS:
        a, b = number(low), number(high)
        if a is not None and b is not None and not (a <= b if op == "<=" else a < b):
            problems.append(f"{low} ({a!r}) must be {op} {high} ({b!r})")
    problems += [f"fact {key!r}: value must be +1 or -1, got {values[key]!r}"
                 for key in SIGN_FACTS if values.get(key) is not None and values[key] not in (1, -1)]
    beams, dropout = (number(k) for k in ("lidar.beams", "lidar.dropout_prob"))
    if beams is not None and beams < 2:
        problems.append(f"fact 'lidar.beams': value must be >= 2, got {beams!r}")
    if dropout is not None and not 0 <= dropout <= 1:
        problems.append(f"fact 'lidar.dropout_prob': value must be a probability in [0, 1], got {dropout!r}")
    for key in ("camera.hfov_deg", "depth.hfov_deg"):
        hfov = number(key)
        if hfov is not None and not 0 < hfov < 180:
            problems.append(f"fact {key!r}: value must be in (0, 180) degrees for a pinhole camera, got {hfov!r}")
    return problems


# ---------------------------------------------------------------------------- primitive bindings


@dataclass(frozen=True)
class Binding:
    """What a primitive needs: an allowed AgenticROS capability, a feature, facts of it that are known, and a
    localization method (the nav primitives run against the agent machine's map stack)."""

    capability: str | None
    feature: str | None
    facts: tuple[str, ...]
    localization: str | None = None
    also: tuple[str, ...] = ()  # further features the primitive needs (no facts of theirs are checked)


PRIMITIVE_BINDINGS = MappingProxyType({
    "read": Binding("subscribe_once", None, ()),
    "check_fresh": Binding("subscribe_once", None, ()),
    "snapshot": Binding("take_snapshot", "camera", ("camera.topic", "camera.type")),
    "timed_move": Binding("timed_move", "drive", ("drive.cmd_topic", "drive.cmd_type", "drive.wheel_base_m")),
    "stop": Binding(None, "drive", ("drive.cmd_topic", "drive.cmd_type")),  # ros2_estop -> cmd_vel binding -> guard
    "gripper_set": Binding("gripper_set", "gripper", ("gripper.topic", "gripper.type")),
    "wait": Binding(None, None, ()),  # local to the instance
    # A6: Nav2 / slam_toolbox in the car's domain on the agent machine; Nav2 drives only through the cmd guard
    # (/hive/cmd_vel_nav). navigate_to_place stays excluded (gen_agenticros_config.py EXCLUDED_BUILTINS).
    "nav_goal": Binding("nav_goal", "drive", ("drive.cmd_topic", "drive.cmd_type"), "slam", also=("lidar",)),
    "path_check": Binding("path_check", "lidar", ("lidar.topic", "lidar.type"), "slam"),
    "save_map": Binding("save_map", "lidar", ("lidar.topic", "lidar.type"), "slam"),
    # B3: turn / drive closed-loop on visual odometry in the behaviour node on the agent machine (car's domain),
    # reached through ros2_service_call (/hive/behavior/start, /hive/behavior/cancel) and ros2_subscribe_once
    # (/hive/behavior/state); it streams to the guard's /hive/cmd_vel_nav. VO needs the camera and its depth.
    "behavior": Binding("behavior", "drive", ("drive.cmd_topic", "drive.cmd_type"), also=("camera", "depth")),
})
# A10: the bindings a localization method changes. A tracked body's Nav2 runs on the peer localizer's pose and the
# observer's static map (scripts/nav_params.py, localization tracked): nav_goal needs no lidar of its own and
# path_check plans on that map. save_map stays slam only: a tracked body has no map of its own to save.
METHOD_BINDINGS = MappingProxyType({
    ("nav_goal", "tracked"): Binding("nav_goal", "drive", ("drive.cmd_topic", "drive.cmd_type"), "tracked"),
    ("path_check", "tracked"): Binding("path_check", None, (), "tracked"),
})
_FEATURE_KIND = {"camera": "sensor", "lidar": "sensor", "depth": "sensor", "drive": "actuator", "gripper": "actuator"}


def binding_of(name, method):
    """The binding of a primitive on a body with this localization method."""
    return METHOD_BINDINGS.get((name, method), PRIMITIVE_BINDINGS[name])


def _binding_methods(name):
    default = PRIMITIVE_BINDINGS[name].localization
    return [default] + [m for (n, m) in METHOD_BINDINGS if n == name and m != default]


def binding_problems(body):
    """Problems of the listed primitives whose binding does not exist on this (overlaid) body."""
    facts, present = flatten(body), features(body)
    problems = []
    for name in body.primitives:
        binding = binding_of(name, body.localization.method)
        needs = []
        if binding.capability is not None and binding.capability not in body.agenticros.capabilities:
            needs.append(f"{binding.capability} in agenticros.capabilities")
        if binding.localization is not None and body.localization.method != binding.localization:
            needs.append(f"localization.method {' or '.join(_binding_methods(name))}")
        needs += [f"a {feature} {_FEATURE_KIND[feature]}" for feature in binding.also if feature not in present]
        if binding.feature is not None and binding.feature not in present:
            needs.append(f"a {binding.feature} {_FEATURE_KIND[binding.feature]}")
        else:
            needs += [f"{key} known (it is unknown)" for key in binding.facts if not facts[key].known]
        if needs:
            problems.append(f"primitive {name!r} has no binding: it needs {', '.join(needs)}")
    return problems


def required_facts(body):
    """{fact key: what requires it} of the facts a body's skills and listed primitives' bindings require."""
    facts = flatten(body)
    out = {}
    for name, skill in body.skills.items():
        for entry in skill.requires:
            if entry in facts:
                out.setdefault(entry, []).append(f"skill {name}")
    for name in body.primitives:
        binding = binding_of(name, body.localization.method)
        for key in (binding.facts if binding is not None else ()):
            if key in facts:
                out.setdefault(key, []).append(f"primitive {name}")
    return {key: tuple(out[key]) for key in sorted(out, key=_ORDER.get)}
