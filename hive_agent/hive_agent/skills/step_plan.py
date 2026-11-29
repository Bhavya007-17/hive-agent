"""hive.step-plan.v1: what a skill will do for one attempt, as typed steps, validated against the body before any
step runs. Published on /<robot_id>/agent/plan and logged to runs/<run_id>/<attempt_id>.jsonl.

A step's `primitive` is one of the body's primitives (schema.PRIMITIVES, bound to the car through AgenticROS) or
one of the core's LOCAL_STEPS, which run on the agent machine and touch no car. Validator rules (plan_problems):
every primitive is in the body or a local step; args are exactly the primitive's and within the body's limits
(timed_move within the body's safety caps and the guard's timed maximum; sensors are body sensors with a known
topic and type, or the pose pseudo-sensors of the body's localization method); a check_fresh of a sensor precedes
every step that consumes it (read, snapshot) and a check_fresh of localization precedes every nav step (nav_goal,
path_check: a map-frame goal x, y, yaw; the goal's workspace bound is the AgenticROS fence's, not the plan's);
save_map names a map, never a path (the runner puts it under the attempt's run directory); commit_point names a
step; robot_id and body_digest are the body's. The local step choose records a choice among options our code made
(candidate id, source llm | fallback, rationale): it runs nothing.

A11: the PEER_STEPS read another car's sensor through that car's read-only peer session (core/instance.py). Their args
are exactly {robot, sensor, timeout_ms}, where (robot, sensor) is one of the body's verification_sources (no other
robot, no other sensor, never this body); they are not body primitives (they touch no part of this car). A
peer_check_fresh of the pair precedes every peer_snapshot of it, and peer_snapshot needs a camera source."""
import math
import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, StrictStr, model_validator

from hive_agent.act.agenticros import GUARD_TIMED_MAX_S
from hive_agent.body.schema import PRIMITIVES

SCHEMA = "hive.step-plan.v1"
LOCAL_STEPS = ("classify", "detect", "store_image", "report", "choose")
SENSOR_STEPS = ("read", "snapshot")  # steps that consume a sensor: need an earlier check_fresh of it
NAV_STEPS = ("nav_goal", "path_check")  # steps that use the map pose: need an earlier check_fresh of localization
NAV_SENSOR = "localization"
PEER_STEPS = ("peer_check_fresh", "peer_snapshot")  # A11: a verification source's sensor, read-only
MAX_TIMEOUT_MS = 60000  # transport bound of one MCP read, not a car limit
MAX_NAV_TIMEOUT_MS = 120000  # one nav mission; the proto took 9-17 s per goal on the arena floor
MAX_WAIT_S = 60.0
_STEP_ID = r"^[a-z][a-z0-9_]{0,31}$"


class Step(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    id: StrictStr = Field(pattern=_STEP_ID)
    primitive: StrictStr = Field(min_length=1, max_length=32)
    args: dict = Field(default_factory=dict)


class StepPlan(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    schema_: Literal["hive.step-plan.v1"] = Field(SCHEMA, alias="schema")
    attempt_id: StrictStr = Field(min_length=1)
    robot_id: StrictStr = Field(min_length=1)
    skill: StrictStr = Field(min_length=1)
    body_digest: StrictStr = Field(pattern=r"^[0-9a-f]{64}$")
    steps: tuple[Step, ...] = Field(min_length=1, max_length=32)
    commit_point: StrictStr
    planner: Literal["template", "llm"]
    rationale: StrictStr = Field(min_length=1, max_length=600)

    @model_validator(mode="after")
    def _unique(self):
        ids = [s.id for s in self.steps]
        if len(set(ids)) != len(ids):
            raise ValueError("step ids must be unique")
        return self

    def as_json(self):
        return self.model_dump(mode="json", by_alias=True)


def _number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _sensors(body):
    """sensor id -> kind of the body's sensors with a known topic and type, and of its pose pseudo-sensors."""
    out = {}
    for sensor in body.summary()["sensors"]:
        topic, mtype = body.facts.get(f"{sensor['id']}.topic"), body.facts.get(f"{sensor['id']}.type")
        if topic is not None and mtype is not None and topic.known and mtype.known:
            out[sensor["id"]] = sensor["kind"]
    for sid, kind, *_ in body.pose_sensors():
        out[sid] = kind
    return out


def _keys(where, args, required, optional=()):
    problems = [f"{where}: unknown arg {k}" for k in sorted(set(args) - set(required) - set(optional))]
    return problems + [f"{where}: missing arg {k}" for k in required if k not in args]


def _sensor_args(where, args, sensors, kind=None):
    problems = _keys(where, args, ("sensor", "timeout_ms"))
    sensor = args.get("sensor")
    if "sensor" in args and sensor not in sensors:
        problems.append(f"{where}: sensor {sensor} is not a body sensor with a known topic and type")
    elif kind is not None and sensor in sensors and sensors[sensor] != kind:
        problems.append(f"{where}: sensor {sensor} is a {sensors[sensor]}, {kind} needed")
    t = args.get("timeout_ms")
    if "timeout_ms" in args and not (isinstance(t, int) and not isinstance(t, bool) and 0 < t <= MAX_TIMEOUT_MS):
        problems.append(f"{where}: timeout_ms {t!r} must be an integer in (0, {MAX_TIMEOUT_MS}]")
    return problems


def _peer_args(where, step, body):
    args = step.args
    problems = _keys(where, args, ("robot", "sensor", "timeout_ms"))
    robot, sensor = args.get("robot"), args.get("sensor")
    if "robot" in args and "sensor" in args:
        if (robot, sensor) not in body.verification_sources:
            problems.append(f"{where}: {robot} {sensor} is not a verification source of {body.robot_id}")
        elif step.primitive == "peer_snapshot" and sensor != "camera":
            problems.append(f"{where}: peer_snapshot needs a camera source, not {sensor}")
    t = args.get("timeout_ms")
    if "timeout_ms" in args and not (isinstance(t, int) and not isinstance(t, bool) and 0 < t <= MAX_TIMEOUT_MS):
        problems.append(f"{where}: timeout_ms {t!r} must be an integer in (0, {MAX_TIMEOUT_MS}]")
    return problems


def _arg_problems(where, step, body, sensors):
    p, args = step.primitive, step.args
    if p in PEER_STEPS:
        return _peer_args(where, step, body)
    if p in ("read", "check_fresh"):
        return _sensor_args(where, args, sensors)
    if p == "snapshot":
        return _sensor_args(where, args, sensors, kind="camera")
    if p == "wait":
        s = args.get("seconds")
        bad = [] if _number(s) and 0 < s <= MAX_WAIT_S else [f"{where}: seconds {s!r} must be in (0, {MAX_WAIT_S:g}]"]
        return _keys(where, args, ("seconds",)) + bad
    if p == "timed_move":
        problems = _keys(where, args, ("v", "w", "duration_s"))
        caps = (("v", body.safety["v_max_mps"]), ("w", body.safety["w_max_radps"]))
        for name, cap in caps:
            value = args.get(name)
            if name in args and not (_number(value) and abs(value) <= cap):
                problems.append(f"{where}: {name} {value!r} exceeds the body's safety cap {cap:g}")
        d = args.get("duration_s")
        if "duration_s" in args and not (_number(d) and 0 < d <= GUARD_TIMED_MAX_S):
            problems.append(f"{where}: duration_s {d!r} must be in (0, {GUARD_TIMED_MAX_S:g}]")
        return problems
    if p == "stop":
        return _keys(where, args, ())
    if p == "save_map":
        name = args.get("name")
        good = "name" not in args or isinstance(name, str) and re.fullmatch(_STEP_ID, name)
        bad = [] if good else [f"{where}: name {name!r} must match {_STEP_ID} (a map name, never a path)"]
        return _keys(where, args, ("name",)) + bad
    if p == "gripper_set":
        bad = [] if isinstance(args.get("open"), bool) else [f"{where}: open must be true or false"]
        return _keys(where, args, ("open",)) + bad
    if p in NAV_STEPS:
        problems = _keys(where, args, ("x", "y", "yaw", "timeout_ms"))
        for name in ("x", "y"):
            if name in args and not _number(args[name]):
                problems.append(f"{where}: {name} {args[name]!r} must be a finite number")
        yaw = args.get("yaw")
        if "yaw" in args and not (_number(yaw) and -math.pi <= yaw <= math.pi):
            problems.append(f"{where}: yaw {yaw!r} must be in [-pi, pi]")
        t = args.get("timeout_ms")
        if "timeout_ms" in args and not (isinstance(t, int) and not isinstance(t, bool) and 0 < t <= MAX_NAV_TIMEOUT_MS):
            problems.append(f"{where}: timeout_ms {t!r} must be an integer in (0, {MAX_NAV_TIMEOUT_MS}]")
        return problems
    if p in LOCAL_STEPS:
        bad = [k for k, v in args.items() if not re.fullmatch(r"[a-z_]{1,32}", k) or not isinstance(v, (str, int, float))
               or isinstance(v, bool)]
        return [f"{where}: local step args must be short scalars, got {bad}"] if bad else []
    return [f"{where}: primitive {p} has no argument rules in this core"]


def plan_problems(plan, body):
    """Every reason plan may not run on body (empty list: it may)."""
    problems = []
    if plan.robot_id != body.robot_id:
        problems.append(f"plan is for robot {plan.robot_id}, the body is {body.robot_id}")
    if plan.body_digest != body.digest:
        problems.append(f"body_digest {plan.body_digest[:12]} is not this body's {body.digest[:12]}")
    sensors = _sensors(body)
    fresh, peer_fresh = set(), []
    for step in plan.steps:
        where = f"step {step.id} ({step.primitive})"
        if step.primitive not in PRIMITIVES + LOCAL_STEPS + PEER_STEPS:
            problems.append(f"{where}: unknown primitive {step.primitive}")
            continue
        if step.primitive in PRIMITIVES and step.primitive not in body.primitives:
            problems.append(f"{where}: primitive {step.primitive} is not in the body ({', '.join(body.primitives)})")
            continue
        problems += _arg_problems(where, step, body, sensors)
        sensor = step.args.get("sensor")
        if step.primitive in PEER_STEPS:
            pair = (step.args.get("robot"), sensor)
            if step.primitive == "peer_check_fresh":
                peer_fresh.append(pair)
            elif pair not in peer_fresh:
                problems.append(f"{where}: consumes {pair[0]} {pair[1]} before a peer_check_fresh of "
                                f"{pair[0]} {pair[1]}")
        elif step.primitive == "check_fresh":
            fresh.add(sensor)
        elif step.primitive in SENSOR_STEPS and sensor not in fresh:
            problems.append(f"{where}: consumes {sensor} before a check_fresh of {sensor}")
        elif step.primitive in NAV_STEPS and NAV_SENSOR not in fresh:
            problems.append(f"{where}: navigates before a check_fresh of {NAV_SENSOR}")
    if plan.commit_point not in {s.id for s in plan.steps}:
        problems.append(f"commit_point {plan.commit_point} names no step")
    return problems
