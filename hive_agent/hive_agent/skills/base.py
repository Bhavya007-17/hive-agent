"""Skill base and the step-plan runner: task -> typed step plan -> execute -> verify -> report.

A Skill is generic: its regions and thresholds come from arena/arena.<profile>.yaml (perception, teach) and the
body, never from code. It declares what it needs and knows how to plan, run its local steps, verify and report:

    requires         the sensor kind the skill reads (the body must have one with a known topic, type, rate)
    params_problem   the envelope params are exactly the skill's (else the goal is rejected bad_params)
    precheck         at acceptance, from the cached health only (no MCP): taught? sensor fresh? -> (code, message)
    plan             the StepPlan (hive.step-plan.v1) of this attempt; the runner validates it against the body
    local_step       the skill's local steps (classify, detect, store_image, report)
    verify           pass | fail | unknown over the step outputs; success is only ever a passed verifier
    outcome          the result / observations of a verified run (fake_world.py's exact keys)
    commit_point     the step at which the report counts as made; failure codes; attempt budget (recoveries);
                     elapsed bound (computed from the plan's own timeouts)

run_skill drives one attempt: plan -> validate -> publish on /<robot>/agent/plan -> run every step (MCP calls
recorded) -> verify -> outcome. Everything goes to runs/<run_id>/<attempt_id>.jsonl. A step that fails with
SENSOR_STALE generates the options [reread_after_1s, report_failed]; the LLM client picks one (budget 1, the
deterministic fallback is reread_after_1s); the runner carries the option out. Unknown never becomes success."""
import asyncio
import json
import math
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

from hive_agent.act import agenticros as ar
from hive_agent.act.agenticros import COMMAND_EXPIRED, SERVICE_UNAVAILABLE, AgenticRosError
from hive_agent.body import load_body
from hive_agent.core.outcome import Outcome
from hive_agent.llm import client as llm
from hive_agent.teach import model as teach_model, store

from . import camera_pose, reading, step_plan as sp

# Failure codes of the skills (CLAUDE.md lists them). fake_world's lowercase codes are kept where the meaning
# matches (not_observable, bad_params, not_ready); these are added:
SENSOR_STALE = "SENSOR_STALE"            # no new message within the freshness bound, or stale / unusable data
AREA_NOT_TAUGHT = "AREA_NOT_TAUGHT"      # no teach.areas.<area>.<robot> on this profile
ROUTE_NOT_TAUGHT = "ROUTE_NOT_TAUGHT"    # no teach.routes.<route>.<robot> on this profile
MANUAL_OVERRIDE = "MANUAL_OVERRIDE"      # the cmd guard reports a foreign /cmd_vel publisher
IMAGE_UNUSABLE = "IMAGE_UNUSABLE"        # a frame without contrast (blackout): never inspected as "nothing there"
FAILURE_CODES = (SENSOR_STALE, AREA_NOT_TAUGHT, ROUTE_NOT_TAUGHT, MANUAL_OVERRIDE, COMMAND_EXPIRED,
                 SERVICE_UNAVAILABLE, IMAGE_UNUSABLE, "not_observable")
# navigation (A6): Nav2's answers mapped to codes; fake_world's route_blocked / unreachable where the meaning matches
NO_PATH = "NO_PATH"                      # the planner finds no path (or the goal is off the map / occupied)
LOCALIZATION_INVALID = "LOCALIZATION_INVALID"  # no ok localization of the taught epoch, or Nav2 has no map pose
PLACE_NOT_TAUGHT = "PLACE_NOT_TAUGHT"    # no teach.places.<location>.<robot> on this profile
NOT_ARRIVED = "NOT_ARRIVED"              # Nav2 succeeded but the read pose is outside the arrival tolerance
ROUTE_BLOCKED = "route_blocked"          # the controller gave up on the way (no progress, patience, no control)
UNREACHABLE = "unreachable"              # the goal is outside the AgenticROS workspaceLimits fence
NAV_CANCELED = "nav_canceled"            # the nav goal was canceled by someone other than this attempt
NAV_FAILED = "nav_failed"                # any other nav answer that is not an arrival
# mapping (A7)
MAP_NOT_SAVED = "MAP_NOT_SAVED"          # save_map answered anything but a clean save (no map file to judge)
COVERAGE_INCOMPLETE = "COVERAGE_INCOMPLETE"  # the saved map covers less of the area than the target
# tracking (A10)
OBSERVER_LEASE = "observer_lease"        # an observer holds a fresh (or unknown) lease: its motion skills wait
_LOCALIZATION_CODES = frozenset({102, 202, 203})  # FollowPath / ComputePathToPose TF_ERROR, START_OUTSIDE_MAP
_NO_PATH_CODES = frozenset({204, 205, 206, 207, 208})  # GOAL_OUTSIDE_MAP .. NO_VALID_PATH (ComputePathToPose)
_BLOCKED_CODES = frozenset({103, 104, 105, 106})  # FollowPath INVALID_PATH .. NO_VALID_CONTROL
_GOAL_SUCCEEDED, _GOAL_CANCELED = 4, 5  # action_msgs/GoalStatus

REREAD, REPORT_FAILED = "reread_after_1s", "report_failed"
REREAD_WAIT_S = 1.0
LOCAL_STEP_S = 2.0       # allowance for the local steps of one plan in the elapsed bound
SAVE_MAP_TIMEOUT_S = 30.0  # slam_toolbox runs map_saver_cli, which first waits for one /map message
TIMED_MOVE_SETTLE_S = 0.2  # after a timed_move's duration: the guard's last command and the car's stop
_SERVER_TIMEOUT = ("timeout waiting", "timed out waiting")


class StepFailure(Exception):
    def __init__(self, code, message, step=None):
        super().__init__(f"{code}: {message}")
        self.code, self.message, self.step = code, message, step


@dataclass(frozen=True)
class Verdict:
    status: str  # pass | fail | unknown
    code: object = None
    message: str = ""


# ------------------------------------------------------------------ environment


def body_sensor(body, kind):
    """(sensor id, topic, type, rate_hz or None) of body's first `kind` sensor with known topic and type, else None."""
    for sensor in body.summary()["sensors"]:
        if sensor["kind"] != kind:
            continue
        sid = sensor["id"]
        facts = body.facts
        topic, mtype, rate = facts.get(f"{sid}.topic"), facts.get(f"{sid}.type"), facts.get(f"{sid}.rate_hz")
        if topic is not None and mtype is not None and topic.known and mtype.known:
            return sid, topic.value, mtype.value, rate.value if rate is not None and rate.known else None
    return None


@dataclass
class SkillEnv:
    """What every skill of one instance shares: the body, the profile, the repo root, the LLM configuration."""

    robot_id: str
    body: object
    profile: str
    root: Path
    llm_config: object = None
    llm_transport: object = None
    runs_dir: object = None

    _sources: dict = field(default_factory=dict, init=False, repr=False, compare=False)

    def __post_init__(self):
        self.root = Path(self.root)
        self.runs_dir = Path(self.runs_dir) if self.runs_dir is not None else self.root / "runs"

    def sensor(self, kind):
        """(sensor id, topic, type, rate_hz or None) of the body's first `kind` sensor with known topic and type,
        or of the pose pseudo-sensor of that kind its localization method gives."""
        found = body_sensor(self.body, kind)
        if found is not None:
            return found
        for sid, pose_kind, topic, mtype, rate in self.body.pose_sensors():
            if pose_kind == kind:
                return sid, topic, mtype, rate
        return None

    def source_sensor(self, robot, kind):
        """A11: (sensor id, topic, type, rate_hz or None) of a verification source's sensor, from the source robot's
        own body file on this profile. None when (robot, kind) is not one of this body's verification_sources or the
        source body has no such sensor with a known topic and type."""
        if (robot, kind) not in tuple(getattr(self.body, "verification_sources", ())):
            return None
        if robot not in self._sources:
            self._sources[robot] = load_body(self.root / "robots", robot, self.profile)
        return body_sensor(self._sources[robot], kind)

    def view(self):
        return store.load_view(self.root, self.profile)

    def knowledge_hits(self, query, k=3):
        """Up to k read-only search hits of the robot's car-code index (A3), or a note why there are none."""
        try:
            from hive_agent.knowledge import search
            hits = search.search(self.root, self.robot_id, query, k, self.profile)
        except Exception as exc:  # noqa: BLE001 - no index (no repo) or a stale one: context without hits
            return [{"note": f"no knowledge hits: {type(exc).__name__}: {str(exc)[:160]}"}]
        return [{"path": h.get("path"), "lines": h.get("lines"), "score": round(float(h.get("score", 0)), 3),
                 "text": str(h.get("text", ""))[:400]} for h in hits[:k]]


class AttemptLog:
    """runs/<run_id>/<attempt_id>.jsonl: one JSON object per line (plan, steps, MCP calls, LLM calls, outcome)."""

    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, kind, **fields):
        line = {"ts": round(time.time(), 3), "kind": kind, **fields}
        with open(self.path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(line, default=str) + "\n")

    def llm(self, record):
        self.write(record.pop("kind", "llm_call"), **record)


async def _logged(log, kind, tool, args, coro, **extra):
    """Await coro and write one attempt-log line of kind (tool, args, ms, ok, error, extra) either way."""
    started = time.monotonic()
    try:
        value = await coro
    except BaseException as exc:
        log.write(kind, **extra, tool=tool, args=args, ms=round((time.monotonic() - started) * 1000, 1), ok=False,
                  error=f"{getattr(exc, 'code', type(exc).__name__)}: {str(exc)[:200]}")
        raise
    log.write(kind, **extra, tool=tool, args=args, ms=round((time.monotonic() - started) * 1000, 1), ok=True,
              error=None)
    return value


class RecordingPeer:
    """A11: a verification source's read-only peer session for one attempt. It offers read and snapshot only (no
    publish, no mission, no service: there is nothing else to call), and every call is written to the attempt log
    as kind peer with the source robot."""

    def __init__(self, source, peer, log):
        self._source, self._peer, self._log = source, peer, log

    async def read(self, topic, mtype, timeout_ms):
        return await _logged(self._log, "peer", "ros2_subscribe_once",
                             {"topic": topic, "type": mtype, "timeout_ms": timeout_ms},
                             self._peer.read(topic, mtype, timeout_ms), source=self._source)

    async def snapshot(self, timeout_ms):
        return await _logged(self._log, "peer", "ros2_camera_snapshot", {"timeout_ms": timeout_ms},
                             self._peer.snapshot(timeout_ms=timeout_ms), source=self._source)


class RecordingClient:
    """The car client of one attempt: every MCP call is written to the attempt log (tool, args, ms, ok, error)."""

    def __init__(self, client, log):
        self._client, self._log = client, log

    async def _call(self, tool, args, coro):
        return await _logged(self._log, "mcp", tool, args, coro)

    async def read(self, topic, mtype, timeout_ms):
        if self._client is None:
            raise AgenticRosError(SERVICE_UNAVAILABLE, "ros2_subscribe_once", "no AgenticROS server")
        return await self._call("ros2_subscribe_once", {"topic": topic, "type": mtype, "timeout_ms": timeout_ms},
                                self._client.read(topic, mtype, timeout_ms))

    async def snapshot(self, timeout_ms):
        if self._client is None:
            raise AgenticRosError(SERVICE_UNAVAILABLE, "ros2_camera_snapshot", "no AgenticROS server")
        return await self._call("ros2_camera_snapshot", {"timeout_ms": timeout_ms},
                                self._client.snapshot(timeout_ms=timeout_ms))

    async def mission(self, steps, *, name=None, timeout_s=None, mission_id=None):
        if self._client is None:
            raise AgenticRosError(SERVICE_UNAVAILABLE, "run_mission", "no AgenticROS server")
        return await self._call("run_mission", {"mission_id": mission_id, "name": name, "timeout_s": timeout_s,
                                                "steps": steps},
                                self._client.mission(steps, name=name, timeout_s=timeout_s, mission_id=mission_id))

    async def publish(self, topic, mtype, msg):
        if self._client is None:
            raise AgenticRosError(SERVICE_UNAVAILABLE, "ros2_publish", "no AgenticROS server")
        return await self._call("ros2_publish", {"topic": topic, "type": mtype, "message": msg},
                                self._client.publish(topic, mtype, msg))

    async def estop(self):
        if self._client is None:
            raise AgenticRosError(SERVICE_UNAVAILABLE, "ros2_estop", "no AgenticROS server")
        return await self._call("ros2_estop", {}, self._client.estop())

    async def service(self, name, stype, args):
        """B4: ros2_service_call (the client's service allowlist applies: hive_agent.core.instance.service_allowlist)."""
        if self._client is None:
            raise AgenticRosError(SERVICE_UNAVAILABLE, "ros2_service_call", "no AgenticROS server")
        return await self._call("ros2_service_call", {"service": name, "type": stype, "args": args},
                                self._client.service(name, stype, args))


@dataclass
class Run:
    """One attempt in flight."""

    env: SkillEnv
    params: dict
    attempt_id: str
    run_id: str
    view: object
    log: AttemptLog
    client: RecordingClient
    outputs: dict = field(default_factory=dict)
    data: dict = field(default_factory=dict)
    ctx: object = None  # the core.skills.SkillContext of the attempt (beliefs, set_location), None outside run_skill


# ------------------------------------------------------------------ the skill base


def lease_problem(health):
    """(OBSERVER_LEASE, why) while the cached health says the robot must stand still for a car it tracks (a fresh
    or unknown observer lease, core/health.py), else None. The precheck of every skill that moves the base."""
    return (OBSERVER_LEASE, health.observer_lease) if health.observer_lease else None


def fresh_timeout_ms(env, view, sensor):
    """The freshness bound of a sensor: perception.freshness.periods / rate_hz, in ms. None when rate is unknown."""
    rate = sensor[3]
    if rate is None or not rate > 0:
        return None
    return int(math.ceil(view.perception.freshness.periods / rate * 1000))


class Skill:
    name = ""
    requires = ()          # sensor kinds
    attempt_budget = 1     # recoveries per attempt
    commit_point = "report"
    failure_codes = FAILURE_CODES

    def params_problem(self, params):
        raise NotImplementedError

    def taught_problem(self, env, view, params):
        """(code, message) when what the params name is not taught for this robot on this profile, else None."""
        return None

    def precheck(self, env, params, health):
        """(code, message) to reject at acceptance, else None. Cached health only, never MCP."""
        problem = self._sensor_setup_problem(env)
        if problem is not None:
            return problem
        try:
            view = env.view()
        except teach_model.ArenaDataError as exc:
            return "not_ready", f"arena: {exc}"
        problem = self.taught_problem(env, view, params)
        if problem is not None:
            return problem
        return self._stale_problem(env, health)

    def _sensor_setup_problem(self, env):
        for kind in self.requires:
            sensor = env.sensor(kind)
            if sensor is None:
                return "not_ready", f"{self.name} needs a {kind} sensor with a known topic and type"
            if sensor[3] is None:
                return "not_ready", f"{self.name} needs {sensor[0]}.rate_hz (unknown): no freshness bound"
        return None

    def _stale_problem(self, env, health):
        for kind in self.requires:
            sid = env.sensor(kind)[0]
            if sid not in health.sensors_ok:
                return SENSOR_STALE, f"{sid}: no fresh message in the cached health snapshot"
        return None

    # ------------------------------------------------------------------ the A9 fleet report
    report_list = None     # the fleet report list (core/report.py REPORT_LISTS) of the ids a goal of it names

    def report(self, env, health):
        """(the precheck every goal of this skill fails now whatever its params, else None; {report_list: the ids a
        goal of it may name now}). The fleet report's view of precheck: same rules, same order, without the
        param-bound ones. Cached health only, never MCP. Lists come from the arena alone: a stale sensor or lost
        pose makes the skill not ready, it never hides what is taught (places need the pose's epoch)."""
        try:
            view, error = env.view(), None
        except teach_model.ArenaDataError as exc:
            view, error = None, exc
        problem = self.ready_problem(env, view, error, health)
        if self.report_list is None:
            return problem, {}
        return problem, {self.report_list: [] if view is None else sorted(self.listed(env, view, health))}

    def ready_problem(self, env, view, error, health):
        """precheck without its param-bound rules: (code, message) or None. error: the arena's, view None then."""
        problem = self._sensor_setup_problem(env)
        if problem is not None:
            return problem
        if error is not None:
            return "not_ready", f"arena: {error}"
        return self._stale_problem(env, health)

    def listed(self, env, view, health):
        """The ids of report_list a goal of this skill may name now (taught for this robot on this profile)."""
        return ()

    @staticmethod
    def _taught_ids(env, section, problem_of):
        """The ids of a teach section taught for this robot whose entry fits the body now (problem_of(id) None)."""
        return [i for i, robots in section.items() if env.robot_id in robots and problem_of(i) is None]

    def plan(self, run, planner, rationale):
        raise NotImplementedError

    async def local_step(self, run, step):
        if step.primitive == "report":
            return True
        raise StepFailure("skill_error", f"{self.name} has no local step {step.primitive}", step.id)

    async def step_failed(self, run, step, failure):
        """The StepFailure a failed primitive step ends with: failure as it is, unless the skill knows better (a
        tracked navigate_to reads its localization: a lost track is LOCALIZATION_INVALID, whatever Nav2 said)."""
        return failure

    def verify(self, run):
        raise NotImplementedError

    def outcome(self, run, verdict):
        raise NotImplementedError

    def recovery_options(self, failure):
        """(options, fallback id) for a failure, None when it has no recovery."""
        if failure.code != SENSOR_STALE:
            return None
        return ([llm.Option(option_id=REREAD, description="wait 1 s, then run the same step plan again from its "
                                                          "check_fresh (read-only; nothing moves)"),
                 llm.Option(option_id=REPORT_FAILED, description=f"stop now and report failed {SENSOR_STALE}")],
                REREAD)

    # helpers for subclasses
    def sensor_steps(self, run, kind, consume):
        """[check_fresh, *consume steps] of the `kind` sensor with the freshness bound as timeout."""
        sensor = run.env.sensor(kind)
        timeout = fresh_timeout_ms(run.env, run.view, sensor)
        steps = [{"id": "fresh", "primitive": "check_fresh", "args": {"sensor": sensor[0], "timeout_ms": timeout}}]
        for sid, primitive in consume:
            steps.append({"id": sid, "primitive": primitive, "args": {"sensor": sensor[0], "timeout_ms": timeout}})
        return steps

    def make_plan(self, run, steps, planner, rationale):
        return sp.StepPlan.model_validate({
            "schema": sp.SCHEMA, "attempt_id": run.attempt_id, "robot_id": run.env.robot_id, "skill": self.name,
            "body_digest": run.env.body.digest, "steps": steps, "commit_point": self.commit_point,
            "planner": planner, "rationale": rationale})


# ------------------------------------------------------------------ primitives


def _sensor_of(env, sid):
    for pose_sid, _, topic, mtype, _ in env.body.pose_sensors():
        if pose_sid == sid:
            return topic, mtype
    facts = env.body.facts
    return facts[f"{sid}.topic"].value, facts[f"{sid}.type"].value


def map_pose(x, y, yaw):
    """A geometry_msgs/PoseStamped of the map frame (the JSON AgenticROS sends as the goal pose)."""
    return {"header": {"frame_id": "map"},
            "pose": {"position": {"x": float(x), "y": float(y), "z": 0.0},
                     "orientation": {"x": 0.0, "y": 0.0, "z": math.sin(yaw / 2), "w": math.cos(yaw / 2)}}}


def _path_length(poses):
    points = [(p["pose"]["position"]["x"], p["pose"]["position"]["y"]) for p in poses]
    if not all(isinstance(c, (int, float)) and not isinstance(c, bool) and math.isfinite(c) for pt in points for c in pt):
        raise ValueError("a path pose has no finite position")
    return sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(points, points[1:]))


def _nav_failure(step, result, mstep, outputs):
    """The StepFailure of a nav mission that is not an arrival, else None. Cancel and the fence first (they say
    nothing of the path), then Nav2's error code; anything else that is not a clean success is NAV_FAILED."""
    code, goal_status = outputs.get("error_code"), outputs.get("goal_status")
    said = " ".join(str(t) for t in (mstep.get("error"), mstep.get("message"), outputs.get("error_msg")) if t)
    detail = f"{step.primitive}: mission {result.status}, goal_status {goal_status}, error_code {code}" + \
        (f" ({said[:200]})" if said else "")
    if result.status == "cancelled" or goal_status == _GOAL_CANCELED:
        return StepFailure(NAV_CANCELED, detail, step.id)
    if "workspaceLimits" in said:
        return StepFailure(UNREACHABLE, detail, step.id)
    if code in _LOCALIZATION_CODES:
        return StepFailure(LOCALIZATION_INVALID, detail, step.id)
    if code in _NO_PATH_CODES:
        return StepFailure(NO_PATH, detail, step.id)
    if code in _BLOCKED_CODES:
        return StepFailure(ROUTE_BLOCKED, detail, step.id)
    clean = result.status == "ok" and mstep.get("status") == "ok" and outputs.get("success") is True \
        and goal_status == _GOAL_SUCCEEDED
    return None if clean else StepFailure(NAV_FAILED, detail, step.id)


async def _run_nav(run, step):
    """nav_goal / path_check as one named AgenticROS mission of one step (mission_cancel can end it by name)."""
    args = step.args
    pose = map_pose(args["x"], args["y"], args["yaw"])
    goal = {"pose": pose} if step.primitive == "nav_goal" else {"goal": pose, "use_start": False, "planner_id": ""}
    mission_id = f"hive_{uuid.uuid4().hex}_{step.id}"
    _, result = await run.client.mission([{"id": step.id, "capability": step.primitive, "inputs": {"goal": goal}}],
                                         name=f"{run.env.robot_id} {step.primitive}", mission_id=mission_id,
                                         timeout_s=args["timeout_ms"] / 1000)
    mstep = next((s for s in result.steps if isinstance(s, dict) and s.get("id") == step.id), {})
    outputs = mstep.get("outputs") if isinstance(mstep.get("outputs"), dict) else {}
    failure = _nav_failure(step, result, mstep, outputs)
    if failure is not None:
        raise failure
    if step.primitive == "nav_goal":
        return {"goal_status": outputs["goal_status"], "mission_id": mission_id}
    path = outputs.get("path")
    poses = path.get("poses") if isinstance(path, dict) else None
    if not isinstance(poses, list) or not poses:
        raise StepFailure(NO_PATH, "path_check: the planner returned no path", step.id)
    try:
        length = _path_length(poses)
    except (KeyError, TypeError, ValueError) as exc:
        raise StepFailure(NAV_FAILED, f"path_check: malformed path ({type(exc).__name__}: {exc})"[:300],
                          step.id) from None
    return {"poses": len(poses), "length_m": round(length, 3)}


def map_dir(run):
    """runs/<run_id>/<attempt_id>_maps: where this attempt's save_map steps write (the agent machine's disk)."""
    return run.env.runs_dir / (run.run_id or "no_run") / f"{run.attempt_id}_maps"


async def _save_map(run, step):
    """save_map as one named AgenticROS mission; the map is <map_dir>/<name>.pgm / .yaml. {"name": that stem}."""
    where = map_dir(run)
    where.mkdir(parents=True, exist_ok=True)
    name = str(where / step.args["name"])
    mission_id = f"hive_{uuid.uuid4().hex}_{step.id}"
    _, result = await run.client.mission([{"id": step.id, "capability": "save_map",
                                           "inputs": {"request": {"name": {"data": name}}}}],
                                         name=f"{run.env.robot_id} save_map", mission_id=mission_id,
                                         timeout_s=SAVE_MAP_TIMEOUT_S)
    mstep = next((s for s in result.steps if isinstance(s, dict) and s.get("id") == step.id), {})
    outputs = mstep.get("outputs") if isinstance(mstep.get("outputs"), dict) else {}
    code = outputs.get("result")
    if not (result.status == "ok" and mstep.get("status") == "ok" and outputs.get("success") is True
            and type(code) is int and code == 0):
        raise StepFailure(MAP_NOT_SAVED, f"save_map: mission {result.status}, step {mstep.get('status')}, "
                                         f"result {code!r} ({str(result.summary)[:200]})", step.id)
    return {"name": name}


def _camera_moves(run, why):
    """A13: a motion the agent is about to send to a body with a camera starts a new camera pose epoch, before it
    is sent (a send that fails may still have moved the car). Logged as kind camera_epoch."""
    env = run.env
    if not camera_pose.has_camera(env.body):
        return
    previous = camera_pose.read(env.runs_dir, env.profile, env.robot_id)
    epoch = camera_pose.bump(env.runs_dir, env.profile, env.robot_id, why)
    run.log.write("camera_epoch", epoch=epoch, previous=previous, why=why)


async def _timed_move(run, step):
    """The cmd guard's timed input (the guard applies the car's caps and floor), then its duration and a settle."""
    args = step.args
    if float(args["v"]) != 0.0 or float(args["w"]) != 0.0:
        _camera_moves(run, f"{run.run_id}/{run.attempt_id} {step.id} timed_move v {args['v']} w {args['w']} "
                           f"{args['duration_s']} s")
    msg = ar.timed_move_message(args["v"], args["w"], args["duration_s"], run.ctx.next_seq())
    await run.client.publish(ar.GUARD_TIMED_TOPIC, ar.GUARD_TIMED_TYPE, msg)
    await asyncio.sleep(float(args["duration_s"]) + TIMED_MOVE_SETTLE_S)
    return True


GRIPPER_FACTS = ("gripper.topic", "gripper.type", "gripper.open_value")


async def _gripper_set(run, step):
    """One std_msgs/Bool-style {data: value} on the body's gripper topic: open_value to open, its negation to close.
    A gripper fact that is not known sends nothing. True once the server took the publish: whether the jaws moved is
    for a verifier to show, never this step."""
    facts = run.env.body.facts
    missing = [key for key in GRIPPER_FACTS if key not in facts or not facts[key].known]
    if missing:
        raise StepFailure("not_ready", f"gripper_set: {', '.join(missing)} not known: nothing is sent", step.id)
    open_value = facts["gripper.open_value"].value
    data = bool(open_value) if step.args["open"] else not bool(open_value)
    await run.client.publish(facts["gripper.topic"].value, facts["gripper.type"].value, {"data": data})
    return True


async def _run_peer(run, step):
    """peer_check_fresh: a new message of the source's sensor (a truncated answer still proves one); peer_snapshot:
    one frame with image data. Both go through ctx.peer(robot), the source's read-only peer session."""
    robot, sensor, timeout_ms = step.args["robot"], step.args["sensor"], step.args["timeout_ms"]
    source = run.env.source_sensor(robot, sensor)
    if source is None:
        raise StepFailure("not_ready", f"{robot} {sensor} is not a verification source of {run.env.robot_id} with a "
                                       "known topic and type", step.id)
    session = run.ctx.peer(robot) if run.ctx is not None else None
    if session is None:
        raise StepFailure(SERVICE_UNAVAILABLE, f"no peer session to {robot} is running", step.id)
    peer = RecordingPeer(robot, session, run.log)
    if step.primitive == "peer_check_fresh":
        _, topic, mtype, _ = source
        try:
            await reading.read_newer(peer, topic, mtype, timeout_ms)
        except reading.NoNewMessage as exc:
            raise StepFailure(SENSOR_STALE, f"{robot}: {exc}", step.id) from None
        return True
    snap = await peer.snapshot(timeout_ms)
    if not snap.data:
        raise StepFailure(SENSOR_STALE, f"the {robot} snapshot holds no image data", step.id)
    return snap


def _failure_of(exc, step):
    if isinstance(exc, AgenticRosError):
        text = (exc.message or "").lower()
        if exc.code == COMMAND_EXPIRED and any(t in text for t in _SERVER_TIMEOUT):
            return StepFailure(SENSOR_STALE, f"no message: {exc.message}", step.id)
        return StepFailure(exc.code, exc.message, step.id)
    return StepFailure("skill_error", f"{type(exc).__name__}: {exc}"[:300], step.id)


async def run_primitive(run, step):
    p, args = step.primitive, step.args
    try:
        if p in ("check_fresh", "read"):
            topic, mtype = _sensor_of(run.env, args["sensor"])
            # a read is a NEW message (AgenticROS returns the latest one): newer than any this attempt has seen
            seen = run.data.setdefault("last_stamp", {})
            try:
                result = await reading.read_newer(run.client, topic, mtype, args["timeout_ms"],
                                                  after=seen.get(topic) if p == "read" else None)
            except reading.NoNewMessage as exc:
                raise StepFailure(SENSOR_STALE, str(exc), step.id) from None
            stamp = None if result.truncated else reading.stamp_of(result.message)
            if stamp is not None and (topic not in seen or stamp > seen[topic]):
                seen[topic] = stamp
            if p == "check_fresh":
                return True  # a truncated answer still proves a fresh message
            if result.truncated or result.message is None:
                raise StepFailure(SENSOR_STALE, f"{topic}: the read came back truncated (no data)", step.id)
            return result.message
        if p == "snapshot":
            snap = await run.client.snapshot(args["timeout_ms"])
            if not snap.data:
                raise StepFailure(SENSOR_STALE, "the snapshot holds no image data", step.id)
            return snap
        if p == "wait":
            await asyncio.sleep(float(args["seconds"]))
            return True
        if p in sp.NAV_STEPS:
            if p == "nav_goal":
                if run.ctx is not None:
                    run.ctx.set_location(None)  # the goal may move the car: its location is unknown until verified
                _camera_moves(run, f"{run.run_id}/{run.attempt_id} {step.id} nav_goal")
            return await _run_nav(run, step)
        if p == "save_map":
            return await _save_map(run, step)
        if p == "timed_move":
            return await _timed_move(run, step)
        if p == "stop":
            await run.client.estop()  # zero velocity on the guard's input; not a motion, so no new camera epoch
            return True
        if p == "gripper_set":
            return await _gripper_set(run, step)
        if p in sp.PEER_STEPS:
            return await _run_peer(run, step)
    except StepFailure:
        raise
    except asyncio.CancelledError:
        raise
    except AgenticRosError as exc:
        if p in sp.NAV_STEPS or p == "save_map":  # a mission's timeout is COMMAND_EXPIRED, never a stale sensor
            raise StepFailure(exc.code, exc.message, step.id) from None
        raise _failure_of(exc, step) from None
    except Exception as exc:  # noqa: BLE001 - mapped to a failure code
        raise _failure_of(exc, step) from None
    raise StepFailure("skill_error", f"primitive {p} is not run by this core's skills", step.id)


# ------------------------------------------------------------------ the runner


def step_seconds(step):
    """The most one step takes under the A4 accounting (a StepPlan step or its dict): its timeout_ms; save_map
    SAVE_MAP_TIMEOUT_S; timed_move its duration_s + TIMED_MOVE_SETTLE_S; wait its seconds; a local step its timeout_ms
    or 0 (LOCAL_STEP_S is per plan).
    The transport's own margins past a timeout (AgenticROS read, snapshot) are not counted (DECISIONS A9)."""
    primitive, args = (step["primitive"], step.get("args", {})) if isinstance(step, dict) else (step.primitive,
                                                                                              step.args)
    if primitive == "save_map":
        return SAVE_MAP_TIMEOUT_S
    if primitive == "timed_move":
        return float(args["duration_s"]) + TIMED_MOVE_SETTLE_S
    if primitive == "wait":
        return float(args["seconds"])
    return args.get("timeout_ms", 0) / 1000


def plan_seconds(steps):
    """The most one plan takes: its steps and the LOCAL_STEP_S allowance for its local steps."""
    return sum(step_seconds(s) for s in steps) + LOCAL_STEP_S


def elapsed_bound(plan, budget):
    """run_skill's deadline (the A4 formula): budget + 1 runs of the plan (a recovery re-plans the same steps) and,
    per recovery, the re-read wait and one LLM choice (the client bounds a choice to its timeout)."""
    return (budget + 1) * plan_seconds(plan.steps) + budget * (REREAD_WAIT_S + llm.DEFAULT_TIMEOUT_S)


def _failed(failure, extra=None):
    return Outcome("failed", result=dict(extra or {}), error={"code": failure.code, "message": failure.message[:300]})


async def run_skill(skill, env, ctx, params):
    """One attempt of skill: the coroutine the instance runs (ctx: core.skills.SkillContext)."""
    log = AttemptLog(env.runs_dir / (ctx.run_id or "no_run") / f"{ctx.attempt_id}.jsonl")
    log.write("attempt", robot_id=env.robot_id, skill=skill.name, params=params, profile=env.profile,
              body_digest=env.body.digest)
    try:
        view = env.view()
    except teach_model.ArenaDataError as exc:
        out = _failed(StepFailure("not_ready", f"arena: {exc}"))
        log.write("outcome", status=out.status, error=out.error)
        return out
    run = Run(env, dict(params), ctx.attempt_id, ctx.run_id, view, log, RecordingClient(ctx.client, log), ctx=ctx)
    budget = skill.attempt_budget
    try:  # a plan needs what the arena held at precheck (a taught place): it may have gone since
        plan = skill.plan(run, "template", f"template plan of {skill.name}")
    except StepFailure as failure:
        out = _failed(failure)
        log.write("outcome", status=out.status, error=out.error)
        return out
    bound = elapsed_bound(plan, budget)
    deadline = time.monotonic() + bound
    log.write("bound", elapsed_bound_s=round(bound, 3))
    recovery = None
    while True:
        problems = sp.plan_problems(plan, env.body)
        log.write("plan", plan=plan.as_json(), problems=problems)
        if problems:
            out = _failed(StepFailure("bad_plan", "; ".join(problems)))
            log.write("outcome", status=out.status, error=out.error)
            return out
        ctx.publish_plan(plan.as_json())
        try:
            await _run_steps(skill, run, plan, ctx, deadline)
            break
        except StepFailure as failure:
            log.write("step_failed", step=failure.step, code=failure.code, message=failure.message)
            options = skill.recovery_options(failure) if budget > 0 else None
            if options is None:
                out = _failed(failure, {"recovery": recovery} if recovery else None)
                log.write("outcome", status=out.status, result=out.result, error=out.error)
                return out
            budget -= 1
            choice = await _choose(env, ctx, log, skill, failure, *options)
            recovery = {"failure": failure.code, "options": [o.option_id for o in options[0]],
                        "chosen": choice.option_id, "source": choice.source}
            if choice.option_id == REPORT_FAILED:
                out = _failed(failure, {"recovery": recovery})
                log.write("outcome", status=out.status, result=out.result, error=out.error)
                return out
            await asyncio.sleep(REREAD_WAIT_S)
            planner = "llm" if choice.source == "llm" else "template"
            why = (f"recovery after {failure.code}: {choice.option_id} chosen by "
                   f"{'the LLM: ' + choice.rationale if planner == 'llm' else choice.rationale}")
            plan = skill.plan(run, planner, why[:600])
    verdict = skill.verify(run)
    log.write("verify", status=verdict.status, code=verdict.code, message=verdict.message)
    if verdict.status != "pass":
        out = _failed(StepFailure(verdict.code or SENSOR_STALE, verdict.message or "verifier did not pass"),
                      {"recovery": recovery} if recovery else None)
    else:
        out = skill.outcome(run, verdict)
    log.write("outcome", status=out.status, result=out.result, error=out.error, observations=out.observations)
    return out


async def _run_steps(skill, run, plan, ctx, deadline):
    run.outputs = {}
    for k, step in enumerate(plan.steps, 1):
        if time.monotonic() > deadline:
            raise StepFailure(COMMAND_EXPIRED, f"the skill's elapsed bound ran out before step {step.id}", step.id)
        if step.primitive in sp.LOCAL_STEPS:
            value = await skill.local_step(run, step)
        else:
            try:
                value = await run_primitive(run, step)
            except StepFailure as failure:
                raise await skill.step_failed(run, step, failure) from None
        run.outputs[step.id] = value
        run.log.write("step", step=step.id, primitive=step.primitive, ok=True)
        ctx.progress(k / (len(plan.steps) + 1))


async def _choose(env, ctx, log, skill, failure, options, fallback):
    context = {"self_model": env.body.summary(), "health": ctx.health(),
               "failure": {"skill": skill.name, "step": failure.step, "code": failure.code, "message": failure.message},
               "knowledge": env.knowledge_hits(f"{failure.code} {failure.message} {skill.name}")}
    log.write("options", failure=failure.code, options=[o.model_dump() for o in options], fallback=fallback)
    chooser = llm.LlmClient(env.llm_config, log=log.llm,
                            **({"transport": env.llm_transport} if env.llm_transport else {}))
    choice = await asyncio.to_thread(chooser.choose, options, context, fallback_id=fallback)
    if choice.option_id not in {o.option_id for o in options}:  # the client already guarantees it; never trust it
        choice = llm.Choice(fallback, "an option we did not generate was refused", "fallback", choice.attempts)
    log.write("choice", **choice.as_dict())
    return choice
