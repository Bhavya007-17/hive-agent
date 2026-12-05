"""map_area(area_id): map an area of the car's SLAM map (A7). Our code makes and validates the choices; the LLM picks
among them; Nav2 drives; the saved map is the verdict.

precheck  the profile has perception.map_area and the area; the body has a map pose (the robot_pose and
          localization pose sensors of its localization method), the primitives map_area runs, and a known
          footprint (body.length_m, body.width_m) and lidar range: unknown never becomes a default number; the
          back-off fits the body's v_max and the guard's timed maximum; the cached localization is ok (any epoch:
          SLAM maps anew, the epoch of the first look is held for the whole attempt)
look      check_fresh localization -> read -> classify (ok, the attempt's epoch) -> check_fresh robot_pose -> read ->
          save_map map_<k> -> coverage = known cells / cells inside the area, from the saved file
candidates frontier clusters -> observation poses (skills/mapping/candidates.py: boundary minus margin, inflated
          obstacles, near a failed or visited pose without new map evidence) -> a path_check of the max_probes best
          (a failed path_check rejects it) -> the top 6 {id, x, y, yaw, est_gain, path_len_m}
choice    the LLM (explore prompt) picks one id of ours with a rationale; anything else, or no LLM, is the fallback:
          the best est_gain / (1 + path_len_m). The go plan records the choice, re-checks localization and the
          chosen pose's path_check, then sends the nav goal: no choice skips path_check
recovery  a goal that fails marks its candidate failed; after a recovery look the options are next_candidate,
          back_off_0_3m_then_retry_once (only where the strip behind the car is known free on the map) and
          stop_and_report; the fallback is next_candidate; budget 2
end       coverage reaches the target, no valid candidates remain, the time budget runs out (checked before every
          goal), the budget is spent or stop_and_report: save_map map_final, and succeeded only when that saved map
          covers the target; below it is failed COVERAGE_INCOMPLETE with the partial map_ref. Result {area_id,
          coverage, map_ref, unknown_regions, goals_sent, failed_candidates}; on success also the observation
          {kind area_mapped, entity_id map:<area_id>, area_id, attrs {coverage, map_ref}} in observations_json
          (A9: where the A8 Executive reads it first), never in result_json. B5: a reachable area (arena
          perception.map_area.areas.<id>.reachable) counts only the box's cells the car can reach without crossing
          a wall seen on the map and the walls that bound them (grid.reachable, from the car's pose at each look):
          coverage, candidates, gain and unknown_regions; its area map writes the other cells occupied (not floor).
          map_ref names the area's map
          (<maps dir>/area/<name>, grid.save_area_map: exactly the cells the coverage counts, so the Executive's
          known_fraction of it is the coverage); the saved map stays beside it. Each .yaml stays beside its .pgm
cancel    ctx.on_interrupt saves map_partial after the instance's safety stop: canceled {effect_committed: false,
          map_ref, coverage}. No effect is marked: mapping moves the car but changes nothing in the world"""
import asyncio
import dataclasses
import math
import time
from collections.abc import Mapping
from dataclasses import dataclass

from hive_agent.act.agenticros import COMMAND_EXPIRED, GUARD_TIMED_MAX_S, SERVICE_UNAVAILABLE
from hive_agent.core.health import localization_of
from hive_agent.core.outcome import Outcome
from hive_agent.llm import client as llm
from hive_agent.teach import model as teach_model

from . import reading, step_plan as sp
from .base import (COVERAGE_INCOMPLETE, LOCALIZATION_INVALID, MAP_NOT_SAVED, NAV_CANCELED, NAV_FAILED, NO_PATH,
                   OBSERVER_LEASE, ROUTE_BLOCKED, SENSOR_STALE, UNREACHABLE, AttemptLog, RecordingClient, Run, Skill,
                   StepFailure, _choose, _failed, fresh_timeout_ms, lease_problem, plan_seconds, run_primitive)
from .mapping import candidates as cd, grid as gd
from .navigate import LOCALIZATION, POSE, _is_id, _option

MAX_CANDIDATES = 6
BACKOFF_M = 0.3
RECOVERY_BUDGET = 2
NEXT, BACK_OFF, STOP = "next_candidate", "back_off_0_3m_then_retry_once", "stop_and_report"
PRIMITIVES = ("check_fresh", "read", "nav_goal", "path_check", "save_map", "timed_move")
FOOTPRINT = ("body.length_m", "body.width_m")
LIDAR = "lidar"  # the sensor kind whose range_max_m bounds est_gain
_GO_FAILURES = frozenset({NO_PATH, ROUTE_BLOCKED, NAV_FAILED, UNREACHABLE, COMMAND_EXPIRED})  # the candidate's fault
_PROBE_REJECT = {NO_PATH: "no_path", NAV_FAILED: "path_check_failed", COMMAND_EXPIRED: "path_check_failed",
                 UNREACHABLE: "path_check_failed", ROUTE_BLOCKED: "path_check_failed"}
_now = time.monotonic  # the time budget's clock (a test replaces it)


@dataclass(frozen=True)
class Setup:
    """What one attempt runs on: the area, the policy, the pose sensors and the body's known numbers."""
    area_id: str
    area: gd.Area
    policy: teach_model.MapAreaParams
    loc: tuple
    pose: tuple
    length_m: float
    width_m: float
    range_m: float
    v_max: float
    w_max: float
    reachable: bool = False   # B5: the area is the box's cells the car can reach (grid.reachable)

    def params(self):
        p = self.policy
        return cd.Params(min_frontier_m=p.min_frontier_m, segment_m=p.segment_m, standoff_m=p.standoff_m,
                         margin_m=p.margin_m, robot_radius_m=0.5 * math.hypot(self.length_m, self.width_m)
                         + p.clearance_m, failed_radius_m=p.failed_radius_m,
                         new_evidence_cells=p.new_evidence_cells, range_m=min(self.range_m, p.sensing_range_m))


def _known_number(env, key):
    fact = env.body.facts.get(key)
    if fact is None or not fact.known:
        return None
    value = fact.value
    ok = isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value > 0
    return float(value) if ok else None


def _body_setup(env):
    """(loc, pose, length, width, range) of the body, or StepFailure(not_ready) naming what is missing."""
    pose, loc = env.sensor(POSE), env.sensor(LOCALIZATION)
    if pose is None or loc is None:
        raise StepFailure("not_ready", f"map_area needs a map pose: the body's localization "
                                       f"({getattr(env.body, 'localization', None)}) gives no robot_pose / "
                                       f"localization")
    for sensor in (pose, loc):
        if sensor[3] is None:
            raise StepFailure("not_ready", f"map_area needs {sensor[0]}'s rate (unknown): no freshness bound")
    missing = [p for p in PRIMITIVES if p not in env.body.primitives]
    if missing:
        raise StepFailure("not_ready", f"map_area needs the primitives {', '.join(missing)} (not in the body)")
    lidar = env.sensor(LIDAR)
    keys = FOOTPRINT + ((f"{lidar[0]}.range_max_m",) if lidar is not None else ())
    unknown = [k for k in keys if _known_number(env, k) is None]
    if lidar is None:
        unknown.append("a lidar sensor with a known topic and type")
    if unknown:
        raise StepFailure("not_ready", f"map_area needs {', '.join(unknown)} (unknown on profile {env.profile}): "
                                       f"the footprint sizes the obstacle clearance and the back-off strip, the "
                                       f"lidar range the gain; never a default number")
    return loc, pose, _known_number(env, FOOTPRINT[0]), _known_number(env, FOOTPRINT[1]), \
        _known_number(env, f"{lidar[0]}.range_max_m")


def setup_of(env, view, area_id):
    """The attempt's Setup, or StepFailure(not_ready) when the body or the profile cannot run it."""
    loc, pose, length, width, range_m = _body_setup(env)
    policy = _policy_of(env, view)
    box = policy.area(area_id)
    if box is None:
        raise StepFailure("not_ready", f"area {area_id} is not in perception.map_area.areas "
                                       f"({', '.join(sorted(policy.areas))})")
    v_max, w_max = _speeds(env, policy)
    area = gd.Area(float(box.x_min), float(box.y_min), float(box.x_max), float(box.y_max))
    return Setup(area_id, area, policy, loc, pose, length, width, range_m, v_max, w_max, bool(box.reachable))


def _policy_of(env, view):
    """perception.map_area of the profile, or StepFailure(not_ready) when the profile has none."""
    policy = view.perception.map_area
    if policy is None:
        raise StepFailure("not_ready", f"arena.{env.profile}.yaml has no perception.map_area (areas, coverage "
                                       f"target, candidate policy): map_area is not set up on this profile")
    return policy


def _speeds(env, policy):
    """(v_max, w_max) of the body, or StepFailure(not_ready) when the policy's back-off cannot run on it."""
    v_max, w_max = float(env.body.safety["v_max_mps"]), float(env.body.safety["w_max_radps"])
    speed = policy.backoff_speed_mps
    if speed > v_max:
        raise StepFailure("not_ready", f"backoff_speed_mps {speed:g} exceeds the body's v_max_mps {v_max:g}")
    if BACKOFF_M / speed > GUARD_TIMED_MAX_S:
        raise StepFailure("not_ready", f"the {BACKOFF_M:g} m back-off at {speed:g} m/s takes "
                                       f"{BACKOFF_M / speed:.2f} s, over the guard's timed maximum "
                                       f"{GUARD_TIMED_MAX_S:g} s")
    return v_max, w_max


def _located(health):
    """(LOCALIZATION_INVALID, message) unless the cached localization is ok (any epoch: map_area makes the map)."""
    state = health.localization
    if state is None:
        return LOCALIZATION_INVALID, f"no localization: {health.localization_error or 'no localization state'}"
    if not state.ok:
        return LOCALIZATION_INVALID, (f"localization is not ok (epoch {state.epoch}, pose age {state.age_s}): is "
                                      f"the nav stack up with SLAM running?")
    return None


# ------------------------------------------------------------------ plans: the attempt's and its elapsed bound's
def loc_steps(env, view, setup):
    """check localization fresh, read it, classify it (ok, the attempt's epoch)."""
    loc = setup.loc
    ms = fresh_timeout_ms(env, view, loc)
    return [{"id": "fresh_loc", "primitive": "check_fresh", "args": {"sensor": loc[0], "timeout_ms": ms}},
            {"id": "loc", "primitive": "read", "args": {"sensor": loc[0], "timeout_ms": ms}},
            {"id": "loc_ok", "primitive": "classify", "args": {"check": "localization"}}]


def look_steps(env, view, setup, k):
    """Look k: the localization steps, the map pose and save_map map_<k>."""
    pose = setup.pose
    ms = fresh_timeout_ms(env, view, pose)
    return loc_steps(env, view, setup) + [
        {"id": "fresh_pose", "primitive": "check_fresh", "args": {"sensor": pose[0], "timeout_ms": ms}},
        {"id": "pose", "primitive": "read", "args": {"sensor": pose[0], "timeout_ms": ms}},
        save_step(f"map_{k}")]


def probe_steps(env, view, setup, poses):
    """The localization steps and a path_check of each (candidate id, x, y, yaw)."""
    ms = setup.policy.path_timeout_ms
    return loc_steps(env, view, setup) + [
        {"id": f"probe_{cid}", "primitive": "path_check", "args": {"x": x, "y": y, "yaw": yaw, "timeout_ms": ms}}
        for cid, x, y, yaw in poses]


def goal_steps(setup, goal):
    """path_check then nav_goal to goal {x, y, yaw}."""
    p = setup.policy
    return [{"id": "path", "primitive": "path_check", "args": {**goal, "timeout_ms": p.path_timeout_ms}},
            {"id": "go", "primitive": "nav_goal", "args": {**goal, "timeout_ms": p.nav_timeout_ms}}]


def back_step(setup):
    """Reverse BACKOFF_M straight at the policy's back-off speed."""
    speed = setup.policy.backoff_speed_mps
    return {"id": "back", "primitive": "timed_move",
            "args": {"v": -float(speed), "w": 0.0, "duration_s": round(BACKOFF_M / speed, 3)}}


def save_step(name):
    return {"id": "save", "primitive": "save_map", "args": {"name": name}}


def elapsed_bound(env, view, area_id):
    """The most one attempt on area_id takes (the A9 timeouts gate); StepFailure(not_ready) as setup_of. The time
    budget is checked before every probe round and every back-off: past the last check that passes, the longest
    tail is a probe round of max_probes, the explore choice, the goal, a recovery look and the recovery choice, or
    the back-off goal, a recovery look and the recovery choice; then the final save. A step counts as
    base.step_seconds, a plan as base.plan_seconds, an LLM choice as the client's timeout."""
    setup = setup_of(env, view, area_id)
    here = {"x": 0.0, "y": 0.0, "yaw": 0.0}
    loc, choice = loc_steps(env, view, setup), llm.DEFAULT_TIMEOUT_S
    probes = plan_seconds(probe_steps(env, view, setup, [(f"c{i}", 0.0, 0.0, 0.0)
                                                         for i in range(setup.policy.max_probes)]))
    go = plan_seconds(loc + goal_steps(setup, here))  # the choose record before them is a local step
    back = plan_seconds([back_step(setup)] + loc + goal_steps(setup, here))
    recovery = plan_seconds(look_steps(env, view, setup, 0)) + choice
    tail = max(probes + choice + go + recovery, back + recovery)
    return setup.policy.time_budget_s + tail + plan_seconds([save_step("map_final")])


class MapArea(Skill):
    name = "map_area"
    requires = ()  # the map pose is a pose sensor of the localization method: precheck checks it
    failure_codes = (COVERAGE_INCOMPLETE, MAP_NOT_SAVED, LOCALIZATION_INVALID, SENSOR_STALE, SERVICE_UNAVAILABLE,
                     NAV_CANCELED, COMMAND_EXPIRED, OBSERVER_LEASE, "not_ready", "bad_plan", "skill_error")

    def params_problem(self, params):
        if not isinstance(params, Mapping) or set(params) != {"area_id"}:  # the envelope's is read-only, no dict
            return f"params must be exactly {{area_id}}, got {sorted(params) if isinstance(params, Mapping) else params}"
        if not _is_id(params["area_id"]):
            return f"area_id must be an id, got {params['area_id']!r}"
        return None

    def precheck(self, env, params, health):
        """(code, message) to reject at acceptance, else None. The cached health only, never MCP."""
        try:
            _body_setup(env)
            view = env.view()
            setup_of(env, view, params["area_id"])
        except teach_model.ArenaDataError as exc:
            return "not_ready", f"arena: {exc}"
        except StepFailure as failure:
            return failure.code, failure.message
        return lease_problem(health) or _located(health)

    # the A9 fleet report: precheck without the area; map_areas are perception.map_area.areas when the body can run
    report_list = "map_areas"

    def ready_problem(self, env, view, error, health):
        try:
            _body_setup(env)
            if error is not None:
                return "not_ready", f"arena: {error}"
            _speeds(env, _policy_of(env, view))
        except StepFailure as failure:
            return failure.code, failure.message
        return lease_problem(health) or _located(health)

    def listed(self, env, view, health):
        try:
            _body_setup(env)
            _speeds(env, _policy_of(env, view))
        except StepFailure:
            return ()
        return list(view.perception.map_area.areas)


async def run_map_area(skill, env, ctx, params):
    """One attempt of map_area: the coroutine the instance runs (ctx: core.skills.SkillContext)."""
    return await _Attempt(skill, env, ctx, params).run()


def map_dir_of(env, run_id, attempt_id):
    """Where an attempt's maps are saved (base.map_dir of its Run)."""
    return env.runs_dir / (run_id or "no_run") / f"{attempt_id}_maps"


class _Attempt:
    def __init__(self, skill, env, ctx, params):
        self.skill, self.env, self.ctx, self.params = skill, env, ctx, dict(params)
        self.log = AttemptLog(env.runs_dir / (ctx.run_id or "no_run") / f"{ctx.attempt_id}.jsonl")
        self.run_ = None
        self.setup = None
        self.epoch = None
        self.round = 0
        self.tried = ()
        self.failed = []
        self.goals_sent = 0
        self.budget = RECOVERY_BUDGET
        self.last_map = None  # (name, grid) of the last saved map
        self.start = None
        self.seed = None      # (x, y) of the car at the last look: where a reachable area's flood starts

    # ---------------------------------------------------------------- the attempt
    async def run(self):
        self.start = _now()
        self.log.write("attempt", robot_id=self.env.robot_id, skill=self.skill.name, params=self.params,
                       profile=self.env.profile, body_digest=self.env.body.digest)
        try:
            view = self.env.view()
            self.setup = setup_of(self.env, view, self.params["area_id"])
        except teach_model.ArenaDataError as exc:
            return self._end(_failed(StepFailure("not_ready", f"arena: {exc}")))
        except StepFailure as failure:
            return self._end(_failed(failure))
        self.run_ = Run(self.env, self.params, self.ctx.attempt_id, self.ctx.run_id, view, self.log,
                        RecordingClient(self.ctx.client, self.log), ctx=self.ctx)
        self.ctx.on_interrupt = self._on_interrupt
        self.log.write("setup", area=self.setup.area.as_dict(), target=self.setup.policy.coverage_target,
                       time_budget_s=self.setup.policy.time_budget_s, params=dataclasses.asdict(self.setup.params()))
        stop, failure = None, None
        try:
            stop = await self._explore()
        except StepFailure as exc:
            failure = exc
            self.log.write("step_failed", step=exc.step, code=exc.code, message=exc.message)
        return await self._finish(stop, failure)

    async def _explore(self):
        """Why the loop stopped (it ends the attempt; the final map decides the outcome). StepFailure: fatal."""
        target, look = self.setup.policy.coverage_target, None
        while True:
            if look is None:
                look = await self._look()
            grid, pose, cov = look
            if cov >= target:
                return f"coverage {cov:.4f} reached the target {target:g}"
            over = self._over_budget()
            if over:
                return over
            top = await self._candidates(grid, pose)
            if not top:
                return f"no valid candidates remain at coverage {cov:.4f}"
            choice = await self._pick(top, cov)
            candidate = next(c for c in top if c.id == choice.option_id)
            failure = await self._go(candidate, choice, grid)
            look = None
            while failure is not None:
                self._mark_failed(candidate, failure, grid)
                if self.budget == 0:
                    return (f"the recovery budget ({RECOVERY_BUDGET}) is spent: {len(self.failed)} goals failed, "
                            f"the last {failure.code}")
                self.budget -= 1
                look = await self._look()
                grid, pose, cov = look
                if cov >= target:
                    return f"coverage {cov:.4f} reached the target {target:g}"
                choice = await self._recover(failure, grid, pose)
                if choice.option_id == STOP:
                    return f"{STOP} chosen after {failure.code} ({choice.source})"
                if choice.option_id == NEXT:
                    failure = None  # the recovery look's map is the next round's
                    break
                over = self._over_budget()
                if over:
                    return over
                failure = await self._back_off(candidate, choice, grid)
                if failure is None:
                    look = None

    def _over_budget(self):
        elapsed, budget = _now() - self.start, self.setup.policy.time_budget_s
        if elapsed >= budget:
            return f"the time budget ({budget:g} s) ran out after {elapsed:.0f} s, before another goal"
        return None

    # ---------------------------------------------------------------- plans
    def _loc_steps(self):
        return loc_steps(self.env, self.run_.view, self.setup)

    def _goal_steps(self, c):
        return goal_steps(self.setup, {"x": c.x, "y": c.y, "yaw": c.yaw})

    async def _run_plan(self, steps, planner, rationale, probe=False):
        """Validate, log, publish and run one plan; {step id: output}. probe: a path_check that fails with a
        candidate's fault is that candidate's output (its StepFailure), not the plan's failure."""
        plan = sp.StepPlan.model_validate({
            "schema": sp.SCHEMA, "attempt_id": self.ctx.attempt_id, "robot_id": self.env.robot_id,
            "skill": self.skill.name, "body_digest": self.env.body.digest, "steps": steps,
            "commit_point": steps[-1]["id"], "planner": planner, "rationale": rationale[:600]})
        problems = sp.plan_problems(plan, self.env.body)
        self.log.write("plan", plan=plan.as_json(), problems=problems)
        if problems:
            raise StepFailure("bad_plan", "; ".join(problems))
        self.ctx.publish_plan(plan.as_json())
        outputs = {}
        for step in plan.steps:
            if step.primitive == "nav_goal":
                self.goals_sent += 1
            try:
                if step.primitive in sp.LOCAL_STEPS:
                    value = self._local(step, outputs)
                else:
                    value = await run_primitive(self.run_, step)
            except StepFailure as failure:
                if probe and step.primitive == "path_check" and failure.code in _PROBE_REJECT:
                    self.log.write("step", step=step.id, primitive=step.primitive, ok=False, code=failure.code)
                    outputs[step.id] = failure
                    continue
                raise
            outputs[step.id] = value
            self.log.write("step", step=step.id, primitive=step.primitive, ok=True)
        return outputs

    def _local(self, step, outputs):
        if step.primitive == "classify" and step.args.get("check") == "localization":
            return self._localized(outputs["loc"], step.id)
        if step.primitive == "choose":
            return dict(step.args)  # the record of a choice among our options: it runs nothing
        raise StepFailure("skill_error", f"map_area has no local step {step.primitive} {step.args}", step.id)

    def _localized(self, message, step_id):
        try:
            state = localization_of(message)
        except ValueError as exc:
            raise StepFailure(LOCALIZATION_INVALID, f"localization_state: {exc}", step_id) from None
        if not state.ok:
            raise StepFailure(LOCALIZATION_INVALID, f"localization is not ok (epoch {state.epoch}, pose age "
                                                    f"{state.age_s}): the map pose is not usable", step_id)
        if self.epoch is None:
            self.epoch = state.epoch
        elif state.epoch != self.epoch:
            raise StepFailure(LOCALIZATION_INVALID, f"localization epoch {state.epoch} is not this attempt's epoch "
                                                    f"{self.epoch}: SLAM was reset, the map so far belongs to "
                                                    f"another session", step_id)
        self.log.write("localization", step=step_id, attempt_epoch=self.epoch, **state.as_dict())
        return state.as_dict()

    def _load(self, name, step_id):
        try:
            grid = gd.load_map(name)
        except (gd.MapFileError, OSError, ValueError) as exc:
            raise StepFailure(MAP_NOT_SAVED, f"save_map answered success, but there is no map file to judge at "
                                             f"{name}: {exc}"[:300], step_id) from None
        self.last_map = (name, grid)
        return grid

    # ---------------------------------------------------------------- look, candidates, choice, goal
    async def _look(self):
        k = self.round
        self.round += 1
        steps = look_steps(self.env, self.run_.view, self.setup, k)
        out = await self._run_plan(steps, "template", f"look {k}: check localization, read the map pose and save "
                                                      f"the map, whose file gives the coverage of the area")
        try:
            pose = reading.map_pose_of(out["pose"])
        except reading.NotInMap as exc:
            raise StepFailure(LOCALIZATION_INVALID, f"robot_pose: {exc}", "pose") from None
        except ValueError as exc:
            raise StepFailure(SENSOR_STALE, f"robot_pose: {exc}", "pose") from None
        name = out["save"]["name"]
        grid = self._load(name, "save")
        self.seed = (pose[0], pose[1])
        mask = self._mask(grid)
        cov = gd.coverage(grid, self.setup.area, mask)
        elapsed = _now() - self.start
        extra = {} if mask is None else {"reachable_cells": int(mask.sum()), "area_cells": int(mask.size)}
        self.log.write("coverage", round=k, coverage=round(cov, 4), elapsed_s=round(elapsed, 1),
                       map=gd.map_ref(name, self.env.root), pose=[round(v, 3) for v in pose], **extra)
        self.ctx.progress(min(cov / self.setup.policy.coverage_target, 1.0))
        return grid, pose, cov

    async def _candidates(self, grid, pose):
        k = self.round - 1  # the round of the look whose map this is
        found, rejected = cd.propose(grid, self.setup.area, self.setup.params(), self.tried, k, self._mask(grid))
        probes = cd.prefilter(found, pose[0], pose[1], self.setup.policy.max_probes)
        survivors, rejected = [], list(rejected)
        if probes:
            steps = probe_steps(self.env, self.run_.view, self.setup, [(c.id, c.x, c.y, c.yaw) for c in probes])
            out = await self._run_plan(steps, "template", f"round {k}: path_check the {len(probes)} best of "
                                                          f"{len(found)} frontier candidates (a pose without a "
                                                          f"planned path is never offered)", probe=True)
            for c in probes:
                value = out[f"probe_{c.id}"]
                if isinstance(value, StepFailure):
                    rejected.append(cd.Rejected(c.id, c.x, c.y, _PROBE_REJECT[value.code]))
                else:
                    survivors.append(dataclasses.replace(c, path_len_m=value["length_m"]))
        top = cd.rank(survivors)[:MAX_CANDIDATES]
        self.log.write("candidates", round=k, found=len(found), probed=[c.id for c in probes],
                       unprobed=[c.id for c in found if c not in probes], rejected=[r.as_dict() for r in rejected],
                       top=[c.as_dict() for c in top])
        return top

    def _body_context(self):
        return {"v_max_mps": self.setup.v_max, "w_max_radps": self.setup.w_max, "lidar_range_m": self.setup.range_m,
                "footprint": {"length_m": self.setup.length_m, "width_m": self.setup.width_m}}

    async def _pick(self, top, cov):
        k = self.round - 1
        options = [llm.Option(option_id=c.id, description=(
            f"go to ({c.x:.2f}, {c.y:.2f}) facing {c.yaw:.2f} rad: est_gain {c.est_gain} unknown area cells within "
            f"lidar range, planned path {c.path_len_m:.2f} m, est_gain / (1 + path) {c.score():.1f}")) for c in top]
        fallback = cd.fallback_id(top)
        context = {"area": {"id": self.setup.area_id, **self.setup.area.as_dict()}, "round": k,
                   "coverage": round(cov, 4), "coverage_target": self.setup.policy.coverage_target,
                   "elapsed_s": round(_now() - self.start, 1), "time_budget_s": self.setup.policy.time_budget_s,
                   "failures": list(self.failed), "body": self._body_context()}
        self.log.write("explore_options", round=k, options=[o.model_dump() for o in options],
                       candidates=[c.as_dict() for c in top], fallback=fallback, context=context)
        chooser = llm.LlmClient(self.env.llm_config, log=self.log.llm,
                                **({"transport": self.env.llm_transport} if self.env.llm_transport else {}))
        choice = await asyncio.to_thread(chooser.choose, options, context, fallback_id=fallback, prompt="explore")
        if choice.option_id not in {o.option_id for o in options}:  # the client already guarantees it; never trust it
            choice = llm.Choice(fallback, "an option we did not generate was refused", "fallback", choice.attempts)
        self.log.write("explore_choice", round=k, **choice.as_dict())
        return choice

    def _why(self, cid, choice, what):
        if choice.source == "llm":
            return f"{what}: {cid} chosen by the LLM: {choice.rationale}"[:600]
        return f"{what}: {cid} chosen by the fallback (best est_gain / (1 + path_len_m)): {choice.rationale}"[:600]

    async def _go(self, c, choice, grid):
        """None on an arrival (the candidate is visited), the StepFailure of a goal that failed for the candidate;
        any other failure is raised."""
        record = {"id": "choose", "primitive": "choose",
                  "args": {"candidate": c.id, "source": choice.source, "rationale": choice.rationale[:300],
                           "est_gain": c.est_gain, "path_len_m": c.path_len_m}}
        planner = "llm" if choice.source == "llm" else "template"
        steps = [record] + self._loc_steps() + self._goal_steps(c)
        return await self._send(c, steps, planner, self._why(c.id, choice, f"round {self.round - 1}"), grid)

    async def _send(self, c, steps, planner, rationale, grid):
        try:
            await self._run_plan(steps, planner, rationale)
        except StepFailure as failure:
            if failure.code in _GO_FAILURES and failure.step in ("path", "go"):
                self.log.write("goal_failed", candidate=c.id, step=failure.step, code=failure.code,
                               message=failure.message)
                return failure
            raise
        known = gd.known_near(grid, c.x, c.y, self.setup.policy.failed_radius_m)
        self.tried = self.tried + (cd.Tried(c.id, c.x, c.y, "visited", None, known),)
        self.log.write("goal_reached", candidate=c.id, x=c.x, y=c.y)
        return None

    def _mark_failed(self, c, failure, grid):
        known = gd.known_near(grid, c.x, c.y, self.setup.policy.failed_radius_m)
        self.tried = self.tried + (cd.Tried(c.id, c.x, c.y, "failed", failure.code, known),)
        self.failed.append({"id": c.id, "x": c.x, "y": c.y, "code": failure.code})

    async def _recover(self, failure, grid, pose):
        x, y, yaw = pose
        refused = cd.backoff_clear(grid, x, y, yaw, self.setup.length_m, self.setup.width_m,
                                   self.setup.policy.clearance_m, BACKOFF_M)
        self.log.write("backoff", round=self.round - 1, pose=[round(v, 3) for v in pose], refused=refused)
        speed = self.setup.policy.backoff_speed_mps
        options = [_option(NEXT, "drop the failed candidate and go to the best validated candidate of the current "
                                 "map (its path is checked first)")]
        if refused is None:
            options.append(_option(BACK_OFF, f"reverse {BACKOFF_M:g} m straight at {speed:g} m/s (the strip behind "
                                             f"the car is known free on the map), then path_check and send the same "
                                             f"goal once more"))
        options.append(_option(STOP, "stop mapping now: save the map and report its coverage (below the target is "
                                     "failed COVERAGE_INCOMPLETE)"))
        return await _choose(self.env, self.ctx, self.log, self.skill, failure, options, NEXT)

    async def _back_off(self, c, choice, grid):
        steps = [back_step(self.setup)] + self._loc_steps() + self._goal_steps(c)
        planner = "llm" if choice.source == "llm" else "template"
        why = (f"recovery: {BACK_OFF} chosen by "
               f"{'the LLM: ' + choice.rationale if planner == 'llm' else 'the fallback: ' + choice.rationale}; "
               f"then {c.id} once more")
        return await self._send(c, steps, planner, why, grid)

    # ---------------------------------------------------------------- the end
    async def _finish(self, stop, failure):
        setup, final = self.setup, None
        try:
            out = await self._run_plan([save_step("map_final")],
                                       "template", "save the final map: its file's coverage is the verdict")
            final = (out["save"]["name"], self._load(out["save"]["name"], "save"))
        except StepFailure as exc:
            self.log.write("final_save_failed", code=exc.code, message=exc.message)
            if failure is None:
                failure = exc
        name, grid = final or self.last_map or (None, None)
        mask = None if grid is None else self._mask(grid)
        result = {"area_id": setup.area_id,
                  "coverage": None if grid is None else round(gd.coverage(grid, setup.area, mask), 4),
                  "map_ref": None if grid is None else self._area_ref(name, grid, mask),
                  "unknown_regions": None if grid is None else gd.unknown_regions(
                      grid, setup.area, math.ceil(setup.policy.region_min_m2 / grid.meta.resolution ** 2),
                      mask=mask),
                  "goals_sent": self.goals_sent, "failed_candidates": list(self.failed)}
        target = setup.policy.coverage_target
        self.log.write("verify", map=result["map_ref"], coverage=result["coverage"], target=target, stop=stop,
                       failure=None if failure is None else failure.code)
        if failure is not None:
            return self._end(_failed(failure, result))
        if result["coverage"] < target:
            return self._end(_failed(StepFailure(COVERAGE_INCOMPLETE, (
                f"the saved map covers {result['coverage']:.4f} of area {setup.area_id}, below the target "
                f"{target:g}: {stop}")), result))
        observation = {"kind": "area_mapped", "entity_id": f"map:{setup.area_id}", "area_id": setup.area_id,
                       "attrs": {"coverage": result["coverage"], "map_ref": result["map_ref"]}}
        self.ctx.progress(1.0)
        return self._end(Outcome("succeeded", result, observations=[observation]))

    def _area_ref(self, name, grid, mask=None):
        """map_ref of the area's map written from grid beside the saved map <name> (grid.save_area_map)."""
        return gd.map_ref(gd.save_area_map(grid, self.setup.area, name, mask), self.env.root)

    def _mask(self, grid):
        """The reachable area's cells on this map (grid.reachable from the car's pose at the last look, half the
        car's width sealing the walls' gaps), None for a box area. StepFailure(not_ready) when the car stands
        outside the area."""
        if not self.setup.reachable:
            return None
        if self.seed is None:
            raise StepFailure("not_ready", "a reachable area needs the car's map pose: no look has read it")
        try:
            return gd.reachable(grid, self.setup.area, self.seed, self.setup.width_m / 2)
        except ValueError as exc:
            raise StepFailure("not_ready", f"area {self.setup.area_id}: {exc}") from None

    def _end(self, out):
        self.log.write("outcome", status=out.status, result=out.result, error=out.error,
                       observations=out.observations)
        return out

    async def _on_interrupt(self, reason):
        """After the instance stopped the car: save the partial map; {map_ref, coverage}. Raises when it cannot."""
        try:
            out = await self._run_plan([save_step("map_partial")],
                                       "template", f"{reason}: save the partial map (the instance stopped the car)")
            name = out["save"]["name"]
            grid = self._load(name, "save")
            mask = self._mask(grid) if self.seed is not None else None
            extra = {"map_ref": self._area_ref(name, grid, mask),
                     "coverage": round(gd.coverage(grid, self.setup.area, mask), 4)}
        except BaseException as exc:
            self.log.write("partial_map_failed", reason=reason, error=f"{type(exc).__name__}: {str(exc)[:200]}")
            raise
        self.log.write("partial_map", reason=reason, **extra)
        return extra
