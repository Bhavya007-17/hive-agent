"""navigate_to(location_id, route_id|null): drive to a taught map place on the car's nav stack (A6).

precheck  the profile has perception.navigate_to; the body has a map pose (the robot_pose and localization pose
          sensors of its localization method) and the nav_goal / path_check primitives; the place is taught for
          this robot on this profile on the body's pose topic; the cached localization is ok and of the place's
          epoch (another epoch is another SLAM session's map, which this place never saw: re-teach)
plan      check_fresh localization -> read it -> classify (ok, the place's epoch) -> path_check -> nav_goal ->
          check_fresh robot_pose -> read robot_pose (newer than the check) -> read localization -> classify the
          arrival -> report (commit point)
arrival   the map pose read after Nav2's success lies within perception.navigate_to.arrival_xy_m / arrival_yaw_rad of
          the place, and localization is still ok in the place's epoch; Nav2's own success is never the evidence
belief    run_primitive clears the location belief (unknown) before the nav goal; it is set to location_id on a
          verified arrival only. No effect is marked: a cancel before arrival ends canceled {effect_committed: false}
          (the instance's cancel path cancels the named nav mission and stops the car)
recovery  NOT_ARRIVED and SENSOR_STALE offer [re-run the plan (the car moves), report_failed]; the deterministic
          fallback is report_failed: without the LLM's choice the car is never sent another goal
result    {location_id, carried_object} (hive fake_world.py execute, navigate_to); route_id is checked and logged
          only: the planner plans the path, a route is no nav constraint here"""
import math
import re

from hive_agent.core.health import localization_of
from hive_agent.core.outcome import Outcome
from hive_agent.llm import client as llm
from hive_agent.teach import model as teach_model

from . import reading, step_plan as sp
from .base import (COMMAND_EXPIRED, LOCALIZATION_INVALID, NAV_CANCELED, NAV_FAILED, NO_PATH, NOT_ARRIVED,
                   PLACE_NOT_TAUGHT, REPORT_FAILED, REREAD, ROUTE_BLOCKED, SENSOR_STALE, SERVICE_UNAVAILABLE,
                   UNREACHABLE, Skill, StepFailure, Verdict, fresh_timeout_ms)

_ID = re.compile(r"[a-z][a-z0-9_]*")
REISSUE = "reissue_nav_goal"
POSE, LOCALIZATION = "pose", "localization"  # the pose sensor kinds of a localization method


def _is_id(value):
    return isinstance(value, str) and bool(_ID.fullmatch(value))


def _localization_problem(state, epoch, error=""):
    """(LOCALIZATION_INVALID, message) unless state is an ok localization of epoch, else None."""
    if state is None:
        return LOCALIZATION_INVALID, f"no localization: {error or 'no localization state'}"
    if not state.ok:
        return LOCALIZATION_INVALID, (f"localization is not ok (epoch {state.epoch}, pose age {state.age_s}): is the "
                                      f"nav stack up and the car localized on the map?")
    if state.epoch != epoch:
        return LOCALIZATION_INVALID, (f"localization epoch {state.epoch} is not the place's epoch {epoch}: SLAM was "
                                      f"reset, the place belongs to another map (re-teach the place)")
    return None


def _option(option_id, description):
    return llm.Option(option_id=option_id, description=description)


class NavigateTo(Skill):
    name = "navigate_to"
    requires = ()  # the map pose is a pose sensor of the localization method: precheck checks it
    failure_codes = (NO_PATH, LOCALIZATION_INVALID, COMMAND_EXPIRED, PLACE_NOT_TAUGHT, NOT_ARRIVED, ROUTE_BLOCKED,
                     UNREACHABLE, NAV_CANCELED, NAV_FAILED, SENSOR_STALE, SERVICE_UNAVAILABLE, "not_ready")

    def params_problem(self, params):
        if set(params) != {"location_id", "route_id"}:
            return f"params must be exactly {{location_id, route_id}} (route_id may be null), got {sorted(params)}"
        if not _is_id(params["location_id"]):
            return f"location_id must be an id, got {params['location_id']!r}"
        if params["route_id"] is not None and not _is_id(params["route_id"]):
            return f"route_id must be an id or null, got {params['route_id']!r}"
        return None

    def _body_problem(self, env):
        pose, loc = env.sensor(POSE), env.sensor(LOCALIZATION)
        if pose is None or loc is None:
            return "not_ready", (f"navigate_to needs a map pose: the body's localization "
                                 f"({getattr(env.body, 'localization', None)}) gives no robot_pose / localization")
        missing = [p for p in sp.NAV_STEPS if p not in env.body.primitives]
        if missing:
            return "not_ready", f"navigate_to needs the primitives {', '.join(missing)} (not in the body)"
        for sensor in (pose, loc):
            if sensor[3] is None:
                return "not_ready", f"navigate_to needs {sensor[0]}'s rate (unknown): no freshness bound"
        return None

    def taught_problem(self, env, view, params):
        loc_id = params["location_id"]
        place = view.teach.place(loc_id, env.robot_id)
        if place is None:
            return PLACE_NOT_TAUGHT, (f"place {loc_id} is not taught for {env.robot_id} on profile {env.profile}: "
                                      f"hive-agent teach place {env.robot_id} {loc_id}")
        sid, topic = env.sensor(POSE)[:2]
        if (place.sensor, place.topic) != (sid, topic):
            return PLACE_NOT_TAUGHT, f"place taught on {place.sensor} {place.topic}, the body's pose is {sid} {topic}"
        return None

    def precheck(self, env, params, health):
        """(code, message) to reject at acceptance, else None. The cached health only, never MCP."""
        problem = self._body_problem(env)
        if problem is not None:
            return problem
        try:
            view = env.view()
        except teach_model.ArenaDataError as exc:
            return "not_ready", f"arena: {exc}"
        problem = self._profile_problem(env, view)
        if problem is not None:
            return problem
        problem = self.taught_problem(env, view, params)
        if problem is not None:
            return problem
        place = view.teach.place(params["location_id"], env.robot_id)
        return _localization_problem(health.localization, place.epoch, health.localization_error)

    @staticmethod
    def _profile_problem(env, view):
        if view.perception.navigate_to is None:
            return "not_ready", (f"arena.{env.profile}.yaml has no perception.navigate_to (arrival tolerance, nav "
                                 f"timeouts): navigate_to is not set up on this profile")
        return None

    # the A9 fleet report: precheck without the place; places are the taught ones of the pose's current epoch
    report_list = "places"

    def ready_problem(self, env, view, error, health):
        problem = self._body_problem(env)
        if problem is not None:
            return problem
        if error is not None:
            return "not_ready", f"arena: {error}"
        problem = self._profile_problem(env, view)
        if problem is not None:
            return problem
        state = health.localization  # any ok epoch: a place of another epoch is not listed, it is not "not ready"
        return _localization_problem(state, getattr(state, "epoch", None), health.localization_error)

    def listed(self, env, view, health):
        state = health.localization
        if self._body_problem(env) is not None or self._profile_problem(env, view) is not None \
                or state is None or not state.ok:
            return ()
        taught = self._taught_ids(env, view.teach.places, lambda place_id: self.taught_problem(
            env, view, {"location_id": place_id, "route_id": None}))
        return [p for p in taught if view.teach.place(p, env.robot_id).epoch == state.epoch]

    def _place(self, run):
        """The taught place and navigate_to's thresholds of this run's arena view; StepFailure when either is gone."""
        nav = run.view.perception.navigate_to
        if nav is None:
            raise StepFailure("not_ready", "the arena has no perception.navigate_to")
        problem = self._body_problem(run.env) or self.taught_problem(run.env, run.view, run.params)
        if problem is not None:
            raise StepFailure(*problem)
        return run.view.teach.place(run.params["location_id"], run.env.robot_id), nav

    def plan(self, run, planner, rationale):
        place, nav = self._place(run)
        loc, pose = run.env.sensor(LOCALIZATION), run.env.sensor(POSE)
        loc_ms, pose_ms = fresh_timeout_ms(run.env, run.view, loc), fresh_timeout_ms(run.env, run.view, pose)
        goal = {"x": place.pose.x, "y": place.pose.y, "yaw": place.pose.yaw}
        steps = [
            {"id": "fresh_loc", "primitive": "check_fresh", "args": {"sensor": loc[0], "timeout_ms": loc_ms}},
            {"id": "loc", "primitive": "read", "args": {"sensor": loc[0], "timeout_ms": loc_ms}},
            {"id": "loc_ok", "primitive": "classify", "args": {"check": "localization"}},
            {"id": "path", "primitive": "path_check", "args": {**goal, "timeout_ms": nav.path_timeout_ms}},
            {"id": "nav", "primitive": "nav_goal", "args": {**goal, "timeout_ms": nav.nav_timeout_ms}},
            {"id": "fresh_pose", "primitive": "check_fresh", "args": {"sensor": pose[0], "timeout_ms": pose_ms}},
            {"id": "pose", "primitive": "read", "args": {"sensor": pose[0], "timeout_ms": pose_ms}},
            {"id": "loc_after", "primitive": "read", "args": {"sensor": loc[0], "timeout_ms": loc_ms}},
            {"id": "arrived", "primitive": "classify", "args": {"check": "arrival"}},
            {"id": "report", "primitive": "report", "args": {}},
        ]
        return self.make_plan(run, steps, planner, rationale)

    def _localized(self, message, epoch, step_id):
        try:
            state = localization_of(message)
        except ValueError as exc:
            raise StepFailure(LOCALIZATION_INVALID, f"localization_state: {exc}", step_id) from None
        problem = _localization_problem(state, epoch)
        if problem is not None:
            raise StepFailure(*problem, step_id)
        return state

    async def local_step(self, run, step):
        if step.primitive != "classify":
            return await super().local_step(run, step)
        place, nav = self._place(run)
        check = step.args.get("check")
        if check == "localization":
            state = self._localized(run.outputs["loc"], place.epoch, step.id)
            run.log.write("localization", step=step.id, place_epoch=place.epoch, **state.as_dict())
            return state.as_dict()
        if check == "arrival":
            return self._arrival(run, step, place, nav)
        raise StepFailure("skill_error", f"navigate_to has no classify check {check!r}", step.id)

    def _arrival(self, run, step, place, nav):
        self._localized(run.outputs["loc_after"], place.epoch, step.id)
        try:
            x, y, yaw = reading.map_pose_of(run.outputs["pose"])
        except reading.NotInMap as exc:
            raise StepFailure(LOCALIZATION_INVALID, f"robot_pose: {exc}", step.id) from None
        except ValueError as exc:
            raise StepFailure(SENSOR_STALE, f"robot_pose: {exc}", step.id) from None
        xy = math.hypot(x - place.pose.x, y - place.pose.y)
        dyaw = abs(math.remainder(yaw - place.pose.yaw, 2 * math.pi))
        path = run.outputs.get("path")
        record = {"location_id": run.params["location_id"], "route_id": run.params["route_id"], "epoch": place.epoch,
                  "pose": [round(x, 4), round(y, 4), round(yaw, 4)],
                  "place": [place.pose.x, place.pose.y, place.pose.yaw],
                  "xy_error_m": round(xy, 4), "yaw_error_rad": round(dyaw, 4),
                  "tolerance": [nav.arrival_xy_m, nav.arrival_yaw_rad],
                  "path_length_m": path.get("length_m") if isinstance(path, dict) else None}
        run.log.write("arrival", **record)
        if xy > nav.arrival_xy_m or dyaw > nav.arrival_yaw_rad:
            raise StepFailure(NOT_ARRIVED, (
                f"Nav2 reported success, but the map pose ({x:.3f}, {y:.3f}, {yaw:.3f}) is {xy:.3f} m / {dyaw:.3f} "
                f"rad from {run.params['location_id']} (tolerance {nav.arrival_xy_m:g} m / {nav.arrival_yaw_rad:g} "
                f"rad)"), step.id)
        return record

    def recovery_options(self, failure):
        if failure.code == NOT_ARRIVED:
            again = _option(REISSUE, "wait 1 s, then run the navigate_to plan again: re-check localization and the "
                                     "path, then send the same nav goal (the car moves)")
        elif failure.code == SENSOR_STALE:
            again = _option(REREAD, "wait 1 s, then run the navigate_to plan again from its first check_fresh: it "
                                    "re-checks localization and sends the same nav goal (the car may move)")
        else:
            return None
        return [again, _option(REPORT_FAILED, f"stop now and report failed {failure.code}")], REPORT_FAILED

    def verify(self, run):
        if not isinstance(run.outputs.get("arrived"), dict) or not run.outputs.get("report"):
            return Verdict("unknown", NOT_ARRIVED, "no verified arrival at the taught place")
        return Verdict("pass")

    def outcome(self, run, verdict):
        location = run.params["location_id"]
        run.ctx.set_location(location)
        return Outcome("succeeded", {"location_id": location, "carried_object": run.ctx.beliefs()["carried_object"]})
