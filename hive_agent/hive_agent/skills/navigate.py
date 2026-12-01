"""navigate_to(location_id, route_id|null): drive to a taught map place on the car's nav stack (A6; tracked A10).

precheck  the profile has perception.navigate_to; the body has a map pose (the robot_pose and localization pose
          sensors of its localization method) and the nav_goal / path_check primitives; the place is taught for
          this robot on this profile on the body's pose topic; the cached localization is ok and of the place's
          epoch (another epoch is another SLAM session's map, which this place never saw: re-teach)
plan      check_fresh localization -> read it -> classify (ok, the place's epoch) -> path_check -> nav_goal ->
          check_fresh robot_pose -> read robot_pose (newer than the check) -> read localization -> classify the
          arrival -> report (commit point)
arrival   the map pose read after Nav2's success lies within perception.navigate_to.arrival_xy_m / arrival_yaw_rad of
          the place, and localization is still ok in the place's epoch; Nav2's own success is never the evidence
belief    run_primitive clears the location belief (unknown) before the nav goal (and a tracked plan before its
          confirm drive); it is set to location_id on a verified arrival only. No effect is marked: a cancel before
          arrival ends canceled {effect_committed: false} (the instance's cancel path cancels the named nav mission
          and stops the car)
recovery  NOT_ARRIVED and SENSOR_STALE offer [re-run the plan (the car moves), report_failed]; the deterministic
          fallback is report_failed: without the LLM's choice the car is never sent another goal
result    {location_id, carried_object} (hive fake_world.py execute, navigate_to); route_id is checked and logged
          only: the planner plans the path, a route is no nav constraint here

tracked   (A10, docs/TRACKING.md) a body localized by another car's lidar through the peer localizer, which also
          publishes /hive/track_state; perception.navigate_to_tracked holds its bounds. precheck passes an ok
          localization of the place's epoch, or an unconfirmed track of this robot and epoch whose confirm strip is
          free (the plan confirms it first); lost, ambiguous, a moving observer, a sigma above its bound, another
          epoch (the observer's nav stack restarted: re-teach) are LOCALIZATION_INVALID. Unless the cached
          localization is ok, the plan starts check_fresh track_state -> read it -> classify confirm_ready (this
          robot's track, the place's epoch, ok or unconfirmed, the strip free; else nothing moves) -> confirm_track
          (a timed_move forward, confirm_v_mps for confirm_s) -> classify confirmed (localization ok and the track
          confirmed within CONFIRM_WAIT_MS; a decoy never confirms) -> wait NAV_READY_S (Nav2 activates on the
          localizer's first TF). Arrival: arrival_updates consecutive new robot_pose stamps (the localizer publishes
          one per measurement update) inside the bounds within the classify's timeout, then localization still ok.
          The localizer publishes no pose while not ok: a pose that stops coming with localization not ok is
          LOCALIZATION_INVALID, never arrived, and so is any primitive failure while not ok (step_failed)."""
import asyncio
import math
import re
import time

from hive_agent.core.health import (GUARD_STATE_TOPIC, GUARD_STATE_TYPE, READ_TIMEOUT_MS, UNCONFIRMED, guard_mode_of,
                                    localization_of, track_state_of)
from hive_agent.core.outcome import Outcome
from hive_agent.llm import client as llm
from hive_agent.teach import model as teach_model

from . import reading, step_plan as sp
from .base import (COMMAND_EXPIRED, LOCALIZATION_INVALID, MANUAL_OVERRIDE, NAV_CANCELED, NAV_FAILED, NO_PATH,
                   NOT_ARRIVED,
                   OBSERVER_LEASE, PLACE_NOT_TAUGHT, REPORT_FAILED, REREAD, ROUTE_BLOCKED, SENSOR_STALE,
                   SERVICE_UNAVAILABLE, UNREACHABLE, Skill, StepFailure, Verdict, _failure_of, fresh_timeout_ms,
                   lease_problem)

_ID = re.compile(r"[a-z][a-z0-9_]*")
REISSUE = "reissue_nav_goal"
POSE, LOCALIZATION, TRACK = "pose", "localization", "track"  # the pose sensor kinds of a localization method
TRACKED = "tracked"  # the localization method of a body another car's lidar tracks
CONFIRM_READY, CONFIRMED, TRACKED_ARRIVAL = "confirm_ready", "confirmed", "tracked_arrival"
CONFIRM_TIMED = ("timed_move", "wait")  # the primitives of the confirm drive
# the localizer judges a confirm episode 0.25 s after the drive's last command, a 0.5 s settle and 3 track centres
# later (docs/TRACKING.md): about 1.5 s after a 0.3 s drive at the emulated lidar's rate; 3 s bounds it
CONFIRM_WAIT_MS = 3000
# confirm_ready waits for the tracked car's cmd guard to be idle: a run reset just before the goal estops every car and
# the guard latches estop for latch_s (1.0 s), dropping a timed move meanwhile; 2 s covers the latch, a state period
# (0.5 s) and a read
GUARD_READY_WAIT_MS = 2000
NAV_READY_S = 3.0  # Nav2's costmaps activate once the localizer's first TF comes (the confirm): wait for them
POLL_S = 0.1  # the confirmed classify's read period
ARRIVAL_SPARE = 2  # the tracked arrival classify's timeout: (arrival_updates + ARRIVAL_SPARE) pose periods
TRACK_REASONS = {
    None: "the track is ok",
    "observer_lost": "the observer is not localized",
    "observer_epoch": "the observer's localization epoch is not the track's",
    "observer_moving": "the observer's guard is not idle: an observer that moves cannot track",
    "ambiguous": "a second car-sized cluster is inside the association gate",
    "lost": "no cluster matched the track within its coast limit (occluded or gone)",
    "sigma": "the track's position sigma is above its bound",
    UNCONFIRMED: "the track has not yet followed a commanded move",
}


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


def _track_text(track):
    return f"track {track.reason or 'ok'}: {TRACK_REASONS.get(track.reason, track.reason)}"


def _confirmable_problem(track, epoch, robot_id):
    """(LOCALIZATION_INVALID, message) unless track is this robot's, of epoch, ok or unconfirmed, with the confirm
    strip ahead of the car free on the static map; else None."""
    if track.tracked != robot_id:
        return LOCALIZATION_INVALID, f"the track state is of {track.tracked}, not of this robot"
    if track.epoch != epoch:
        return LOCALIZATION_INVALID, (f"the track is of observer epoch {track.epoch}, not the place's epoch {epoch}: "
                                      f"the observer's nav stack restarted since the place was taught (re-teach)")
    if track.reason not in (None, UNCONFIRMED):
        return LOCALIZATION_INVALID, f"{_track_text(track)}: the car has no pose to navigate on"
    if not track.strip_free:
        return LOCALIZATION_INVALID, (f"{_track_text(track)}, and the confirm strip ahead of the car is not free on "
                                      f"the static map: the confirm drive cannot run here")
    return None


def _tracked_problem(robot_id, health, epoch):
    """(LOCALIZATION_INVALID, message) unless the cached tracked localization is ok in epoch, or unconfirmed but
    confirmable (the plan's confirm drive); else None. Unknown is never ok."""
    state = health.localization
    if state is None:
        return LOCALIZATION_INVALID, f"no localization: {health.localization_error or 'no localization state'}"
    if state.epoch != epoch:
        return LOCALIZATION_INVALID, (f"localization epoch {state.epoch} is not the place's epoch {epoch}: the "
                                      f"observer's nav stack restarted since the place was taught (re-teach the "
                                      f"place)")
    if state.ok:
        return None
    if health.track is None:
        return LOCALIZATION_INVALID, (f"localization is not ok and the track state is unknown: "
                                      f"{health.track_error or 'no track state'}")
    return _confirmable_problem(health.track, epoch, robot_id)


def _option(option_id, description):
    return llm.Option(option_id=option_id, description=description)


class NavigateTo(Skill):
    name = "navigate_to"
    requires = ()  # the map pose is a pose sensor of the localization method: precheck checks it
    failure_codes = (NO_PATH, LOCALIZATION_INVALID, COMMAND_EXPIRED, PLACE_NOT_TAUGHT, NOT_ARRIVED, ROUTE_BLOCKED,
                     UNREACHABLE, NAV_CANCELED, NAV_FAILED, SENSOR_STALE, SERVICE_UNAVAILABLE, OBSERVER_LEASE,
                     "not_ready")

    def params_problem(self, params):
        if set(params) != {"location_id", "route_id"}:
            return f"params must be exactly {{location_id, route_id}} (route_id may be null), got {sorted(params)}"
        if not _is_id(params["location_id"]):
            return f"location_id must be an id, got {params['location_id']!r}"
        if params["route_id"] is not None and not _is_id(params["route_id"]):
            return f"route_id must be an id or null, got {params['route_id']!r}"
        return None

    @staticmethod
    def _tracked(env):
        return getattr(env.body, "localization", None) == TRACKED

    def _body_problem(self, env):
        pose, loc = env.sensor(POSE), env.sensor(LOCALIZATION)
        if pose is None or loc is None:
            return "not_ready", (f"navigate_to needs a map pose: the body's localization "
                                 f"({getattr(env.body, 'localization', None)}) gives no robot_pose / localization")
        missing = [p for p in sp.NAV_STEPS if p not in env.body.primitives]
        if missing:
            return "not_ready", f"navigate_to needs the primitives {', '.join(missing)} (not in the body)"
        sensors = (pose, loc)
        if self._tracked(env):
            track = env.sensor(TRACK)
            if track is None:
                return "not_ready", "a tracked navigate_to needs the track_state pose sensor"
            missing = [p for p in CONFIRM_TIMED if p not in env.body.primitives]
            if missing:
                return "not_ready", (f"a tracked navigate_to needs the primitives {', '.join(missing)} (its confirm "
                                     f"drive; not in the body)")
            sensors += (track,)
        for sensor in sensors:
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
        problem = self._profile_problem(env, view) or lease_problem(health)
        if problem is not None:
            return problem
        problem = self.taught_problem(env, view, params)
        if problem is not None:
            return problem
        place = view.teach.place(params["location_id"], env.robot_id)
        if self._tracked(env):
            return _tracked_problem(env.robot_id, health, place.epoch)
        return _localization_problem(health.localization, place.epoch, health.localization_error)

    def _profile_problem(self, env, view):
        if self._tracked(env):
            if view.perception.navigate_to_tracked is None:
                return "not_ready", (f"arena.{env.profile}.yaml has no perception.navigate_to_tracked (arrival "
                                     f"bounds, coast limit): navigate_to is not set up for a tracked body here")
            return None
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
        problem = self._profile_problem(env, view) or lease_problem(health)
        if problem is not None:
            return problem
        state = health.localization  # any ok epoch: a place of another epoch is not listed, it is not "not ready"
        if self._tracked(env):
            return _tracked_problem(env.robot_id, health, getattr(state, "epoch", None))
        return _localization_problem(state, getattr(state, "epoch", None), health.localization_error)

    def listed(self, env, view, health):
        state = health.localization
        if self._body_problem(env) is not None or self._profile_problem(env, view) is not None or state is None:
            return ()
        if self._tracked(env):
            if _tracked_problem(env.robot_id, health, state.epoch) is not None:
                return ()
        elif not state.ok:
            return ()
        taught = self._taught_ids(env, view.teach.places, lambda place_id: self.taught_problem(
            env, view, {"location_id": place_id, "route_id": None}))
        return [p for p in taught if view.teach.place(p, env.robot_id).epoch == state.epoch]

    def _place(self, run):
        """The taught place and navigate_to's thresholds of this run's arena view; StepFailure when either is gone."""
        tracked = self._tracked(run.env)
        nav = run.view.perception.navigate_to_tracked if tracked else run.view.perception.navigate_to
        if nav is None:
            raise StepFailure("not_ready", f"the arena has no perception.navigate_to{'_tracked' if tracked else ''}")
        problem = self._body_problem(run.env) or self.taught_problem(run.env, run.view, run.params)
        if problem is not None:
            raise StepFailure(*problem)
        return run.view.teach.place(run.params["location_id"], run.env.robot_id), nav

    @staticmethod
    def _cached_ok(run):
        """The instance's cached localization is ok (ctx.health(), never MCP); unknown (no ctx, no snapshot) is not."""
        try:
            return run.ctx.health()["snapshot"]["localization"]["state"]["ok"] is True
        except (AttributeError, KeyError, TypeError):
            return False

    def plan(self, run, planner, rationale):
        place, nav = self._place(run)
        loc, pose = run.env.sensor(LOCALIZATION), run.env.sensor(POSE)
        loc_ms, pose_ms = fresh_timeout_ms(run.env, run.view, loc), fresh_timeout_ms(run.env, run.view, pose)
        goal = {"x": place.pose.x, "y": place.pose.y, "yaw": place.pose.yaw}
        head, fresh_pose = [], {"id": "fresh_pose", "primitive": "check_fresh",
                                "args": {"sensor": pose[0], "timeout_ms": pose_ms}}
        if self._tracked(run.env):
            if not self._cached_ok(run):
                head = self._confirm_steps(run, nav)
            tail = [fresh_pose, {"id": "arrived", "primitive": "classify", "args": {
                "check": TRACKED_ARRIVAL, "timeout_ms": (nav.arrival_updates + ARRIVAL_SPARE) * pose_ms}}]
        else:
            tail = [
                fresh_pose,
                {"id": "pose", "primitive": "read", "args": {"sensor": pose[0], "timeout_ms": pose_ms}},
                {"id": "loc_after", "primitive": "read", "args": {"sensor": loc[0], "timeout_ms": loc_ms}},
                {"id": "arrived", "primitive": "classify", "args": {"check": "arrival"}},
            ]
        steps = head + [
            {"id": "fresh_loc", "primitive": "check_fresh", "args": {"sensor": loc[0], "timeout_ms": loc_ms}},
            {"id": "loc", "primitive": "read", "args": {"sensor": loc[0], "timeout_ms": loc_ms}},
            {"id": "loc_ok", "primitive": "classify", "args": {"check": "localization"}},
            {"id": "path", "primitive": "path_check", "args": {**goal, "timeout_ms": nav.path_timeout_ms}},
            {"id": "nav", "primitive": "nav_goal", "args": {**goal, "timeout_ms": nav.nav_timeout_ms}},
        ] + tail + [{"id": "report", "primitive": "report", "args": {}}]
        return self.make_plan(run, steps, planner, rationale)

    @staticmethod
    def _confirm_steps(run, nav):
        track = run.env.sensor(TRACK)
        track_ms = fresh_timeout_ms(run.env, run.view, track)
        return [
            {"id": "fresh_track", "primitive": "check_fresh", "args": {"sensor": track[0], "timeout_ms": track_ms}},
            {"id": "track", "primitive": "read", "args": {"sensor": track[0], "timeout_ms": track_ms}},
            {"id": "confirm_ready", "primitive": "classify",
             "args": {"check": CONFIRM_READY, "timeout_ms": GUARD_READY_WAIT_MS}},
            {"id": "confirm_track", "primitive": "timed_move",
             "args": {"v": nav.confirm_v_mps, "w": 0.0, "duration_s": nav.confirm_s}},
            {"id": "confirmed", "primitive": "classify", "args": {"check": CONFIRMED, "timeout_ms": CONFIRM_WAIT_MS}},
            {"id": "nav_ready", "primitive": "wait", "args": {"seconds": NAV_READY_S}},
        ]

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
        if check == CONFIRM_READY:
            return await self._confirm_ready(run, step, place)
        if check == CONFIRMED:
            return await self._confirmed(run, step, place)
        if check == TRACKED_ARRIVAL:
            return await self._tracked_arrival(run, step, place, nav)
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

    # ------------------------------------------------------------------ a tracked body (A10)

    async def _confirm_ready(self, run, step, place):
        try:
            track = track_state_of(run.outputs["track"])
        except ValueError as exc:
            raise StepFailure(LOCALIZATION_INVALID, f"track_state: {exc}", step.id) from None
        problem = _confirmable_problem(track, place.epoch, run.env.robot_id)
        if problem is not None:
            raise StepFailure(*problem, step.id)
        reads = await self._guard_idle(run, step)
        run.log.write("confirm_ready", step=step.id, guard_reads=reads, **track.as_dict())
        if run.ctx is not None:
            run.ctx.set_location(None)  # the confirm drive moves the car: its location is unknown until verified
        return track.as_dict()

    @staticmethod
    async def _guard_idle(run, step):
        """Poll the car's /hive/guard_state until it is idle (the number of reads); a timed move sent in an estop
        latch is dropped. Override: MANUAL_OVERRIDE at once; any other mode or no state until the timeout: the
        confirm drive cannot run (LOCALIZATION_INVALID: the track stays unconfirmed)."""
        ms = step.args["timeout_ms"]
        deadline, reads = time.monotonic() + ms / 1000, 0
        while True:
            reads += 1
            try:
                read = await run.client.read(GUARD_STATE_TOPIC, GUARD_STATE_TYPE, min(READ_TIMEOUT_MS, ms))
                mode, why = guard_mode_of(read.message), None
            except Exception as exc:  # noqa: BLE001 - unreadable or malformed: unknown, never idle
                mode, why = None, f"{exc}"[:160]
            if mode == "idle":
                return reads
            if mode == "override":
                raise StepFailure(MANUAL_OVERRIDE, "the cmd guard reports a manual override: no confirm drive",
                                  step.id)
            if time.monotonic() >= deadline:
                state = f"in {mode}" if mode is not None else f"unreadable ({why})"
                raise StepFailure(LOCALIZATION_INVALID, (
                    f"the cmd guard is {state}, not idle, {ms} ms after confirm_ready: the confirm drive cannot run "
                    f"and the track stays unconfirmed"), step.id)
            await asyncio.sleep(POLL_S)

    @staticmethod
    async def _read_states(run):
        """(localization state or None, track state or None, why any is None), read now (MCP)."""
        out, errors = [], []
        for kind, parse in ((LOCALIZATION, localization_of), (TRACK, track_state_of)):
            sensor = run.env.sensor(kind)
            try:
                read = await run.client.read(sensor[1], sensor[2], fresh_timeout_ms(run.env, run.view, sensor))
                out.append(parse(read.message))
            except Exception as exc:  # noqa: BLE001 - unreadable or malformed: unknown, never ok
                out.append(None)
                errors.append(f"{sensor[0]}: {exc}"[:160])
        return out[0], out[1], "; ".join(errors)

    @staticmethod
    async def _confirmed(run, step, place):
        """Poll the localization and track states until both are ok in place's epoch for this robot (the confirm
        drive confirmed the track); LOCALIZATION_INVALID at the step's timeout."""
        ms = step.args["timeout_ms"]
        deadline, polls = time.monotonic() + ms / 1000, 0
        while True:
            state, track, why = await NavigateTo._read_states(run)
            polls += 1
            if state is not None and state.ok and state.epoch == place.epoch and track is not None \
                    and track.tracked == run.env.robot_id and track.ok and track.epoch == place.epoch:
                record = {"epoch": place.epoch, "polls": polls, "confirm": track.confirm}
                run.log.write("confirmed", step=step.id, **record)
                return record
            if time.monotonic() >= deadline:
                text = _track_text(track) if track is not None else why or "no track state"
                raise StepFailure(LOCALIZATION_INVALID, (
                    f"the track did not confirm within {ms} ms of the confirm drive ({text}; localization "
                    f"{None if state is None else state.as_dict()}; confirm {None if track is None else track.confirm}"
                    f")"), step.id)
            await asyncio.sleep(POLL_S)

    async def _lost(self, run, step, failure):
        """LOCALIZATION_INVALID when the tracked localization is not ok now (or not of the place's epoch), with
        failure's own detail; else failure. The localizer publishes no pose and stops Nav2's TF while not ok."""
        place = run.view.teach.place(run.params["location_id"], run.env.robot_id)
        epoch = getattr(place, "epoch", None)
        state, track, why = await self._read_states(run)
        if state is not None and state.ok and (epoch is None or state.epoch == epoch):
            return failure
        text = _track_text(track) if track is not None else why or "no track state"
        loc = "no localization state" if state is None else f"localization ok {state.ok} epoch {state.epoch}"
        return StepFailure(LOCALIZATION_INVALID, (f"the tracked localization is not ok ({text}; {loc}) after "
                                                  f"{failure.code}: {failure.message}"), failure.step or step.id)

    async def step_failed(self, run, step, failure):
        if not self._tracked(run.env) or failure.code in (NAV_CANCELED, LOCALIZATION_INVALID) \
                or step.primitive == "timed_move":
            return failure
        return await self._lost(run, step, failure)

    async def _tracked_arrival(self, run, step, place, nav):
        sensor = run.env.sensor(POSE)
        topic, mtype, pose_ms = sensor[1], sensor[2], fresh_timeout_ms(run.env, run.view, sensor)
        ms = step.args["timeout_ms"]
        deadline = time.monotonic() + ms / 1000
        seen = run.data.setdefault("last_stamp", {})
        inside, reads, last = 0, 0, None
        while inside < nav.arrival_updates:
            remaining = int((deadline - time.monotonic()) * 1000)
            if remaining <= 0:
                raise StepFailure(NOT_ARRIVED, (
                    f"Nav2 reported success, but {inside} of {nav.arrival_updates} consecutive tracked poses lay "
                    f"within {nav.arrival_xy_m:g} m / {nav.arrival_yaw_rad:g} rad of {run.params['location_id']} "
                    f"after {ms} ms ({reads} poses, last error {last})"), step.id)
            try:
                result = await reading.read_newer(run.client, topic, mtype, min(pose_ms, remaining),
                                                  after=seen.get(topic))
            except reading.NoNewMessage as exc:  # occluded past the coast limit: the localizer publishes none
                if remaining < pose_ms:  # the window's last read, cut short by the window: NOT_ARRIVED at the top
                    continue
                raise await self._lost(run, step, StepFailure(SENSOR_STALE, str(exc), step.id)) from None
            except Exception as exc:  # noqa: BLE001 - the server's own read timeout is the same: no new pose
                raise await self._lost(run, step, _failure_of(exc, step)) from None
            stamp = None if result.truncated else reading.stamp_of(result.message)
            if stamp is None:
                raise StepFailure(SENSOR_STALE, f"{topic}: a tracked pose without a header stamp (or truncated)",
                                  step.id)
            seen[topic], reads = stamp, reads + 1
            try:
                x, y, yaw = reading.map_pose_of(result.message)
            except reading.NotInMap as exc:
                raise StepFailure(LOCALIZATION_INVALID, f"robot_pose: {exc}", step.id) from None
            except ValueError as exc:
                raise StepFailure(SENSOR_STALE, f"robot_pose: {exc}", step.id) from None
            xy = math.hypot(x - place.pose.x, y - place.pose.y)
            dyaw = abs(math.remainder(yaw - place.pose.yaw, 2 * math.pi))
            last = [round(xy, 4), round(dyaw, 4)]
            inside = inside + 1 if xy <= nav.arrival_xy_m and dyaw <= nav.arrival_yaw_rad else 0
        state, _, why = await self._read_states(run)
        problem = _localization_problem(state, place.epoch, why)
        if problem is not None:
            raise StepFailure(*problem, step.id)
        path = run.outputs.get("path")
        record = {"location_id": run.params["location_id"], "route_id": run.params["route_id"], "epoch": place.epoch,
                  "tracked": True, "pose": [round(x, 4), round(y, 4), round(yaw, 4)],
                  "place": [place.pose.x, place.pose.y, place.pose.yaw],
                  "xy_error_m": last[0], "yaw_error_rad": last[1], "updates": inside,
                  "needed": nav.arrival_updates, "reads": reads,
                  "tolerance": [nav.arrival_xy_m, nav.arrival_yaw_rad],
                  "path_length_m": path.get("length_m") if isinstance(path, dict) else None}
        run.log.write("arrival", **record)
        return record

    # ------------------------------------------------------------------ recovery and the outcome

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
