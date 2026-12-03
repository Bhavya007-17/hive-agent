"""search_object and approach_object (A13, docs/CAMERA_CAR.md sections 2-3): a camera car alone, by its own camera.

Both are camera-relative: no map, no pose, no taught area, so no camera pose epoch gate (the epoch is still bumped by
every move, base._camera_moves, so inspect_area refuses camera_moved after them). Every look is one plan: an optional
move (a timed move at the deadband floor, then perception.<skill>.settle_s), on the first look and every verify look a
check that the cmd guard is idle (the car is still), then check_fresh and a snapshot of the camera. A frame is used
only when it is not byte-identical to an earlier one of the attempt (a frozen camera), decodes and has contrast
(perception.capture_image.min_pixel_std). Blobs are the label's colour profile (perception.inspect_area) of at least
min_blob_px pixels anywhere in the frame; the bearing of a blob is -atan(e / f) with e its centroid's column minus the
image centre and f = (width / 2) / tan(hfov / 2), positive to the left (counter-clockwise).

search_object(label): exactly one blob: turn toward it (each turn <= turn_max_s, its length from the bearing and the
turn ratio learned from the previous turn) and look again until |e| <= center_tol_px, then succeeded with an
object_seen observation in camera terms only (no location_id, no arena xy). Several blobs: failed ambiguous_object.
None: one sweep of step_deg counter-clockwise and look again, at most max_steps sweeps (the angle is commanded, not
measured), then failed object_not_present. It never moves forward.

approach_object(label): needs the robot's taught stop (teach.approaches, `hive-agent teach approach`): the bottom row
of a blob whose near edge is standoff_m ahead of the car's front. On a snapshot newer than the last move: no blob
(target_lost) or several (ambiguous_object) stop the car; past the stop row by more than stop_tol_past_px is
overshoot; off centre by more than center_tol_px a turn; within stop_tol_before_px short of the stop a verify look
(still, fresh, in band and centred: succeeded); else one forward step at the floor speed of step_s scaled down by the
row error over slow_px (at least min_step_s). max_steps looks or max_elapsed_s abort it. No move is sent without a
fresh sighting of exactly one blob of the label just before it.

A verdict (not present, ambiguous, lost, overshoot, aborted) after a move stops the car through the guard first and
is failed. Any other failure after a move (a stale or frozen camera, an unreadable guard) stops the car best-effort
and is uncertain: the car moved and what it did is not verified. Nothing marks an effect: a cancel ends canceled and
the instance stops the car. The plans are the skill's own: no LLM choice, no recovery."""
import asyncio
import hashlib
import math
import time
from dataclasses import dataclass

import cv2
import numpy as np

from hive_agent.core.health import GUARD_STATE_TOPIC, GUARD_STATE_TYPE, READ_TIMEOUT_MS, guard_mode_of
from hive_agent.core.outcome import Outcome
from hive_agent.teach import model as teach_model

from . import step_plan as sp, vision
from .base import (FAILURE_CODES, IMAGE_UNUSABLE, MANUAL_OVERRIDE, SENSOR_STALE, AttemptLog, RecordingClient, Run,
                   Skill, StepFailure, _failed, fresh_timeout_ms, lease_problem, plan_seconds, run_primitive)
from .map_area import _known_number
from .navigate import GUARD_READY_WAIT_MS, POLL_S
from .pickplace import AMBIGUOUS_OBJECT, MIN_MOVE_S, OBJECT_NOT_PRESENT, _clamp, _ids_problem, _learn, _r

SEARCH, APPROACH = "search_object", "approach_object"
CAMERA = "camera"
# codes
TARGET_LOST = "target_lost"              # the one blob an approach follows is gone from a fresh frame: stopped
OVERSHOOT = "overshoot"                  # past the taught stop row by more than stop_tol_past_px: stopped
APPROACH_UNTAUGHT = "approach_untaught"  # no taught stop for this robot's camera (hive-agent teach approach)
ABORTED = "aborted"                      # max_steps / max_elapsed_s / max_center_steps reached: stopped
NOT_STATIONARY = "not_stationary"        # the guard did not report idle within GUARD_READY_WAIT_MS of a still check
NOT_OBSERVABLE = "not_observable"
SEEK_CODES = (OBJECT_NOT_PRESENT, AMBIGUOUS_OBJECT, TARGET_LOST, OVERSHOOT, APPROACH_UNTAUGHT, ABORTED,
              NOT_STATIONARY)

PRIMITIVES = ("read", "check_fresh", "snapshot", "timed_move", "stop", "wait")
TURN_FACTS = ("deadband.w_start_radps", "deadband.wheel_start_mps", "drive.wheel_base_m")
STRAIGHT_FACTS = ("deadband.v_start_mps", "deadband.wheel_start_mps")
STILL = "stationary"
STOP_STEPS = ({"id": "stop", "primitive": "stop", "args": {}},)


@dataclass(frozen=True)
class Setup:
    policy: object     # perception.search_object / approach_object
    sensor: tuple      # (sensor id, topic, type, rate_hz) of the camera
    hfov_rad: float
    w: float           # the floor turn rate: no slower spin turns as commanded through the guard
    v: float           # the floor speed (0.0 for search: it never drives)
    fresh_ms: int


@dataclass(frozen=True)
class Seen:
    """One blob of a frame in camera terms."""

    centroid_px: tuple
    bottom_row: float
    area_px: float
    confidence: float
    center_err_px: float   # centroid column minus the image centre, + right
    bearing_rad: float     # + left (counter-clockwise)


@dataclass(frozen=True)
class Sight:
    image_ref: str
    width: int
    height: int
    blobs: tuple


def setup_of(env, view, name):
    """The Setup of the skill on this body and profile, or StepFailure(not_ready) naming what is missing."""
    policy = getattr(view.perception, name)
    if policy is None:
        raise StepFailure("not_ready", f"arena.{env.profile}.yaml has no perception.{name}: {name} is not set up on "
                                       f"this profile")
    sensor = env.sensor(CAMERA)
    if sensor is None or sensor[3] is None:
        raise StepFailure("not_ready", f"{name} needs a {CAMERA} with a known topic, type and rate_hz")
    keys = (f"{sensor[0]}.hfov_deg",) + TURN_FACTS + (STRAIGHT_FACTS if name == APPROACH else ())
    unknown = [k for k in dict.fromkeys(keys) if _known_number(env, k) is None]
    if unknown:
        raise StepFailure("not_ready", f"{name} needs {', '.join(unknown)} (unknown on profile {env.profile}): the "
                                       f"field of view sets the bearing, the deadband the speeds; never a default "
                                       f"number")
    missing = [p for p in PRIMITIVES if p not in env.body.primitives]
    if missing:
        raise StepFailure("not_ready", f"{name} needs the primitives {', '.join(missing)} (not in the body)")
    if view.perception.inspect_area is None:
        raise StepFailure("not_ready", f"arena.{env.profile}.yaml has no perception.inspect_area: no colour profiles")
    number = lambda key: _known_number(env, key)  # noqa: E731
    up = lambda value: math.ceil(value * 1e4) / 1e4  # noqa: E731  (the rounded command stays at or above the floor)
    v_max, w_max = float(env.body.safety["v_max_mps"]), float(env.body.safety["w_max_radps"])
    # the guard floors each wheel to wheel_start: a spin slower than 2 wheel_start / wheel_base is altered
    w = up(max(number("deadband.w_start_radps"), 2 * number("deadband.wheel_start_mps") / number("drive.wheel_base_m")))
    if w > w_max:
        raise StepFailure("not_ready", f"{name}: the floor turn rate {w:.3f} rad/s exceeds the body's w_max_radps "
                                       f"{w_max:g}")
    v = 0.0
    if name == APPROACH:
        v = up(max(number("deadband.v_start_mps"), number("deadband.wheel_start_mps")))
        if v > v_max:
            raise StepFailure("not_ready", f"{name}: the floor speed {v:g} m/s exceeds the body's v_max_mps {v_max:g}")
    fresh_ms = fresh_timeout_ms(env, view, sensor)
    return Setup(policy, sensor, math.radians(number(f"{sensor[0]}.hfov_deg")), w, v, fresh_ms)


def colour_of(view, label):
    """The HsvProfile of label, StepFailure(not_observable) without one."""
    section = view.perception.inspect_area
    colour = None if section is None else section.profile_for(label)
    if colour is None:
        raise StepFailure(NOT_OBSERVABLE, f"no colour profile for {label} in perception.inspect_area.labels")
    return colour


def stop_of(env, view):
    """The robot's taught stop for its camera, StepFailure(approach_untaught) without one."""
    sid, topic = env.sensor(CAMERA)[:2]
    entry = view.teach.approach(env.robot_id)
    if entry is None:
        raise StepFailure(APPROACH_UNTAUGHT, f"{env.robot_id} has no taught approach stop on profile {env.profile}: "
                                             f"run hive-agent teach approach {env.robot_id} --standoff-m <d>")
    if (entry.sensor, entry.topic) != (sid, topic):
        raise StepFailure(APPROACH_UNTAUGHT, f"the approach stop was taught on {entry.sensor} {entry.topic}, the "
                                             f"body's camera is {sid} {topic}: run hive-agent teach approach "
                                             f"{env.robot_id} --standoff-m <d> again")
    return entry


def _move(v, w, duration_s):
    return {"v": _r(v), "w": _r(w), "duration_s": _r(duration_s)}


def look_steps(setup, move=None, still=False):
    """One look: [move, settle], [still], check_fresh, snapshot."""
    sid, ms = setup.sensor[0], setup.fresh_ms
    steps = []
    if move is not None:
        steps.append({"id": "move", "primitive": "timed_move", "args": move})
        if setup.policy.settle_s > 0:
            steps.append({"id": "settle", "primitive": "wait", "args": {"seconds": setup.policy.settle_s}})
    if still:
        steps.append({"id": "still", "primitive": "classify", "args": {"check": STILL, "timeout_ms": GUARD_READY_WAIT_MS}})
    return steps + [{"id": "fresh", "primitive": "check_fresh", "args": {"sensor": sid, "timeout_ms": ms}},
                    {"id": "snapshot", "primitive": "snapshot", "args": {"sensor": sid, "timeout_ms": ms}}]


def sweep_move(setup):
    """One search sweep: step_deg counter-clockwise at the floor turn rate (commanded, not measured)."""
    return _move(0.0, setup.w, math.radians(setup.policy.step_deg) / setup.w)


def turn_move(setup, bearing, ratio=1.0):
    """A turn toward a bearing at the floor rate, its length from the learned ratio, within [MIN_MOVE_S, turn_max_s]."""
    duration = _clamp(abs(bearing) / (setup.w * ratio), MIN_MOVE_S, setup.policy.turn_max_s)
    return _move(0.0, math.copysign(setup.w, bearing), duration)


def forward_move(setup, row_err):
    """A forward step at the floor speed: step_s, scaled down by row_err / slow_px, at least min_step_s."""
    p = setup.policy
    return _move(setup.v, 0.0, _clamp(p.step_s * row_err / p.slow_px, p.min_step_s, p.step_s))


def steps_bound(env, view, name):
    """The most the plans of one attempt take under the A4 accounting (base.plan_seconds), every loop at its most
    iterations: search: the first look, max_steps sweeps, max_center_steps turns of turn_max_s and a stop; approach:
    the first look, max_steps iterations each at the longest of a turn of turn_max_s, a forward step of step_s and a
    verify look, and two stops (the verdict's, the uncertain one's). StepFailure(not_ready) as setup_of."""
    setup = setup_of(env, view, name)
    p = setup.policy
    first, stop = plan_seconds(look_steps(setup, still=True)), plan_seconds(STOP_STEPS)
    turn = plan_seconds(look_steps(setup, _move(0.0, setup.w, p.turn_max_s)))
    if name == SEARCH:
        return first + p.max_steps * plan_seconds(look_steps(setup, sweep_move(setup))) + p.max_center_steps * turn + stop
    return first + p.max_steps * _iteration(setup) + 2 * stop


def _iteration(setup):
    p = setup.policy
    return max(plan_seconds(look_steps(setup, _move(0.0, setup.w, p.turn_max_s))),
               plan_seconds(look_steps(setup, _move(setup.v, 0.0, p.step_s))),
               plan_seconds(look_steps(setup, still=True)))


def elapsed_bound(env, view, name):
    """The most one attempt takes (the A9 timeouts gate): steps_bound, and for approach at most max_elapsed_s (the
    clock starts before the first look) plus the one iteration begun before it ran out and the two stops."""
    bound = steps_bound(env, view, name)
    if name == SEARCH:
        return bound
    setup = setup_of(env, view, name)
    return min(bound, setup.policy.max_elapsed_s + _iteration(setup) + 2 * plan_seconds(STOP_STEPS))


# ------------------------------------------------------------------ the skills


class _SeekSkill(Skill):
    requires = (CAMERA,)
    report_list = None     # no fleet report list: the labels are the arena's, not taught ids (Hive's report stays)
    failure_codes = FAILURE_CODES + SEEK_CODES + (NOT_OBSERVABLE,)

    def params_problem(self, params):
        return _ids_problem(params, ("label",))

    def _problem(self, env, view, health, label=None):
        try:
            setup_of(env, view, self.name)
            if label is not None:
                colour_of(view, label)
            if self.name == APPROACH:
                stop_of(env, view)
        except StepFailure as failure:
            return failure.code, failure.message
        problem = self._stale_problem(env, health)
        if problem is not None:
            return problem
        # estop holds the wheels at zero (a fleet reset's 1 s latch): stationary; the first look's still step
        # waits for idle before any move
        if health.guard_mode not in ("idle", "estop"):
            return "not_ready", (f"the car is not stationary: the cmd guard's mode is {health.guard_mode} in the "
                                 f"cached health, not idle or estop")
        return lease_problem(health)

    def precheck(self, env, params, health):
        problem = self._sensor_setup_problem(env)
        if problem is not None:
            return problem
        try:
            view = env.view()
        except teach_model.ArenaDataError as exc:
            return "not_ready", f"arena: {exc}"
        return self._problem(env, view, health, params["label"])

    def ready_problem(self, env, view, error, health):
        problem = self._sensor_setup_problem(env)
        if problem is not None:
            return problem
        if error is not None:
            return "not_ready", f"arena: {error}"
        return self._problem(env, view, health)


class SearchObject(_SeekSkill):
    name = SEARCH


class ApproachObject(_SeekSkill):
    name = APPROACH


# ------------------------------------------------------------------ one attempt


class _Seek:
    def __init__(self, skill, env, ctx, params):
        self.skill, self.env, self.ctx, self.params = skill, env, ctx, dict(params)
        self.label = self.params.get("label")
        self.log = AttemptLog(env.runs_dir / (ctx.run_id or "no_run") / f"{ctx.attempt_id}.jsonl")
        self.view = self.setup = self.colour = self.stop = self.run_ = None
        self.frames = []
        self.moved = False
        self.ratio = 1.0

    async def run(self):
        self.log.write("attempt", robot_id=self.env.robot_id, skill=self.skill.name, params=self.params,
                       profile=self.env.profile, body_digest=self.env.body.digest)
        started = time.monotonic()
        try:
            self.view = self.env.view()
            self.setup = setup_of(self.env, self.view, self.skill.name)
            self.colour = colour_of(self.view, self.label)
            if self.skill.name == APPROACH:
                self.stop = stop_of(self.env, self.view)
        except teach_model.ArenaDataError as exc:
            return self._end(_failed(StepFailure("not_ready", f"arena: {exc}")))
        except StepFailure as failure:
            return self._end(_failed(failure))
        self.run_ = Run(self.env, self.params, self.ctx.attempt_id, self.ctx.run_id, self.view, self.log,
                        RecordingClient(self.ctx.client, self.log), ctx=self.ctx)
        self.log.write("setup", w_floor=self.setup.w, v_floor=self.setup.v, fresh_ms=self.setup.fresh_ms,
                       stop_row=None if self.stop is None else self.stop.stop_row)
        try:
            out = await (self._search() if self.skill.name == SEARCH else self._approach(started))
        except StepFailure as failure:
            self.log.write("step_failed", step=failure.step, code=failure.code, message=failure.message,
                           moved=self.moved)
            if not self.moved:
                return self._end(_failed(failure))
            await self._stop_best_effort()
            out = Outcome("uncertain", {"label": self.label},
                          {"code": failure.code,
                           "message": f"{failure.code} at {failure.step} after the car moved: {failure.message}"[:300]})
        return self._end(out)

    def _end(self, out):
        self.log.write("outcome", status=out.status, result=out.result, error=out.error, observations=out.observations)
        return out

    async def _stop_best_effort(self):
        try:
            await self._run_plan(STOP_STEPS, "stop after a failure that followed a move")
        except StepFailure as failure:
            self.log.write("stop_failed", code=failure.code, message=failure.message)

    async def _halt(self, code, message, result):
        """A verdict: stop the car through the guard when it moved, then failed."""
        if self.moved:
            await self._run_plan(STOP_STEPS, f"stop: {code}")
        return _failed(StepFailure(code, message), {"label": self.label, **result})

    async def _run_plan(self, steps, rationale):
        steps = [dict(s) for s in steps]
        plan = sp.StepPlan.model_validate({
            "schema": sp.SCHEMA, "attempt_id": self.ctx.attempt_id, "robot_id": self.env.robot_id,
            "skill": self.skill.name, "body_digest": self.env.body.digest, "steps": steps,
            "commit_point": steps[-1]["id"], "planner": "template", "rationale": rationale[:600]})
        problems = sp.plan_problems(plan, self.env.body)
        self.log.write("plan", plan=plan.as_json(), problems=problems)
        if problems:
            raise StepFailure("bad_plan", "; ".join(problems))
        self.ctx.publish_plan(plan.as_json())
        outputs = {}
        for step in plan.steps:
            if step.primitive == "classify":
                value = await self._still(step)
            else:
                if step.primitive == "timed_move":
                    self.moved = True   # from here a failure is uncertain: the car may have moved
                value = await run_primitive(self.run_, step)
            outputs[step.id] = value
            self.log.write("step", step=step.id, primitive=step.primitive, ok=True)
        return outputs

    async def _still(self, step):
        """Poll the guard state until idle (the car is still): override is MANUAL_OVERRIDE at once; any other mode or
        no state until timeout_ms is NOT_STATIONARY (unknown is never still)."""
        if step.args.get("check") != STILL:
            raise StepFailure("skill_error", f"{self.skill.name} has no classify check {step.args.get('check')!r}",
                              step.id)
        ms = step.args["timeout_ms"]
        deadline = time.monotonic() + ms / 1000
        while True:
            try:
                read = await self.run_.client.read(GUARD_STATE_TOPIC, GUARD_STATE_TYPE, min(READ_TIMEOUT_MS, ms))
                mode, why = guard_mode_of(read.message), None
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 - unreadable or malformed: unknown, never still
                mode, why = None, f"{exc}"[:160]
            if mode == "idle":
                return True
            if mode == "override":
                raise StepFailure(MANUAL_OVERRIDE, "the cmd guard reports a manual override", step.id)
            if time.monotonic() >= deadline:
                state = f"in {mode}" if mode is not None else f"unreadable ({why})"
                raise StepFailure(NOT_STATIONARY, f"the cmd guard is {state}, not idle, after {ms} ms: the car is not "
                                                  f"known to be still", step.id)
            await asyncio.sleep(POLL_S)

    async def _look(self, why, move=None, still=False):
        outputs = await self._run_plan(look_steps(self.setup, move, still), why)
        return self._sight(outputs["snapshot"], "snapshot")

    def _sight(self, snap, step_id):
        """The blobs of the label in a fresh frame (checked: not frozen, decodable, with contrast, the taught size)."""
        digest = hashlib.sha256(snap.data).hexdigest()
        if digest in self.frames:
            raise StepFailure(SENSOR_STALE, "the frame is byte-identical to an earlier one of this attempt: the camera "
                                            "is frozen", step_id)
        self.frames.append(digest)
        bgr = cv2.imdecode(np.frombuffer(snap.data, dtype=np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            raise StepFailure(SENSOR_STALE, "the snapshot is not a decodable image", step_id)
        std = float(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).std())
        floor = self.view.perception.capture_image.min_pixel_std
        if std < floor:
            raise StepFailure(IMAGE_UNUSABLE, f"frame grey-level std {std:.2f} < {floor:g}: no contrast (blackout?)",
                              step_id)
        height, width = bgr.shape[:2]
        if self.stop is not None and (width, height) != (self.stop.image.width, self.stop.image.height):
            raise StepFailure(SENSOR_STALE, f"the frame is {width}x{height}, the stop was taught on "
                                            f"{self.stop.image.width}x{self.stop.image.height}", step_id)
        path = self.env.runs_dir / (self.ctx.run_id or "no_run") / "images" / \
            f"{self.ctx.attempt_id}_{len(self.frames)}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(snap.data)
        frame = [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]]
        found = vision.find_blobs(bgr, frame, self.colour, kernel_px=self.view.perception.inspect_area.morph_kernel_px,
                                  min_blob_px=self.setup.policy.min_blob_px)
        f = (width / 2) / math.tan(self.setup.hfov_rad / 2)
        blobs = []
        for b in found:
            e = float(b.centroid_px[0]) - (width - 1) / 2
            blobs.append(Seen((_r(b.centroid_px[0], 1), _r(b.centroid_px[1], 1)), float(b.contact_px[1]),
                              float(b.area_px), _r(b.confidence, 3), _r(e, 1), _r(-math.atan(e / f))))
        sight = Sight(path.resolve().as_uri(), width, height, tuple(blobs))
        self.log.write("frame", k=len(self.frames), path=str(path), sha256=digest, grey_std=round(std, 2),
                       blobs=[{"centroid_px": s.centroid_px, "bottom_row": s.bottom_row, "area_px": s.area_px,
                               "bearing_rad": s.bearing_rad} for s in blobs])
        return sight

    def _learn_turn(self, before, move, after):
        """The turn ratio from a turn between two sightings of one blob (the bearing change over the commanded)."""
        if len(after.blobs) != 1:
            return
        achieved = (before.bearing_rad - after.blobs[0].bearing_rad) * math.copysign(1.0, move["w"])
        self.ratio = _learn(achieved, abs(move["w"]) * move["duration_s"])
        self.log.write("ratio", turn=round(self.ratio, 3))

    async def _turn(self, seen, why):
        move = turn_move(self.setup, seen.bearing_rad, self.ratio)
        sight = await self._look(why, move)
        self._learn_turn(seen, move, sight)
        return sight

    # ------------------------------------------------------------------ search_object

    async def _search(self):
        p, label = self.setup.policy, self.label
        sight = await self._look("search: the first look, the car still", still=True)
        sweeps = turns = 0
        swept = 0.0
        while True:
            if len(sight.blobs) > 1:
                return await self._search_verdict(AMBIGUOUS_OBJECT, (
                    f"{len(sight.blobs)} {label} blobs in one frame: which one is meant is not known"),
                    {"found": False, "blobs": len(sight.blobs), "image_ref": sight.image_ref})
            if not sight.blobs:
                if sweeps >= p.max_steps:
                    return await self._search_verdict(OBJECT_NOT_PRESENT, (
                        f"no {label} blob in {sweeps + 1} looks over {sweeps} sweeps of {p.step_deg:g} deg "
                        f"({math.degrees(swept):.0f} deg commanded, not measured)"),
                        {"found": False, "sweeps": sweeps, "swept_deg_commanded": round(math.degrees(swept), 1)})
                sweeps += 1
                move = sweep_move(self.setup)
                swept += move["w"] * move["duration_s"]
                sight = await self._look(f"search: sweep {sweeps} of {p.max_steps}, then look", move)
                continue
            seen = sight.blobs[0]
            if abs(seen.center_err_px) <= p.center_tol_px:
                return self._found(sight, seen)
            if turns >= p.max_center_steps:
                return await self._search_verdict(ABORTED, (
                    f"{label} still {seen.center_err_px:+.0f} px off centre after max_center_steps "
                    f"{p.max_center_steps} turns"), {"found": False, "center_err_px": seen.center_err_px})
            turns += 1
            sight = await self._turn(seen, f"search: centring turn {turns} toward {seen.bearing_rad:+.3f} rad")

    async def _search_verdict(self, code, message, result):
        # every search move is a timed turn that ended before the look: the car is still; the instance stops it on
        # any non-success, so no stop of its own (its estop latch would only delay the next skill)
        return _failed(StepFailure(code, message), {"label": self.label, **result})

    def _found(self, sight, seen):
        result = {"label": self.label, "found": True, "bearing_rad": seen.bearing_rad,
                  "center_err_px": seen.center_err_px, "bottom_row": seen.bottom_row, "image_ref": sight.image_ref}
        observation = {"kind": "object_seen", "entity_id": f"{self.label}_1", "label": self.label,
                       "attrs": {"profile": self.label, "confidence": seen.confidence,
                                 "centroid_px": list(seen.centroid_px), "area_px": seen.area_px,
                                 "bearing_rad": seen.bearing_rad, "center_err_px": seen.center_err_px,
                                 "bottom_row": seen.bottom_row, "image_ref": sight.image_ref, "frame": "camera"}}
        return Outcome("succeeded", result, None, [observation])

    # ------------------------------------------------------------------ approach_object

    async def _approach(self, started):
        p, label, stop_row = self.setup.policy, self.label, self.stop.stop_row
        sight = await self._look("approach: the first look, the car still", still=True)
        if not sight.blobs:
            return _failed(StepFailure(OBJECT_NOT_PRESENT, f"no {label} blob in view: nothing to approach (search "
                                                           f"first)"), {"label": label, "image_ref": sight.image_ref})
        if len(sight.blobs) > 1:
            return _failed(StepFailure(AMBIGUOUS_OBJECT, f"{len(sight.blobs)} {label} blobs in view: which one to "
                                                         f"approach is not known"),
                           {"label": label, "blobs": len(sight.blobs), "image_ref": sight.image_ref})
        steps = 0
        while True:
            if not sight.blobs:
                return await self._halt(TARGET_LOST, f"the {label} blob is gone from a fresh frame after {steps} "
                                                     f"step(s): stopped", {"steps": steps, "image_ref": sight.image_ref})
            if len(sight.blobs) > 1:
                return await self._halt(AMBIGUOUS_OBJECT, f"{len(sight.blobs)} {label} blobs in a fresh frame after "
                                                          f"{steps} step(s): stopped",
                                        {"steps": steps, "image_ref": sight.image_ref})
            seen = sight.blobs[0]
            row_err = stop_row - seen.bottom_row   # > 0: short of the stop
            facts = {"steps": steps, "bottom_row": seen.bottom_row, "stop_row": stop_row,
                     "center_err_px": seen.center_err_px, "image_ref": sight.image_ref}
            if row_err < -p.stop_tol_past_px:
                return await self._halt(OVERSHOOT, f"the {label} blob's bottom row {seen.bottom_row:.0f} is "
                                                   f"{-row_err:.0f} px past the stop row {stop_row} (tolerance "
                                                   f"{p.stop_tol_past_px:g}): stopped", facts)
            if steps >= p.max_steps:
                return await self._halt(ABORTED, f"max_steps {p.max_steps} reached {row_err:.0f} px short of the "
                                                 f"stop: stopped", facts)
            elapsed = time.monotonic() - started
            if elapsed >= p.max_elapsed_s:
                return await self._halt(ABORTED, f"max_elapsed_s {p.max_elapsed_s:g} reached ({elapsed:.1f} s) "
                                                 f"{row_err:.0f} px short of the stop: stopped", facts)
            steps += 1
            if abs(seen.center_err_px) > p.center_tol_px:
                sight = await self._turn(seen, f"approach: step {steps}, turn toward {seen.bearing_rad:+.3f} rad")
            elif row_err <= p.stop_tol_before_px:
                sight = await self._look(f"approach: step {steps}, verify at the stop, the car still", still=True)
                done = self._reached(sight, steps)
                if done is not None:
                    return done
            else:
                move = forward_move(self.setup, row_err)
                sight = await self._look(f"approach: step {steps}, forward {row_err:.0f} px short of the stop", move)

    def _reached(self, sight, steps):
        """succeeded when the verify frame holds one blob, centred, its bottom row in the stop band; else None."""
        p, stop_row = self.setup.policy, self.stop.stop_row
        if len(sight.blobs) != 1:
            return None
        seen = sight.blobs[0]
        if not (stop_row - p.stop_tol_before_px <= seen.bottom_row <= stop_row + p.stop_tol_past_px) or \
                abs(seen.center_err_px) > p.center_tol_px:
            return None
        return Outcome("succeeded", {"label": self.label, "reached": True, "bottom_row": seen.bottom_row,
                                     "center_err_px": seen.center_err_px, "stop_row": stop_row,
                                     "standoff_m": self.stop.standoff_m, "image_ref": sight.image_ref,
                                     "steps": steps})


async def run_seek(skill, env, ctx, params):
    """One attempt of search_object or approach_object: the coroutine the instance runs (ctx: SkillContext)."""
    return await _Seek(skill, env, ctx, params).run()
