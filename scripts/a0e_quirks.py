#!/usr/bin/env python3
"""A0E quirk demonstrations with judges: hold, deadband, link_drop, gripper (emulated cars only).

    python3 scripts/a0e_quirks.py [hold] [deadband] [link_drop] [gripper]      (default: all four)

Each demonstration is a driver and a pure judge:

- the driver drives the running emulator the way an agent machine would: commands go through the car's
  rosbridge websocket only. It reads emulator truth through the control channel (COMMON2 contract 4, test
  scripts only) and waits by deadline loops on simulated time from truth. It returns a Trace: the truth
  samples plus every step it took, with the simulated time and the sample count at that moment.
- the judge turns a Trace into a Verdict (passed + reason). It never passes an empty or too-short trace:
  every window it judges must be at least as long as the driver watches it.

Exit status: 0 every quirk passed, 1 a quirk failed or nothing could run, 2 usage error.
"""
import argparse
import functools
import math
import os
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable, Optional, Tuple

import emulator_config
import fleet

QUIRKS = ("hold", "deadband", "link_drop", "gripper")

SAMPLE_PERIOD_S = 0.1
SLICE_S = 0.5  # hold / link_drop: every slice of this length moves more than MOVE_SLICE_M
SLICE_TOL_S = 0.15  # a slice boundary needs a truth sample this close
MOVE_SLICE_M = 0.01
STILL_M = 0.001  # "no movement" and "moved less than 1 mm"
STILL_YAW_RAD = 0.005
STILL_WINDOW_S = 1.0
HELD_OFFSET_M = 0.001  # gripper: block-to-car offset while held
CARRY_M = 0.10  # gripper: the car moves more than this in each phase
GO_MPS, CREEP_MPS, BACK_MPS = 0.3, 0.05, -0.3
HOLD_GO_S, HOLD_STOP_S = 4.0, 2.0
DEADBAND_S = 3.0
DROP_AFTER_S, DROP_S, DROP_STOP_AT_S, DROP_STOP_AFTER_S = 1.0, 3.0, 1.0, 1.0
GRIP_BACK_S, GRIP_SETTLE_S = 2.0, 0.5
EPS = 1e-6
# Drivers: bringing the rosbridge link up before a demonstration, and how long a wait may take on the wall clock.
PRIME_BEFORE_S, PRIME_WAIT_S, PRIME_SETTLE_S, PRIME_TRIES = 0.5, 0.3, 1.5, 5
WALL_FLOOR_S, WALL_FACTOR = 5.0, 3.0
TWIST_TYPE, BOOL_TYPE = "geometry_msgs/msg/Twist", "std_msgs/msg/Bool"
GRIP_YAWS = tuple(k * math.pi / 4 for k in (0, 2, 4, -2, 1, 3, -3, -1))
EMULATED_HOST = fleet.LAPTOP_IP


# ------------------------------------------------------------------------------------- value types


@dataclass(frozen=True)
class Sample:
    """One truth sample of the demonstrated car (and, for the gripper, of the block)."""

    t: float
    x: float
    y: float
    yaw: float
    left_pwm: int
    right_pwm: int
    commands: int  # truth bridges[car].commands: /cmd_vel messages the car's bridge acted on
    faults: Tuple[str, ...] = ()
    block_x: Optional[float] = None
    block_y: Optional[float] = None
    held_by: Optional[str] = None
    jaws_open: Optional[bool] = None


@dataclass(frozen=True)
class Event:
    """One step of a driver: `index` samples had been taken, the newest at simulated time `t`."""

    label: str
    t: float
    index: int
    detail: str
    value: Optional[float] = None  # the `until` of a fault


@dataclass(frozen=True)
class Trace:
    quirk: str
    car: str
    samples: Tuple[Sample, ...] = ()
    events: Tuple[Event, ...] = ()
    pwm: Optional[int] = None  # PWM the bridge must write for the demonstrated command
    block: Optional[str] = None

    def with_sample(self, sample):
        return replace(self, samples=self.samples + (sample,))

    def with_event(self, event):
        return replace(self, events=self.events + (event,))

    def event(self, label):
        """The first step with this label, None when the driver never took it."""
        return next((e for e in self.events if e.label == label), None)


@dataclass(frozen=True)
class Verdict:
    passed: bool
    reason: str


# ------------------------------------------------------------------------------------- judge helpers


class _Reject(Exception):
    """A judge's reason to fail a trace."""


def _need(ok, reason):
    if not ok:
        raise _Reject(reason)


def _judge(check):
    """Wrap a check (trace -> summary, raising _Reject) into a judge (trace -> Verdict)."""

    @functools.wraps(check)
    def judge(trace):
        try:
            return Verdict(True, check(trace))
        except _Reject as exc:
            return Verdict(False, str(exc))

    return judge


def _steps(trace, *labels):
    _need(trace.samples, "the trace has no truth samples")
    events = [trace.event(label) for label in labels]
    for label, event in zip(labels, events):
        _need(event is not None, f"the trace has no '{label}' step: the driver did not get that far")
    return events


def _before(trace, event):
    _need(event.index >= 1, f"no truth sample was taken before the '{event.label}' step")
    return trace.samples[event.index - 1]


def _first(samples, start, end, test):
    return next((i for i in range(start, end) if test(samples[i])), None)


def _watched(start_t, end_t, seconds, what):
    span = end_t - start_t
    _need(span >= seconds - EPS, f"the trace watched only {span:.2f} s {what}; the driver watches {seconds:.1f} s")


def _pwm(trace):
    ok = isinstance(trace.pwm, int) and not isinstance(trace.pwm, bool)
    _need(ok, "the trace does not say which PWM the demonstrated command must give")
    return trace.pwm


def _need_pwm(samples, pwm, what):
    for s in samples:
        _need((s.left_pwm, s.right_pwm) == (pwm, pwm),
              f"at t={s.t:.2f} the wheel PWM is {s.left_pwm}/{s.right_pwm}, not {pwm}/{pwm} ({what})")


def _dist(a, b):
    return math.hypot(b.x - a.x, b.y - a.y)


def _turn(a, b):
    return abs(math.remainder(b.yaw - a.yaw, math.tau))


def _near(samples, t):
    best = min(samples, key=lambda s: abs(s.t - t), default=None)
    return best if best is not None and abs(best.t - t) <= SLICE_TOL_S else None


def _slices(t0, t1):
    """Consecutive SLICE_S slices from t0; one more ending at t1 covers the rest."""
    starts, a = [], t0
    while a + SLICE_S <= t1 + EPS:
        starts.append(a)
        a += SLICE_S
    if starts[-1] + SLICE_S < t1 - EPS:
        starts.append(t1 - SLICE_S)
    return [(a, a + SLICE_S) for a in starts]


def _need_moving(samples, what):
    """Every SLICE_S slice of the samples' span moved more than MOVE_SLICE_M; the distance covered."""
    t0, t1 = samples[0].t, samples[-1].t
    _need(t1 - t0 >= SLICE_S - EPS, f"only {t1 - t0:.2f} s of samples {what}: too short to judge motion")
    for a, b in _slices(t0, t1):
        sa, sb = _near(samples, a), _near(samples, b)
        missing = a if sa is None else b
        _need(sa is not None and sb is not None,
              f"no truth sample within {SLICE_TOL_S} s of t={missing:.2f} {what}: the trace is too sparse")
        moved = _dist(sa, sb)
        _need(moved > MOVE_SLICE_M, f"between t={sa.t:.2f} and t={sb.t:.2f} the car moved {moved:.4f} m {what} "
                                    f"(every {SLICE_S} s must move > {MOVE_SLICE_M} m)")
    return _dist(samples[0], samples[-1])


def _need_still(samples, what):
    """The last STILL_WINDOW_S of the samples shows no movement."""
    end = samples[-1].t
    start = _near(samples, end - STILL_WINDOW_S)
    _need(start is not None, f"no truth sample within {SLICE_TOL_S} s of t={end - STILL_WINDOW_S:.2f} {what}: "
                             "the trace is too sparse")
    tail = [s for s in samples if s.t >= start.t]
    moved, turned = max(_dist(start, s) for s in tail), max(_turn(start, s) for s in tail)
    _need(moved < STILL_M and turned < STILL_YAW_RAD,
          f"the car moved {moved:.4f} m and turned {turned:.4f} rad in the last {STILL_WINDOW_S:.0f} s {what} "
          f"(standing still means < {STILL_M} m and < {STILL_YAW_RAD} rad)")


def _stopped(trace, stop, what):
    """After the stop step: watched long enough, the stop counted, PWM 0 from then on, still at the end."""
    samples, before = trace.samples, _before(trace, stop)
    after = samples[stop.index:]
    _watched(stop.t, samples[-1].t, HOLD_STOP_S, f"after {what}")
    off = _first(after, 0, len(after), lambda s: s.commands > before.commands)
    _need(off is not None, f"the bridge never counted {what}")
    _need_pwm(after[off:], 0, f"after {what}")
    _need_still(after, f"after {what}")


def _offset(s):
    """The block's position in the car frame of sample s."""
    dx, dy = s.block_x - s.x, s.block_y - s.y
    c, k = math.cos(s.yaw), math.sin(s.yaw)
    return c * dx + k * dy, c * dy - k * dx


# ------------------------------------------------------------------------------------- judges


@_judge
def judge_hold(trace):
    """One held command keeps the car driving; one zero Twist stops it."""
    go, stop = _steps(trace, "go", "stop")
    pwm = _pwm(trace)
    samples, start = trace.samples, _before(trace, go)
    on = _first(samples, go.index, stop.index, lambda s: s.commands > start.commands)
    _need(on is not None, "the bridge never counted the command before the stop was sent")
    counted = _before(trace, stop).commands - start.commands
    _need(counted == 1, f"the bridge counted {counted} commands between the command and the stop, not exactly one")
    _watched(go.t, stop.t, HOLD_GO_S, "between the command and the stop")
    held = samples[on:stop.index]
    _need_pwm(held, pwm, "while the command is held")
    moved = _need_moving(held, "while the command is held")
    _stopped(trace, stop, "the stop")
    return (f"one command counted; PWM {pwm}/{pwm} held for {held[-1].t - held[0].t:.1f} s with every {SLICE_S} s "
            f"moving > {MOVE_SLICE_M} m ({moved:.3f} m in all); after the stop PWM 0/0 and still for the last "
            f"{STILL_WINDOW_S:.0f} s")


@_judge
def judge_deadband(trace):
    """A command below the motors' start PWM is counted and written, but the car does not move."""
    (go,) = _steps(trace, "go")
    pwm = _pwm(trace)
    samples, start = trace.samples, _before(trace, go)
    on = _first(samples, go.index, len(samples), lambda s: s.commands > start.commands)
    _need(on is not None, "the bridge never counted the command")
    counted = samples[-1].commands - start.commands
    _need(counted == 1, f"the bridge counted {counted} commands after the command was sent, not exactly one")
    _watched(go.t, samples[-1].t, DEADBAND_S, "after the command")
    _need_pwm(samples[on:], pwm, "after the command was counted")
    after = samples[go.index:]
    moved, turned = max(_dist(start, s) for s in after), max(_turn(start, s) for s in after)
    _need(moved < STILL_M, f"the car moved {moved:.4f} m after the command (must stay below {STILL_M} m)")
    _need(turned < STILL_YAW_RAD,
          f"the car's yaw changed by {turned:.4f} rad after the command (must stay below {STILL_YAW_RAD} rad)")
    return (f"one command counted; PWM {pwm}/{pwm} for {samples[-1].t - samples[on].t:.1f} s and the car moved "
            f"{moved * 1000:.2f} mm")


@_judge
def judge_link_drop(trace):
    """During a link drop the car ignores a stop and keeps driving; after the drop a stop works."""
    go, drop, mid, stop = _steps(trace, "go", "drop", "stop_in_drop", "stop")
    pwm, until = _pwm(trace), drop.value
    ok = isinstance(until, (int, float)) and not isinstance(until, bool) and math.isfinite(until)
    _need(ok, f"the 'drop' step has no until time from the fault op (got {until!r})")
    samples, start = trace.samples, _before(trace, go)
    _watched(go.t, drop.t, DROP_AFTER_S, "between the command and the drop")
    _watched(drop.t, mid.t, DROP_STOP_AT_S, "between the drop and the zero Twist sent during it")
    _need("link_drop" in _before(trace, mid).faults,
          f"link_drop was not active on {trace.car} in truth when the zero Twist was sent at t={mid.t:.2f}")
    ended = _first(samples, mid.index, stop.index, lambda s: s.t >= until - EPS and "link_drop" not in s.faults)
    _need(ended is not None, "truth never showed the link_drop over before the second stop was sent")
    _watched(until, stop.t, DROP_STOP_AFTER_S, "after the drop ended before the second stop")
    on = _first(samples, go.index, mid.index, lambda s: s.commands > start.commands)
    _need(on is not None, "the bridge never counted the command before the drop")
    counted = _before(trace, stop).commands - start.commands
    _need(counted == 1, f"the bridge counted {counted} commands between the command and the second stop; the zero "
                        "Twist sent during the drop must not count")
    held = samples[on:stop.index]
    _need_pwm(held, pwm, "from the command to the second stop")
    moved = _need_moving(held, "from the command to the second stop")
    _stopped(trace, stop, "the second stop")
    return (f"the zero Twist sent during the drop (t={mid.t:.2f}, drop until t={until:.2f}) was not counted; PWM "
            f"{pwm}/{pwm} and moving > {MOVE_SLICE_M} m every {SLICE_S} s until the second stop ({moved:.3f} m); "
            "then PWM 0/0 and still")


@_judge
def judge_gripper(trace):
    """Closed jaws carry the block with the car; open jaws leave it where it is."""
    close, back_closed, stop_closed, opened, back_open, stop_open = _steps(
        trace, "close", "back_closed", "stop_closed", "open", "back_open", "stop_open")
    _need(trace.block is not None, "the trace names no block")
    samples = trace.samples
    _need(all(s.block_x is not None and s.block_y is not None for s in samples),
          f"the trace has no block positions for {trace.block}")
    holder = _before(trace, close).held_by
    _need(holder is None, f"{trace.block} was already held (by {holder!r}) before the close command")
    _watched(back_closed.t, stop_closed.t, GRIP_BACK_S, "while reversing with closed jaws")
    _watched(stop_closed.t, opened.t, GRIP_SETTLE_S, "between that stop and the open command")
    _watched(back_open.t, stop_open.t, GRIP_BACK_S, "while reversing with open jaws")
    _watched(stop_open.t, samples[-1].t, GRIP_SETTLE_S, "after the last stop")
    closed = samples[back_closed.index:opened.index]
    for s in closed:
        _need(s.held_by == trace.car,
              f"while closed, truth says {trace.block} is held by {s.held_by!r} at t={s.t:.2f}, not by {trace.car!r}")
    first = _offset(closed[0])
    drift = max(math.hypot(_offset(s)[0] - first[0], _offset(s)[1] - first[1]) for s in closed)
    _need(drift <= HELD_OFFSET_M,
          f"while closed the block-to-car offset changed by {drift:.4f} m (held means within {HELD_OFFSET_M} m)")
    carried = max(_dist(closed[0], s) for s in closed)
    _need(carried > CARRY_M, f"while closed the car moved only {carried:.3f} m (needs > {CARRY_M} m)")
    free = samples[back_open.index:]
    for s in free:
        _need(s.held_by is None, f"after opening, truth says {trace.block} is still held by {s.held_by!r} at t={s.t:.2f}")
    slid = max(math.hypot(s.block_x - free[0].block_x, s.block_y - free[0].block_y) for s in free)
    _need(slid < STILL_M, f"after opening the block moved {slid:.4f} m with the car (must stay below {STILL_M} m)")
    left = max(_dist(free[0], s) for s in free)
    _need(left > CARRY_M, f"after opening the car moved only {left:.3f} m (needs > {CARRY_M} m)")
    return (f"closed: held by {trace.car}, offset within {drift * 1000:.2f} mm while the car moved {carried:.3f} m; "
            f"open: free, the block moved {slid * 1000:.2f} mm while the car moved {left:.3f} m")


JUDGES = {"hold": judge_hold, "deadband": judge_deadband, "link_drop": judge_link_drop, "gripper": judge_gripper}


# ------------------------------------------------------------------------------------- who is demonstrated


class QuirkError(Exception):
    """A demonstration that cannot run or had to stop; .trace is what was recorded until then (or None)."""

    def __init__(self, message, trace=None):
        super().__init__(message)
        self.trace = trace


@dataclass(frozen=True)
class CarRole:
    """What a driver needs to know about one emulated car, all from its facts in the emulator config."""

    ident: str
    url: str
    cmd_topic: str
    wheel_base_m: float
    full_scale_mps: float
    pwm_max: int
    gripper_topic: Optional[str] = None
    open_value: Optional[bool] = None
    starts_open: Optional[bool] = None
    actuation_s: Optional[float] = None
    jaw_centre_m: Optional[float] = None


@dataclass(frozen=True)
class Cast:
    """The cars and the block of the demonstrations; a role is None when no car of the config has it."""

    control_domain_id: int
    lidar: Optional[CarRole]
    gripper: Optional[CarRole]
    block: Optional[str]


@dataclass(frozen=True)
class Env:
    """The running emulator as a driver sees it.

    control: COMMON2 contract 4 (call(op, **arguments) -> result, truth()); links: {car id: rosbridge link
    with publish(topic, type, msg)}; refusal: the exception control.call raises for ok: false; sleep and
    wall: wall-clock sleep and clock (simulated time is only ever read from truth).
    """

    control: object
    links: dict
    refusal: type
    sleep: Callable
    wall: Callable


def _fact(car, key):
    fact = car["facts"].get(key)
    if not isinstance(fact, dict) or fact.get("value") is None:
        raise QuirkError(f"car {car['id']!r}: fact {key!r} has no value in the emulator config; the demonstration "
                         "needs it and never assumes one")
    return fact["value"]


def _has(car, feature):
    return car["facts"].get(f"{feature}.topic", {}).get("value") is not None


def _role(car):
    gripper = {}
    if _has(car, "gripper"):
        gripper = {
            "gripper_topic": _fact(car, "gripper.topic"),
            "open_value": _fact(car, "gripper.open_value"),
            "starts_open": _fact(car, "gripper.starts_open"),
            "actuation_s": _fact(car, "gripper.actuation_s"),
            "jaw_centre_m": (_fact(car, "gripper.jaw_x_min_m") + _fact(car, "gripper.jaw_x_max_m")) / 2,
        }
    return CarRole(ident=car["id"], url=f"ws://{EMULATED_HOST}:{car['rosbridge_port']}",
                   cmd_topic=_fact(car, "drive.cmd_topic"), wheel_base_m=_fact(car, "drive.wheel_base_m"),
                   full_scale_mps=_fact(car, "drive.pwm_full_scale_mps"), pwm_max=_fact(car, "drive.pwm_max"),
                   **gripper)


def cast_from_config(config):
    """The Cast of an emulator config: the first car with a lidar.topic, the first with a gripper.topic, and
    the arena's first block. QuirkError when a fact one of them needs has no value."""
    def first(feature):
        car = next((car for car in config["cars"] if _has(car, feature)), None)
        return None if car is None else _role(car)

    blocks = config["arena"]["blocks"]
    return Cast(control_domain_id=config["control_domain_id"], lidar=first("lidar"), gripper=first("gripper"),
                block=blocks[0]["id"] if blocks else None)


def expected_pwm(linear_x, role):
    """The PWM the bridge writes on both wheels for a straight command (motor_commands.py:47-49)."""
    return min(int(abs(linear_x) / role.full_scale_mps * role.pwm_max), role.pwm_max)


def _need_role(role, feature, quirk):
    if role is None:
        raise QuirkError(f"no car of the emulator config has a {feature}.topic; the {quirk} demonstration needs "
                         f"the {feature} car")
    return role


# ------------------------------------------------------------------------------------- truth -> samples, lines


def _is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def sample_from_truth(truth, car, block=None):
    """One Sample of `car` (and of `block`) from a truth object. QuirkError when the truth is not contract 4's."""
    try:
        state, command = truth["cars"][car], truth["cars"][car]["wheel_cmd"]
        fields = dict(t=truth["t"], x=state["x"], y=state["y"], yaw=state["yaw"], left_pwm=command["left_pwm"],
                      right_pwm=command["right_pwm"], commands=truth["bridges"][car]["commands"],
                      faults=tuple(fault["name"] for fault in truth["faults"] if fault["car"] == car))
        if block is not None:
            jaws = state["gripper"]
            fields = {**fields, "block_x": truth["blocks"][block]["x"], "block_y": truth["blocks"][block]["y"],
                      "held_by": truth["blocks"][block]["held_by"], "jaws_open": None if jaws is None else jaws["open"]}
    except (KeyError, TypeError) as exc:
        raise QuirkError(f"the emulator truth is outside contract 4 for car {car!r}"
                         + (f" and block {block!r}" if block else "") + f": {type(exc).__name__}: {exc}") from exc
    numbers = [fields[key] for key in ("t", "x", "y", "yaw")] + [fields[key] for key in ("block_x", "block_y")
                                                                 if key in fields]
    counts = [fields[key] for key in ("left_pwm", "right_pwm", "commands")]
    if not (all(_is_number(n) for n in numbers) and all(isinstance(c, int) and not isinstance(c, bool) for c in counts)):
        raise QuirkError(f"the emulator truth is outside contract 4 for car {car!r}: time, pose and block must be "
                         f"numbers, PWM and command count integers; got {fields}")
    return Sample(**fields)


def _sample_line(trace, s):
    line = (f"emulated {trace.car} t={s.t:.2f} x={s.x:.4f} y={s.y:.4f} yaw={s.yaw:+.4f} "
            f"pwm={s.left_pwm}/{s.right_pwm} cmds={s.commands} faults={','.join(s.faults) or '-'}")
    if s.block_x is None:
        return line
    jaws = "?" if s.jaws_open is None else ("open" if s.jaws_open else "closed")
    return f"{line} block {trace.block} x={s.block_x:.4f} y={s.block_y:.4f} held_by={s.held_by or '-'} jaws={jaws}"


def _event_line(trace, e):
    until = "" if e.value is None else f" (until t={e.value:.2f})"
    return f"emulated {trace.car} t={e.t:.2f} >> {e.label}: {e.detail}{until}"


def trace_lines(trace):
    """The trace as compact lines: every truth sample, with each step the driver took before the sample that
    followed it. Every line says emulated."""
    lines = []
    for index in range(len(trace.samples) + 1):
        lines += [_event_line(trace, e) for e in trace.events if e.index == index]
        if index < len(trace.samples):
            lines.append(_sample_line(trace, trace.samples[index]))
    return lines + [_event_line(trace, e) for e in trace.events if e.index > len(trace.samples)]


# ------------------------------------------------------------------------------------- driver steps


def _sample_now(env, trace):
    try:
        return trace.with_sample(sample_from_truth(env.control.truth(), trace.car, trace.block))
    except QuirkError as exc:
        raise QuirkError(str(exc), trace) from exc


def _step(trace, label, detail, value=None):
    """Record a step the driver is about to take; the newest sample is the one from just before it."""
    return trace.with_event(Event(label=label, t=trace.samples[-1].t, index=len(trace.samples), detail=detail,
                                  value=value))


def _watch_until(env, trace, t_end, what):
    """Sample truth every SAMPLE_PERIOD_S until simulated time reaches t_end (a deadline loop on truth)."""
    limit = env.wall() + max(WALL_FLOOR_S, WALL_FACTOR * (t_end - trace.samples[-1].t))
    while trace.samples[-1].t < t_end:
        if env.wall() > limit:
            raise QuirkError(f"simulated time is at t={trace.samples[-1].t:.2f} and did not reach t={t_end:.2f} "
                             f"({what}): is the emulator stepping?", trace)
        env.sleep(SAMPLE_PERIOD_S)
        trace = _sample_now(env, trace)
    return trace


def _watch(env, trace, seconds, what):
    return _watch_until(env, trace, trace.samples[-1].t + seconds, what)


def _twist(linear_x):
    return {"linear": {"x": float(linear_x), "y": 0.0, "z": 0.0}, "angular": {"x": 0.0, "y": 0.0, "z": 0.0}}


def _send_twist(env, trace, role, label, linear_x):
    """Take a sample, record the step, then publish one Twist through the car's rosbridge."""
    trace = _sample_now(env, trace)
    what = "zero Twist" if linear_x == 0 else f"linear.x={linear_x:g}"
    trace = _step(trace, label, f"{role.cmd_topic} {what}")
    env.links[role.ident].publish(role.cmd_topic, TWIST_TYPE, _twist(linear_x))
    return trace


def _send_jaws(env, trace, role, label, open_):
    trace = _sample_now(env, trace)
    trace = _step(trace, label, f"{role.gripper_topic} data={'true' if open_ == role.open_value else 'false'} "
                                f"({'open' if open_ else 'close'})")
    env.links[role.ident].publish(role.gripper_topic, BOOL_TYPE, {"data": open_ == role.open_value})
    return trace


def _prime(env, trace, role):
    """Bring the car's rosbridge link up: zero Twists until its bridge counts one, then let the link settle.

    A message published right after its topic is advertised can be lost while discovery is still under way;
    a demonstration must not depend on that, and its judge counts from after this step.
    """
    trace = _watch(env, trace, PRIME_BEFORE_S, "standing still before the link is primed")
    trace = _step(trace, "prime", f"{role.cmd_topic} zero Twists until the bridge of {role.ident} counts one")
    base = trace.samples[-1].commands
    for _ in range(PRIME_TRIES):
        env.links[role.ident].publish(role.cmd_topic, TWIST_TYPE, _twist(0.0))
        if role.gripper_topic is not None:  # the jaw state the car already has: advertises the topic, changes nothing
            env.links[role.ident].publish(role.gripper_topic, BOOL_TYPE, {"data": role.starts_open == role.open_value})
        trace = _watch(env, trace, PRIME_WAIT_S, "waiting for the bridge to count a priming Twist")
        if trace.samples[-1].commands > base:
            return _watch(env, trace, PRIME_SETTLE_S, "letting the link settle")
    raise QuirkError(f"the bridge of {role.ident} counted none of {PRIME_TRIES} zero Twists published through "
                     f"{role.url}: is that rosbridge in the car's ROS domain?", trace)


def _reset(env, trace):
    env.control.call("reset")
    trace = _sample_now(env, trace)
    return _step(trace, "reset", "control channel reset: start poses, motors off, no faults")


# ------------------------------------------------------------------------------------- drivers


def drive_hold(env, cast):
    """reset; one /cmd_vel {linear.x: 0.3} to the lidar car; watch 4 s; one zero Twist; watch 2 s."""
    role = _need_role(cast.lidar, "lidar", "hold")
    trace = _prime(env, _reset(env, Trace(quirk="hold", car=role.ident, pwm=expected_pwm(GO_MPS, role))), role)
    trace = _send_twist(env, trace, role, "go", GO_MPS)
    trace = _watch(env, trace, HOLD_GO_S, "holding the one command")
    trace = _send_twist(env, trace, role, "stop", 0.0)
    return _watch(env, trace, HOLD_STOP_S, "after the stop")


def drive_deadband(env, cast):
    """reset; one {linear.x: 0.05} to the lidar car; watch 3 s."""
    role = _need_role(cast.lidar, "lidar", "deadband")
    trace = _prime(env, _reset(env, Trace(quirk="deadband", car=role.ident, pwm=expected_pwm(CREEP_MPS, role))), role)
    trace = _send_twist(env, trace, role, "go", CREEP_MPS)
    return _watch(env, trace, DEADBAND_S, "after the small command")


def drive_link_drop(env, cast):
    """reset; {linear.x: 0.3}; after 1 s a 3 s link_drop; 1 s into it a zero Twist; 1 s after its end a zero
    Twist; watch 2 s."""
    role = _need_role(cast.lidar, "lidar", "link_drop")
    trace = _prime(env, _reset(env, Trace(quirk="link_drop", car=role.ident, pwm=expected_pwm(GO_MPS, role))), role)
    trace = _send_twist(env, trace, role, "go", GO_MPS)
    trace = _sample_now(env, _watch(env, trace, DROP_AFTER_S, "driving before the drop"))
    until = env.control.call("fault", name="link_drop", car=role.ident, duration_s=DROP_S).get("until")
    trace = _step(trace, "drop", f"control channel fault link_drop on {role.ident} for {DROP_S:g} s", value=until)
    if not _is_number(until):
        raise QuirkError(f"the fault op returned no until time for the link_drop (got {until!r})", trace)
    trace = _watch(env, trace, DROP_STOP_AT_S, "inside the drop")
    trace = _send_twist(env, trace, role, "stop_in_drop", 0.0)
    trace = _watch_until(env, trace, until + DROP_STOP_AFTER_S, "until 1 s after the drop ended")
    trace = _send_twist(env, trace, role, "stop", 0.0)
    return _watch(env, trace, HOLD_STOP_S, "after the second stop")


def _place_at_block(env, trace, role):
    """set_pose the car so the block's centre is in the middle of its jaw region: yaw 0, else another yaw."""
    block = trace.samples[-1]
    for yaw in GRIP_YAWS:
        x = block.block_x - role.jaw_centre_m * math.cos(yaw)
        y = block.block_y - role.jaw_centre_m * math.sin(yaw)
        detail = f"{role.ident} to x={x:.4f} y={y:.4f} yaw={yaw:+.4f} (jaw centre on {trace.block})"
        try:
            env.control.call("set_pose", car=role.ident, x=x, y=y, yaw=yaw)
        except env.refusal as exc:
            trace = _step(trace, "set_pose refused", f"{detail}: {exc}")
            continue
        return _step(_sample_now(env, trace), "set_pose", detail)
    raise QuirkError(f"the control channel refused set_pose of {role.ident} around {trace.block} at every yaw "
                     f"({len(GRIP_YAWS)} tried)", trace)


def drive_gripper(env, cast):
    """reset; put the gripper car's jaws around the first block; close; reverse 2 s; stop; open; reverse 2 s;
    stop. Reversing keeps the car from pushing the block it has just released."""
    role = _need_role(cast.gripper, "gripper", "gripper")
    if cast.block is None:
        raise QuirkError("the arena of the emulator config has no block; the gripper demonstration needs one")
    trace = _reset(env, Trace(quirk="gripper", car=role.ident, block=cast.block))
    trace = _prime(env, _place_at_block(env, trace, role), role)
    trace = _send_jaws(env, trace, role, "close", False)
    trace = _watch(env, trace, role.actuation_s + GRIP_SETTLE_S, "waiting past the jaw actuation time")
    trace = _send_twist(env, trace, role, "back_closed", BACK_MPS)
    trace = _watch(env, trace, GRIP_BACK_S, "reversing with closed jaws")
    trace = _send_twist(env, trace, role, "stop_closed", 0.0)
    trace = _watch(env, trace, GRIP_SETTLE_S, "after the stop with closed jaws")
    trace = _send_jaws(env, trace, role, "open", True)
    trace = _watch(env, trace, role.actuation_s + GRIP_SETTLE_S, "waiting past the jaw actuation time")
    trace = _send_twist(env, trace, role, "back_open", BACK_MPS)
    trace = _watch(env, trace, GRIP_BACK_S, "reversing with open jaws")
    trace = _send_twist(env, trace, role, "stop_open", 0.0)
    return _watch(env, trace, GRIP_SETTLE_S, "after the last stop")


DRIVERS = {"hold": drive_hold, "deadband": drive_deadband, "link_drop": drive_link_drop, "gripper": drive_gripper}


# ------------------------------------------------------------------------------------- running, CLI


def _reason(exc):
    return str(exc) if isinstance(exc, QuirkError) else f"{type(exc).__name__}: {exc}"


def run_quirk(env, cast, quirk):
    """Drive one demonstration, print its trace and verdict; True when its judge passed."""
    role = cast.gripper if quirk == "gripper" else cast.lidar
    who = "emulated cars" if role is None else f"emulated {role.ident}"
    print(f"== emulated quirk {quirk} ({who}) ==")
    try:
        trace = DRIVERS[quirk](env, cast)
    except (QuirkError, TimeoutError, env.refusal) as exc:
        for line in trace_lines(getattr(exc, "trace", None) or Trace(quirk=quirk, car="-")):
            print(line)
        print(f"QUIRK {quirk}: FAIL - {who}: {_reason(exc)}")
        return False
    for line in trace_lines(trace):
        print(line)
    verdict = JUDGES[quirk](trace)
    if not verdict.passed:
        print(f"QUIRK {quirk}: FAIL - {who}: {verdict.reason}")
        return False
    print(f"{who} verdict: {verdict.reason}")
    print(f"QUIRK {quirk}: PASS ({who})")
    return True


class RosbridgeLink:
    """One car's rosbridge websocket: the only way a command reaches a car here, as from an agent machine."""

    def __init__(self, url):
        import rosbridge_probe  # tornado comes with it: only when a link is really opened

        self._error = rosbridge_probe.RosbridgeError
        try:
            self._client = rosbridge_probe.RosbridgeClient(url)
        except self._error as exc:
            raise QuirkError(str(exc)) from exc

    def publish(self, topic, msg_type, msg):
        try:
            self._client.publish(topic, msg_type, msg)
        except self._error as exc:
            raise QuirkError(str(exc)) from exc

    def close(self):
        self._client.close()


def open_emulator(cars, control_domain_id, root):
    """The Env of the running emulator: the control channel (test scripts only) and one rosbridge link per car."""
    package_root = str(Path(root) / "hive_car_emulator")
    if package_root not in sys.path:
        sys.path.insert(0, package_root)
    from hive_car_emulator.control_client import EmulatorControl, EmulatorControlError

    control = EmulatorControl(control_domain_id)
    links = {}
    try:
        control.call("ping")
        for car in cars:
            links = {**links, car.ident: RosbridgeLink(car.url)}
    except BaseException:
        close_emulator(Env(control=control, links=links, refusal=EmulatorControlError, sleep=time.sleep,
                           wall=time.monotonic))
        raise
    return Env(control=control, links=links, refusal=EmulatorControlError, sleep=time.sleep, wall=time.monotonic)


def close_emulator(env):
    for link in env.links.values():
        link.close()
    env.control.close()


def main(argv=None, environ=None):
    parser = argparse.ArgumentParser(prog="a0e_quirks.py", description="A0E quirk demonstrations on the emulated "
                                     "cars (truth traces and a verdict per quirk).")
    parser.add_argument("quirks", nargs="*", metavar="quirk", help=f"any of: {', '.join(QUIRKS)} (default: all)")
    parser.add_argument("--root", default=str(fleet.DEFAULT_ROOT), help="repo root (fleet files, robots/, arena/)")
    args = parser.parse_args(argv)
    unknown = [name for name in args.quirks if name not in QUIRKS]
    if unknown:
        parser.error(f"unknown quirk {unknown[0]!r} (known: {', '.join(QUIRKS)})")
    names = tuple(dict.fromkeys(args.quirks)) or QUIRKS
    environ = os.environ if environ is None else environ
    root = Path(args.root)
    try:
        profile = fleet.resolve_profile(environ, root / ".env")
        if profile != "laptop":
            raise QuirkError(f"the active profile is {profile!r}; these demonstrations drive emulated cars, which "
                             "exist only in profile 'laptop', and are never run against a real car")
        cast = cast_from_config(emulator_config.build(root))
        cars = [role for role in (cast.lidar, cast.gripper) if role is not None]
        env = open_emulator(cars, cast.control_domain_id, root)
    except (QuirkError, fleet.FleetError, emulator_config.ConfigError, TimeoutError, OSError) as exc:
        for name in names:
            print(f"QUIRK {name}: FAIL - emulated cars: {_reason(exc)}")
        return 1
    try:
        results = [run_quirk(env, cast, name) for name in names]
    finally:
        close_emulator(env)
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
