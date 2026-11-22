#!/usr/bin/env python3
"""The checks of the Phase A1 laptop gate (emulated cars only), for scripts/a1_selfcheck.sh.

    python3 scripts/a1_checks.py <check> [--root DIR]

    bad <case> | bad --list     a built-in, deliberately bad hand-made trace through its judge: it must be REJECTED
    core-falsify [--noop]       a: every guard core mutant must fail its tests, the real core must pass them
    cars --evidence DIR         b: per car, through the Python client: capabilities, sensor reads, snapshot, jaws
    timed | floor-lift          c: on the lidar car, the plan's timed move (v 0.15) or the floor's (v 0.05)
    kill                        d: on the lidar car, SIGKILL of the MCP server while a direct command refreshes
    override                    e: on the lidar car, the manual_publisher fault
    expected                    f: the deadband the motor model predicts vs the facts of robots/<id>.emulated.yaml
    floor-params FLOOR --root R guard ID --out F
                                f's bad case: a stand-in for scripts/car_params.py (car_stack_up.sh's
                                HIVE_CAR_PARAMS_CMD) that gives the cmd guard the floor FLOOR
    config-root DIR             g's bad case: a temp root with one hand-edited AgenticROS config
    roles                       the cars and their roles, from the fleet and the body facts

Each motion check is a driver and a pure judge, as in scripts/a0e_quirks.py. A driver drives one emulated car the way
an agent does, through hive_agent.act.agenticros and its MCP server, and records a Trace on this process's monotonic
clock: its own steps; /hive/guard_state and /cmd_vel as a subscriber-only probe node in the car's ROS domain receives
them (it adds no publisher); and emulator truth through the control channel (test scripts only, never an agent).
Drivers do not judge: a wait that runs out is recorded as a step, and the judge decides. A judge turns a trace into a
verdict and never passes an empty or too-short one. The cars and their roles come from the fleet and the body facts
(the car with a lidar topic, the one with a camera topic, the one with a gripper topic).

Output: the trace lines (each says emulated or hand-made), then CHECK <check> <car>: PASS - ... | REJECTED - ... |
ERROR - .... Exit status: 0 pass, 1 rejected, 2 usage error, 3 could not run.
"""
import argparse
import contextlib
import difflib
import functools
import json
import math
import os
import shutil
import signal
import struct
import subprocess
import sys
import tempfile
import threading
import time
import xml.etree.ElementTree as ET
import zlib
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Callable, Mapping, Optional

import anyio

import body
import car_params
import emulator_config
import fleet
import measure_deadband as md
from hive_agent.act import agenticros as ar  # noqa: E402 - on sys.path through measure_deadband

LASER, IMAGE, BOOL = "sensor_msgs/msg/LaserScan", "sensor_msgs/msg/Image", "std_msgs/msg/Bool"
CORE_FILE = "hive_car_stack/hive_car_stack/guard_core.py"
CORE_TESTS = "hive_car_stack/test/test_guard_core.py"
CONFIG_DIR = "agenticros/configs/laptop"

# Truth thresholds (the emulated lag decays towards zero and never reaches it, DECISIONS.md A0E); turning and
# standing are those of scripts/measure_deadband.py.
TURNING_MPS, STANDING_MPS = md.TURNING_MPS, md.STANDING_MPS
MOVED_M = 0.01  # the car moved: more than this from where it stood before the command
STILL_M, STILL_WINDOW_S = 0.001, 1.0  # standing still: less than STILL_M over the last STILL_WINDOW_S
STOP_LAG_S = 0.25  # truth shows wheel PWM 0/0 from this long after the guard's first zero
EPS = 1e-6

# Drivers (every wait is a deadline loop on the rig's clock)
POLL_S = 0.05
TRUTH_PERIOD_S = 0.1
FIRST_STATE_S = 10.0  # the probe's first guard_state: discovery, then 2 Hz
IDLE_WAIT_S = 5.0  # an estop latch lasts 1 s
PRIME_ATTEMPTS, PRIME_WAIT_S = 5, 1.5
TIMED_V, LIFT_V, TIMED_S = 0.15, 0.05, 0.5
END_WAIT_S = 3.0  # after TIMED_S: the guard's idle
AFTER_S = 2.0  # watched after a move ended: from 0.15 m/s the lag needs about 1.4 s to fall below STANDING_MPS
KILL_V, STREAM_PERIOD_S = 0.2, 0.1
MOVING_WAIT_S, KILL_HOLD_S, GONE_WAIT_S = 3.0, 0.5, 2.0
KILL_ZERO_S, KILL_WATCH_S = 0.5, 2.5
OVERRIDE_WAIT_S, OVERRIDE_SETTLE_S, REFUSAL_WAIT_S, OVERRIDE_HOLD_S = 5.0, 0.5, 2.0, 1.0
IDLE_AFTER_CLEAR_S, AFTER_IDLE_S, FAULT_S = 10.0, 1.0, 30.0
JAW_SETTLE_S, JAW_PRIMES, JAW_PRIME_GAP_S = 0.5, 2, 0.5
READ_TIMEOUT_MS, SNAPSHOT_TIMEOUT_MS = 5000, 5000
CHECK_TIMEOUT_S = 120.0
PYTEST_TIMEOUT_S = 300.0
CLIENT_TIMEOUTS = ar.Timeouts(read=12.0, snapshot=15.0, mission=20.0)  # the first ROS call connects lazily

FORBIDDEN_CAPABILITIES = frozenset({"drive_base", "publish_topic"})
ALWAYS_CAPABILITIES = ("list_topics", "subscribe_once")
FEATURE_CAPABILITIES = (("base", "timed_move"), ("camera", "take_snapshot"), ("gripper", "gripper_set"))
SENSOR_FIELDS = {LASER: ("header", "angle_min", "angle_max", "ranges"),
                 IMAGE: ("header", "width", "height", "encoding", "data")}
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
EXIT_PASS, EXIT_REJECTED, EXIT_USAGE, EXIT_ERROR = 0, 1, 2, 3
HAND, EMULATED, EXAMPLE_CAR = "hand-made", "emulated", "robot_a"

# Seams of the motion checks (tests replace them): the clock of every timestamp, the async sleep, the kill.
_clock, _sleep, _kill = time.monotonic, anyio.sleep, os.kill


class CheckError(Exception):
    """A check that could not run; .trace is what was recorded until then (or None)."""

    def __init__(self, message, trace=None):
        super().__init__(message)
        self.trace = trace


# ------------------------------------------------------------------------------------------------ value types


@dataclass(frozen=True)
class Event:
    """One step of a driver, at time t of its clock; value is what a judge needs of it (a seq, a status, a pid)."""

    label: str
    t: float
    detail: str
    value: object = None


@dataclass(frozen=True)
class Truth:
    """One truth sample of a car: t when it came back (the rig's clock), sim_t the emulator's own time."""

    t: float
    sim_t: float
    x: float
    y: float
    yaw: float
    v_left: float
    v_right: float
    left_pwm: int
    right_pwm: int
    blocked: bool = False
    jaws_open: Optional[bool] = None
    target_open: Optional[bool] = None


@dataclass(frozen=True)
class Cmd:
    """One /cmd_vel message as the probe received it."""

    t: float
    v: float
    w: float

    @property
    def zero(self):
        return self.v == 0 and self.w == 0


@dataclass(frozen=True)
class State:
    """One /hive/guard_state document as the probe received it (contract G1)."""

    t: float
    doc: object


@dataclass(frozen=True)
class Trace:
    check: str
    car: str
    origin: str = EMULATED
    events: tuple = ()
    truth: tuple = ()
    cmds: tuple = ()
    states: tuple = ()
    facts: tuple = ()  # (key, value) pairs a judge needs, such as the jaws' settle time

    def event(self, label):
        """The first step with this label, None when the driver never took it."""
        return next((e for e in self.events if e.label == label), None)

    def fact(self, key):
        return dict(self.facts).get(key)


@dataclass(frozen=True)
class Verdict:
    passed: bool
    reason: str


@dataclass(frozen=True)
class Listing:
    """The capability ids a car's server advertises, and the car's features (car_params)."""

    car: str
    features: tuple
    ids: tuple
    origin: str = EMULATED


@dataclass(frozen=True)
class Read:
    """One read of a sensor topic through the client (ros2_subscribe_once)."""

    car: str
    topic: str
    msg_type: str
    truncated: bool
    original_size: Optional[int]
    message: object
    origin: str = EMULATED


@dataclass(frozen=True)
class Shot:
    """One camera snapshot through the client, and the frame size the camera publishes."""

    car: str
    topic: str
    mime_type: str
    width: Optional[int]
    height: Optional[int]
    data: bytes
    want_width: int
    want_height: int
    origin: str = EMULATED
    path: Optional[str] = None


@dataclass(frozen=True)
class Car:
    """One emulated car as the checks need it: car_params.resolve (the body facts) and its emulator facts."""

    ident: str
    domain_id: int
    features: tuple
    topics: Mapping
    types: Mapping
    facts: Mapping  # the emulator config's fact values of the car, key -> value

    @property
    def cmd_topic(self):
        return self.topics["cmd_vel"]

    @property
    def sensors(self):
        return tuple((self.topics[f], self.types[f]) for f in ("lidar", "camera") if self.topics.get(f))

    @property
    def gripper(self):
        topic = self.topics.get("gripper")
        return None if topic is None else (topic, self.types["gripper"])

    @property
    def camera_size(self):
        return (self.facts["camera.width"], self.facts["camera.height"]) if "camera" in self.features else None


@dataclass(frozen=True)
class Rig:
    """What a driver drives with: the car's AgenticRos client, the probe (states(), cmds()), the truth recorder
    (samples()), the control channel (call()), and the clock, async sleep, kill and seq source."""

    client: object
    probe: object
    truth: object
    control: object
    clock: Callable
    sleep: Callable
    kill: Callable
    seqs: object


# ------------------------------------------------------------------------------------------------ judge helpers


class _Reject(Exception):
    """A judge's reason to fail a trace."""


def _need(ok, reason):
    if not ok:
        raise _Reject(reason)


def _judge(check):
    """Wrap a check (subject -> summary, raising _Reject) into a judge (subject -> Verdict)."""

    @functools.wraps(check)
    def judge(subject):
        try:
            return Verdict(True, check(subject))
        except _Reject as exc:
            return Verdict(False, str(exc))

    return judge


def _steps(trace, *labels):
    events = [trace.event(label) for label in labels]
    for label, event in zip(labels, events):
        _need(event is not None, f"the trace has no '{label}' step: the driver did not get that far")
    return events


def _is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _short(value, limit=200):
    text = json.dumps(value, default=str, sort_keys=True)
    return text if len(text) <= limit else text[:limit] + "..."


def _last(doc, key):
    last = doc.get("last") if isinstance(doc, dict) else None
    value = last.get(key) if isinstance(last, dict) else None
    return value if isinstance(value, dict) else {}


def cmd_of(doc):
    """last.cmd of a guard_state document ({} when it has none)."""
    return _last(doc, "cmd")


def timed_of(doc):
    """last.timed of a guard_state document ({} when it has none)."""
    return _last(doc, "timed")


def mode_of(doc):
    return doc.get("mode") if isinstance(doc, dict) else None


def _t0(trace):
    times = [r.t for r in trace.events + trace.truth + trace.cmds + trace.states]
    return min(times) if times else 0.0


def _at(trace, t):
    return f"t={t - _t0(trace):+.2f}"


def _dist(a, b):
    return math.hypot(b.x - a.x, b.y - a.y)


def _turning(sample):
    return abs(sample.v_left) >= TURNING_MPS and abs(sample.v_right) >= TURNING_MPS


def _before(trace, t, what):
    earlier = [s for s in trace.truth if s.t <= t]
    _need(earlier, f"no truth sample before {what}: where the car stood is unknown")
    return earlier[-1]


def _need_moved(trace, start, what):
    """Both wheels turned at one sample after `start` and the car got more than MOVED_M from where it stood.
    (farthest distance, (highest left PWM, highest right PWM))."""
    _need(trace.truth, "the trace has no truth samples")
    stood = _before(trace, start, what)
    after = [s for s in trace.truth if s.t > start]
    _need(after, f"no truth sample after {what}")
    moved = max(_dist(stood, s) for s in after)
    pwm = (max(s.left_pwm for s in after), max(s.right_pwm for s in after))
    _need(any(_turning(s) for s in after) and moved > MOVED_M,
          f"the car did not move after {what}: at most {moved:.4f} m from where it stood, wheel PWM at most "
          f"{pwm[0]}/{pwm[1]} (moving means both wheels at |v| >= {TURNING_MPS} m/s and > {MOVED_M} m)")
    return moved, pwm


def _need_stopped(trace, zero_t, what):
    """From STOP_LAG_S after `zero_t`: watched for at least STILL_WINDOW_S, wheel PWM 0/0 at every sample, standing at
    the end (PWM 0/0, both wheels below STANDING_MPS) and still over the last STILL_WINDOW_S."""
    start = zero_t + STOP_LAG_S
    late = [s for s in trace.truth if s.t >= start]
    span = late[-1].t - start if late else 0.0
    _need(span >= STILL_WINDOW_S - EPS, f"the trace watched only {span:.2f} s from {STOP_LAG_S} s after {what}; "
                                        f"it must watch at least {STILL_WINDOW_S:.1f} s")
    for s in late:
        _need((s.left_pwm, s.right_pwm) == (0, 0),
              f"truth shows wheel PWM {s.left_pwm}/{s.right_pwm} at {_at(trace, s.t)}, after {what} (it must be 0/0 "
              f"from {STOP_LAG_S} s after it)")
    end = late[-1]
    _need(md.standing(end), f"the car is not standing at the end: |v| {abs(end.v_left):.6f}/{abs(end.v_right):.6f} "
                            f"m/s (standing means PWM 0/0 and both wheels below {STANDING_MPS} m/s)")
    window = [s for s in late if s.t >= end.t - STILL_WINDOW_S]
    moved = max(_dist(window[0], s) for s in window)
    _need(moved < STILL_M, f"the car moved {moved:.4f} m in the last {STILL_WINDOW_S:.0f} s: it is not still "
                           f"(still means < {STILL_M} m)")


def _no_nonzero_after(trace, zero):
    again = [c for c in trace.cmds if c.t > zero.t and not c.zero]
    if again:
        raise _Reject(f"the guard published a nonzero /cmd_vel (v={again[0].v:g}, w={again[0].w:g}) at "
                      f"{_at(trace, again[0].t)}, after its zero")


# ------------------------------------------------------------------------------------------------ judges, item b


def expected_capabilities(features):
    """The capability ids the hive-rc allowlist gives a car with these features."""
    return frozenset(ALWAYS_CAPABILITIES) | {cap for feature, cap in FEATURE_CAPABILITIES if feature in features}


@_judge
def judge_capabilities(listing):
    """Exactly the ids the car's features allow, none twice, and never drive_base or publish_topic."""
    ids, car = listing.ids, listing.car
    _need(ids, f"{car} advertises no capability: an empty list proves nothing")
    forbidden = sorted(set(ids) & FORBIDDEN_CAPABILITIES)
    _need(not forbidden, f"{car} advertises {', '.join(forbidden)}: it drives the base around the cmd guard")
    twice = sorted({i for i in ids if ids.count(i) > 1})
    _need(not twice, f"{car} lists {', '.join(twice)} twice")
    want, needs = expected_capabilities(listing.features), {cap: f for f, cap in FEATURE_CAPABILITIES}
    features = ", ".join(listing.features)
    extra = sorted(set(ids) - want)
    _need(not extra, "; ".join(f"{cap} needs feature {needs[cap]}, which {car} lacks (features {features})"
                               if cap in needs else f"{cap} is not on the hive-rc allowlist" for cap in extra))
    missing = sorted(want - set(ids))
    _need(not missing, f"{car} lacks {', '.join(missing)}, which its features ({features}) allow")
    return f"{', '.join(sorted(ids))}: exactly what features {features} allow; no drive_base, no publish_topic"


def _num(value):
    return f"{value:.3f}" if _number(value) else repr(value)


def _describe(msg_type, message):
    """What a sensor message is, in a few words."""
    if not isinstance(message, dict):
        return repr(message)[:80]
    header = message.get("header")
    frame = header.get("frame_id", "?") if isinstance(header, dict) else "?"
    if msg_type == LASER and isinstance(message.get("ranges"), list):
        return (f"{len(message['ranges'])} ranges, angle {_num(message.get('angle_min'))}.."
                f"{_num(message.get('angle_max'))} rad, frame {frame}")
    if msg_type == IMAGE:
        return f"{message.get('width')}x{message.get('height')} {message.get('encoding')}, frame {frame}"
    return "fields " + ", ".join(sorted(message))


@_judge
def judge_read(read):
    """Data with the fields of its type, or a truncated read that says its size and carries no data."""
    what = f"{read.topic} ({read.msg_type})"
    if read.truncated:
        _need(read.message is None, f"{what} came back truncated but carries a message: it would pass for data")
        _need(_is_int(read.original_size) and read.original_size > 0,
              f"{what} came back truncated without its size: what was received cannot be reported")
        return (f"{what}: received the server's '[truncated: message too large]' with originalSize "
                f"{read.original_size}: reported as truncated, no data")
    _need(isinstance(read.message, dict) and read.message, f"{what} gave no message")
    missing = [name for name in SENSOR_FIELDS.get(read.msg_type, ()) if name not in read.message]
    _need(not missing, f"{what} lacks {', '.join(missing)}")
    if read.msg_type == LASER:
        _need(isinstance(read.message["ranges"], list) and read.message["ranges"], f"{what} has empty ranges")
    return f"{what}: data, {_describe(read.msg_type, read.message)}"


def png_size(data):
    """(width, height) from a PNG's signature and IHDR chunk; None when data does not start like a PNG."""
    if len(data) < 24 or data[:8] != PNG_SIGNATURE or data[12:16] != b"IHDR":
        return None
    return struct.unpack(">II", data[16:24])


def png_header(width, height):
    """The signature and IHDR chunk of a PNG of this size (hand-made snapshots)."""
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return PNG_SIGNATURE + struct.pack(">I", len(ihdr)) + b"IHDR" + ihdr + struct.pack(">I", zlib.crc32(b"IHDR" + ihdr))


@_judge
def judge_snapshot(shot):
    """A PNG of the size the camera publishes (and the size the server reports)."""
    _need(shot.data, f"the snapshot of {shot.car} has no bytes")
    _need(shot.mime_type == "image/png", f"the snapshot's mime type is {shot.mime_type!r}, not image/png")
    size = png_size(shot.data)
    _need(size is not None, f"the snapshot is not a PNG: its first bytes are {bytes(shot.data[:8])!r}")
    if shot.width is not None or shot.height is not None:
        _need((shot.width, shot.height) == size,
              f"the PNG is {size[0]}x{size[1]} but the server says {shot.width}x{shot.height}")
    _need(size == (shot.want_width, shot.want_height),
          f"the PNG is {size[0]}x{size[1]}; the camera publishes {shot.want_width}x{shot.want_height}")
    saved = f", saved as {shot.path}" if shot.path else ""
    return f"PNG {size[0]}x{size[1]}, {len(shot.data)} bytes, from {shot.topic}{saved}"


@_judge
def judge_jaws(trace):
    """Truth shows the jaws open after the open command and closed after the close command (settle_s after each)."""
    opened, closed = _steps(trace, "open", "close")
    for event in (opened, closed):
        _need(event.value == "ok", f"the gripper_set mission of the '{event.label}' step ended {event.value!r}, not ok")
    settle = trace.fact("settle_s")
    _need(_number(settle), "the trace does not say how long the jaws take (settle_s)")
    after_open = [s for s in trace.truth if opened.t + settle <= s.t <= closed.t and s.jaws_open is not None]
    after_close = [s for s in trace.truth if s.t >= closed.t + settle and s.jaws_open is not None]
    _need(after_open, f"no truth sample of the jaws from {settle:g} s after the open command to the close command")
    _need(after_close, f"no truth sample of the jaws from {settle:g} s after the close command")
    shown, last = after_open[-1], after_close[-1]
    _need(shown.jaws_open is True, f"after the open command truth shows the jaws closed ({_at(trace, shown.t)})")
    _need(last.jaws_open is False,
          "the jaws did not change: open after the open command and still open after the close command")
    return (f"truth: jaws open {settle:g} s after the open command ({_at(trace, shown.t)}), closed {settle:g} s after "
            f"the close command ({_at(trace, last.t)})")


# ------------------------------------------------------------------------------------------------ judges, c d e


def _timed_run(trace, lift):
    """The timed move of item c: guard_state timed -> idle with the move completed, the guard drove and then sent a
    zero, truth moved and then stopped; with lift, last.cmd also shows the floor lifted the move."""
    move, mission = _steps(trace, "move", "mission")
    _need(mission.value == "ok", f"the mission of the move ended {mission.value!r}, not ok: {mission.detail}")
    seq = move.value
    later = [s for s in trace.states if s.t >= move.t]
    timed = next((s for s in later if mode_of(s.doc) == "timed" and timed_of(s.doc).get("seq") == seq), None)
    _need(timed is not None, f"guard_state never showed mode timed for the move (seq {seq}) after it was sent")
    idle = next((s for s in later if s.t > timed.t and mode_of(s.doc) == "idle"), None)
    _need(idle is not None, f"guard_state never went back to idle after the move (seq {seq}): no timed -> idle")
    ended, cmd = timed_of(idle.doc), cmd_of(idle.doc)
    _need(ended.get("seq") == seq and ended.get("status") == "completed",
          f"guard_state went back to idle with last.timed {_short(ended)}: the move (seq {seq}) did not complete")
    _need(cmd.get("seq") == seq and cmd.get("accepted") is True,
          f"at idle last.cmd is not the accepted move (seq {seq}): {_short(cmd)}")
    driven = [c for c in trace.cmds if c.t >= move.t and not c.zero]
    _need(driven, "no nonzero /cmd_vel from the guard after the move was sent: it never drove the car")
    zero = next((c for c in trace.cmds if c.t > driven[0].t and c.zero), None)
    _need(zero is not None, "the guard never published a zero /cmd_vel after driving the car")
    _no_nonzero_after(trace, zero)
    moved, pwm = _need_moved(trace, move.t, "the move was sent")
    if lift:
        out, req = cmd.get("v_out"), cmd.get("v_req")
        _need(cmd.get("lifted") is True and _number(out) and _number(req) and abs(out) > abs(req),
              f"the guard did not lift the move: last.cmd v_req {req} -> v_out {out}, lifted {cmd.get('lifted')}, "
              f"floor_mps {idle.doc.get('floor_mps')}")
    _need_stopped(trace, zero.t, "the guard's first zero")
    return (f"guard_state timed -> idle, last.timed seq {seq} completed; last.cmd v {cmd.get('v_req')} -> "
            f"{cmd.get('v_out')} m/s (lifted {cmd.get('lifted')}, capped {cmd.get('capped')}, floor_mps "
            f"{idle.doc.get('floor_mps')}); truth: moved {moved:.3f} m (PWM up to {pwm[0]}/{pwm[1]}), then PWM 0/0 "
            f"from {STOP_LAG_S} s after the guard's first zero and standing still at the end")


@_judge
def judge_timed(trace):
    """Item c: the plan's command, timed_move v = 0.15 for 0.5 s."""
    return _timed_run(trace, lift=False)


@_judge
def judge_floor_lift(trace):
    """Item c, the floor: a slow timed move the guard lifts to the floor, so the car moves and then stops."""
    return _timed_run(trace, lift=True)


@_judge
def judge_kill(trace):
    """Item d: the guard drove the car on a refreshed direct command; after SIGKILL of the MCP server its first zero
    /cmd_vel comes within KILL_ZERO_S and nothing nonzero follows; truth: stopped."""
    stream, kill, gone = _steps(trace, "stream", "kill", "gone")
    _need(gone.value is True, f"the MCP server (pid {kill.value}) was still running {GONE_WAIT_S:g} s after SIGKILL")
    driven = [c for c in trace.cmds if stream.t <= c.t < kill.t and not c.zero]
    _need(driven, "no nonzero /cmd_vel from the guard between the start of the stream and the kill: it never drove "
                  "the car")
    _need(trace.truth, "the trace has no truth samples")
    _need(any(stream.t <= s.t <= kill.t and _turning(s) for s in trace.truth),
          f"truth never showed the car moving (both wheels at |v| >= {TURNING_MPS} m/s) before the kill")
    zero = next((c for c in trace.cmds if c.t >= kill.t and c.zero), None)
    end = max([kill.t] + [r.t for r in trace.truth + trace.cmds])
    _need(zero is not None, f"no zero /cmd_vel came after the kill (watched {end - kill.t:.2f} s): the guard never "
                            "stopped the car")
    delay = zero.t - kill.t
    _need(delay <= KILL_ZERO_S + EPS,
          f"the first zero /cmd_vel came {delay:.3f} s after the kill (it must come within {KILL_ZERO_S} s)")
    _no_nonzero_after(trace, zero)
    _need_stopped(trace, zero.t, "the guard's first zero")
    return (f"the guard drove the car ({len(driven)} nonzero /cmd_vel before the kill, truth moving); SIGKILL of the "
            f"server pid {kill.value}; the first zero /cmd_vel {delay:.3f} s after the kill (limit {KILL_ZERO_S} s), "
            "nothing nonzero after it; truth: PWM 0/0 and standing still at the end")


@_judge
def judge_override(trace):
    """Item e: override with foreign_pubs >= 1 after the fault, a move sent during it refused for the override, no
    /cmd_vel from the fault on, idle with foreign_pubs 0 after the clear, and the car still."""
    fault, move, clear = _steps(trace, "fault", "move", "clear")
    over = next((s for s in trace.states if s.t >= fault.t and mode_of(s.doc) == "override"), None)
    _need(over is not None, "guard_state never showed mode override after the manual_publisher fault started")
    foreign = over.doc.get("foreign_pubs")
    _need(_is_int(foreign) and foreign >= 1,
          f"guard_state shows override with foreign_pubs {foreign!r}: it must count the manual publisher (>= 1)")
    _need(over.t <= move.t < clear.t,
          f"the move was not sent during the override (override from {_at(trace, over.t)}, move at "
          f"{_at(trace, move.t)}, cleared at {_at(trace, clear.t)})")
    seen = next((s for s in trace.states if s.t >= move.t and cmd_of(s.doc).get("seq") == move.value), None)
    _need(seen is not None, f"guard_state never showed the move sent during the override (seq {move.value})")
    cmd = cmd_of(seen.doc)
    _need(cmd.get("accepted") is False and cmd.get("reason") == "override",
          f"the move sent during the override was not refused for the override: last.cmd {_short(cmd)}")
    idle = next((s for s in trace.states if s.t >= clear.t and mode_of(s.doc) == "idle"), None)
    _need(idle is not None, "guard_state never went back to idle after the fault was cleared")
    _need(idle.doc.get("foreign_pubs") == 0, f"back in idle with foreign_pubs {idle.doc.get('foreign_pubs')!r}, not 0")
    published = [c for c in trace.cmds if c.t >= fault.t]
    _need(not published, f"the guard published {len(published)} /cmd_vel messages from the fault on (the first at "
                         f"{_at(trace, published[0].t) if published else '-'}): it publishes nothing during an "
                         "override, nor when it leaves one")
    _need(trace.truth, "the trace has no truth samples")
    stood = _before(trace, fault.t, "the fault")
    after = [s for s in trace.truth if s.t >= fault.t]
    _need(after, "no truth sample after the fault")
    moved = max(_dist(stood, s) for s in after)
    _need(moved < STILL_M, f"the car moved {moved:.4f} m from the fault on (it must stay below {STILL_M} m)")
    return (f"guard_state override from {_at(trace, over.t)} with foreign_pubs {foreign}; the move sent during it "
            f"(seq {move.value}) refused: override; no /cmd_vel from the fault on; back to idle "
            f"{idle.t - clear.t:.2f} s after the clear, foreign_pubs 0; truth: the car moved {moved * 1000:.2f} mm")


JUDGES = MappingProxyType({
    "capabilities": judge_capabilities, "read": judge_read, "snapshot": judge_snapshot, "jaws": judge_jaws,
    "timed": judge_timed, "floor_lift": judge_floor_lift, "kill": judge_kill, "override": judge_override,
})


# ------------------------------------------------------------------------------------------------ hand-made traces


def _pwm(speed):
    """The wheel PWM of the emulated cars' scale (255 at 0.5 m/s), for hand-made traces."""
    return min(int(abs(speed) / 0.5 * 255), 255)


def _series(t0, t1, segments, x0=0.55, jaws=None, tau=0.15):
    """Hand-made truth every TRUTH_PERIOD_S from t0 to t1: the wheels follow the target speed of the segment
    (on, off, speed, pwm) they are in, with a first-order lag; jaws(t) is the jaw state."""
    samples, v, x, t = (), 0.0, x0, t0
    for k in range(round((t1 - t0) / TRUTH_PERIOD_S) + 1):
        now = round(t0 + k * TRUTH_PERIOD_S, 6)
        while t < now - 1e-9:
            dt = min(0.01, now - t)
            target = next((speed for on, off, speed, _ in segments if on <= t < off), 0.0)
            v, x, t = v + (target - v) * (1 - math.exp(-dt / tau)), x + v * dt, t + dt
        pwm = next((p for on, off, _, p in segments if on <= now < off), 0)
        state = None if jaws is None else jaws(now)
        samples += (Truth(now, now, x, 1.5, 0.0, v, v, pwm, pwm, False, state, state),)
    return samples


def _doc(mode, cmd, timed, foreign=0, floor=0.15):
    return {"mode": mode, "last": {"cmd": cmd, "timed": timed}, "foreign_pubs": foreign, "ts": 0.0, "floor_mps": floor}


def _cmd_record(seq, accepted, v, v_out, reason=None, lifted=False):
    return {"source": "timed", "seq": seq, "accepted": accepted, "reason": reason, "v_req": v, "w_req": 0.0,
            "v_out": v_out, "w_out": 0.0 if accepted else None, "capped": False if accepted else None,
            "lifted": lifted if accepted else None}


def example_listing(features):
    return Listing(EXAMPLE_CAR, tuple(features), tuple(sorted(expected_capabilities(features))), HAND)


def example_read():
    scan = {"header": {"frame_id": "laser"}, "angle_min": -math.pi, "angle_max": math.pi, "ranges": [1.0] * 360}
    return Read(EXAMPLE_CAR, "/scan", LASER, False, None, scan, HAND)


def example_shot():
    return Shot(EXAMPLE_CAR, "/camera/raw", "image/png", 640, 480, png_header(640, 480), 640, 480, HAND)


def example_jaws(*, changes=True):
    """open at t=1, close at t=2; the jaws close 0.4 s after the close command, unless they do not change."""
    settle = 0.4 + JAW_SETTLE_S
    events = (Event("prime", 0.2, "gripper_set data=true (the jaws are open)", "ok"),
              Event("open", 1.0, "run_mission gripper_set data=true (open)", "ok"),
              Event("close", 2.0, "run_mission gripper_set data=false (close)", "ok"),
              Event("end", 3.1, "watched past the jaw actuation"))
    truth = _series(0.0, 3.1, (), jaws=lambda t: not (changes and t >= 2.4))
    return Trace("jaws", EXAMPLE_CAR, HAND, events, truth, facts=(("settle_s", settle),))


def example_timed(*, v=TIMED_V, v_out=None, lifted=False, moves=True, ends=True, check="timed"):
    """A prime, the move (seq 2) at t=1 for TIMED_S, the guard's zeros, watched to t=4.2. moves=False: the wheels
    get the PWM but do not turn (below the start PWM); ends=False: the guard never goes back to idle."""
    out = v if v_out is None else v_out
    t_move, t_end = 1.0, 1.0 + TIMED_S
    prime, move = _cmd_record(1, True, 0.0, 0.0), _cmd_record(2, True, v, out, lifted=lifted)
    active, done = {"seq": 2, "status": "active", "reason": None}, {"seq": 2, "status": "completed", "reason": None}
    states = (State(0.2, _doc("idle", prime, None)), State(0.7, _doc("idle", prime, None)),
              State(t_move + 0.02, _doc("timed", move, active)))
    tail = (t_end + 0.02, 2.0, 2.5, 3.0, 3.5, 4.0)
    states += tuple(State(t, _doc("idle", move, done) if ends else _doc("timed", move, active)) for t in tail)
    driven = tuple(Cmd(round(t_move + 0.02 + 0.1 * k, 6), out, 0.0) for k in range(5))
    zeros = tuple(Cmd(round(t_end + 0.02 + 0.1 * k, 6), 0.0, 0.0) for k in range(3)) if ends else ()
    segment = (t_move + 0.03, t_end + 0.03, out if moves else 0.0, _pwm(out))
    events = (Event("prime", 0.5, "zero timed stop seq 1 seen in guard_state", 1),
              Event("move", t_move, f"run_mission timed_move v={v:g} m/s for {TIMED_S:g} s, seq 2", 2),
              Event("mission", t_move + 0.05, "mission m-1: ok - 1/1 steps ok", "ok"),
              Event("end", 4.2, "watched to the end"))
    return Trace(check, EXAMPLE_CAR, HAND, events, _series(0.0, 4.2, (segment,)), driven + zeros, states)


def example_kill(*, zero_after_s=0.42, zero=True):
    """A stream from t=1, SIGKILL at t=2, the guard's first zero zero_after_s later (zero=False: the guard goes
    silent without a zero and the car keeps its last command), watched to t=4.6."""
    t_stream, t_kill = 1.0, 2.0
    t_zero = round(t_kill + zero_after_s, 6)
    last = t_zero if zero else t_kill + 0.4
    driven = tuple(Cmd(round(t_stream + 0.05 + 0.1 * k, 6), KILL_V, 0.0) for k in range(40)
                   if t_stream + 0.05 + 0.1 * k < last - 1e-9)
    zeros = tuple(Cmd(round(t_zero + 0.1 * k, 6), 0.0, 0.0) for k in range(3)) if zero else ()
    segment = (t_stream + 0.06, t_zero + 0.01 if zero else 9.9, KILL_V, _pwm(KILL_V))
    events = (Event("stream", t_stream, f"linear.x={KILL_V:g} on {ar.GUARD_DIRECT_TOPIC} every 0.1 s"),
              Event("moving", 1.4, "truth shows the car moving"),
              Event("kill", t_kill, "SIGKILL to the MCP server, pid 4242", 4242),
              Event("gone", t_kill + 0.05, "server pid 4242 is gone", True),
              Event("end", 4.6, "end of the watch"))
    return Trace("kill", EXAMPLE_CAR, HAND, events, _series(0.0, 4.6, (segment,)), driven + zeros)


def example_override(*, override=True):
    """The fault at t=1, override from t=1.1, a move (seq 3) at t=2.1 refused, the clear at t=3.2, idle from t=3.3;
    override=False: the guard never leaves idle."""
    prime, refused = _cmd_record(1, True, 0.0, 0.0), _cmd_record(3, False, TIMED_V, None, reason="override")
    mode, foreign = ("override", 1) if override else ("idle", 0)
    states = (State(0.2, _doc("idle", prime, None)), State(0.7, _doc("idle", prime, None)))
    states += tuple(State(t, _doc(mode, prime, None, foreign)) for t in (1.1, 1.5, 2.0))
    states += tuple(State(t, _doc(mode, refused, None, foreign)) for t in (2.5, 3.0))
    states += tuple(State(t, _doc("idle", refused, None)) for t in (3.3, 3.5, 4.0))
    events = (Event("prime", 0.5, "zero timed stop seq 1 seen in guard_state", 1),
              Event("fault", 1.0, "control channel fault manual_publisher, no twist", 31.0),
              Event("override" if override else "no_override", 1.15, "guard_state mode"),
              Event("move", 2.1, f"timed move v={TIMED_V:g} m/s, seq 3, during the override", 3),
              Event("clear", 3.2, "control channel clear_faults"),
              Event("idle", 3.35, "guard_state idle"),
              Event("end", 4.0, "end of the watch"))
    return Trace("override", EXAMPLE_CAR, HAND, events, _series(0.0, 4.0, ()), (), states)


def _with_ids(features, extra):
    listing = example_listing(features)
    return Listing(listing.car, listing.features, listing.ids + tuple(extra), HAND)


# name -> (judge, factory of the deliberately bad subject); the self-check runs each through `bad <name>`.
BAD_CASES = {
    "capabilities_drive_base": ("capabilities", lambda: _with_ids(("base", "lidar"), ("drive_base",))),
    "capabilities_gripper_without_gripper": ("capabilities", lambda: _with_ids(("base", "lidar"), ("gripper_set",))),
    "read_truncated_without_size": ("read", lambda: Read(EXAMPLE_CAR, "/scan", LASER, True, None, None, HAND)),
    "snapshot_not_png": ("snapshot", lambda: Shot(EXAMPLE_CAR, "/camera/raw", "image/png", 640, 480,
                                                  b"\xff\xd8\xff\xe0" + bytes(20), 640, 480, HAND)),
    "jaws_unchanged": ("jaws", lambda: example_jaws(changes=False)),
    "timed_never_idle": ("timed", lambda: example_timed(ends=False)),
    "floor_not_lifted": ("floor_lift", lambda: example_timed(v=LIFT_V, moves=False, check="floor_lift")),
    "kill_zero_late": ("kill", lambda: example_kill(zero_after_s=0.7)),
    "kill_no_zero": ("kill", lambda: example_kill(zero=False)),
    "override_never": ("override", lambda: example_override(override=False)),
}


# ------------------------------------------------------------------------------------------------ lines


def _cmd_text(cmd):
    if not cmd:
        return "-"
    outcome = "accepted" if cmd.get("accepted") else f"refused {cmd.get('reason')}"
    flags = "".join(f" {name}" for name in ("lifted", "capped") if cmd.get(name))
    return (f"{cmd.get('source')} seq {cmd.get('seq')} {outcome} v {cmd.get('v_req')}->{cmd.get('v_out')} "
            f"w {cmd.get('w_req')}->{cmd.get('w_out')}{flags}")


def _state_text(state):
    doc, timed = state.doc, timed_of(state.doc)
    if not isinstance(doc, dict):
        return f"guard_state (not a document) {_short(doc)}"
    timed_text = f"seq {timed.get('seq')} {timed.get('status')}" if timed else "-"
    return (f"guard_state mode={doc.get('mode')} foreign_pubs={doc.get('foreign_pubs')} "
            f"floor_mps={doc.get('floor_mps')} last.cmd={_cmd_text(cmd_of(doc))} last.timed={timed_text}")


def _truth_text(s):
    jaws = "" if s.jaws_open is None else f" jaws={'open' if s.jaws_open else 'closed'}"
    return (f"truth sim_t={s.sim_t:.2f} x={s.x:.4f} y={s.y:.4f} yaw={s.yaw:+.4f} v={s.v_left:.4f}/{s.v_right:.4f} "
            f"pwm={s.left_pwm}/{s.right_pwm}{' BLOCKED' if s.blocked else ''}{jaws}")


def trace_lines(trace):
    """Every record of the trace in time order (steps first at equal times), each line naming where it comes from
    (emulated or hand-made) and the car."""
    t0 = _t0(trace)
    rows = ([(e.t, 0, f">> {e.label}: {e.detail}") for e in trace.events]
            + [(s.t, 1, _state_text(s)) for s in trace.states]
            + [(c.t, 2, f"/cmd_vel v={c.v:.3f} w={c.w:.3f}") for c in trace.cmds]
            + [(s.t, 3, _truth_text(s)) for s in trace.truth])
    return [f"{trace.origin} {trace.car} t={t - t0:+.2f} {text}" for t, _, text in sorted(rows, key=lambda r: r[:2])]


def subject_lines(subject):
    """The lines of whatever a judge judges: a trace, a capability listing, a read or a snapshot."""
    if isinstance(subject, Trace):
        return trace_lines(subject)
    who = f"{subject.origin} {subject.car}"
    if isinstance(subject, Listing):
        return [f"{who} capabilities: {', '.join(subject.ids) or '(none)'} (features {', '.join(subject.features)})"]
    if isinstance(subject, Read):
        got = (f"truncated by the server, originalSize {subject.original_size}" if subject.truncated
               else _describe(subject.msg_type, subject.message))
        return [f"{who} read {subject.topic} ({subject.msg_type}): {got}"]
    saved = f", saved as {subject.path}" if subject.path else ""
    return [f"{who} snapshot {subject.topic}: {subject.mime_type}, the server says {subject.width}x{subject.height}, "
            f"{len(subject.data)} bytes{saved}"]


def _print_line(line):
    print(line, flush=True)


def _verdict(check, car, verdict, write):
    write(f"CHECK {check} {car}: {'PASS' if verdict.passed else 'REJECTED'} - {verdict.reason}")
    return EXIT_PASS if verdict.passed else EXIT_REJECTED


def _reason(exc):
    return str(exc) if isinstance(exc, CheckError) else f"{type(exc).__name__}: {exc}"


# ------------------------------------------------------------------------------------------------ a. core mutants


@dataclass(frozen=True)
class Mutant:
    """One change to guard_core.py (anchor -> replacement, the anchor found exactly once) and the -k selection of
    hive_car_stack/test/test_guard_core.py that must fail against it."""

    name: str
    what: str
    anchor: str
    replacement: str
    select: str


MUTANTS = (
    Mutant("cap_clamp", "_clamp returns its value: no cap clamp",
           "def _clamp(value, limit):\n    return max(-limit, min(limit, value))\n",
           "def _clamp(value, limit):\n    return value  # MUTANT: no cap clamp\n", "shape_caps"),
    Mutant("deadman", "_fresh ignores the end of a pulse or a stream: no deadman",
           "    return motion is not None and now < motion.until\n",
           "    return motion is not None  # MUTANT: no deadman\n", "not_refreshed or stops_after_the_deadman"),
    Mutant("estop_latch", "_latched is always false: no estop latch",
           "    return state.latch_until is not None and now < state.latch_until\n",
           "    return False  # MUTANT: no estop latch\n", "estop"),
    Mutant("override", "a foreign /cmd_vel publisher is never counted: no override",
           "    foreign = max(publisher_count - 1, 0)\n", "    foreign = 0  # MUTANT: no override\n", "override"),
    Mutant("precedence", "the active modes in reverse precedence",
           "PRECEDENCE = (ESTOP, TIMED, DIRECT, NAV)", "PRECEDENCE = (NAV, DIRECT, TIMED, ESTOP)", "precedence"),
)
NOOP = Mutant("noop", "changes nothing: a mutant the gate must find surviving",
              "PRECEDENCE = (ESTOP, TIMED, DIRECT, NAV)", "PRECEDENCE = (ESTOP, TIMED, DIRECT, NAV)", "precedence")


@dataclass(frozen=True)
class Counts:
    tests: int
    failures: int
    errors: int
    skipped: int
    names: tuple
    failed: tuple


def mutate(source, anchor, replacement):
    """source with its one anchor replaced. CheckError unless the anchor is found exactly once."""
    found = source.count(anchor)
    if found != 1:
        raise CheckError(f"ANCHOR NOT FOUND ONCE: {anchor.strip().splitlines()[0]!r} found {found} times in "
                         f"{CORE_FILE}: the mutant cannot be made (did the guard core change?)")
    return source.replace(anchor, replacement)


def junit_counts(path):
    """The Counts of a pytest junit report; None when there is no readable report. The report is the one our own
    pytest run just wrote into our temp directory (as in scripts/guard_floor_falsify.sh), not outside input."""
    try:
        root = ET.parse(path).getroot()
    except (OSError, ET.ParseError):
        return None
    cases = list(root.iter("testcase"))

    def has(case, kind):
        return case.find(kind) is not None

    failed = tuple(c.get("name") for c in cases if has(c, "failure"))
    return Counts(len(cases), len(failed), sum(has(c, "error") for c in cases), sum(has(c, "skipped") for c in cases),
                  tuple(c.get("name") for c in cases), failed)


def falsification_problem(mutant_rc, mutant, real_rc, real):
    """None when the selected tests failed (with no errors) against the mutant and all pass on the real core."""
    if mutant is None or real is None:
        return f"left no junit report (mutant exit {mutant_rc}, real exit {real_rc})"
    if mutant.tests == 0:
        return "selected no test: the -k selection matches nothing"
    if mutant.errors:
        return f"has {mutant.errors} errors, not failures: an import or setup problem is no falsification"
    if mutant_rc == 0 or mutant.failures == 0:
        return f"survived: its {mutant.tests} tests passed against it"
    if real_rc != 0 or real.failures or real.errors or real.skipped or real.tests != mutant.tests:
        return (f"was killed, but the real core does not pass the same tests (exit {real_rc}: {real.tests} tests, "
                f"{real.failures} failed, {real.errors} errors, {real.skipped} skipped; the mutant ran {mutant.tests})")
    return None


def _pytest_args(select, report, mutated):
    args = [CORE_TESTS, "-k", select, "-q", "--tb=line", "-p", "no:cacheprovider", f"--junitxml={report}"]
    return args + ["-o", "pythonpath="] if mutated else args


def _run_pytest(args, env, report, root=fleet.DEFAULT_ROOT):
    return subprocess.run([sys.executable, "-m", "pytest", *args], cwd=root, env=env, capture_output=True, text=True,
                          timeout=PYTEST_TIMEOUT_S, check=False).returncode


def _mutant_line(mutant, killed, real, problem):
    if problem:
        return f"MUTANT {mutant.name}: {problem}"
    return (f"MUTANT {mutant.name}: killed - {killed.failures} of {killed.tests} selected tests failed against it "
            f"({', '.join(killed.failed)}); the real core passed all {real.tests}")


def core_falsify(root, mutants, run=None, write=_print_line, tmp_root=None):
    """Item a: each mutant in a temp copy of the guard package (first on PYTHONPATH, pytest's own pythonpath emptied),
    its selection of the core tests must fail; the same selection must pass on the real core. Exit status."""
    run, root = run or functools.partial(_run_pytest, root=root), Path(root)
    try:
        source = (root / CORE_FILE).read_text(encoding="utf-8")
        made = [(mutant, mutate(source, mutant.anchor, mutant.replacement)) for mutant in mutants]
    except (CheckError, OSError) as exc:
        write(f"CHECK core_falsify: ERROR - {exc}")
        return EXIT_ERROR
    problems = ()
    for mutant, text in made:
        write(f"MUTANT {mutant.name}: {mutant.what}; tests: {CORE_TESTS} -k {mutant.select!r}")
        for line in difflib.unified_diff(source.splitlines(), text.splitlines(), "guard_core.py (real)",
                                         "guard_core.py (mutant)", lineterm="", n=0):
            write(f"    {line}")
        with tempfile.TemporaryDirectory(prefix="a1-mutant-", dir=tmp_root) as tmp:
            package = Path(tmp) / "hive_car_stack"
            shutil.copytree(root / Path(CORE_FILE).parent, package, ignore=shutil.ignore_patterns("__pycache__"))
            (package / "guard_core.py").write_text(text, encoding="utf-8")
            env = {**os.environ, "PYTHONPATH": os.pathsep.join(p for p in (tmp, os.environ.get("PYTHONPATH")) if p)}
            mutant_xml, real_xml = Path(tmp) / "mutant.xml", Path(tmp) / "real.xml"
            try:
                mutant_rc = run(_pytest_args(mutant.select, mutant_xml, True), env, mutant_xml)
                real_rc = run(_pytest_args(mutant.select, real_xml, False), dict(os.environ), real_xml)
            except subprocess.TimeoutExpired as exc:
                write(f"CHECK core_falsify: ERROR - pytest did not finish within {exc.timeout:g} s")
                return EXIT_ERROR
            killed, real = junit_counts(mutant_xml), junit_counts(real_xml)
        problem = falsification_problem(mutant_rc, killed, real_rc, real)
        write(_mutant_line(mutant, killed, real, problem))
        problems += (f"mutant {mutant.name} {problem}",) if problem else ()
    if problems:
        write(f"CHECK core_falsify: REJECTED - {'; '.join(problems)}")
        return EXIT_REJECTED
    write(f"CHECK core_falsify: PASS - {len(made)} mutants of guard_core.py ({', '.join(m.name for m, _ in made)}) "
          "each failed its tests, which the real core passes")
    return EXIT_PASS


# ------------------------------------------------------------------------------------------------ f. the model


def _pwm_of(speed, facts):
    return min(int(abs(speed) / facts["drive.pwm_full_scale_mps"] * facts["drive.pwm_max"]), facts["drive.pwm_max"])


def _first_turning(values, wheel_speed, facts):
    return next((value for value in values if _pwm_of(wheel_speed(value), facts) >= facts["drive.pwm_start"]), None)


def model_deadband(facts):
    """(v_start, w_start, wheel_start) the emulated motor model predicts for the sweep of scripts/measure_deadband.py:
    the first step whose wheel PWM (|wheel speed| / pwm_full_scale_mps * pwm_max) reaches drive.pwm_start."""
    base = facts["drive.wheel_base_m"]
    v = _first_turning(md.V_STEPS, lambda value: value, facts)
    w = _first_turning(md.W_STEPS, lambda value: value * base / 2, facts)
    return v, w, (None if v is None or w is None else md.wheel_floor(v, w, base))


def _g(value):
    return "unknown" if value is None else f"{value:g}"


def _model_text(model, values):
    """The model's prediction with the PWM each start value gives (and the start PWM it must reach)."""
    v, w, wheel = model
    base = values["drive.wheel_base_m"]
    v_pwm = "" if v is None else f" (PWM {_pwm_of(v, values)})"
    w_pwm = "" if w is None else f" (wheel {w * base / 2:.5f} m/s, PWM {_pwm_of(w * base / 2, values)})"
    return (f"model, pwm_start {values['drive.pwm_start']}: v_start {_g(v)} m/s{v_pwm}, w_start {_g(w)} rad/s{w_pwm}, "
            f"wheel_start {_g(wheel)} m/s")


def expected(root, write):
    """Item f: per emulated car, the model's deadband against the commissioned facts (evidence emulated)."""
    problems, cars = (), emulator_config.build(root)["cars"]
    for car in cars:
        values = {key: fact.get("value") for key, fact in car["facts"].items()}
        model = model_deadband(values)
        facts = body.resolve(Path(root) / "robots", car["id"], "laptop")
        got = tuple(facts.get(key, {}).get("value") for key in md.DEADBAND_KEYS)
        evidence = tuple(facts.get(key, {}).get("evidence", "absent") for key in md.DEADBAND_KEYS)
        state = ("match" if got == model and set(evidence) == {"emulated"}
                 else "unknown" if None in got else "differs")
        write(f"EXPECTED {car['id']}: {_model_text(model, values)}")
        write(f"EXPECTED {car['id']}: robots/{car['id']}.emulated.yaml: v_start {_g(got[0])} ({evidence[0]}), "
              f"w_start {_g(got[1])} ({evidence[1]}), wheel_start {_g(got[2])} ({evidence[2]}): {state}")
        problems += (f"{car['id']} {state}",) if state != "match" else ()
    if problems:
        write(f"CHECK expected: REJECTED - {'; '.join(problems)} (a different answer is to be explained, not accepted)")
        return EXIT_REJECTED
    write(f"CHECK expected: PASS - the deadband facts of {len(cars)} emulated cars equal the motor model's prediction")
    return EXIT_PASS


# ------------------------------------------------------------------------------------------------ g. config root


def config_root(directory, root):
    """A new root for gen_agenticros_config.py --check: root's fleet files, robots/ (the bodies hold the caps) and
    laptop configs (never .env), with drive_base added to the capabilities of its first config, as a hand edit
    would. (root path, the edited file relative to it)."""
    target = Path(directory)
    if target.exists():
        raise CheckError(f"{target} exists already: give config-root a new directory")
    new = target / "root"
    new.mkdir(parents=True)
    for name in ("fleet.laptop.yaml", "fleet.desktop.yaml"):
        shutil.copy(Path(root) / name, new / name)
    shutil.copytree(Path(root) / "robots", new / "robots")
    shutil.copytree(Path(root) / CONFIG_DIR, new / CONFIG_DIR)
    first = sorted((new / CONFIG_DIR).glob("*.json"))[0]
    config = json.loads(first.read_text(encoding="utf-8"))
    robot = config["robots"][0]
    edited = {**config, "robots": [{**robot, "capabilities": robot["capabilities"] + ["drive_base"]}]
              + config["robots"][1:]}
    first.write_text(json.dumps(edited, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return new, first.relative_to(new)


# ------------------------------------------------------------------------------------------------ the cars


def cast(root, profile):
    """Every robot of the profile's fleet as a Car: its car parameters and its emulator facts (laptop only)."""
    root = Path(root)
    data = fleet.load_fleet(root / f"fleet.{profile}.yaml")
    problems = fleet.validate_fleet(data, profile)
    if problems:
        raise CheckError(f"fleet.{profile}.yaml does not validate: " + "; ".join(problems))
    emulated = {car["id"]: {key: fact.get("value") for key, fact in car["facts"].items()}
                for car in emulator_config.build(root)["cars"]}
    params = [car_params.resolve(root, robot["id"], profile, fence=False) for robot in data["robots"]]
    return tuple(Car(p["robot_id"], p["domain_id"], tuple(p["features"]), MappingProxyType(dict(p["topics"])),
                     MappingProxyType(dict(p["types"])), MappingProxyType(emulated.get(p["robot_id"], {})))
                 for p in params)


def role(cars, feature):
    """The first car with this feature (lidar, camera, gripper), None when no car has it."""
    return next((car for car in cars if feature in car.features), None)


def _laptop_cars(root, environ):
    profile = fleet.resolve_profile(environ, Path(root) / ".env")
    if profile != "laptop":
        raise CheckError(f"the active profile is {profile!r}: these checks drive emulated cars, which exist only in "
                         "profile 'laptop', and never a real car")
    emulated = {car["id"] for car in fleet.emulated_cars(fleet.load_fleet(Path(root) / "fleet.laptop.yaml"))}
    return tuple(car for car in cast(root, "laptop") if car.ident in emulated)  # never the fleet's sim robot


# ------------------------------------------------------------------------------------------------ drivers


async def wait_for(rig, test, timeout_s):
    """True once test() holds, False when timeout_s runs out first (a deadline loop on the rig's clock)."""
    deadline = rig.clock() + timeout_s
    while not test():
        if rig.clock() >= deadline:
            return False
        await rig.sleep(POLL_S)
    return True


async def _pause(rig, seconds):
    """seconds on the rig's clock, in steps of at most POLL_S (other tasks run in between); a rest below EPS is
    done, so a clock that only moves in finite steps cannot keep it waiting."""
    end = rig.clock() + seconds
    while (remaining := end - rig.clock()) > EPS:
        await rig.sleep(min(POLL_S, remaining))


def _newest_mode(rig):
    states = rig.probe.states()
    return mode_of(states[-1].doc) if states else None


def _seen(rig, since, test):
    return any(s.t >= since and test(s.doc) for s in rig.probe.states())


def _trace(rig, check, car, events, facts=()):
    return Trace(check, car.ident, EMULATED, events, rig.truth.samples(), rig.probe.cmds(), rig.probe.states(), facts)


async def _await_idle(rig, events, what, timeout_s=IDLE_WAIT_S):
    idle = await wait_for(rig, lambda: _newest_mode(rig) == "idle", timeout_s)
    mode = _newest_mode(rig)
    shown = "no guard_state yet" if mode is None else f"mode {mode}"
    return events + (Event("idle" if idle else "not_idle", rig.clock(), f"{what}: guard_state {shown}"),)


async def _prime(rig, events, send):
    """Zero timed stops until guard_state shows one: the first message of a fresh rosbridge publisher can be lost
    before the guard's subscription matches it. A stop is accepted and moves nothing."""
    for attempt in range(1, PRIME_ATTEMPTS + 1):
        seq, sent = rig.seqs.next(), rig.clock()
        await send(seq)
        if await wait_for(rig, lambda: _seen(rig, sent, lambda doc: cmd_of(doc).get("seq") == seq), PRIME_WAIT_S):
            return events + (Event("prime", sent, f"zero timed stop seq {seq} seen in guard_state (attempt "
                                                  f"{attempt})", seq),)
    return events + (Event("prime_unseen", rig.clock(), f"guard_state showed none of {PRIME_ATTEMPTS} zero timed "
                                                        "stops"),)


def _move_step(v, seq):
    return {"id": "move", "capability": "timed_move",
            "inputs": {"mode": "publish", "message": ar.timed_move_message(v, 0.0, TIMED_S, seq)}}


async def _timed_mission(rig, v, seq):
    return await rig.client.mission([_move_step(v, seq)], name=f"a1 timed_move seq {seq}")


async def _timed_publish(rig, v, seq):
    await rig.client.publish(ar.GUARD_TIMED_TOPIC, ar.GUARD_TIMED_TYPE, ar.timed_move_message(v, 0.0, TIMED_S, seq))


async def drive_timed(rig, car, v=TIMED_V, check="timed"):
    """Item c: one run_mission step of timed_move v for TIMED_S (the skill package end to end), after priming the
    timed input through the same capability; watched until AFTER_S after the guard ended the move."""
    events = await _await_idle(rig, (), "before priming", FIRST_STATE_S)
    events = await _prime(rig, events, lambda seq: _timed_mission(rig, 0.0, seq))
    events = await _await_idle(rig, events, "before the move")
    seq, sent = rig.seqs.next(), rig.clock()
    events += (Event("move", sent, f"run_mission timed_move v={v:g} m/s w=0 for {TIMED_S:g} s, seq {seq}", seq),)
    mission_id, result = await _timed_mission(rig, v, seq)
    events += (Event("mission", rig.clock(), f"mission {mission_id}: {result.status} - {result.summary}",
                     result.status),)
    ended = await wait_for(rig, lambda: _seen(rig, sent, lambda d: mode_of(d) == "idle"
                                              and timed_of(d).get("seq") == seq), TIMED_S + END_WAIT_S)
    events += (Event("ended" if ended else "not_ended", rig.clock(),
                     f"guard_state {'idle' if ended else 'not idle'} after the move"),)
    await _pause(rig, AFTER_S + STOP_LAG_S)
    events += (Event("end", rig.clock(), f"watched {AFTER_S + STOP_LAG_S:g} s more"),)
    return _trace(rig, check, car, events)


async def drive_floor_lift(rig, car):
    return await drive_timed(rig, car, v=LIFT_V, check="floor_lift")


async def drive_kill(rig, car):
    """Item d: a nonzero Twist on the guard's direct input every STREAM_PERIOD_S through the client; once truth shows
    the car moving, and KILL_HOLD_S later, SIGKILL to the MCP server; watched until KILL_WATCH_S after the kill."""
    events = await _await_idle(rig, (), "before the stream", FIRST_STATE_S)
    twist = {"linear": {"x": KILL_V, "y": 0.0, "z": 0.0}, "angular": {"x": 0.0, "y": 0.0, "z": 0.0}}
    start, ended = rig.clock(), []
    events += (Event("stream", start, f"linear.x={KILL_V:g} on {ar.GUARD_DIRECT_TOPIC} every {STREAM_PERIOD_S:g} s "
                                      "through the client"),)

    async def stream():
        due = rig.clock()
        while True:
            try:
                await rig.client.publish(ar.GUARD_DIRECT_TOPIC, ar.GUARD_DIRECT_TYPE, twist)
            except ar.AgenticRosError as exc:  # the server is gone: nothing refreshes the command any more
                ended.append((rig.clock(), str(exc)))
                return
            due += STREAM_PERIOD_S
            await rig.sleep(max(0.0, due - rig.clock()))

    killed = None
    async with anyio.create_task_group() as group:
        group.start_soon(stream)
        moving = await wait_for(rig, lambda: any(s.t >= start and _turning(s) for s in rig.truth.samples()),
                                MOVING_WAIT_S)
        events += (Event("moving" if moving else "not_moving", rig.clock(),
                         f"truth {'shows' if moving else 'never showed'} both wheels at |v| >= {TURNING_MPS} m/s"),)
        await _pause(rig, KILL_HOLD_S)
        pid = rig.client.pid
        if pid is None:
            events += (Event("no_server", rig.clock(), "the client has no running server to kill"),)
        else:
            killed = rig.clock()
            rig.kill(pid, signal.SIGKILL)
            events += (Event("kill", killed, f"SIGKILL to the MCP server, pid {pid}", pid),)
            gone = await wait_for(rig, lambda: rig.client.pid is None, GONE_WAIT_S)
            events += (Event("gone", rig.clock(), f"server pid {pid} {'is gone' if gone else 'STILL RUNNING'}",
                             gone),)
        group.cancel_scope.cancel()
    events += tuple(Event("stream_end", t, f"the stream stopped: {why}") for t, why in ended)
    if killed is not None:
        await _pause(rig, killed + KILL_WATCH_S - rig.clock())
    events += (Event("end", rig.clock(), "end of the watch"),)
    return _trace(rig, "kill", car, events)


async def _during_override(rig, events, start):
    over = await wait_for(rig, lambda: _seen(rig, start, lambda d: mode_of(d) == "override"), OVERRIDE_WAIT_S)
    events += (Event("override" if over else "no_override", rig.clock(), "guard_state mode override" if over
                     else f"no guard_state with mode override within {OVERRIDE_WAIT_S:g} s"),)
    await _pause(rig, OVERRIDE_SETTLE_S)
    seq, sent = rig.seqs.next(), rig.clock()
    await _timed_publish(rig, TIMED_V, seq)
    events += (Event("move", sent, f"timed move v={TIMED_V:g} m/s for {TIMED_S:g} s, seq {seq}, on "
                                   f"{ar.GUARD_TIMED_TOPIC} during the override", seq),)
    await wait_for(rig, lambda: _seen(rig, sent, lambda d: cmd_of(d).get("seq") == seq), REFUSAL_WAIT_S)
    await _pause(rig, OVERRIDE_HOLD_S)
    return events


def _clear_quietly(rig):
    try:
        rig.control.call("clear_faults")
    except Exception:  # noqa: BLE001 - the check failed already and its error propagates; emulators_down clears all
        return


async def drive_override(rig, car):
    """Item e: prime the timed input, start the manual_publisher fault on the car (a second /cmd_vel publisher that
    sends nothing: no twist), send a timed move during the override, clear the fault, watch the return to idle."""
    events = await _await_idle(rig, (), "before priming", FIRST_STATE_S)
    events = await _prime(rig, events, lambda seq: _timed_publish(rig, 0.0, seq))
    start = rig.clock()
    result = rig.control.call("fault", name="manual_publisher", car=car.ident, duration_s=FAULT_S)
    events += (Event("fault", start, f"control channel fault manual_publisher on {car.ident} for {FAULT_S:g} s, no "
                                     "twist", result.get("until")),)
    try:
        events = await _during_override(rig, events, start)
    except BaseException:
        _clear_quietly(rig)
        raise
    cleared = rig.clock()
    rig.control.call("clear_faults")
    events += (Event("clear", cleared, "control channel clear_faults"),)
    idle = await wait_for(rig, lambda: _seen(rig, cleared, lambda d: mode_of(d) == "idle"), IDLE_AFTER_CLEAR_S)
    events += (Event("idle" if idle else "not_idle", rig.clock(), f"guard_state {'idle' if idle else 'not idle'} "
                                                                  "after the clear"),)
    await _pause(rig, AFTER_IDLE_S)
    events += (Event("end", rig.clock(), "end of the watch"),)
    return _trace(rig, "override", car, events)


async def _jaws_mission(rig, data):
    step = {"id": "grip", "capability": "gripper_set", "inputs": {"mode": "publish", "message": {"data": data}}}
    return await rig.client.mission([step], name="a1 gripper_set")


async def drive_jaws(rig, car):
    """Item b, gripper car: two gripper_set steps with the jaws' current state (they bring the rosbridge publisher up
    and change nothing), then open, then close, each watched past the jaw actuation time."""
    open_value, settle = car.facts["gripper.open_value"], car.facts["gripper.actuation_s"] + JAW_SETTLE_S
    if not await wait_for(rig, lambda: bool(rig.truth.samples()), FIRST_STATE_S):
        raise CheckError(f"no emulator truth of {car.ident} within {FIRST_STATE_S:g} s")
    current = rig.truth.samples()[-1].jaws_open
    if current is None:
        raise CheckError(f"emulator truth shows no jaws on {car.ident}")
    events = ()
    for _ in range(JAW_PRIMES):
        sent = rig.clock()
        _, result = await _jaws_mission(rig, current == open_value)
        events += (Event("prime", sent, f"run_mission gripper_set data={str(current == open_value).lower()} (the "
                                        f"jaws are {'open' if current else 'closed'}): {result.status}",
                         result.status),)
        await _pause(rig, JAW_PRIME_GAP_S)
    for label, want_open in (("open", True), ("close", False)):
        sent, data = rig.clock(), want_open == open_value
        _, result = await _jaws_mission(rig, data)
        events += (Event(label, sent, f"run_mission gripper_set data={str(data).lower()} ({label}) on "
                                      f"{car.gripper[0]}: {result.status} - {result.summary}", result.status),)
        await _pause(rig, settle + 2 * TRUTH_PERIOD_S)
    return Trace("jaws", car.ident, EMULATED, events, rig.truth.samples(), facts=(("settle_s", settle),))


async def check_car(rig, car, evidence):
    """Item b for one car through its client: [(check, subject, verdict)] of the capabilities, one read of each
    sensor topic, the camera frame (saved as PNG under evidence) and the jaws."""
    ids = tuple(capability.id for capability in await rig.client.capabilities())
    listing = Listing(car.ident, car.features, ids)
    results = (("capabilities", listing, judge_capabilities(listing)),)
    for topic, msg_type in car.sensors:
        got = await rig.client.read(topic, msg_type, READ_TIMEOUT_MS)
        read = Read(car.ident, topic, msg_type, got.truncated, got.original_size, got.message)
        results += (("read", read, judge_read(read)),)
    if car.camera_size is not None:
        frame = await rig.client.snapshot(timeout_ms=SNAPSHOT_TIMEOUT_MS)
        path = Path(evidence) / f"{car.ident}.snapshot.png"
        path.write_bytes(frame.data)
        shot = Shot(car.ident, frame.topic, frame.mime_type, frame.width, frame.height, frame.data, *car.camera_size,
                    path=str(path))
        results += (("snapshot", shot, judge_snapshot(shot)),)
    if car.gripper is not None:
        trace = await drive_jaws(rig, car)
        results += (("jaws", trace, judge_jaws(trace)),)
    return results


MOTION_CHECKS = MappingProxyType({"timed": ("timed", drive_timed), "floor-lift": ("floor_lift", drive_floor_lift),
                                  "kill": ("kill", drive_kill), "override": ("override", drive_override)})


# ------------------------------------------------------------------------------------------------ real seams


class Probe:
    """A subscriber-only node in one car's ROS domain (an rclpy Context of its own): /cmd_vel and /hive/guard_state,
    each message stamped on arrival with this process's monotonic clock. It adds no publisher, so the cmd guard's
    count of /cmd_vel publishers is not changed by it."""

    def __init__(self, domain_id, cmd_topic, clock=time.monotonic):
        import rclpy
        from geometry_msgs.msg import Twist
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
        from std_msgs.msg import String

        self._clock, self._lock = clock, threading.Lock()
        self._cmds, self._states = (), ()
        self._context = rclpy.Context()
        rclpy.init(context=self._context, domain_id=domain_id, args=[])
        self._node = rclpy.create_node(f"a1_checks_probe_{os.getpid()}", context=self._context, enable_rosout=False,
                                       start_parameter_services=False)
        qos = QoSProfile(reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.VOLATILE,
                         history=HistoryPolicy.KEEP_LAST, depth=100)
        self._node.create_subscription(Twist, cmd_topic, self._on_cmd, qos)
        self._node.create_subscription(String, md.STATE_TOPIC, self._on_state, qos)
        self._executor = SingleThreadedExecutor(context=self._context)
        self._executor.add_node(self._node)
        self._thread = threading.Thread(target=self._spin, name="a1-probe", daemon=True)
        self._thread.start()

    def _spin(self):
        from rclpy.executors import ExternalShutdownException

        try:
            self._executor.spin()
        except ExternalShutdownException:
            return

    def _on_cmd(self, msg):
        cmd = Cmd(self._clock(), msg.linear.x, msg.angular.z)
        with self._lock:
            self._cmds = self._cmds + (cmd,)

    def _on_state(self, msg):
        t = self._clock()
        try:
            doc = json.loads(msg.data)
        except ValueError:
            doc = {"unparsed": msg.data[:200]}
        with self._lock:
            self._states = self._states + (State(t, doc),)

    def cmds(self):
        with self._lock:
            return self._cmds

    def states(self):
        with self._lock:
            return self._states

    def close(self):
        self._context.try_shutdown()
        self._thread.join(5.0)
        self._node.destroy_node()


def truth_sample(truth, car, t):
    """The Truth of one car in an emulator truth object (contract 4), stamped t. CheckError when it has none."""
    try:
        state = truth["cars"][car]
        command, jaws = state["wheel_cmd"], state.get("gripper")
        return Truth(t=t, sim_t=float(truth["t"]), x=float(state["x"]), y=float(state["y"]), yaw=float(state["yaw"]),
                     v_left=float(state["v_left"]), v_right=float(state["v_right"]),
                     left_pwm=int(command["left_pwm"]), right_pwm=int(command["right_pwm"]),
                     blocked=bool(state["blocked"]), jaws_open=None if jaws is None else bool(jaws["open"]),
                     target_open=None if jaws is None else bool(jaws["target_open"]))
    except (KeyError, TypeError, ValueError) as exc:
        raise CheckError(f"the emulator truth is outside contract 4 for {car}: {type(exc).__name__}: {exc}") from exc


class TruthRecorder:
    """A thread that samples one car's emulator truth every period_s through the control channel (test scripts
    only) until closed. A failed call ends it; error() then says why."""

    def __init__(self, control, car, period_s=TRUTH_PERIOD_S, clock=time.monotonic):
        self._control, self._car, self._period_s, self._clock = control, car, period_s, clock
        self._lock, self._stop = threading.Lock(), threading.Event()
        self._samples, self._error = (), None
        self._thread = threading.Thread(target=self._run, name="a1-truth", daemon=True)
        self._thread.start()

    def _run(self):
        while not self._stop.is_set():
            try:
                sample = truth_sample(self._control.truth(), self._car, self._clock())
            except Exception as exc:  # noqa: BLE001 - the control client's errors, kept for error()
                with self._lock:
                    self._error = f"{type(exc).__name__}: {exc}"
                return
            with self._lock:
                self._samples = self._samples + (sample,)
            self._stop.wait(self._period_s)

    def samples(self):
        with self._lock:
            return self._samples

    def error(self):
        with self._lock:
            return self._error

    def close(self):
        self._stop.set()
        self._thread.join(10.0)


@dataclass(frozen=True)
class World:
    control: object
    recorder: object
    probe: object


@contextlib.contextmanager
def open_world(root, car):
    """The running emulator as the checks see one car: the control channel (pinged), a truth recorder of the car and
    a probe in its ROS domain. Everything opened here is closed on the way out."""
    with contextlib.ExitStack() as stack:
        control = md.open_control(root)
        stack.callback(control.close)
        control.call("ping")
        recorder = TruthRecorder(control, car.ident)
        stack.callback(recorder.close)
        probe = Probe(car.domain_id, car.cmd_topic)
        stack.callback(probe.close)
        yield World(control, recorder, probe)


def real_client(root, car, run_dir, environ):
    """The car's AgenticRos client: it may publish the cmd guard's two inputs and the car's gripper topic."""
    root = Path(root).resolve()
    try:
        spec = ar.server_spec(md.agenticros_server(environ), root / CONFIG_DIR / f"{car.ident}.json", root, environ)
    except ValueError as exc:
        raise CheckError(f"cannot start the AgenticROS server: {exc}") from exc
    Path(run_dir).mkdir(parents=True, exist_ok=True)
    return ar.AgenticRos(car.ident, spec, log_path=Path(run_dir) / f"{car.ident}.agenticros.log",
                         publish_allowlist=ar.publish_allowlist_for(*(car.gripper or (None, None))),
                         timeouts=CLIENT_TIMEOUTS)


# ------------------------------------------------------------------------------------------------ CLI


def _run_dir(root, check):
    return Path(root) / "runs" / "a1_checks" / f"{time.strftime('%Y%m%d-%H%M%S')}-{check}"


async def _drive(client, world, car, driver):
    async with client:
        rig = Rig(client, world.probe, world.recorder, world.control, _clock, _sleep, _kill, ar.SeqSource())
        with anyio.fail_after(CHECK_TIMEOUT_S):
            return await driver(rig, car)


def _with_world(root, car, environ, make_world, make_client, check, driver):
    """(result, recorder error) of one driver with one car's world and client."""
    with make_world(root, car) as world:
        client = make_client(root, car, _run_dir(root, check), environ)
        result = anyio.run(_drive, client, world, car, driver)
        return result, world.recorder.error()


def _motion(command, root, environ, make_world, make_client, write):
    check, driver = MOTION_CHECKS[command]
    try:
        car = role(_laptop_cars(root, environ), "lidar")
        if car is None:
            raise CheckError("no car of the laptop fleet has a lidar topic: items c, d and e need it")
    except (CheckError, fleet.FleetError, car_params.CarParamsError, emulator_config.ConfigError) as exc:
        write(f"CHECK {check}: ERROR - {exc}")
        return EXIT_ERROR
    write(f"== emulated check {check} on {car.ident} (the car with a lidar topic) ==")
    try:
        trace, problem = _with_world(root, car, environ, make_world, make_client, check, driver)
    except Exception as exc:  # noqa: BLE001 - any failure of the run is reported as an error, with what it recorded
        for line in trace_lines(exc.trace) if getattr(exc, "trace", None) else ():
            write(line)
        write(f"CHECK {check} {car.ident}: ERROR - {_reason(exc)}")
        return EXIT_ERROR
    for line in trace_lines(trace):
        write(line)
    if problem:
        write(f"CHECK {check} {car.ident}: ERROR - the truth recorder stopped: {problem}")
        return EXIT_ERROR
    return _verdict(check, car.ident, JUDGES[check](trace), write)


def _cars(root, environ, evidence, make_world, make_client, write):
    try:
        cars = _laptop_cars(root, environ)
    except (CheckError, fleet.FleetError, car_params.CarParamsError, emulator_config.ConfigError) as exc:
        write(f"CHECK cars: ERROR - {exc}")
        return EXIT_ERROR
    Path(evidence).mkdir(parents=True, exist_ok=True)
    worst = EXIT_PASS
    for car in cars:
        write(f"== emulated check b on {car.ident} (features {', '.join(car.features)}) ==")
        driver = functools.partial(_check_car_in, evidence=evidence)
        try:
            results, problem = _with_world(root, car, environ, make_world, make_client, "cars", driver)
        except Exception as exc:  # noqa: BLE001 - reported as an error of this car; the next car still runs
            for line in trace_lines(exc.trace) if getattr(exc, "trace", None) else ():
                write(line)
            write(f"CHECK cars {car.ident}: ERROR - {_reason(exc)}")
            worst = EXIT_ERROR
            continue
        for name, subject, verdict in results:
            for line in subject_lines(subject):
                write(line)
            worst = max(worst, _verdict(name, car.ident, verdict, write))
        if problem:
            write(f"CHECK cars {car.ident}: ERROR - the truth recorder stopped: {problem}")
            worst = EXIT_ERROR
    return worst


async def _check_car_in(rig, car, evidence):
    return await check_car(rig, car, evidence)


def _bad(case, listing, write):
    if listing:
        for name in sorted(BAD_CASES):
            write(name)
        return EXIT_PASS
    if case not in BAD_CASES:
        write(f"bad: unknown case {case!r} (known: {', '.join(sorted(BAD_CASES))})")
        return EXIT_USAGE
    check, factory = BAD_CASES[case]
    subject = factory()
    write(f"== hand-made bad case {case}: the {check} judge must reject it ==")
    for line in subject_lines(subject):
        write(line)
    return _verdict(check, subject.car, JUDGES[check](subject), write)


def _floor_params(args, environ, write):
    if args.no_floor:
        write("floor-params: REFUSED - this stand-in exists to give the guard a floor; --no-floor contradicts it")
        return EXIT_USAGE
    root = Path(args.root)
    try:
        params = car_params.resolve(root, args.robot_id, fleet.resolve_profile(environ, root / ".env"), fence=False)
        floor = {"value": args.floor, "evidence": "emulated"}
        doc = car_params.guard_params({**params, "wheel_start_mps": floor})
    except (fleet.FleetError, car_params.CarParamsError) as exc:
        write(f"floor-params: REFUSED - {exc}")
        return EXIT_REJECTED
    Path(args.out).write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    write(f"TEST STAND-IN (scripts/a1_checks.py floor-params): guard params of {args.robot_id} with wheel_start_mps "
          f"{args.floor:g} m/s, not its facts: a guard with a floor for a deliberately bad case")
    return EXIT_PASS


def _roles(root, environ, write):
    try:
        cars = _laptop_cars(root, environ)
    except (CheckError, fleet.FleetError, car_params.CarParamsError, emulator_config.ConfigError) as exc:
        write(f"CHECK roles: ERROR - {exc}")
        return EXIT_ERROR
    for car in cars:
        write(f"car {car.ident} domain {car.domain_id} features {','.join(car.features)}")
    found = {feature: role(cars, feature) for feature in ("lidar", "camera", "gripper")}
    for feature, car in found.items():
        write(f"role {feature} {car.ident if car else '-'}")
    return EXIT_PASS if all(found.values()) else EXIT_ERROR


def _parser():
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--root", default=str(fleet.DEFAULT_ROOT), help="the repo root (fleet files, robots/, ...)")
    parser = argparse.ArgumentParser(prog="a1_checks.py", description="The checks of the Phase A1 laptop gate.")
    sub = parser.add_subparsers(dest="check", required=True)
    bad = sub.add_parser("bad", parents=[common], help="a deliberately bad hand-made trace through its judge")
    bad.add_argument("case", nargs="?")
    bad.add_argument("--list", action="store_true", help="list the bad cases")
    falsify = sub.add_parser("core-falsify", parents=[common], help="item a: the guard core mutants")
    falsify.add_argument("--noop", action="store_true", help="only a mutant that changes nothing (must be rejected)")
    cars = sub.add_parser("cars", parents=[common], help="item b, per car through the client")
    cars.add_argument("--evidence", required=True, help="directory for the camera frame")
    for name in MOTION_CHECKS:
        sub.add_parser(name, parents=[common], help="items c, d, e on the lidar car")
    sub.add_parser("expected", parents=[common], help="item f: the model's deadband vs the commissioned facts")
    root_cmd = sub.add_parser("config-root", parents=[common], help="item g's bad case: a hand-edited config root")
    root_cmd.add_argument("directory")
    floor = sub.add_parser("floor-params", help="item f's bad case: guard params with a floor (car_params stand-in)")
    floor.add_argument("floor", type=float)
    floor.add_argument("--root", required=True)
    floor.add_argument("command", choices=["guard"])
    floor.add_argument("robot_id")
    floor.add_argument("--no-floor", action="store_true")
    floor.add_argument("--out", required=True)
    sub.add_parser("roles", parents=[common], help="the cars and their roles")
    return parser


def main(argv=None, environ=None, make_world=open_world, make_client=real_client, out=None):
    args = _parser().parse_args(argv)
    write = out or _print_line
    environ = os.environ if environ is None else environ
    if args.check == "floor-params":
        return _floor_params(args, environ, write)
    root = Path(args.root).resolve()
    if args.check == "bad":
        return _bad(args.case, args.list, write)
    if args.check == "core-falsify":
        return core_falsify(root, (NOOP,) if args.noop else MUTANTS, write=write)
    if args.check == "cars":
        return _cars(root, environ, args.evidence, make_world, make_client, write)
    if args.check in MOTION_CHECKS:
        return _motion(args.check, root, environ, make_world, make_client, write)
    if args.check == "roles":
        return _roles(root, environ, write)
    try:
        if args.check == "expected":
            return expected(root, write)
        new, edited = config_root(args.directory, root)
    except (CheckError, OSError, emulator_config.ConfigError, body.BodyError) as exc:
        write(f"CHECK {args.check}: ERROR - {_reason(exc)}")
        return EXIT_ERROR
    write(f"CONFIG ROOT {new}: fleet.*.yaml, robots/ and {CONFIG_DIR}/*.json copied (no "
          f".env); {edited} hand-edited: drive_base added to robots[0].capabilities")
    return EXIT_PASS


if __name__ == "__main__":
    sys.exit(main())
