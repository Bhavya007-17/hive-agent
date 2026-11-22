#!/usr/bin/env python3
"""Deadband commissioning: the sweep that finds where a car's wheels start to turn, and the overlay it writes.

    python3 scripts/measure_deadband.py <robot_id> [--dry-run] [--root DIR]

The car's cmd guard must run without a floor (scripts/car_stack_up.sh --no-floor). Every step is one timed move of
MOVE_S on the guard's timed input (/hive/cmd_vel_timed, through hive_agent.act.agenticros): first v = 0.05 .. 0.30
m/s with w = 0, then w = 0.3 .. 2.0 rad/s with v = 0. Nothing here publishes /cmd_vel. After each move the script
reads /hive/guard_state and counts the step only when the guard completed exactly that move, neither capped nor
lifted. An axis ends at its first "yes" once the next step (if there is one) confirms it; a "no" after a "yes", or
no "yes" in the whole range, refuses the run. The result: deadband.v_start_mps, deadband.w_start_radps and
deadband.wheel_start_mps = max(v_start, w_start * wheel_base / 2), the per-wheel floor of the cmd guard.

The car's fleet entry, never a flag, decides where the answers come from and where they go:
    laptop, emulated: true     emulator truth (EmulatedSource)        robots/<id>.emulated.yaml, evidence emulated
    desktop, emulated: false   the operator (OperatorSource): one     robots/<id>.measured.yaml, evidence measured
                               MOTION REQUEST, the line "go", then
                               "wheels turned? [y/n]" after each step
The result replaces (or appends) one marked block at the end of the overlay's facts: mapping, once the new text
validated with scripts/body.py (its validators and a full resolve, in a temp copy of robots/) and its floor passed
the guard's consistency rule (scripts/car_params.py). --dry-run sweeps, validates and prints; it writes nothing.

Exit status: 0 written (or dry run ok), 1 refused, 2 usage error.
"""
import argparse
import datetime
import json
import math
import os
import shutil
import sys
import tempfile
import textwrap
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import anyio

import body
import car_params
import emu_ctl
import fleet

_AGENT_PACKAGE = str(Path(__file__).resolve().parent.parent / "hive_agent")
if _AGENT_PACKAGE not in sys.path:  # the agent package is used from the checkout, not installed
    sys.path.insert(0, _AGENT_PACKAGE)
from hive_agent.act import agenticros as ar  # noqa: E402

V_STEPS = tuple(round(0.05 * k, 2) for k in range(1, 7))  # 0.05 .. 0.30 m/s, w = 0
W_STEPS = tuple(round(0.1 * k, 1) for k in range(3, 21))  # 0.3 .. 2.0 rad/s, v = 0
AXES = (("v", V_STEPS), ("w", W_STEPS))
UNITS = {"v": "m/s", "w": "rad/s"}
MOVE_S = 1.0
DEADBAND_KEYS = ("deadband.v_start_mps", "deadband.w_start_radps", "deadband.wheel_start_mps")
OVERLAY_OF_PROFILE = {"laptop": "emulated", "desktop": "measured"}

# Emulator truth: the first-order wheel lag never reaches 0 exactly, so "turned" and "stands" need thresholds. The
# slowest turning wheel of the emulated cars (steady state at its pwm_start) runs at 0.041 m/s.
TURNING_MPS = 0.01  # a wheel turned: |v| at or above this at one truth sample
STANDING_MPS = 1e-4  # a wheel stands: PWM 0 and |v| below this
TRUTH_PERIOD_S = 0.02
STAND_TIMEOUT_S = 5.0

STATE_TOPIC, STATE_TYPE = "/hive/guard_state", "std_msgs/msg/String"  # contract G1, published at 2 Hz
READ_TIMEOUT_MS = 3000
IDLE_WAIT_S = 5.0  # an estop latch lasts 1 s
PRIME_ATTEMPTS, PRIME_WAIT_S = 5, 1.5
END_WAIT_S = 3.0  # after MOVE_S; the guard ends a timed move within about 20 ms of its duration
STOP_TIMEOUT_S = 5.0
CLIENT_TIMEOUTS = ar.Timeouts(read=12.0)  # the first ROS call connects rosbridge lazily (up to 10 s)

BEGIN_MARK = "  # --- deadband commissioning: written by scripts/measure_deadband.py, do not edit by hand ---"
END_MARK = "  # --- end deadband commissioning ---"
MAX_LINE = 120


class Refused(Exception):
    """The run is refused: nothing is written, exit 1. The message says why and what to do."""


class SweepError(Refused):
    """A step that is neither a yes nor a no (the guard changed it, the truth is unusable): the run stops."""


@dataclass(frozen=True)
class Step:
    axis: str  # "v" or "w"
    v: float
    w: float
    seq: int

    @property
    def value(self):
        return self.v if self.axis == "v" else self.w


@dataclass(frozen=True)
class StepAnswer:
    step: Step
    turned: bool
    evidence: str  # the class of the source that answered: emulated or measured
    detail: str


@dataclass(frozen=True)
class Commissioning:
    robot_id: str
    evidence: str
    method: str
    v_start: float
    w_start: float
    wheel_start: float
    wheel_base: float
    answers: tuple
    date: str


@dataclass(frozen=True)
class TruthSample:
    t: float
    v_left: float
    v_right: float
    left_pwm: int
    right_pwm: int
    blocked: bool = False


def _short(value, limit=160):
    text = json.dumps(value, default=str)
    return text if len(text) <= limit else text[:limit] + "..."


def _same(value, want):
    number = isinstance(value, (int, float)) and not isinstance(value, bool)
    return number and math.isclose(value, want, rel_tol=0.0, abs_tol=1e-9)


# ----------------------------------------------------------------------------------- the sweep (pure)


def axis_outcome(values, answers, axis=None):
    """The start value of one axis from its answers so far, in sweep order; None while the sweep must go on.

    The first yes counts once the next value (if there is one) is also yes. Refused: a no after a yes
    (non-monotonic), or every value answered without a yes (not found: the fact stays unknown)."""
    if len(answers) > len(values):
        raise ValueError(f"more answers ({len(answers)}) than sweep values ({len(values)})")
    label = "" if axis is None else f"{axis} ({UNITS[axis]}): "
    first = next((i for i, turned in enumerate(answers) if turned), None)
    if first is None:
        if len(answers) < len(values):
            return None
        raise Refused(f"{label}not found: no yes from {values[0]:g} to {values[-1]:g}; the fact stays unknown")
    if not all(answers[first:]):
        listed = ", ".join(f"{value:g} {'y' if turned else 'n'}" for value, turned in zip(values, answers))
        raise Refused(f"{label}non-monotonic answers ({listed}): a no after a yes; nothing is written")
    if first == len(values) - 1 or len(answers) > first + 1:
        return values[first]
    return None


def check_caps(caps):
    """Refused when a sweep step is above the car's caps: the guard would clamp it, a refusal and not a clamp."""
    problems = [f"{axis} {max(values):g} {UNITS[axis]} is above the cap {key} {caps[key]:g}"
                for (axis, values), key in zip(AXES, ("v_max_mps", "w_max_radps")) if max(values) > caps[key]]
    if problems:
        raise Refused("the sweep would exceed the car's caps: " + "; ".join(problems))


def state_problem(doc):
    """None for a /hive/guard_state document (contract G1), else what is wrong with it."""
    last = doc.get("last") if isinstance(doc, dict) else None
    if (isinstance(doc, dict) and isinstance(doc.get("mode"), str) and isinstance(last, dict)
            and {"cmd", "timed"} <= set(last) and "floor_mps" in doc):
        return None
    return f"not a guard_state document (contract G1: mode, last.cmd, last.timed, floor_mps): {_short(doc)}"


def floor_problem(doc):
    """None when the guard runs without a floor; a floor would lift every slow step and the sweep measure nothing."""
    floor = doc.get("floor_mps")
    if floor is None:
        return None
    return (f"the cmd guard runs with a floor (floor_mps {floor!r}): it would lift every slow step and the sweep "
            "would measure nothing; start the car stack with scripts/car_stack_up.sh --no-floor")


def step_problem(doc, step):
    """None when the guard ran exactly this step's timed move, plainly; else why the step does not count."""
    problem = state_problem(doc) or floor_problem(doc)
    if problem:
        return problem
    cmd, timed = doc["last"]["cmd"], doc["last"]["timed"]
    if not (isinstance(cmd, dict) and cmd.get("source") == "timed" and cmd.get("seq") == step.seq):
        return f"last.cmd is not this step's timed move (seq {step.seq}): {_short(cmd)}"
    if cmd.get("accepted") is not True:
        return f"the guard refused this step's timed move: {cmd.get('reason')}"
    if not (isinstance(timed, dict) and timed.get("seq") == step.seq):
        return f"last.timed is not this step's move (seq {step.seq}): {_short(timed)}"
    status = timed.get("status")
    if status == "active":
        return f"the guard's timed move {step.seq} is still active {MOVE_S + END_WAIT_S:g} s after it was sent"
    if status != "completed":
        reason = f" ({timed['reason']})" if timed.get("reason") else ""
        return f"the guard's timed move {step.seq} ended {status}{reason}, not completed"
    flags = [name for name in ("lifted", "capped") if cmd.get(name) is not False]
    if flags:
        return f"the guard {' and '.join(flags)} this step's move: the car did not get it as sent"
    changed = [f"{name} {cmd.get(name)!r} != {want:g}" for name, want in
               (("v_req", step.v), ("v_out", step.v), ("w_req", step.w), ("w_out", step.w))
               if not _same(cmd.get(name), want)]
    return "the guard changed this step's move: " + ", ".join(changed) if changed else None


def wheel_floor(v_start, w_start, wheel_base):
    """The per-wheel floor: the larger wheel speed of the two starts, straight (v) and spinning (w * base / 2)."""
    return round(max(v_start, w_start * wheel_base / 2), 6)


def motion_request(robot_id, wheel_base):
    """The text of the MOTION REQUEST: the car, its fastest wheel speed and the longest move of the sweep."""
    fastest = max(V_STEPS[-1], W_STEPS[-1] * wheel_base / 2)
    return (f"{robot_id} deadband sweep {fastest:.2f} m/s {MOVE_S:.1f} s (timed moves of {MOVE_S:g} s: v "
            f"{V_STEPS[0]:g}..{V_STEPS[-1]:g} m/s, then spins w {W_STEPS[0]:g}..{W_STEPS[-1]:g} rad/s; at most "
            f"{len(V_STEPS) + len(W_STEPS)} moves, at most {sum(V_STEPS) * MOVE_S:.2f} m forward)")


def choose_evidence(profile, emulated):
    """The evidence class of a car's answers, from its fleet entry: emulated on the laptop, measured on the desktop."""
    if profile == "laptop" and emulated is True:
        return "emulated"
    if profile == "desktop" and emulated is False:
        return "measured"
    if profile == "desktop":
        raise Refused("the emulated path does not exist on the desktop: emulated cars are commissioned on the laptop")
    raise Refused("the laptop profile has only emulated cars: a real car is commissioned on the desktop")


# ----------------------------------------------------------------------------------- emulator truth


def wheels_turned(samples):
    """True when both wheels turned at one sample, False when neither ever did. SweepError otherwise."""
    if not samples:
        raise SweepError("no truth sample of the step: the answer cannot be given")
    both = any(abs(s.v_left) >= TURNING_MPS and abs(s.v_right) >= TURNING_MPS for s in samples)
    either = any(abs(s.v_left) >= TURNING_MPS or abs(s.v_right) >= TURNING_MPS for s in samples)
    if either and not both:
        raise SweepError(f"only one wheel turned at a time (|v| >= {TURNING_MPS:g} m/s): neither a yes nor a no")
    return both


def standing(sample):
    return (sample.left_pwm == 0 and sample.right_pwm == 0
            and abs(sample.v_left) < STANDING_MPS and abs(sample.v_right) < STANDING_MPS)


def judge_samples(samples):
    """(turned, detail) of one step's truth samples, from the step's start until the car stood again."""
    if any(s.blocked for s in samples):
        raise SweepError("the car was blocked during the step (it touches a wall, an obstacle or a block) and the "
                         "emulator zeroed its wheel speeds: move it to open space and run again")
    turned = wheels_turned(samples)
    detail = (f"pwm {max(s.left_pwm for s in samples)}/{max(s.right_pwm for s in samples)}, max |v| "
              f"{max(abs(s.v_left) for s in samples):.4f}/{max(abs(s.v_right) for s in samples):.4f} m/s, "
              f"{len(samples)} truth samples, stood at t {samples[-1].t:.2f} s")
    return turned, detail


def sample_of(truth, robot_id):
    """The TruthSample of one car in one emulator truth object. SweepError when it has none."""
    try:
        car = truth["cars"][robot_id]
        cmd = car["wheel_cmd"]
        return TruthSample(t=float(truth["t"]), v_left=float(car["v_left"]), v_right=float(car["v_right"]),
                           left_pwm=int(cmd["left_pwm"]), right_pwm=int(cmd["right_pwm"]), blocked=car["blocked"])
    except (KeyError, TypeError, ValueError) as exc:
        raise SweepError(f"emulator truth has no usable sample of {robot_id} (t, v_left, v_right, wheel_cmd, "
                         f"blocked): {exc!r}") from exc


class EmulatedSource:
    """Answers from emulator truth (laptop): a thread samples the car from each step's start until it stands.

    Turned: both wheels at |v| >= TURNING_MPS at one sample. The next step starts only once the car stands (PWM 0,
    both wheels below STANDING_MPS). Emulator truth: for commissioning the emulated cars, never for an agent."""

    evidence = "emulated"

    def __init__(self, control, robot_id, period_s=TRUTH_PERIOD_S, stand_timeout_s=STAND_TIMEOUT_S,
                 clock=time.monotonic):
        self._control, self._robot_id = control, robot_id
        self._period_s, self._stand_timeout_s, self._clock = period_s, stand_timeout_s, clock
        self._lock = threading.Lock()
        self._samples, self._error = (), None
        self._stop, self._thread = threading.Event(), None

    @property
    def method(self):
        return (f"emulated motor model, answers from emulator truth sampled every {self._period_s:g} s from each "
                f"step's start until the car stood: turned = both wheels at |v| >= {TURNING_MPS:g} m/s at one "
                f"sample, stood = PWM 0/0 and both wheels below {STANDING_MPS:g} m/s")

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        self._halt()
        self._control.close()

    def _take(self):
        try:
            truth = self._control.truth()
        except Exception as exc:  # the control client's TimeoutError / EmulatorControlError, raised in our thread
            raise SweepError(f"the emulator control channel failed: {type(exc).__name__}: {exc}") from exc
        return sample_of(truth, self._robot_id)

    def approve(self, request):
        """The emulator answers and the car stands before the first step (no operator: request is not shown)."""
        deadline = self._clock() + self._stand_timeout_s
        while not standing(self._take()):
            if self._clock() >= deadline:
                raise Refused(f"{self._robot_id} is moving before the sweep ({request}); stop it first")
            time.sleep(self._period_s)

    def begin(self, step):
        self._halt()
        self._samples, self._error = (), None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._record, args=(self._stop,), name="deadband-truth", daemon=True)
        self._thread.start()

    def _record(self, stop):
        while not stop.is_set():
            try:
                sample = self._take()
            except SweepError as exc:
                with self._lock:
                    self._error = str(exc)
                return
            with self._lock:
                self._samples = self._samples + (sample,)
            stop.wait(self._period_s)

    def _halt(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(self._stand_timeout_s + 1.0)
            self._thread = None

    def answer(self, step):
        """(turned, detail) of the step begun last, once the car stands again after the guard ended the move."""
        with self._lock:
            start = len(self._samples)
        deadline = self._clock() + self._stand_timeout_s
        while True:
            with self._lock:
                samples, error = self._samples, self._error
            if error is not None:
                self._halt()
                raise SweepError(error)
            stood = next((i for i in range(start, len(samples)) if standing(samples[i])), None)
            if stood is not None:
                self._halt()
                return judge_samples(samples[: stood + 1])
            if self._clock() >= deadline:
                self._halt()
                raise SweepError(f"{self._robot_id} did not stand still within {self._stand_timeout_s:g} s after "
                                 f"the move of step seq {step.seq} (PWM 0 and |v| < {STANDING_MPS:g} m/s)")
            time.sleep(self._period_s)


class OperatorSource:
    """Answers from the operator (desktop): one MOTION REQUEST, the literal line "go", then y/n after each step."""

    evidence = "measured"
    method = (f"measured by eye: the operator watched both wheels during each timed move of {MOVE_S:g} s and "
              "answered y (both turned) or n (neither did)")

    def __init__(self, stdin, write):
        self._stdin, self._write = stdin, write

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        return None

    def approve(self, request):
        self._write(f"MOTION REQUEST: {request}")
        self._write("type go and Enter to start; anything else, or end of input, aborts with nothing published")
        line = self._stdin.readline()
        if line.rstrip("\r\n") != "go":
            raise Refused(f"no 'go' line (got {line.rstrip(chr(10))!r}): aborted, nothing was published")

    def begin(self, step):
        self._write(f"next: timed move v={step.v:g} m/s w={step.w:g} rad/s for {MOVE_S:g} s")

    def answer(self, step):
        self._write("wheels turned? [y/n]")
        reply = self._stdin.readline().rstrip("\r\n")
        if reply not in ("y", "n"):
            raise Refused(f"answer y or n (got {reply!r}): the sweep stops, nothing is written")
        return reply == "y", f"operator: {reply}"


# ----------------------------------------------------------------------------------- the driver


async def read_state(guard):
    """One /hive/guard_state document, read through the client. SweepError when it is not one."""
    result = await guard.read(STATE_TOPIC, STATE_TYPE, READ_TIMEOUT_MS)
    if result.truncated:
        raise SweepError(f"{STATE_TOPIC} came back truncated ({result.original_size} bytes): it is not readable")
    try:
        doc = json.loads(result.message["data"])
    except (KeyError, TypeError, ValueError) as exc:
        raise SweepError(f"{STATE_TOPIC} is not a std_msgs/String of JSON: {exc!r}") from exc
    problem = state_problem(doc)
    if problem:
        raise SweepError(problem)
    return doc


async def publish_move(guard, v, w, seq):
    await guard.publish(ar.GUARD_TIMED_TOPIC, ar.GUARD_TIMED_TYPE, ar.timed_move_message(v, w, MOVE_S, seq))


async def wait_idle(guard, doc, clock):
    """Wait out an estop latch or a move that is ending; refuse an override at once."""
    deadline = clock() + IDLE_WAIT_S
    while doc["mode"] != "idle":
        if doc["mode"] == "override":
            raise Refused(f"the cmd guard is in mode override ({doc.get('foreign_pubs')} foreign /cmd_vel "
                          "publishers): someone else drives the car; stop them first")
        if clock() >= deadline:
            raise Refused(f"the cmd guard stayed in mode {doc['mode']} for {IDLE_WAIT_S:g} s; wait until it is idle")
        doc = await read_state(guard)
    return doc


async def prime(guard, seqs, clock):
    """Send zero timed stops until guard_state shows one: the first message on a fresh rosbridge publisher can be
    lost before the guard's subscription matches it. A stop is accepted and moves nothing."""
    for _ in range(PRIME_ATTEMPTS):
        seq = seqs.next()
        await publish_move(guard, 0.0, 0.0, seq)
        deadline = clock() + PRIME_WAIT_S
        while clock() < deadline:
            cmd = (await read_state(guard))["last"]["cmd"]
            if isinstance(cmd, dict) and cmd.get("source") == "timed" and cmd.get("seq") == seq:
                if cmd.get("accepted") is not True:
                    raise Refused(f"the cmd guard refused the priming stop: {cmd.get('reason')}")
                return
    raise Refused(f"the cmd guard never showed a priming stop in {STATE_TOPIC} ({PRIME_ATTEMPTS} stops sent): is it "
                  f"subscribed to {ar.GUARD_TIMED_TOPIC}?")


def _ended(doc, step):
    timed, cmd = doc["last"]["timed"], doc["last"]["cmd"]
    if isinstance(timed, dict) and timed.get("seq") == step.seq and timed.get("status") != "active":
        return True
    return isinstance(cmd, dict) and cmd.get("seq") == step.seq and cmd.get("accepted") is False


async def run_step(guard, source, step, clock):
    """One timed move, the guard's account of it, then the source's answer. SweepError when it does not count."""
    source.begin(step)
    await publish_move(guard, step.v, step.w, step.seq)
    deadline = clock() + MOVE_S + END_WAIT_S
    doc = await read_state(guard)
    while not _ended(doc, step) and clock() < deadline:
        doc = await read_state(guard)
    problem = step_problem(doc, step)
    if problem:
        raise SweepError(f"step v={step.v:g} w={step.w:g} (seq {step.seq}) does not count: {problem}")
    turned, detail = await anyio.to_thread.run_sync(source.answer, step)
    return StepAnswer(step, turned, source.evidence, detail)


async def sweep_axis(guard, source, seqs, axis, values, write, clock):
    """(start value, answers) of one axis."""
    answers, start = (), None
    while start is None:
        value = values[len(answers)]
        step = Step(axis, value if axis == "v" else 0.0, value if axis == "w" else 0.0, seqs.next())
        answer = await run_step(guard, source, step, clock)
        write(f"step v={step.v:g} w={step.w:g} seq={step.seq}: {'yes' if answer.turned else 'no'} - {answer.detail}")
        answers = answers + (answer,)
        start = axis_outcome(values, tuple(a.turned for a in answers), axis)
    return start, answers


async def stop_quietly(guard, seqs, write):
    """A zero timed stop after a failure; the guard ends a move on its own within MOVE_S anyway."""
    try:
        with anyio.fail_after(STOP_TIMEOUT_S):
            await publish_move(guard, 0.0, 0.0, seqs.next())
    except Exception as exc:  # the run has failed already: report and keep that failure
        write(f"note: the stop after the failure was not sent: {exc!r}")


async def run_sweep(guard, source, seqs, robot_id, wheel_base, write, clock=time.monotonic):
    """(v_start, w_start, answers) of one car: guard checks, approval, priming, then both axes."""
    doc = await read_state(guard)
    problem = floor_problem(doc)
    if problem:
        raise Refused(problem)
    await wait_idle(guard, doc, clock)
    await anyio.to_thread.run_sync(source.approve, motion_request(robot_id, wheel_base))
    await prime(guard, seqs, clock)
    try:
        v_start, v_answers = await sweep_axis(guard, source, seqs, "v", V_STEPS, write, clock)
        w_start, w_answers = await sweep_axis(guard, source, seqs, "w", W_STEPS, write, clock)
    except BaseException:
        with anyio.CancelScope(shield=True):
            await stop_quietly(guard, seqs, write)
        raise
    return v_start, w_start, v_answers + w_answers


# ----------------------------------------------------------------------------------- the overlay block


def _answer_list(result, axis):
    pairs = ", ".join(f"{a.step.value:g} {'y' if a.turned else 'n'}" for a in result.answers if a.step.axis == axis)
    return f"{axis} ({UNITS[axis]}): {pairs}"


def deadband_facts(result):
    """The three deadband facts of a result, as overlay facts of hive.body.v1: {value, evidence: {class, source
    (measured only), note}}."""
    run = f"scripts/measure_deadband.py, {result.date}"
    spin = round(result.w_start * result.wheel_base / 2, 6)
    first = "the first yes of the sweep, confirmed by the next step when there is one"
    rules = {
        DEADBAND_KEYS[0]: f"v_start is {first}",
        DEADBAND_KEYS[1]: f"w_start is {first}",
        DEADBAND_KEYS[2]: (f"wheel_start = max(v_start {result.v_start:g}, w_start {result.w_start:g} * wheel_base "
                           f"{result.wheel_base:g} / 2 = {spin:g}) = {result.wheel_start:g}"),
    }
    steps = {DEADBAND_KEYS[0]: _answer_list(result, "v"), DEADBAND_KEYS[1]: _answer_list(result, "w")}
    values = dict(zip(DEADBAND_KEYS, (result.v_start, result.w_start, result.wheel_start)))
    if result.evidence == "measured":
        source = f"{run}: operator answers {_answer_list(result, 'v')}; {_answer_list(result, 'w')}"
        return {key: {"value": values[key], "evidence": {"class": "measured", "source": source,
                                                         "note": f"{result.method}; {rules[key]}"}}
                for key in DEADBAND_KEYS}
    return {key: {"value": values[key], "evidence": {
                "class": result.evidence,
                "note": " ".join(filter(None, (f"ASSUMED: {result.method}.", f"Run {run}.",
                                               f"Steps {steps[key]}." if key in steps else "", f"{rules[key]}.")))}}
            for key in DEADBAND_KEYS}


def _folded(field, text):
    """An evidence field (under evidence:, at 6 spaces) as a folded scalar, its text at 8 spaces."""
    indent = "        "
    lines = textwrap.wrap(text, MAX_LINE - len(indent), break_long_words=False, break_on_hyphens=False)
    return [f"      {field}: >-"] + [indent + line for line in lines]


def block_lines(facts):
    """The marked block of the three facts, one line per entry, without newlines."""
    lines = [BEGIN_MARK]
    for key in DEADBAND_KEYS:
        fact, evidence = facts[key], facts[key]["evidence"]
        lines += [f"  {key}:", f"    value: {float(fact['value'])!r}", "    evidence:",
                  f"      class: {evidence['class']}"]
        for field in ("source", "note"):
            if field in evidence:
                lines += _folded(field, evidence[field])
    return lines + [END_MARK]


def _facts_line(lines):
    """The index of the top-level facts: line; Refused unless facts: is the last top-level key."""
    keys = [(i, line.split(":", 1)[0]) for i, line in enumerate(lines) if line[:1] not in ("", " ", "\t", "#")]
    if not any(key == "facts" for _, key in keys):
        raise Refused("the overlay has no top-level facts: mapping")
    if keys[-1][1] != "facts":
        raise Refused(f"facts: is not the last top-level key of the overlay ({keys[-1][1]!r} comes after it): the "
                      "block can only go at the end of facts:")
    return keys[-1][0]


def with_block(text, lines):
    """The overlay text with the deadband block replaced in place, or appended at the end of facts:."""
    current = text.splitlines()
    facts_at = _facts_line(current)
    begins = [i for i, line in enumerate(current) if line.strip() == BEGIN_MARK.strip()]
    ends = [i for i, line in enumerate(current) if line.strip() == END_MARK.strip()]
    if not begins and not ends:
        kept = "\n".join(current).rstrip("\n").split("\n")
        return "\n".join(kept + lines) + "\n"
    if len(begins) == 1 and len(ends) == 1 and facts_at < begins[0] < ends[0]:
        return "\n".join(current[: begins[0]] + lines + current[ends[0] + 1:]) + "\n"
    raise Refused(f"the deadband block of the overlay is malformed ({len(begins)} begin and {len(ends)} end "
                  "markers, or outside facts:): fix it by hand")


def new_overlay_text(robot_id, kind):
    """A new overlay holding no facts yet, for the block to be appended to."""
    what = {"measured": "Measured overlay (wins over the body file)", "emulated": "Emulated overlay (ASSUMED values)"}
    return (f"# {what[kind]} of {robot_id}, schema {body.SCHEMAS[kind]}: created by scripts/measure_deadband.py.\n"
            f"schema: {body.SCHEMAS[kind]}\nrobot_id: {robot_id}\nfacts:\n")


def _check_classes(robot_id, result, profile, kind):
    classes = sorted({a.evidence for a in result.answers} | {result.evidence})
    if len(classes) > 1:
        raise Refused(f"the result mixes evidence classes ({', '.join(classes)}): nothing is written")
    target = body.file_name(robot_id, kind)
    if result.evidence != kind:
        raise Refused(f"{result.evidence} answers are never written to robots/{target}")
    if OVERLAY_OF_PROFILE.get(profile) != kind:
        raise Refused(f"profile {profile} writes robots/{body.file_name(robot_id, OVERLAY_OF_PROFILE[profile])}, "
                      f"never robots/{target}")


def _guard_check(params, facts):
    floor = facts[DEADBAND_KEYS[2]]
    try:
        car_params.guard_params({**params, "wheel_start_mps": {"value": floor["value"], "evidence": floor["evidence"]}})
    except car_params.CarParamsError as exc:
        raise Refused(f"the cmd guard would refuse this floor: {exc}") from exc


def _validated(robots_dir, robot_id, profile, kind, text, facts, params):
    """Refused unless text, as robots/<id>.<kind>.yaml in a temp copy of robots_dir, validates, reads back the
    facts as given and resolves to them; params (resolved car parameters) also checks the floor with the guard."""
    name = body.file_name(robot_id, kind)
    loader = {"measured": body.load_measured, "emulated": body.load_emulated}[kind]
    with tempfile.TemporaryDirectory(prefix="measure_deadband-") as tmp:
        copy = Path(tmp) / "robots"
        shutil.copytree(robots_dir, copy)
        (copy / name).write_text(text, encoding="utf-8")
        try:
            data = loader(copy, robot_id)
            problems = body.VALIDATORS[kind](data, robot_id)
            if problems:
                raise Refused(f"robots/{name} would not validate: " + "; ".join(problems))
            if {key: data["facts"].get(key) for key in DEADBAND_KEYS} != facts:
                raise Refused(f"robots/{name}: the block does not read back as written")
            resolved = body.resolve(copy, robot_id, profile)
        except body.BodyError as exc:
            raise Refused(f"robots/{name} would not resolve: {exc}") from exc
    shadowed = [key for key in DEADBAND_KEYS if (resolved[key]["value"], resolved[key]["evidence"]) !=
                (facts[key]["value"], facts[key]["evidence"]["class"])]
    if shadowed:
        raise Refused(f"robots/{name}: on profile {profile} another file decides {', '.join(shadowed)}")
    if params is not None:
        _guard_check(params, resolved)


def overlay_update(robots_dir, robot_id, result, profile, kind, params=None):
    """(path, new text) of the overlay the result goes to, validated; nothing is written. Raises Refused.

    kind is the overlay: emulated (laptop) or measured (desktop); the result's answers must all be of that class."""
    _check_classes(robot_id, result, profile, kind)
    path = Path(robots_dir) / body.file_name(robot_id, kind)
    current = path.read_text(encoding="utf-8") if path.exists() else new_overlay_text(robot_id, kind)
    facts = deadband_facts(result)
    text = with_block(current, block_lines(facts))
    _validated(robots_dir, robot_id, profile, kind, text, facts, params)
    return path, text


def write_atomic(path, text):
    """Replace path by text: a temp file next to it, then a rename. The file keeps its mode."""
    path = Path(path)
    mode = path.stat().st_mode & 0o777 if path.exists() else 0o644
    handle, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            stream.write(text)
        os.chmod(tmp, mode)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


# ----------------------------------------------------------------------------------- real seams


def agenticros_server(environ):
    """The built AgenticROS MCP server, as scripts/pins.sh names it."""
    home = environ.get("AGENTICROS_HOME") or str(Path(environ.get("HOME") or Path.home()) / ".hive-agenticros")
    return Path(home) / "synapse" / "packages" / "synapse-claude-code" / "dist" / "index.js"


def real_client(root, params, profile, run_dir, environ):
    """The car's AgenticRos client: it may publish only the cmd guard's two inputs."""
    root = Path(root).resolve()
    robot_id = params["robot_id"]
    config = root / "agenticros" / "configs" / profile / f"{robot_id}.json"
    try:
        spec = ar.server_spec(agenticros_server(environ), config, root, environ)
    except ValueError as exc:
        raise Refused(f"cannot start the AgenticROS server: {exc}") from exc
    Path(run_dir).mkdir(parents=True, exist_ok=True)
    return ar.AgenticRos(robot_id, spec, log_path=Path(run_dir) / f"{robot_id}.agenticros.log",
                         publish_allowlist=ar.publish_allowlist_for(None, None), timeouts=CLIENT_TIMEOUTS)


def open_control(root):
    """The emulator's control channel (emulator truth): the emulated answer source is its only user here."""
    package_root = str(Path(root) / "hive_car_emulator")
    if package_root not in sys.path:
        sys.path.insert(0, package_root)
    from hive_car_emulator.control_client import EmulatorControl

    return EmulatorControl(emu_ctl.control_domain_id(root))


def real_source(evidence, robot_id, root, stdin, write):
    """The answer source of an evidence class: the operator for measured, emulator truth for emulated."""
    if evidence == "measured":
        return OperatorSource(stdin, write)
    return EmulatedSource(open_control(root), robot_id)


# ----------------------------------------------------------------------------------- CLI


def _parser():
    parser = argparse.ArgumentParser(prog="measure_deadband.py", description="Deadband commissioning of one car.")
    parser.add_argument("robot_id")
    parser.add_argument("--dry-run", action="store_true", help="sweep, validate and print the result; write nothing")
    parser.add_argument("--root", default=str(fleet.DEFAULT_ROOT),
                        help="directory holding fleet.*.yaml, robots/, hive_car_stack/config/ (default: the repo)")
    return parser


def _print_line(line):
    print(line, flush=True)


async def _sweep_with(client, source, robot_id, wheel_base, write):
    async with client:
        return await run_sweep(client, source, ar.SeqSource(), robot_id, wheel_base, write)


def _commission(args, root, environ, make_client, make_source, stdin, write, today):
    robot_id = args.robot_id
    profile = fleet.resolve_profile(environ, root / ".env")
    params = car_params.resolve(root, robot_id, profile, fence=False)  # the sweep needs no goal fence
    kind = choose_evidence(profile, params["emulated"])
    check_caps(params["caps"])
    base = params["wheel_base_m"]["value"]
    write(f"DEADBAND {robot_id}: {kind} sweep on profile {profile}, timed moves on {ar.GUARD_TIMED_TOPIC}")
    run_dir = root / "runs" / "deadband" / f"{time.strftime('%Y%m%d-%H%M%S')}-{robot_id}"
    with make_source(kind, robot_id, root, stdin, write) as source:
        if source.evidence != kind:
            raise Refused(f"the answer source gives {source.evidence} answers, the fleet entry needs {kind}")
        client = make_client(root, params, profile, run_dir, environ)
        v_start, w_start, answers = anyio.run(_sweep_with, client, source, robot_id, base, write)
        method = source.method
    result = Commissioning(robot_id=robot_id, evidence=source.evidence, method=method, v_start=v_start,
                           w_start=w_start, wheel_start=wheel_floor(v_start, w_start, base), wheel_base=base,
                           answers=answers, date=today())
    write(f"DEADBAND {robot_id}: v_start {v_start:g} m/s, w_start {w_start:g} rad/s, wheel_start "
          f"{result.wheel_start:g} m/s ({result.evidence})")
    path, text = overlay_update(root / "robots", robot_id, result, profile, kind, params=params)
    for line in block_lines(deadband_facts(result)):
        write(line)
    if args.dry_run:
        write(f"DEADBAND {robot_id}: DRY RUN - valid, nothing written (robots/{path.name} unchanged)")
        return 0
    try:
        write_atomic(path, text)
    except OSError as exc:
        raise Refused(f"cannot write robots/{path.name}: {exc}") from exc
    write(f"DEADBAND {robot_id}: WRITTEN robots/{path.name} ({kind})")
    return 0


def main(argv=None, environ=None, make_client=real_client, make_source=real_source, stdin=None, out=None,
         today=None):
    args = _parser().parse_args(argv)
    write = out or _print_line
    environ = os.environ if environ is None else environ
    try:
        return _commission(args, Path(args.root).resolve(), environ, make_client, make_source, stdin or sys.stdin,
                           write, today or (lambda: datetime.date.today().isoformat()))
    except (Refused, fleet.FleetError, car_params.CarParamsError, body.BodyError, ar.AgenticRosError) as exc:
        write(f"DEADBAND {args.robot_id}: REFUSED - {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
