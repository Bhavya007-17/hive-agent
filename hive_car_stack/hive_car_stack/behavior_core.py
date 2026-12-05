"""Phase B3 behaviours, pure: turn(deg) and drive(m) closed-loop on visual odometry, with a depth bumper.

hive_car_stack.behavior_node feeds a Behavior readings and a monotonic clock and streams what it answers to the cmd
guard's /hive/cmd_vel_nav (the guard's caps and its 0.4 s deadman apply; a zero there ends the stream at once).
Nothing here reads a clock, does I/O or imports ROS.

    start(kind, target, cfg, now, vo, percept, guard_mode, ident) -> Behavior     raises Refused(code, message)
    Behavior.step(now, vo, percept, guard_mode) -> (v, w) to stream | STOP | None (send nothing)
    Behavior.state(now) -> dict                                                   one /hive/behavior/state entry

cfg is hive_agent.calib.behavior.behavior_config(...) of a calibrated body. Signs: a turn target is degrees
counter-clockwise seen from above, a drive target metres forward (negative: back). The robot's own command signs
come from its calibration (response.v_sign / w_sign: what +v / +w did on VO).

Turns are pivots on one wheel (the inner wheel stopped, the outer one forward): the slowest turn the robot makes,
and they creep forward. A turn needs a bumper that sees (a floor fit, a fresh state), except a turn back the way the
robot came (blind_ok, the agent's call: the user, 2026-12-05), but the depth gap never stops it. An escape move
(blind_ok: that turn back, or a reverse away from a wall) always runs open loop, timed at the self-measured rate:
next to the white wall the odometry was lost and jumped, and a closed-loop turn back reported success at -2.98 of
-17.7 deg. Also: the user's call at the real camera car, 2026-12-05 (a small field, a small rover: a car 2 cm from a toy could not
turn away from it).
Closed loop (VO fresh and not lost at the start): cruise at cfg's cruise level (never below the self-measured floor),
stop once the predicted rest reaches the target (predicted_rest: the newest reading + speed x (its age since arrival
+ the self-measured coast - half a frame period); the speed is the self-measured rate of the leg's command after its
motor lag while that lag rises, VO's rate after), wait for rest, then up to behavior.max_corrections corrections at
the floor command; succeeded when the settled VO reading is within the tolerance. drive holds its start heading
(behavior.heading_gain_per_s).
Pulses (behavior.pulse_s, policy): a leg moves for at most pulse_s, then rests; still short of the target, the leg's
next pulse follows (not a correction; `pulses` in the state). The real camera car, driven continuously at its slowest
command, sped up to about 2.6 rad/s and VO lost tracking; its short calibration steps never lost VO.
A leg stops on its prediction only after the guard reported mode nav for it (the guard streams a nav twist from its
next 10 Hz tick; an earlier zero would send nothing). The guard's state missing mid-move: stop, failed guard_absent.
VO lost (a lost reading, or none within vo_stale_periods frame periods) during the move: stop, failed vo_lost.
No usable VO at the start: open loop, a timed move at the self-measured rate (cruise level x its gain, shortened by
the coast), status unverified (nothing measured the result), labelled open_loop.
Depth bumper (any forward drive, both modes; a turn only goes blind, above): the newest perception state's
clearance ahead (corridor or view basis),
less the body's front offset and what the robot moved since that frame, must stay above behavior.margin_m
(policy) + |rate| x the self-measured coast; else stop, status stopped, reason bumper. A state without a usable clearance counts like a late one (the newest usable state stands in within the stale
bound). A missing, failed or stale
state (bumper_stale_periods state periods) is a blind bumper: a forward drive is refused or stopped (bumper_blind).

B4: approach(stop_m, query) drives up to the object the perception node tracks and stops stop_m from it, facing it
(class Approach, start_approach; its step also takes the track of the perception state, track_of).
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

import numpy as np

SCHEMA_STATE = "hive.behavior-state.v1"
TURN, DRIVE = "turn", "drive"
CLOSED, OPEN = "closed_loop", "open_loop"
RUNNING, SUCCEEDED, FAILED, CANCELLED, STOPPED, UNVERIFIED = (
    "running", "succeeded", "failed", "cancelled", "stopped", "unverified")
CRUISE, SETTLE, CORRECT, DONE = "cruise", "settle", "correct", "done"
STOP = "stop"
MAX_TURN_DEG = 360.0  # one full turn per behaviour: a larger target is two behaviours
GUARD_BLOCKING = ("override", "estop")


class Refused(ValueError):
    def __init__(self, code: str, message: str):
        super().__init__(f"{code}: {message}")
        self.code = code


@dataclass(frozen=True)
class Vo:
    stamp: float          # the frame's stamp (camera clock, s)
    recv: float           # local monotonic receive time (s)
    rot: tuple            # 3x3 rotation, rows (optical frame of the odometry's first image)
    pos: tuple            # (x, y, z) m
    lost: bool


@dataclass(frozen=True)
class Percept:
    recv: float                   # local monotonic receive time of the state
    frame_stamp: float | None     # the state's frame stamp (camera clock)
    frame_age_s: float | None     # the frame's age when the state was published
    clear_m: float | None         # clearance ahead from the camera (corridor or view)
    basis: str | None             # corridor | view
    ok: bool
    why: str | None = None


def percept_of(state: dict, recv: float, basis: str) -> Percept:
    """A Percept of one hive.perception-state.v1 document on the bumper's basis (corridor | view)."""
    if not isinstance(state, dict) or state.get("error"):
        return Percept(recv, None, None, None, basis, False, (state or {}).get("error") or "no state")
    floor = state.get("floor") or {}
    if not floor.get("ok"):
        return Percept(recv, state.get("frame_stamp"), state.get("frame_age_s"), None, basis, False,
                       f"no floor fit: {floor.get('why')}")
    free = state.get("free") or {}
    part = free.get("corridor") if basis == "corridor" else free.get("view")
    clear = None if not part else part.get("clear_m")
    if clear is None:
        return Percept(recv, state.get("frame_stamp"), state.get("frame_age_s"), None, basis, False,
                       f"no {basis} clearance in the state")
    return Percept(recv, state.get("frame_stamp"), state.get("frame_age_s"), float(clear), basis, True)


def _up(cfg):
    cam = cfg["self"]["camera"]
    p, r = math.radians(cam["pitch_down_deg"]), math.radians(cam["roll_deg"])
    return np.array([math.cos(p) * math.sin(r), -math.cos(p) * math.cos(r), -math.sin(p)])


def _rotvec(rot):
    cos = max(-1.0, min(1.0, (np.trace(rot) - 1.0) / 2.0))
    angle = math.acos(cos)
    axis = np.array([rot[2, 1] - rot[1, 2], rot[0, 2] - rot[2, 0], rot[1, 0] - rot[0, 1]])
    s = np.linalg.norm(axis)
    if angle < 1e-9 or s < 1e-9:
        return 0.5 * axis
    return axis / s * angle


GUARD_TICK_S = 0.1   # the cmd guard streams a nav twist at its 10 Hz tick: the shortest a command lasts
RATE_PAIRS = 4   # reading pairs in VO's rate (_rate): about 0.27 s at the real car's 15 Hz, 0.8 s at the emulator's 5 Hz


def _settled(values, threshold):
    """No drift over a rest window: the medians of its halves within threshold (one VO spike cannot move a median;
    the real camera car's VO jitters +-1 cm and spikes after a move). 2+ readings (two: their difference; the
    emulated camera's 5 Hz puts two in a 0.4 s window). As hive_agent.calib.analysis."""
    if len(values) < 2:
        return False
    half = len(values) // 2
    return abs(float(np.median(values[:half])) - float(np.median(values[len(values) - half:]))) <= threshold


def _rest_window(hist, rest_s):
    """The readings of the last rest_s and the newest one at or before its start: a window that spans at least rest_s
    whatever the frame interval; None while the history is shorter. B4's laptop gate: a window cut at exactly rest_s
    (0.4 s) holds two frames spanning under 0.75 rest_s when frames come 0.2-0.3 s apart (the emulated 5 Hz camera on
    a loaded laptop came at 4 Hz) and every pulse ended not_at_rest."""
    start = hist[-1][0] - rest_s
    for i in range(len(hist) - 1, -1, -1):
        if hist[i][0] <= start:
            return [hist[j] for j in range(i, len(hist))]
    return None


def _vo_ok(vo, now, stale_s):
    return vo is not None and not vo.lost and now - vo.recv <= stale_s


def _percept_problem(p, now, stale_s):
    if p is None:
        return "no perception state"
    if now - p.recv > stale_s:
        return f"the perception state is {now - p.recv:.2f} s old (> {stale_s:g} s)"
    if not p.ok:
        return p.why or "the perception state is not ok"
    return None


class Behavior:
    """One running behaviour (module doc). Build it with start()."""

    blind_ok = False   # a turn back the way the robot came: no seeing bumper needed (module doc)

    def __init__(self, kind, target, cfg, now, vo, ident, open_loop=False):
        self.kind, self.target, self.cfg, self.ident = kind, float(target), cfg, ident
        pol, slf = cfg["policy"], cfg["self"]
        self.pol, self.slf = pol, slf
        self.up = _up(cfg)
        z = np.array([0.0, 0.0, 1.0])
        fwd = z - (z @ self.up) * self.up
        self.fwd = fwd / np.linalg.norm(fwd)
        resp = slf["response"]
        if kind == TURN:
            self.goal = math.radians(self.target)
            self.axis_sign, self.coast_s = resp["w_sign"], resp["w_coast_s"]
            self.cruise, self.cruise_rate = slf["cruise"]["w_radps"], slf["cruise"]["w_achieved_radps"]
            self.floor, self.floor_rate = slf["floor"]["w_radps"], slf["floor_achieved"]["w_radps"]
            # the user's call at the real camera car (2026-12-04), as for drives: within the larger of
            # behavior.turn_tol_deg and half the smallest turn step (floor rate 1.88 rad/s x (0.20 s coast + one guard
            # tick) = 32 deg there: turns failed tolerance 17-20 deg short); the emulated car's is 2-5 deg
            step = self.floor_rate * (self.coast_s + GUARD_TICK_S)
            self.tol = max(math.radians(pol["behavior.turn_tol_deg"]), step / 2)
            self.tol_basis = "behavior.turn_tol_deg" if self.tol == math.radians(pol["behavior.turn_tol_deg"]) else \
                f"half the smallest step ({self.floor_rate:g} rad/s x ({self.coast_s:g} s coast + {GUARD_TICK_S:g} s))"
        else:
            self.goal = self.target
            self.axis_sign, self.coast_s = resp["v_sign"], resp["v_coast_s"]
            self.cruise, self.cruise_rate = slf["cruise"]["v_mps"], slf["cruise"]["v_achieved_mps"]
            self.floor, self.floor_rate = slf["floor"]["v_mps"], slf["floor_achieved"]["v_mps"]
            # the user's call at the real camera car (2026-12-04): a drive is judged within the larger of
            # behavior.drive_tol_m and half the robot's smallest step (its self-measured floor speed x (its coast + one
            # guard tick): once it moves at all it moves that far; 0.213 m/s x 0.40 s = 8.5 cm there, so a 4-6 cm
            # correction could never be made and drives failed tolerance 4.4 and 6.5 cm short)
            step = self.floor_rate * (self.coast_s + GUARD_TICK_S)
            self.tol = max(pol["behavior.drive_tol_m"], step / 2)
            self.tol_basis = "behavior.drive_tol_m" if self.tol == pol["behavior.drive_tol_m"] else \
                f"half the smallest step ({self.floor_rate:g} m/s x ({self.coast_s:g} s coast + {GUARD_TICK_S:g} s))"
        rate_hz = cfg["camera"]["rate_hz"]
        self.vo_stale_s = pol["behavior.vo_stale_periods"] / rate_hz
        self.bumper_stale_s = pol["behavior.bumper_stale_periods"] / pol["perception.state_hz"]  # its source's rate
        self.t0 = now
        self.mode = CLOSED if _vo_ok(vo, now, self.vo_stale_s) and not open_loop else OPEN
        self.status, self.phase, self.reason = RUNNING, CRUISE, None
        self.corrections = 0
        self.leg_dir = 1 if self.goal > 0 else -1    # the direction of the current leg (cruise or a correction)
        self.leg_phase = CRUISE                       # what a pulse of the leg goes back to after its rest
        self.leg_cmd = self.cruise
        self.leg_rate = self.cruise_rate
        self.settle_since = None
        self.leg_t0 = now
        self.leg_readings = 0
        self.leg_nav_seen = False   # the guard reported mode nav during this leg (it streams our twist)
        self.last_vo_recv = now
        self.tau = slf["motor_time_constant_s"] or 0.0   # unmeasured: stops are predicted on VO's rate alone
        self.stop_sent = 0
        self.end_reason = None
        self.final = None
        self.bumper = {"basis": cfg["bumper"]["basis"], "reference": cfg["bumper"]["reference"], "gap_m": None,
                       "stop_m": None, "blind": None}
        expected = abs(self.goal) / max(self.cruise_rate, 1e-6)
        # a leg moves in pulses of at most behavior.pulse_s (policy), each followed by a rest (module doc); None:
        # one continuous leg
        self.pulse_s = pol.get("behavior.pulse_s")
        pulses = math.ceil(expected / self.pulse_s) if self.pulse_s else 0
        self.pulses = 0
        self.timeout_s = pulses * pol["calibration.settle_max_s"] + pol["behavior.timeout_factor"] * (
            expected + pol["calibration.settle_max_s"]) \
            + pol["behavior.max_corrections"] * pol["calibration.settle_max_s"]
        self.hist = deque(maxlen=400)       # (stamp, progress, heading) of every VO reading of the behaviour
        self.seen = deque(maxlen=400)       # (frame stamp, progress at it, gap ahead) of every depth frame of a drive
        self.last_ok = None                 # the newest usable perception state (a clearance on a floor fit)
        self.progress, self.heading = 0.0, 0.0
        if self.mode == CLOSED:
            self.r_prev = np.array(vo.rot, dtype=float).reshape(3, 3)
            self.r0, self.p0 = self.r_prev.copy(), np.array(vo.pos, dtype=float)
            self.last_vo_stamp, self.last_vo_recv = vo.stamp, vo.recv
            self.hist.append((vo.stamp, 0.0, 0.0))
        else:
            remaining = max(0.0, abs(self.goal) - self.cruise_rate * self.coast_s)
            self.ol_duration = remaining / max(self.cruise_rate, 1e-6)

    # ------------------------------------------------------------------ readings
    def _take(self, vo):
        """Fold a new VO reading into progress and heading; False when it is not new."""
        if vo.stamp <= self.last_vo_stamp:
            return False
        rot = np.array(vo.rot, dtype=float).reshape(3, 3)
        step = float(_rotvec(self.r_prev.T @ rot) @ self.up)
        self.heading += step
        self.r_prev = rot
        if self.kind == TURN:
            self.progress = self.heading
        else:
            self.progress = float((self.r0.T @ (np.array(vo.pos, dtype=float) - self.p0)) @ self.fwd)
        self.last_vo_stamp, self.last_vo_recv = vo.stamp, vo.recv
        self.leg_readings += 1
        self.hist.append((vo.stamp, self.progress, self.heading))
        return True

    def _rate(self):
        """VO's rate (progress / s): the median of the reading-to-reading rates of the newest RATE_PAIRS pairs of
        this leg. B3, the real camera car: its VO jitters about 1 cm at rest; the newest pair alone once read 4 m/s
        on a 0.25 m/s drive, so the predicted rest passed the goal at 0.2 m, both corrections stopped the same way
        and the drive failed short (mission 20261204T221447Z). One jumpy reading cannot move a median."""
        recent = list(self.hist)[-(min(RATE_PAIRS, max(self.leg_readings, 1)) + 1):]
        rates = [(s2 - s1) / (t2 - t1) for (t1, s1, _), (t2, s2, _) in zip(recent, recent[1:]) if t2 > t1]
        return float(np.median(rates)) if rates else 0.0

    def _progress_at(self, stamp):
        """VO progress at a camera stamp (linear between readings); None before the first reading."""
        if stamp is None or not self.hist or stamp < self.hist[0][0]:
            return None
        prev = self.hist[0]
        for item in self.hist:
            if item[0] >= stamp:
                if item[0] == prev[0]:
                    return item[1]
                a = (stamp - prev[0]) / (item[0] - prev[0])
                return prev[1] + a * (item[1] - prev[1])
            prev = item
        return self.hist[-1][1]

    def _rest_value(self):
        """Where the robot rests: the median progress of the readings in the last calibration.rest_s (the newest
        reading alone carries VO's jitter, about 1 cm on the real camera car, into the tolerance check)."""
        last = self.hist[-1][0]
        window = [h[1] for h in self.hist if h[0] >= last - self.pol["calibration.rest_s"]]
        return float(np.median(window)) if window else self.progress

    def _at_rest(self, now):
        rest_s = self.pol["calibration.rest_s"]
        if self.settle_since is None or now - self.settle_since < rest_s or len(self.hist) < 2:
            return False
        window = _rest_window(self.hist, rest_s)
        if window is None:
            return False
        prog = [h[1] for h in window]
        head = [h[2] for h in window]
        lim = math.radians(self.pol["behavior.rest_deg"]) if self.kind == TURN else self.pol["behavior.rest_m"]
        return _settled(prog, lim) and _settled(head, math.radians(self.pol["behavior.rest_deg"]))

    # ------------------------------------------------------------------ outcomes
    def _finish(self, status, reason=None):
        self.status, self.reason, self.phase = status, reason, DONE
        if self.mode == CLOSED and self.final is None:
            self.final = self.progress

    def _stop(self, now, end_reason=None):
        if self.phase not in (SETTLE, DONE):
            self.phase, self.settle_since, self.end_reason = SETTLE, now, end_reason
            self.stop_sent = 0

    def cancel(self, now):
        if self.status == RUNNING:
            self._stop(now, "cancelled")
            self._finish(CANCELLED, "cancelled")

    # ------------------------------------------------------------------ bumper
    def _forward(self):
        """True while the current leg moves the robot forward: a drive leg toward +, and every turn (a pivot on one
        wheel creeps forward)."""
        return self.kind == TURN or self.leg_dir > 0

    def _bumper_check(self, now, percept, rate_abs, open_travel=None):
        """None when the bumper allows going on, else (status reason). A state without a usable clearance (no floor
        fit in that frame) counts like a late one: the newest usable state stands in while it is within
        behavior.bumper_stale_periods (what the robot moved since its frame is taken off as for any state); after that
        the bumper is blind. At the real camera car single frames lost the floor fit in motion (white sheet) and
        stopped every move with 0.37-0.65 m clear."""
        if percept is not None and percept.ok:
            self.last_ok = percept
        elif self.last_ok is not None and _percept_problem(self.last_ok, now, self.bumper_stale_s) is None:
            percept = self.last_ok
        problem = _percept_problem(percept, now, self.bumper_stale_s)
        self.bumper["blind"] = problem
        if problem:
            return None if getattr(self, "blind_ok", False) else "bumper_blind"   # an approach has none
        if open_travel is not None:
            travelled = open_travel(percept)
        elif self.kind == TURN:   # a pivot: no VO metres of its own; what it crept since that frame at its speed
            travelled = rate_abs * ((percept.frame_age_s or 0.0) + (now - percept.recv))
        else:
            then = self._progress_at(percept.frame_stamp)
            age = (percept.frame_age_s or 0.0) + (now - percept.recv)
            travelled = (self.progress - then) if then is not None else rate_abs * age
        front = self.cfg["bumper"]["front_offset_m"] or 0.0
        gap = percept.clear_m - front - max(0.0, travelled)
        if open_travel is None and self.kind != TURN:
            gap = self._remembered_gap(percept, gap, front)
        if self.kind == TURN:   # a turn that sees the floor goes on whatever the gap (module doc, the user 2026-12-05)
            self.bumper.update(gap_m=round(gap, 3), stop_m=None)
            return None
        stop_at = self.cfg["bumper"]["margin_m"] + rate_abs * self.coast_s
        self.bumper.update(gap_m=round(gap, 3), stop_m=round(stop_at, 3))
        return "bumper" if gap < stop_at else None

    def _remembered_gap(self, percept, gap, front):
        """A closed-loop drive's gap, with what the depth no longer sees: each earlier frame's clearance less VO's
        progress since that frame. The real D4xx returns nothing under about 0.18 m, so an obstacle the drive closes
        on drops out of the fresh reading before behavior.margin_m (5 cm) and the next thing behind it would be read.
        The fresh gap always counts; from memory the second-smallest counts (one frame's spike alone stops nothing; an
        approaching obstacle was seen in many frames). A frame from before the start counts from progress 0."""
        if percept.frame_stamp is not None and (not self.seen or percept.frame_stamp > self.seen[-1][0]):
            then = self._progress_at(percept.frame_stamp)
            self.seen.append((percept.frame_stamp, 0.0 if then is None else then, percept.clear_m - front))
        gaps = sorted(g - max(0.0, self.progress - p) for _, p, g in self.seen)
        return min(gap, gaps[1]) if len(gaps) >= 2 else gap

    # ------------------------------------------------------------------ the step
    def _command(self):
        cmd = self.leg_dir * self.axis_sign * self.leg_cmd
        if self.kind == TURN:
            # a pivot on one wheel: v = |w| b / 2 stops the inner wheel (left for w > 0, right for w < 0) and drives
            # the outer one forward at |w| b
            v = abs(cmd) * self.cfg["wheel_base_m"] / 2 * self.cfg["self"]["response"]["v_sign"]
            return (v, cmd)
        caps = self.cfg["caps"]
        yaw_rate = -self.pol["behavior.heading_gain_per_s"] * self.heading   # hold the start heading
        w = self.cfg["self"]["response"]["w_sign"] * yaw_rate
        return (cmd, max(-caps["w_max_radps"], min(caps["w_max_radps"], w)))

    def step(self, now, vo, percept, guard_mode):
        if self.phase == DONE:
            if self.stop_sent < 2:
                self.stop_sent += 1
                return STOP
            return None
        if guard_mode in GUARD_BLOCKING and self.phase != SETTLE:
            self._stop(now, f"guard_{guard_mode}")
            self._finish(FAILED, f"guard_{guard_mode}")
            return STOP
        if guard_mode is None:
            self._stop(now, "guard_absent")
            self._finish(FAILED, "guard_absent")
            return STOP
        if guard_mode == "nav":
            self.leg_nav_seen = True
        if now - self.t0 > self.timeout_s:
            self._stop(now, "timeout")
            self._finish(FAILED, "timeout")
            return STOP
        if self.mode == OPEN:
            return self._step_open(now, percept)
        if not _vo_ok(vo, now, self.vo_stale_s):
            self._stop(now, "vo_lost")
            self._finish(FAILED, "vo_lost")
            return STOP
        self._take(vo)
        if self.phase in (CRUISE, CORRECT):
            return self._step_leg(now, percept)
        return self._step_settle(now)

    def _speed(self, now):
        """|speed| for the stop prediction: the self-measured rate of the leg's command (after the motor lag, when
        one was measured) while the lag is still rising (3 tau) or the leg has fewer than RATE_PAIRS + 1 VO readings;
        after that VO's rate (_rate, a median). B3, the real camera car: no motor lag fits its VO, and with one or
        two pairs of a jittery VO at the start of each pulse the rate read rest jitter (+-0.15 m/s at 15 Hz) and the
        stop prediction fired at once."""
        elapsed = now - self.leg_t0
        if self.leg_readings < RATE_PAIRS + 1 or (self.tau > 0 and elapsed < 3 * self.tau):
            if self.tau > 0:
                return self.leg_rate * (1.0 - math.exp(-elapsed / self.tau))
            return self.leg_rate
        return abs(self._rate())

    def predicted_rest(self, now, speed):
        """Where the robot comes to rest if the stop goes out now: the newest reading, plus what it moved since that
        reading arrived, plus the self-measured coast less half a frame period (the coast was measured from the newest
        reading at a stop of random phase, on average half a period old on arrival)."""
        k = (now - self.last_vo_recv) + self.coast_s - 0.5 / self.cfg["camera"]["rate_hz"]
        return self.progress + self.leg_dir * speed * max(k, 0.0)

    def _step_leg(self, now, percept):
        rate = self._speed(now)
        if self._forward():
            linear = abs(rate) * self.cfg["wheel_base_m"] / 2 if self.kind == TURN else abs(rate)
            hit = self._bumper_check(now, percept, linear)
            if hit:
                self._stop(now, hit)
                if hit == "bumper_blind":
                    self._finish(FAILED, "bumper_blind")
                return STOP
        # a leg stops on its prediction only once the guard has streamed it: the guard sends a nav twist at its next
        # 10 Hz tick, and a zero sent before that tick ends the stream with nothing sent (seen: two corrections of a
        # 4.75 deg overshoot that never moved the robot)
        if self.leg_nav_seen and (self.predicted_rest(now, rate) - self.goal) * self.leg_dir >= 0:
            self._stop(now, None)
            return STOP
        if self.pulse_s and self.leg_nav_seen and now - self.leg_t0 >= self.pulse_s:
            self._stop(now, "pulse")   # the pulse is over: rest, then the next one (_step_settle)
            return STOP
        return self._command()

    def _step_settle(self, now):
        if self.stop_sent < 2:
            self.stop_sent += 1
            return STOP
        if not self._at_rest(now):
            if now - self.settle_since > self.pol["calibration.settle_max_s"]:
                self._finish(FAILED, "not_at_rest")
                return STOP
            return None
        self.final = self._rest_value()
        if self.end_reason == "bumper":
            self._finish(STOPPED, "bumper")
            return None
        err = self.goal - self.final
        if abs(err) <= self.tol:
            self._finish(SUCCEEDED)
            return None
        if self.end_reason == "pulse" and err * self.leg_dir > 0:
            # the leg's next pulse, short of the goal still: not a correction
            self.pulses += 1
            self.phase = self.leg_phase
            self.settle_since, self.end_reason, self.leg_t0, self.leg_readings = None, None, now, 0
            self.leg_nav_seen = False
            return self._command()
        if self.corrections >= self.pol["behavior.max_corrections"]:
            self._finish(FAILED, "tolerance")
            return None
        self.corrections += 1
        self.phase, self.leg_phase, self.leg_dir = CORRECT, CORRECT, (1 if err > 0 else -1)
        self.leg_cmd, self.leg_rate = self.floor, self.floor_rate
        self.settle_since, self.end_reason, self.leg_t0, self.leg_readings = None, None, now, 0
        self.leg_nav_seen = False
        return self._command()

    def _step_open(self, now, percept):
        elapsed = now - self.t0
        if self.phase == CRUISE:
            if self._forward():
                linear = self.cruise_rate * (self.cfg["wheel_base_m"] / 2 if self.kind == TURN else 1.0)
                travelled_now = linear * elapsed

                def open_travel(p):
                    return travelled_now - max(0.0, travelled_now - linear *
                                               ((p.frame_age_s or 0.0) + (now - p.recv)))
                hit = self._bumper_check(now, percept, linear, open_travel)
                if hit:
                    self._stop(now, hit)
                    self._finish(FAILED if hit == "bumper_blind" else STOPPED, hit)
                    return STOP
            if elapsed >= self.ol_duration:
                self._stop(now, None)
                return STOP
            return self._command()
        if self.stop_sent < 2:
            self.stop_sent += 1
            return STOP
        wait = self.pol["calibration.rest_s"] + 3 * self.coast_s
        if now - self.settle_since >= wait:
            self._finish(UNVERIFIED, "open_loop: no odometry measured the result")
        return None

    # ------------------------------------------------------------------ state
    def state(self, now):
        unit = "deg" if self.kind == TURN else "m"

        def show(x):
            if x is None:
                return None
            return round(math.degrees(x), 2) if self.kind == TURN else round(x, 4)
        expected = self.goal if self.mode == OPEN and self.status == UNVERIFIED else None
        return {"id": self.ident, "kind": self.kind, "target": self.target, "unit": unit, "mode": self.mode,
                "status": self.status, "phase": self.phase, "reason": self.reason,
                "achieved": show(self.final) if self.mode == CLOSED and self.phase == DONE else None,
                "progress": show(self.progress) if self.mode == CLOSED else None,
                "expected_open_loop": show(expected), "corrections": self.corrections, "pulses": self.pulses,
                "tolerance": show(self.tol), "tolerance_basis": self.tol_basis,
                "elapsed_s": round(now - self.t0, 3), "bumper": dict(self.bumper),
                "command": {"cruise": self.cruise, "floor": self.floor, "sign": self.axis_sign}}


# ---------------------------------------------------------------------------------------------- B4: approach
APPROACH = "approach"
REDETECT = "redetect"


@dataclass(frozen=True)
class Track:
    """The perception state's track block (hive_agent.perception.core.track_state) as the approach reads it."""

    recv: float                  # local monotonic receive time of the state carrying it
    state: str | None            # tracking | lost | ... (None: no track in the state)
    bearing_deg: float | None    # + left
    range_m: float | None        # |xyz_cam| of the box centre at its inner depth median
    frame_stamp: float | None    # camera clock, as the VO stamps
    track_id: str | None = None


def track_of(state: dict, recv: float) -> Track | None:
    """The Track of one hive.perception-state.v1 document, None when it carries no track."""
    track = (state or {}).get("track") if isinstance(state, dict) else None
    if not isinstance(track, dict):
        return None
    return Track(recv, track.get("state"), track.get("bearing_deg"), track.get("range_m"), track.get("frame_stamp"),
                 track.get("id"))


def _track_problem(track, now, stale_s):
    if track is None:
        return "no track in the perception state"
    if now - track.recv > stale_s:
        return f"the track is {now - track.recv:.2f} s old (> {stale_s:g} s)"
    if track.state != "tracking":
        return f"the track is {track.state}"
    if track.bearing_deg is None:
        return "the track has no bearing"
    return None




class Approach:
    """B4: drive up to a tracked object and stop stop_m from it, facing it (start_approach builds one).

    Steering on the track's bearing (behavior.heading_gain_per_s per rad, within the w cap); a bearing beyond
    approach.turn_first_deg turns first, a pivot on one wheel as Behavior's turns (at least the self-measured turn
    floor; it creeps forward, so the bumper watches it and its memory starts again after it). Under the depth's
    minimum range the track has no range: the stop then rests on the last valid range less VO's progress. Speed from range: the
    self-measured floor at the stop, rising to the cruise level approach.slow_m before it. The stop goes out when the
    range now (the track's range less what VO moved since its frame) less the speed x (the self-measured coast + the
    newest reading's age) reaches stop_m; then rest (VO), then a verdict on a track frame newer than the stop: within
    approach.range_tol_m past stop_m and approach.bearing_tol_deg of centre is succeeded, else a correction (back to
    the approach, at most behavior.max_corrections), else failed tolerance. A lost track (lost, gone or older than
    behavior.bumper_stale_periods state periods): stop, rest, then one detection of the query (redetect_needed: the
    node detects and re-seeds the track, then calls redetected); none: failed target_lost. VO lost: stop, failed
    vo_lost. The depth bumper guards every forward command as in drive (stopped, bumper). In pulses,
    approach.stall_pulses pulses in a row that neither moved the robot behavior.rest_m nor turned it behavior.rest_deg
    (VO, at rest after each) end it: stopped, stalled (something the depth does not see holds it)."""

    def __init__(self, stop_m, query, cfg, now, vo, ident):
        self.kind, self.target, self.query, self.cfg, self.ident = APPROACH, float(stop_m), query, cfg, ident
        pol, slf = cfg["policy"], cfg["self"]
        self.pol, self.slf = pol, slf
        self.up = _up(cfg)
        z = np.array([0.0, 0.0, 1.0])
        fwd = z - (z @ self.up) * self.up
        self.fwd = fwd / np.linalg.norm(fwd)
        resp = slf["response"]
        self.v_sign, self.w_sign, self.coast_s = resp["v_sign"], resp["w_sign"], resp["v_coast_s"]
        self.w_coast_s = resp["w_coast_s"]
        self.v_cruise, self.v_floor = slf["cruise"]["v_mps"], slf["floor"]["v_mps"]
        self.v_rate_cruise = slf["cruise"]["v_achieved_mps"]
        self.w_cruise, self.w_floor = slf["cruise"]["w_radps"], slf["floor"]["w_radps"]
        self.range_tol, self.bearing_tol = pol["approach.range_tol_m"], math.radians(pol["approach.bearing_tol_deg"])
        self.turn_first = math.radians(pol["approach.turn_first_deg"])
        self.slow_m, self.gain = pol["approach.slow_m"], pol["behavior.heading_gain_per_s"]
        rate_hz = cfg["camera"]["rate_hz"]
        self.vo_stale_s = pol["behavior.vo_stale_periods"] / rate_hz
        self.stale_s = pol["behavior.bumper_stale_periods"] / pol["perception.state_hz"]
        self.bumper_stale_s = self.stale_s   # Behavior._bumper_check reads it
        self.last_ok = None                  # and keeps the newest usable perception state here
        self.t0 = now
        self.mode = CLOSED
        self.status, self.phase, self.reason = RUNNING, CRUISE, None
        self.corrections = self.redetects = 0
        self.redetect_needed = False
        self.redetect_pending = False
        self.settle_since = None
        self.stop_sent = 0
        self.end_reason = None
        self.final = None
        self.last_track = None
        self.stop_vo_stamp = None
        self.stall_pulses = pol.get("approach.stall_pulses")
        self.stalled = 0            # pulses in a row that moved and turned the robot under the rest thresholds
        self.pulse_from = None      # (progress, heading) where the current pulse began
        self.bumper = {"basis": cfg["bumper"]["basis"], "reference": cfg["bumper"]["reference"], "gap_m": None,
                       "stop_m": None, "blind": None}
        self.hist = deque(maxlen=600)   # (stamp, forward progress, heading)
        self.r_prev = np.array(vo.rot, dtype=float).reshape(3, 3)
        self.p_prev = np.array(vo.pos, dtype=float)
        self.last_vo_stamp, self.last_vo_recv = vo.stamp, vo.recv
        self.progress, self.heading = 0.0, 0.0
        self.hist.append((vo.stamp, 0.0, 0.0))
        self.leg_readings = 0   # VO readings since the current leg (a pulse, a correction) began: Behavior._rate
        self.max_redetects = pol["behavior.max_corrections"]
        self.reseed_at = None   # when the node re-seeded the track (redetected ok)
        # pulses as Behavior's legs (behavior.pulse_s, policy; None: continuous): at most pulse_s of motion, then a
        # rest, then the approach goes on from a fresh track
        self.pulse_s = pol.get("behavior.pulse_s")
        self.pulse_t0 = None
        self.pulses = 0
        self.timeout_s = None   # set by start_approach from the first range
        self.seen = deque(maxlen=400)   # the bumper's memory (Behavior._remembered_gap), cleared by every pivot
        self.last_range = None  # (range_m, VO progress at its frame): the track's last valid range

    # --- readings (forward progress accumulates along the robot's own forward axis, so turning does not count)
    def _take(self, vo):
        if vo.stamp <= self.last_vo_stamp:
            return False
        rot = np.array(vo.rot, dtype=float).reshape(3, 3)
        pos = np.array(vo.pos, dtype=float)
        self.heading += float(_rotvec(self.r_prev.T @ rot) @ self.up)
        self.progress += float((self.r_prev.T @ (pos - self.p_prev)) @ self.fwd)
        self.r_prev, self.p_prev = rot, pos
        self.last_vo_stamp, self.last_vo_recv = vo.stamp, vo.recv
        self.leg_readings += 1
        self.hist.append((vo.stamp, self.progress, self.heading))
        return True

    _rate = Behavior._rate
    _progress_at = Behavior._progress_at
    _remembered_gap = Behavior._remembered_gap

    def _pulse_stalled(self):
        """True once approach.stall_pulses pulses in a row moved the robot under behavior.rest_m and turned it under
        behavior.rest_deg (this one judged now, at rest)."""
        if not self.stall_pulses or self.pulse_from is None:
            return False
        moved = abs(self.progress - self.pulse_from[0])
        turned = abs(self.heading - self.pulse_from[1])
        still = moved < self.pol["behavior.rest_m"] and turned < math.radians(self.pol["behavior.rest_deg"])
        self.stalled = self.stalled + 1 if still else 0
        return self.stalled >= self.stall_pulses

    def _at_rest(self, now):
        rest_s = self.pol["calibration.rest_s"]
        if self.settle_since is None or now - self.settle_since < rest_s or len(self.hist) < 2:
            return False
        window = _rest_window(self.hist, rest_s)
        if window is None:
            return False
        prog, head = [h[1] for h in window], [h[2] for h in window]
        return _settled(prog, self.pol["behavior.rest_m"]) and \
            _settled(head, math.radians(self.pol["behavior.rest_deg"]))

    def _range_now(self, track):
        then = self._progress_at(track.frame_stamp)
        travelled = (self.progress - then) if then is not None else 0.0
        return track.range_m - max(0.0, travelled)

    def _range_est(self, track):
        """The range now: the track's (less VO's progress since its frame), or, once the depth gives none (the real
        D4xx returns nothing under about 0.18 m), its last valid range less the progress since that frame; None
        before any range."""
        if track.range_m is not None:
            then = self._progress_at(track.frame_stamp)
            self.last_range = (track.range_m, self.progress if then is None else then)
            return self._range_now(track)
        if self.last_range is None:
            return None
        rng, then = self.last_range
        return rng - max(0.0, self.progress - then)

    # --- outcomes
    def _finish(self, status, reason=None):
        self.status, self.reason, self.phase = status, reason, DONE

    def _stop(self, now, end_reason=None, phase=SETTLE):
        if self.phase not in (SETTLE, REDETECT, DONE):
            self.phase, self.settle_since, self.end_reason = phase, now, end_reason
            self.stop_sent = 0
            self.stop_vo_stamp = self.last_vo_stamp

    def cancel(self, now):
        if self.status == RUNNING:
            self._stop(now, "cancelled")
            self._finish(CANCELLED, "cancelled")

    def redetected(self, ok, why, now):
        """The node's redetect answer: ok, the track re-seeded on a detection of the query; else target_lost."""
        self.redetect_pending = False
        if self.status != RUNNING:
            return
        if not ok:
            self._finish(FAILED, f"target_lost: {why}"[:200])
            return
        self.redetects += 1
        self.reseed_at = now
        self.last_range = None
        self.phase, self.settle_since, self.end_reason, self.leg_readings = CRUISE, None, None, 0

    # --- the step
    def _pivot(self, w_mag, bearing):
        """(v, w) of a turn toward bearing as Behavior turns: a pivot on one wheel (the inner wheel stopped), so it
        creeps forward |w| b / 2 and the bumper watches it. The bumper's memory holds what was ahead along one
        heading only: a pivot clears it."""
        self.seen.clear()
        w = self.w_sign * math.copysign(w_mag, bearing)
        return abs(w_mag) * self.cfg["wheel_base_m"] / 2 * self.v_sign, w

    def _forward_cmd(self, track, rng=None):
        """(v, w) toward the track: a pivot beyond turn_first (at least the turn floor, at most the cruise level),
        else forward at the range's speed (rng: _range_est) while steering on the bearing (+ bearing = left)."""
        b = math.radians(track.bearing_deg)
        caps = self.cfg["caps"]
        w = max(-caps["w_max_radps"], min(caps["w_max_radps"], self.gain * b))
        if abs(b) > self.turn_first:
            mag = min(max(abs(w), self.w_floor), max(self.w_cruise, self.w_floor))
            return self._pivot(mag, b)
        gap = (rng if rng is not None else self.target + self.slow_m) - self.target
        frac = max(0.0, min(1.0, gap / self.slow_m)) if self.slow_m > 0 else 1.0
        speed = self.v_floor + (self.v_cruise - self.v_floor) * frac
        return self.v_sign * speed, self.w_sign * w

    def step(self, now, vo, percept, track, guard_mode):
        if self.phase == DONE:
            if self.stop_sent < 2:
                self.stop_sent += 1
                return STOP
            return None
        if guard_mode in GUARD_BLOCKING and self.phase != SETTLE:
            self._stop(now, f"guard_{guard_mode}")
            self._finish(FAILED, f"guard_{guard_mode}")
            return STOP
        if guard_mode is None:
            self._stop(now, "guard_absent")
            self._finish(FAILED, "guard_absent")
            return STOP
        if self.timeout_s is not None and now - self.t0 > self.timeout_s:
            self._stop(now, "timeout")
            self._finish(FAILED, "timeout")
            return STOP
        if not _vo_ok(vo, now, self.vo_stale_s):
            self._stop(now, "vo_lost")
            self._finish(FAILED, "vo_lost")
            return STOP
        self._take(vo)
        if self.phase == CRUISE:
            return self._step_cruise(now, percept, track)
        return self._step_stopped(now, track)

    def _heading_rate(self):
        if len(self.hist) < 2:
            return 0.0
        (t1, _, h1), (t2, _, h2) = self.hist[-2], self.hist[-1]
        return (h2 - h1) / (t2 - t1) if t2 > t1 else 0.0

    def _face(self, now, percept, track):
        """Within stop distance: STOP once the bearing predicted after the turn's coast is within half the bearing
        tolerance (the verdict then has room), else pivot toward it (at least the floor, at most cruise); the pivot
        creeps forward, so the bumper watches it."""
        b = math.radians(track.bearing_deg)
        lag = self.w_coast_s + max(0.0, now - track.recv)
        b_pred = b - self._heading_rate() * lag   # turning left (+ heading) moves the object right (- bearing)
        if abs(b_pred) <= self.bearing_tol / 2 or b_pred * b < 0:
            self._stop(now, None)
            return STOP
        mag = min(max(self.gain * abs(b), self.w_floor), max(self.w_cruise, self.w_floor))
        return self._guarded(now, percept, self._pivot(mag, b))

    def _guarded(self, now, percept, cmd):
        """cmd, or STOP when it moves forward and the bumper says so (as drive), or when its pulse is over."""
        if cmd[0] * self.v_sign > 0:
            hit = Behavior._bumper_check(self, now, percept, abs(self._rate()))
            if hit:
                self._stop(now, hit)
                if hit == "bumper_blind":
                    self._finish(FAILED, "bumper_blind")
                return STOP
        if self.pulse_s:
            if self.pulse_t0 is None:
                self.pulse_t0, self.pulse_from = now, (self.progress, self.heading)
            elif now - self.pulse_t0 >= self.pulse_s:
                self._stop(now, "pulse")   # rest, then the next pulse (_step_stopped)
                return STOP
        return cmd

    def _step_cruise(self, now, percept, track):
        problem = _track_problem(track, now, self.stale_s)
        if problem is not None and self.reseed_at is not None and now - self.reseed_at <= self.stale_s and                 (track is None or track.recv <= self.reseed_at):
            return None   # the re-seeded track is not in a perception state yet: hold (nothing sent)
        if problem is not None:
            if self.redetects >= self.max_redetects:
                self._stop(now, "target_lost")
                self._finish(FAILED, f"target_lost: {problem} after {self.redetects} redetects")
                return STOP
            self._stop(now, f"lost: {problem}", phase=REDETECT)
            return STOP
        self.last_track = track
        rate = abs(self._rate())
        rng = self._range_est(track)
        if rng is not None:
            rest = rng - rate * (self.coast_s + (now - self.last_vo_recv))
            if rest <= self.target:
                return self._face(now, percept, track)
        return self._guarded(now, percept, self._forward_cmd(track, rng))

    def _step_stopped(self, now, track):
        if self.stop_sent < 2:
            self.stop_sent += 1
            return STOP
        if not self._at_rest(now):
            if now - self.settle_since > self.pol["calibration.settle_max_s"]:
                self._finish(FAILED, "not_at_rest")
                return STOP
            return None
        if self.phase == REDETECT:
            if not self.redetect_pending:
                self.redetect_needed, self.redetect_pending = True, True
            return None
        if self.end_reason == "bumper":
            self._finish(STOPPED, "bumper")
            return None
        if self.end_reason == "pulse":   # the pulse is over and the robot rests: the next one (not a correction)
            if self._pulse_stalled():
                self._finish(STOPPED, "stalled")
                return None
            self.pulses += 1
            self.phase, self.settle_since, self.end_reason, self.pulse_t0 = CRUISE, None, None, None
            self.leg_readings = 0
            return None
        # the verdict reads a track frame newer than the stop
        if _track_problem(track, now, self.stale_s) is not None or track.frame_stamp is None or \
                self.stop_vo_stamp is None or track.frame_stamp <= self.stop_vo_stamp:
            if now - self.settle_since > self.pol["calibration.settle_max_s"]:
                if self.redetects >= self.max_redetects:
                    self._finish(FAILED, "target_lost: no fresh track after the stop")
                    return None
                self.phase, self.settle_since = REDETECT, now
                self.redetect_needed, self.redetect_pending = True, True
            return None
        self.last_track = track
        self.final = {"range_m": track.range_m, "bearing_deg": track.bearing_deg}
        in_range = track.range_m is not None and track.range_m <= self.target + self.range_tol
        centred = abs(math.radians(track.bearing_deg)) <= self.bearing_tol
        if in_range and centred:
            self._finish(SUCCEEDED)
            return None
        if self.corrections >= self.pol["behavior.max_corrections"]:
            self._finish(FAILED, f"tolerance: range {track.range_m} m, bearing {track.bearing_deg} deg")
            return None
        self.corrections += 1
        self.phase, self.settle_since, self.end_reason, self.leg_readings = CRUISE, None, None, 0
        return None

    def take_redetect(self):
        """True once per redetect the node must run now (it then calls redetected)."""
        if self.redetect_needed:
            self.redetect_needed = False
            return True
        return False

    def state(self, now):
        t = self.last_track
        return {"id": self.ident, "kind": APPROACH, "target": self.target, "unit": "m", "query": self.query,
                "mode": self.mode, "status": self.status, "phase": self.phase, "reason": self.reason,
                "achieved": None if self.final is None else self.final.get("range_m"),
                "range_m": None if t is None else t.range_m, "bearing_deg": None if t is None else t.bearing_deg,
                "progress": round(self.progress, 4), "corrections": self.corrections, "redetects": self.redetects,
                "elapsed_s": round(now - self.t0, 3), "bumper": dict(self.bumper),
                "command": {"cruise": self.v_cruise, "floor": self.v_floor, "sign": self.v_sign}}


def start_approach(stop_m, query, cfg, now, vo, percept, track, guard_mode, ident) -> Approach:
    """A new Approach, or Refused: bad_target (stop_m not a number above the bumper's stop, no query),
    calibration_due, guard_<mode>, vo_lost (no fresh odometry: an approach is closed loop only), no_track (no
    tracking track in a fresh perception state), bumper_blind."""
    if not isinstance(stop_m, (int, float)) or isinstance(stop_m, bool) or not math.isfinite(stop_m) or stop_m <= 0:
        raise Refused("bad_target", f"stop_m must be a positive finite number, got {stop_m!r}")
    if not isinstance(query, str) or not query.strip():
        raise Refused("bad_target", f"approach needs the track's query (text), got {query!r}")
    if not cfg.get("calibrated"):
        raise Refused("calibration_due", cfg.get("due") or "no calibration")
    pol, slf = cfg["policy"], cfg["self"]
    bumper_stop = cfg["bumper"]["margin_m"] + slf["cruise"]["v_achieved_mps"] * slf["response"]["v_coast_s"]
    if stop_m < bumper_stop:
        raise Refused("bad_target", f"stop_m {stop_m:g} is inside the depth bumper's stop {bumper_stop:.3f} m "
                                    "(behavior.margin_m, policy, + the self-measured coast)")
    if guard_mode is None:
        raise Refused("guard_absent", "no /hive/guard_state: the cmd guard is not running")
    if guard_mode in GUARD_BLOCKING:
        raise Refused(f"guard_{guard_mode}", f"the cmd guard is in {guard_mode}")
    vo_stale = pol["behavior.vo_stale_periods"] / cfg["camera"]["rate_hz"]
    if not _vo_ok(vo, now, vo_stale):
        raise Refused("vo_lost", "no fresh visual odometry: an approach runs closed loop only")
    stale = pol["behavior.bumper_stale_periods"] / pol["perception.state_hz"]
    problem = _track_problem(track, now, stale)
    if problem:
        raise Refused("no_track", f"start a track on the detection first: {problem}")
    problem = _percept_problem(percept, now, stale)
    if problem:
        raise Refused("bumper_blind", f"an approach needs the depth bumper: {problem}")
    a = Approach(stop_m, query.strip(), cfg, now, vo, ident)
    rng = track.range_m if track.range_m is not None else stop_m + 1.0
    expected = max(rng - stop_m, 0.0) / max(a.v_rate_cruise, 1e-6) + math.pi / max(
        slf["cruise"]["w_achieved_radps"], 1e-6)
    pulses = math.ceil(expected / a.pulse_s) if a.pulse_s else 0   # each pulse rests up to settle_max_s
    a.timeout_s = pol["behavior.timeout_factor"] * (expected + pol["calibration.settle_max_s"]) \
        + (pol["behavior.max_corrections"] * 2 + 2 + pulses) * pol["calibration.settle_max_s"]
    a.last_track = track
    return a


def start(kind, target, cfg, now, vo, percept, guard_mode, ident, blind_ok=False) -> Behavior:
    """A new Behavior, or Refused(code, message): bad_target, calibration_due, guard_<mode>, bumper_blind.
    blind_ok: an escape move (a turn back the way the robot came, a reverse away from a wall): no seeing bumper,
    open loop (module doc); never a forward drive."""
    if kind not in (TURN, DRIVE):
        raise Refused("bad_target", f"kind must be {TURN!r} or {DRIVE!r}, got {kind!r}")
    if blind_ok is not False and (blind_ok is not True or (kind == DRIVE and not target < 0)):
        raise Refused("bad_target", f"blind_ok is true for a turn or a reverse only, got {blind_ok!r} for {kind!r} "
                                    f"{target!r}")
    if not isinstance(target, (int, float)) or isinstance(target, bool) or not math.isfinite(target) or target == 0:
        raise Refused("bad_target", f"the target must be a nonzero finite number, got {target!r}")
    limit = MAX_TURN_DEG if kind == TURN else cfg["policy"]["mission.radius_m"]
    if abs(target) > limit:
        raise Refused("bad_target", f"|{target}| is beyond {limit:g} ({'one turn' if kind == TURN else 'mission.radius_m, policy'})")
    if not cfg.get("calibrated"):
        raise Refused("calibration_due", cfg.get("due") or "no calibration")
    if guard_mode is None:
        raise Refused("guard_absent", "no /hive/guard_state: the cmd guard is not running")
    if guard_mode in GUARD_BLOCKING:
        raise Refused(f"guard_{guard_mode}", f"the cmd guard is in {guard_mode}")
    behavior = Behavior(kind, target, cfg, now, vo, ident, open_loop=blind_ok)
    behavior.blind_ok = blind_ok
    if behavior._forward() and not blind_ok:
        problem = _percept_problem(percept, now, behavior.bumper_stale_s)
        if problem:
            raise Refused("bumper_blind", f"a forward drive needs the depth bumper: {problem}")
    return behavior
