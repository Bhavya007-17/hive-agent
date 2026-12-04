"""B3: hive_car_stack.behavior_core against a simulated robot (first-order lag, VO readings late and 5 Hz)."""
import math

import numpy as np
import pytest

from hive_car_stack import behavior_core as core

PITCH = 12.0
UP = np.array([0.0, -math.cos(math.radians(PITCH)), -math.sin(math.radians(PITCH))])
FWD = np.cross(np.cross(UP, [0, 0, 1.0]), UP)
FWD = FWD / np.linalg.norm(FWD)


def cfg(**over):
    c = {"calibrated": True, "due": None, "caps": {"v_max_mps": 0.3, "w_max_radps": 2.0}, "wheel_base_m": 0.2032,
         "camera": {"rate_hz": 5.0},
         "bumper": {"margin_m": 0.15, "basis": "corridor", "front_offset_m": 0.03, "reference": "body_front"},
         "policy": {"behavior.state_hz": 10, "behavior.control_hz": 20, "behavior.turn_tol_deg": 4.0,
                    "behavior.drive_tol_m": 0.03, "behavior.heading_gain_per_s": 1.5,
                    "behavior.vo_stale_periods": 5, "behavior.bumper_stale_periods": 3,
                    "behavior.max_corrections": 2, "behavior.timeout_factor": 3.0, "behavior.rest_m": 0.005,
                    "behavior.rest_deg": 0.5, "calibration.rest_s": 0.4, "calibration.settle_max_s": 3.0,
                    "perception.state_hz": 5, "mission.radius_m": 4.0},
         "self": {"floor": {"v_mps": 0.13, "w_radps": 1.2, "wheel_mps": 0.13},
                  "response": {"v_sign": 1, "w_sign": 1, "v_coast_s": 0.40, "w_coast_s": 0.40},
                  "cruise": {"v_mps": 0.186, "w_radps": 1.464, "v_achieved_mps": 0.12, "w_achieved_radps": 0.7},
                  "floor_achieved": {"v_mps": 0.08, "w_radps": 0.55},
                  "camera": {"pitch_down_deg": PITCH, "roll_deg": 0.0}, "motor_time_constant_s": 0.15}}
    for k, v in over.items():
        c[k] = v
    return c


def rot_about(axis, a):
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + math.sin(a) * k + (1 - math.cos(a)) * (k @ k)


class Robot:
    """Achieved speed follows gain x command (0 below the floor) with a first-order lag; VO sees the pose late."""

    def __init__(self, gain_v=0.65, gain_w=0.48, tau=0.15, v_floor=0.13, w_floor=1.2, latency=0.06, w_sign=1,
                 wall_m=None):
        self.yaw = self.dist = self.v = self.w = 0.0
        self.cmd = (0.0, 0.0)
        self.gain_v, self.gain_w, self.tau, self.vf, self.wf = gain_v, gain_w, tau, v_floor, w_floor
        self.latency, self.w_sign, self.wall_m = latency, w_sign, wall_m
        self.hist = []
        self.vo_on, self.vo_lost_at = True, None
        self.guard_tick, self.out, self.next_tick = None, (0.0, 0.0), 0.0   # guard_tick (s): the guard's nav tick

    def guard(self, t):
        """The cmd guard's nav input: a twist goes out at the next tick, a zero at once (20 ms watch, taken as 0)."""
        if self.guard_tick is None:
            return "nav" if self.cmd != (0.0, 0.0) else "idle"
        if self.cmd == (0.0, 0.0):
            self.out = (0.0, 0.0)
        elif t >= self.next_tick:
            self.out = self.cmd
        if t >= self.next_tick:
            self.next_tick += self.guard_tick
        return "nav" if self.out != (0.0, 0.0) else "idle"

    def step(self, t, dt):
        cv, cw = self.cmd if self.guard_tick is None else self.out
        tv = self.gain_v * cv if abs(cv) >= self.vf else 0.0
        tw = self.w_sign * self.gain_w * cw if abs(cw) >= self.wf else 0.0
        a = 1 - math.exp(-dt / self.tau)
        self.v += (tv - self.v) * a
        self.w += (tw - self.w) * a
        self.yaw += self.w * dt
        self.dist += self.v * dt
        if self.wall_m is not None and self.dist > self.wall_m:
            self.dist, self.v = self.wall_m, 0.0
        self.hist.append((t, self.yaw, self.dist))

    def reading(self, t, frame_t):
        """The VO reading of the frame taken at frame_t, received at frame_t + latency."""
        state = min(self.hist, key=lambda h: abs(h[0] - frame_t))
        lost = self.vo_lost_at is not None and frame_t >= self.vo_lost_at
        rot = rot_about(UP, state[1])
        return core.Vo(frame_t, frame_t + self.latency, tuple(rot.ravel()), tuple(state[2] * FWD), lost)


def run(kind, target, robot, c=None, percept_fn=None, until=25.0, start_t=1.0):
    c = c or cfg()
    if percept_fn is None:
        percept_fn = clear_ahead(5.0)   # B3: turns are pivots and creep forward: the bumper watches them too
    dt, t = 0.01, 0.0
    robot.hist.append((0.0, 0.0, 0.0))
    vo = None
    beh = None
    next_frame, next_ctrl = 0.0, 0.0
    pending = []
    outs = []
    while t < until:
        robot.step(t, dt)
        if t >= next_frame and robot.vo_on:
            pending.append(next_frame)
            next_frame += 1 / c["camera"]["rate_hz"]
        for f in [f for f in pending if f + robot.latency <= t]:
            vo = robot.reading(t, f)
            pending.remove(f)
        percept = percept_fn(t, robot) if percept_fn else None
        if t >= next_ctrl:
            next_ctrl += 1 / c["policy"]["behavior.control_hz"]
            if beh is None and t >= start_t:
                beh = core.start(kind, target, c, t, vo, percept, "idle", "b1")
            elif beh is not None:
                out = beh.step(t, vo, percept, robot.guard(t))
                if out == core.STOP:
                    robot.cmd = (0.0, 0.0)
                elif out is not None:
                    robot.cmd = out
                outs.append(out)
                if beh.phase == core.DONE and beh.stop_sent >= 2:
                    break
        t += dt
    return beh, robot


def clear_ahead(wall_m):
    def fn(t, robot):
        clear = wall_m - robot.dist + 0.03      # from the camera (front offset 0.03)
        frame = max(0.0, t - 0.1)
        return core.Percept(t, frame, 0.1, clear, "corridor", True)
    return fn


# ----------------------------------------------------------------------------------- refusals first


def test_start_refuses_bad_targets_due_calibration_guard_and_a_blind_bumper():
    vo = core.Vo(1.0, 1.0, tuple(np.eye(3).ravel()), (0, 0, 0), False)
    with pytest.raises(core.Refused, match="bad_target"):
        core.start("turn", 0, cfg(), 1.0, vo, None, "idle", "b")
    with pytest.raises(core.Refused, match="bad_target"):
        core.start("turn", 400, cfg(), 1.0, vo, None, "idle", "b")
    with pytest.raises(core.Refused, match="bad_target"):
        core.start("drive", 5.0, cfg(), 1.0, vo, None, "idle", "b")
    with pytest.raises(core.Refused, match="calibration_due"):
        core.start("turn", 90, cfg(calibrated=False, due="no calibration"), 1.0, vo, None, "idle", "b")
    with pytest.raises(core.Refused, match="guard_absent"):
        core.start("turn", 90, cfg(), 1.0, vo, None, None, "b")
    with pytest.raises(core.Refused, match="guard_override"):
        core.start("turn", 90, cfg(), 1.0, vo, None, "override", "b")
    with pytest.raises(core.Refused, match="bumper_blind"):
        core.start("drive", 0.5, cfg(), 1.0, vo, None, "idle", "b")
    stale = core.Percept(0.0, 0.0, 0.1, 2.0, "corridor", True)       # 1 s old > 3 / 5 Hz
    with pytest.raises(core.Refused, match="bumper_blind"):
        core.start("drive", 0.5, cfg(), 1.0, vo, stale, "idle", "b")
    # backing up needs no bumper; a turn needs it (a pivot on one wheel creeps forward)
    assert core.start("drive", -0.3, cfg(), 1.0, vo, None, "idle", "b").mode == core.CLOSED
    with pytest.raises(core.Refused, match="bumper_blind"):
        core.start("turn", 90, cfg(), 1.0, vo, None, "idle", "b")
    assert core.start("turn", 90, cfg(), 1.0, vo, CLEAR(1.0), "idle", "b").mode == core.CLOSED


def CLEAR(now):
    return core.Percept(now, now - 0.1, 0.1, 3.0, "corridor", True)


def test_a_turn_is_a_pivot_on_one_wheel():
    vo = core.Vo(1.0, 1.0, tuple(np.eye(3).ravel()), (0, 0, 0), False)
    for target, inner in ((90, "left"), (-90, "right")):
        b = core.start("turn", target, cfg(), 1.0, vo, CLEAR(1.0), "idle", "b")
        v, w = b._command()
        left, right = v - w * 0.2032 / 2, v + w * 0.2032 / 2
        assert v > 0 and (left if inner == "left" else right) == pytest.approx(0.0)
        assert (right if inner == "left" else left) > 0


def test_no_vo_at_the_start_is_open_loop_and_labelled():
    b = core.start("turn", 90, cfg(), 1.0, None, CLEAR(1.0), "idle", "b")
    assert b.mode == core.OPEN


# ----------------------------------------------------------------------------------- closed loop


@pytest.mark.parametrize("target", [90.0, -90.0, 45.0, 180.0])
def test_turn_ends_within_tolerance(target):
    beh, robot = run("turn", target, Robot())
    assert beh.status == core.SUCCEEDED, beh.state(0)
    assert abs(math.degrees(robot.yaw) - target) <= 4.0
    assert abs(beh.state(0)["achieved"] - math.degrees(robot.yaw)) < 1.0   # VO saw what the robot did


def test_turn_follows_the_measured_sign():
    c = cfg()
    c["self"]["response"]["w_sign"] = -1                # +w turns this robot clockwise
    beh, robot = run("turn", 90.0, Robot(w_sign=-1), c)
    assert beh.status == core.SUCCEEDED and math.degrees(robot.yaw) == pytest.approx(90, abs=4)


def test_drive_ends_within_tolerance_and_never_below_the_floor():
    beh, robot = run("drive", 0.5, Robot(), percept_fn=clear_ahead(3.0))
    assert beh.status == core.SUCCEEDED
    assert robot.dist == pytest.approx(0.5, abs=0.03)
    assert beh.cruise >= cfg()["self"]["floor"]["v_mps"]


def test_bumper_stops_a_drive_at_the_margin():
    wall = 0.8
    beh, robot = run("drive", 2.0, Robot(), percept_fn=clear_ahead(wall))
    assert beh.status == core.STOPPED and beh.reason == "bumper"
    gap = wall - robot.dist
    assert 0.12 <= gap <= 0.26, gap                     # margin 0.15 m (policy), body front


def test_bumper_remembers_an_obstacle_the_depth_no_longer_sees():
    """B3, the real D4xx: nothing under about 0.18 m. The obstacle drops out of the fresh reading (the wall behind it,
    2 m, is read instead) and the drive still stops at the margin on what it saw, less VO's progress since."""
    box, min_range = 0.8, 0.18

    def fn(t, robot):
        clear = box - robot.dist + 0.03
        if clear < min_range:
            clear = 2.0                          # the box is under the depth's minimum range: the wall behind it
        return core.Percept(t, max(0.0, t - 0.1), 0.1, clear, "corridor", True)
    c = cfg()
    c["bumper"] = {**c["bumper"], "margin_m": 0.05}
    beh, robot = run("drive", 2.0, Robot(), c=c, percept_fn=fn)
    assert beh.status == core.STOPPED and beh.reason == "bumper"
    gap = box - robot.dist
    assert 0.0 < gap <= 0.15, gap                        # stopped short of the box, not driven into it


def test_one_spike_in_memory_stops_nothing():
    """One frame reads 0.35 m (above the stop, so the fresh reading goes on), never again: remembered alone it would
    stop the drive 0.25 m later; it needs a second frame."""
    def fn(t, robot):
        frame = max(0.0, t - 0.1)
        clear = 0.35 if abs(frame - 1.5) < 0.02 else 3.0
        return core.Percept(t, frame, 0.1, clear, "corridor", True)
    c = cfg()
    c["bumper"] = {**c["bumper"], "margin_m": 0.05}
    beh, _ = run("drive", 0.5, Robot(), c=c, percept_fn=fn)
    assert beh.status == core.SUCCEEDED, (beh.status, beh.reason, beh.bumper)


@pytest.mark.parametrize("kind,target", [("turn", 90.0), ("turn", -90.0), ("drive", 0.5)])
def test_a_pulsed_behaviour_moves_in_short_pulses_and_ends_within_tolerance(kind, target):
    """B3, the real camera car: legs of at most behavior.pulse_s, a rest after each (VO kept; no whip to full speed)."""
    c = cfg()
    c["policy"] = {**c["policy"], "behavior.pulse_s": 0.3}
    beh, robot = run(kind, target, Robot(), c=c, until=60.0)
    assert beh.status == core.SUCCEEDED, (beh.status, beh.reason)
    assert beh.pulses >= 2 and beh.corrections <= 1
    st = beh.state(robot.t if hasattr(robot, "t") else 0.0)
    assert st["pulses"] == beh.pulses


@pytest.mark.parametrize("rate_hz", [5.0, 4.0, 3.5])
@pytest.mark.parametrize("kind,target", [("turn", 45.0), ("turn", -90.0), ("drive", 0.3)])
def test_a_pulsed_behaviour_comes_to_rest_whatever_the_frame_interval(kind, target, rate_hz):
    """B4's laptop gate: the emulated 5 Hz camera came every 0.2-0.3 s on a loaded laptop. A rest window cut at
    exactly rest_s (0.4 s) then held two frames spanning under 0.75 rest_s and every pulse ended not_at_rest."""
    c = cfg()
    c["camera"] = {**c["camera"], "rate_hz": rate_hz}
    c["policy"] = {**c["policy"], "behavior.pulse_s": 0.3}
    beh, _ = run(kind, target, Robot(), c=c, until=90.0)
    assert beh.status == core.SUCCEEDED, (beh.status, beh.reason)
    assert beh.pulses >= 1


def test_a_rest_window_spans_rest_s_from_the_reading_before_it():
    hist = [(t / 4, 0.0, 0.0) for t in range(8)]               # 4 Hz: 0.25 s apart
    assert [h[0] for h in core._rest_window(hist, 0.4)] == [1.25, 1.5, 1.75]
    assert [h[0] for h in core._rest_window(hist, 0.5)] == [1.25, 1.5, 1.75]   # one exactly rest_s back
    assert core._rest_window(hist[:2], 0.4) is None              # shorter than rest_s: no window yet
    drift = [(0.0, 0.0, 0.0), (0.25, 0.0, 0.0), (0.5, 0.004, 0.0), (0.75, 0.008, 0.0)]
    window = core._rest_window(drift, 0.4)
    assert not core._settled([h[1] for h in window], 0.005)      # 8 mm over the window: still moving


def test_single_frames_without_a_floor_fit_do_not_blind_the_bumper():
    """B3, the real camera car on a white sheet: every third state lost its floor fit in motion. The newest usable
    state stands in within behavior.bumper_stale_periods, so the drive goes on; a lasting loss still stops it."""
    def flicker(t, robot):
        frame = max(0.0, t - 0.1)
        if int(round(t * 5)) % 3 == 0:
            return core.Percept(t, frame, 0.1, None, "corridor", False, "no floor fit: one frame")
        return core.Percept(t, frame, 0.1, 3.0, "corridor", True)
    beh, _ = run("drive", 0.5, Robot(), percept_fn=flicker)
    assert beh.status == core.SUCCEEDED, (beh.status, beh.reason, beh.bumper)

    def lost_for_good(t, robot):
        frame = max(0.0, t - 0.1)
        if t > 1.5:
            return core.Percept(t, frame, 0.1, None, "corridor", False, "no floor fit")
        return core.Percept(t, frame, 0.1, 3.0, "corridor", True)
    beh, _ = run("drive", 2.0, Robot(), percept_fn=lost_for_good)
    assert beh.status == core.FAILED and beh.reason == "bumper_blind"


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_jittery_vo_does_not_stop_a_drive_short(seed):
    """B3, the real camera car: VO jitters about 1 cm on every reading (10 mm at rest in its calibration); the newest
    pair alone read 4 m/s on a 0.25 m/s drive, so every leg's predicted rest passed the goal early and the drive
    failed short at 0.2 m (mission 20261204T221447Z). The rate is now a median of recent pairs."""
    rng = np.random.default_rng(seed)
    c = cfg()
    c["camera"] = {**c["camera"], "rate_hz": 15.0}
    # the real car's calibration: no motor lag fitted (the stop prediction reads VO's rate from the first reading),
    # coast 0.30 s, pulses of 0.3 s
    c["self"] = {**c["self"], "motor_time_constant_s": None,
                 "response": {**c["self"]["response"], "v_coast_s": 0.30}}
    c["policy"] = {**c["policy"], "behavior.pulse_s": 0.3}

    class Jittery(Robot):
        def reading(self, t, frame_t):
            v = super().reading(t, frame_t)
            return core.Vo(v.stamp, v.recv, v.rot, tuple(np.array(v.pos) + rng.normal(0.0, 0.01) * FWD), v.lost)
    beh, robot = run("drive", 0.5, Jittery(), c=c, until=40.0)
    assert beh.status == core.SUCCEEDED, (beh.status, beh.reason, beh.final, beh.corrections)


def test_a_drive_is_judged_within_half_its_smallest_step_when_that_is_larger():
    """The user's call at the real camera car: its floor speed 0.213 m/s and coast 0.30 s make its smallest move
    0.213 x (0.30 + 0.1) = 8.5 cm, so the drive's tolerance is half that, 4.3 cm (the 3 cm policy otherwise); turns
    get the same rule (behavior.turn_tol_deg when the half step is smaller)."""
    c = cfg()
    c["self"] = {**c["self"], "floor_achieved": {**c["self"]["floor_achieved"], "v_mps": 0.213},
                 "response": {**c["self"]["response"], "v_coast_s": 0.30}}
    vo = core.Vo(1.0, 1.0, tuple(np.eye(3).ravel()), (0.0, 0.0, 0.0), False)
    p = core.Percept(1.0, 0.9, 0.1, 3.0, "corridor", True)
    beh = core.start("drive", 0.5, c, 1.0, vo, p, "idle", "b1")
    assert beh.tol == pytest.approx(0.213 * 0.40 / 2) and "smallest step" in beh.state(1.0)["tolerance_basis"]
    assert core.start("drive", 0.5, cfg(), 1.0, vo, p, "idle", "b2").tol == 0.03       # the emulator's: the policy
    slow = cfg()
    slow["self"] = {**slow["self"], "floor_achieved": {**slow["self"]["floor_achieved"], "w_radps": 0.16}}
    turn = core.start("turn", 90.0, slow, 1.0, vo, p, "idle", "b3")   # the emulated car's: 0.16 x 0.5 / 2 < 4 deg
    assert turn.tol == pytest.approx(math.radians(4.0)) and turn.state(1.0)["tolerance_basis"] == "behavior.turn_tol_deg"
    fast = cfg()
    fast["self"] = {**fast["self"], "floor_achieved": {**fast["self"]["floor_achieved"], "w_radps": 1.878},
                    "response": {**fast["self"]["response"], "w_coast_s": 0.1991}}
    real = core.start("turn", 90.0, fast, 1.0, vo, p, "idle", "b4")   # the real car's: 16 deg
    assert real.tol == pytest.approx(1.878 * 0.2991 / 2) and "smallest step" in real.state(1.0)["tolerance_basis"]


def test_bumper_going_blind_stops_a_drive():
    def blind_after(t, robot):
        if t > 2.0:
            return core.Percept(t, t - 0.1, 0.1, None, "corridor", False, "no floor fit")
        return clear_ahead(3.0)(t, robot)
    beh, robot = run("drive", 1.0, Robot(), percept_fn=blind_after)
    assert beh.status == core.FAILED and beh.reason == "bumper_blind"
    assert robot.cmd == (0.0, 0.0)


def test_vo_lost_mid_move_stops_and_reports():
    robot = Robot()
    robot.vo_lost_at = 2.0
    beh, robot = run("turn", 180.0, robot)
    assert beh.status == core.FAILED and beh.reason == "vo_lost"
    assert robot.cmd == (0.0, 0.0)


def test_vo_going_silent_counts_as_lost():
    robot = Robot()
    beh = None

    def silence(t, r):
        if t > 2.0:
            r.vo_on = False
        return clear_ahead(5.0)(t, r)
    beh, robot = run("turn", 180.0, robot, percept_fn=silence)
    assert beh.status == core.FAILED and beh.reason == "vo_lost"


def test_open_loop_turn_is_unverified():
    robot = Robot()
    robot.vo_on = False
    beh, robot = run("turn", 90.0, robot)
    assert beh.mode == core.OPEN and beh.status == core.UNVERIFIED
    assert beh.state(0)["achieved"] is None and beh.state(0)["expected_open_loop"] == 90.0


def test_guard_override_fails_the_behaviour():
    vo = core.Vo(1.0, 1.0, tuple(np.eye(3).ravel()), (0, 0, 0), False)
    b = core.start("turn", 90, cfg(), 1.0, vo, CLEAR(1.0), "idle", "b")
    assert b.step(1.05, vo, CLEAR(1.05), "override") == core.STOP
    assert b.status == core.FAILED and b.reason == "guard_override"


def test_cancel():
    vo = core.Vo(1.0, 1.0, tuple(np.eye(3).ravel()), (0, 0, 0), False)
    b = core.start("turn", 90, cfg(), 1.0, vo, CLEAR(1.0), "idle", "b")
    b.cancel(1.1)
    assert b.status == core.CANCELLED and b.step(1.15, vo, CLEAR(1.15), "nav") == core.STOP


def test_percept_of_a_perception_state():
    state = {"floor": {"ok": True}, "free": {"corridor": {"clear_m": 1.2}, "view": {"clear_m": 0.9}},
             "frame_stamp": 5.0, "frame_age_s": 0.1}
    assert core.percept_of(state, 6.0, "corridor").clear_m == 1.2
    assert core.percept_of(state, 6.0, "view").clear_m == 0.9
    assert not core.percept_of({"error": "x"}, 6.0, "view").ok
    assert not core.percept_of({"floor": {"ok": False, "why": "w"}}, 6.0, "view").ok
    assert not core.percept_of({"floor": {"ok": True}, "free": {"corridor": None}}, 6.0, "corridor").ok



def test_a_leg_does_not_stop_before_the_guard_streamed_it():
    """B3: the guard sends a nav twist only at its next 10 Hz tick; a zero sent before then ends the stream with nothing
    sent (seen on the emulator: two corrections of a 4.75 deg overshoot never moved the robot). A leg whose prediction
    already says stop keeps commanding until the guard reports nav, then stops."""
    vo = core.Vo(1.0, 1.0, tuple(np.eye(3).ravel()), (0, 0, 0), False)
    b = core.start("turn", 90, cfg(), 1.0, vo, CLEAR(1.0), "idle", "b")
    b.phase, b.leg_dir, b.leg_cmd, b.leg_rate = core.CORRECT, -1, b.floor, b.floor_rate
    b.goal, b.leg_t0, b.leg_nav_seen = -1e-4, 1.0, False      # the prediction says stop at once
    out = b.step(1.05, vo, CLEAR(1.05), "idle")
    assert out != core.STOP and out[1] < 0                       # still commanding the correction
    assert b.step(1.10, vo, CLEAR(1.10), "nav") == core.STOP     # streamed: now it stops


@pytest.mark.parametrize("target", [90.0, -90.0])
def test_turn_through_a_ticking_guard(target):
    robot = Robot()
    robot.guard_tick = 0.1
    beh, robot = run("turn", target, robot)
    assert beh.status == core.SUCCEEDED, beh.state(0)
    assert abs(math.degrees(robot.yaw) - target) <= 4.0

def test_a_missing_guard_state_mid_move_stops():
    vo = core.Vo(1.0, 1.0, tuple(np.eye(3).ravel()), (0, 0, 0), False)
    b = core.start("turn", 90, cfg(), 1.0, vo, CLEAR(1.0), "idle", "b")
    assert b.step(1.05, vo, CLEAR(1.05), None) == core.STOP
    assert b.status == core.FAILED and b.reason == "guard_absent"
