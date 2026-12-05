"""B4: behavior_core.Approach against a simulated robot on the floor (first-order lag, deadband, VO readings late at
5 Hz, the track of the perception state at 5 Hz): refusals first, then it drives up to the object and stops stop_m
from it, facing it; a lost track stops, asks for one redetect, and ends target_lost when that finds nothing."""
import math

import numpy as np
import pytest

from hive_car_stack import behavior_core as core

from test_behavior_core import FWD, UP, cfg as b3_cfg, rot_about

LEFT = np.cross(UP, FWD)
APPROACH_POLICY = {"approach.range_tol_m": 0.10, "approach.bearing_tol_deg": 10.0, "approach.turn_first_deg": 15.0,
                   "approach.slow_m": 0.4, "approach.stall_pulses": 3}


def cfg(**over):
    c = b3_cfg(**over)
    c["policy"] = {**c["policy"], **APPROACH_POLICY}
    c["bumper"] = {"margin_m": 0.15, "basis": "view", "front_offset_m": None, "reference": "from_camera"}
    return c


class Robot2D:
    """Achieved speeds follow gain x command with a first-order lag; a turn command below the floor moves only while
    the robot drives (each wheel above its own floor then)."""

    def __init__(self, obj, gain_v=0.65, gain_w=0.48, tau=0.15, v_floor=0.13, w_floor=1.2, latency=0.06,
                 min_range=0.0, held_after=None):
        self.obj, self.min_range = obj, min_range   # min_range: the depth returns nothing closer (real D4xx ~0.18 m)
        self.held_after = held_after                # from then on something the depth does not see holds the robot
        self.x = self.y = self.yaw = self.v = self.w = 0.0
        self.cmd = (0.0, 0.0)
        self.gv, self.gw, self.tau, self.vf, self.wf, self.latency = gain_v, gain_w, tau, v_floor, w_floor, latency
        self.hist = [(0.0, 0.0, 0.0, 0.0)]
        self.hidden = []          # [(t0, t1)] the tracker loses the object
        self.closest = math.inf

    def step(self, t, dt):
        if self.held_after is not None and t >= self.held_after:
            self.v = self.w = 0.0
            self.hist.append((t, self.x, self.y, self.yaw))
            return
        cv, cw = self.cmd
        driving = abs(cv) >= self.vf
        tv = self.gv * cv if driving else 0.0
        tw = self.gw * cw if (abs(cw) >= self.wf or (driving and cw)) else 0.0
        a = 1 - math.exp(-dt / self.tau)
        self.v += (tv - self.v) * a
        self.w += (tw - self.w) * a
        self.yaw += self.w * dt
        self.x += self.v * math.cos(self.yaw) * dt
        self.y += self.v * math.sin(self.yaw) * dt
        self.hist.append((t, self.x, self.y, self.yaw))
        self.closest = min(self.closest, self.range())

    def at(self, t):
        return min(self.hist, key=lambda h: abs(h[0] - t))

    def range(self, state=None):
        _, x, y, _ = state or self.hist[-1]
        return math.hypot(self.obj[0] - x, self.obj[1] - y)

    def bearing(self, state=None):
        _, x, y, yaw = state or self.hist[-1]
        b = math.atan2(self.obj[1] - y, self.obj[0] - x) - yaw
        return math.degrees((b + math.pi) % (2 * math.pi) - math.pi)

    def vo(self, frame_t):
        _, x, y, yaw = self.at(frame_t)
        return core.Vo(frame_t, frame_t + self.latency, tuple(rot_about(UP, yaw).ravel()), tuple(x * FWD + y * LEFT),
                       False)

    def track(self, frame_t, recv):
        s = self.at(frame_t)
        lost = any(a <= frame_t < b for a, b in self.hidden)
        rng = None if lost or self.range(s) < self.min_range else round(self.range(s), 4)
        return core.Track(recv, "lost" if lost else "tracking", None if lost else round(self.bearing(s), 3),
                          rng, frame_t, "d1-0")

    def percept(self, frame_t, recv):
        s = self.at(frame_t)
        b = self.bearing(s)
        near = self.range(s) * math.cos(math.radians(b))
        clear = near if abs(b) < 12 and self.range(s) >= self.min_range else 3.0   # under min range: sees past it
        return core.Percept(recv, frame_t, 0.1, clear, "view", True)


def run(robot, c=None, stop_m=0.35, until=40.0, redetect=None, vo_lost_at=None, frame_s=0.2):
    c = c or cfg()
    dt, t = 0.01, 0.0
    vo = track = percept = None
    beh = None
    next_frame, next_ctrl = 0.0, 0.0
    pending = []
    asked = []
    while t < until:
        robot.step(t, dt)
        if t >= next_frame:
            pending.append(next_frame)
            next_frame += frame_s
        for f in [f for f in pending if f + 0.1 <= t]:
            pending.remove(f)
            vo = robot.vo(f)
            if vo_lost_at is not None and f >= vo_lost_at:
                vo = core.Vo(vo.stamp, vo.recv, vo.rot, vo.pos, True)
            track, percept = robot.track(f, t), robot.percept(f, t)
        if t >= next_ctrl:
            next_ctrl += 0.05
            guard = "nav" if robot.cmd != (0.0, 0.0) else "idle"
            if beh is None and t >= 1.0:
                beh = core.start_approach(stop_m, "red box", c, t, vo, percept, track, guard, "b1")
            elif beh is not None:
                out = beh.step(t, vo, percept, track, guard)
                if out == core.STOP:
                    robot.cmd = (0.0, 0.0)
                elif out is not None:
                    robot.cmd = out
                if beh.take_redetect():
                    asked.append(t)
                    if redetect is not None:
                        redetect(beh, robot, t)
                if beh.phase == core.DONE and beh.stop_sent >= 2:
                    break
        t += dt
    return beh, robot, asked


def fresh(robot, t=1.0):
    return robot.vo(t), robot.track(t, t), robot.percept(t, t)


# ----------------------------------------------------------------------------------- refusals first


def test_start_refuses_a_stop_inside_the_bumper_no_query_no_track_lost_vo_and_a_blind_bumper():
    r = Robot2D((1.5, 0.3))
    vo, track, percept = fresh(r)
    with pytest.raises(core.Refused, match="bad_target"):
        core.start_approach(0.1, "red box", cfg(), 1.0, vo, percept, track, "idle", "b")   # < 0.15 + 0.12 x 0.4
    with pytest.raises(core.Refused, match="bad_target"):
        core.start_approach(0.35, " ", cfg(), 1.0, vo, percept, track, "idle", "b")
    with pytest.raises(core.Refused, match="no_track"):
        core.start_approach(0.35, "red box", cfg(), 1.0, vo, percept, None, "idle", "b")
    r.hidden = [(0.0, 9.0)]
    with pytest.raises(core.Refused, match="no_track"):
        core.start_approach(0.35, "red box", cfg(), 1.0, vo, percept, r.track(1.0, 1.0), "idle", "b")
    with pytest.raises(core.Refused, match="vo_lost"):
        core.start_approach(0.35, "red box", cfg(), 1.0, core.Vo(1.0, 1.0, vo.rot, vo.pos, True), percept, track,
                            "idle", "b")
    with pytest.raises(core.Refused, match="bumper_blind"):
        core.start_approach(0.35, "red box", cfg(), 1.0, vo, None, track, "idle", "b")
    with pytest.raises(core.Refused, match="guard_override"):
        core.start_approach(0.35, "red box", cfg(), 1.0, vo, percept, track, "override", "b")
    assert core.start_approach(0.35, "red box", cfg(), 1.0, vo, percept, track, "idle", "b").status == core.RUNNING


# ----------------------------------------------------------------------------------- driving up to it


@pytest.mark.parametrize("obj", [(1.5, 0.3), (1.0, -0.15), (0.7, 0.8), (-0.2, 1.0)])
def test_it_stops_stop_m_from_the_object_facing_it(obj):
    beh, robot, _ = run(Robot2D(obj))
    assert beh.status == core.SUCCEEDED, beh.state(0)
    assert robot.range() <= 0.35 + 0.10 and robot.range() >= 0.35 - 0.10
    assert abs(robot.bearing()) <= 10.0
    assert robot.closest > 0.2                                  # never inside the bumper's stop
    assert beh.final["range_m"] == pytest.approx(robot.range(), abs=0.03)


def test_the_state_reports_range_bearing_and_the_query():
    beh, _, _ = run(Robot2D((1.2, 0.0)))
    s = beh.state(99.0)
    assert s["kind"] == "approach" and s["query"] == "red box" and s["status"] == core.SUCCEEDED
    assert s["achieved"] == s["range_m"] and s["unit"] == "m"


# ----------------------------------------------------------------------------------- losing it


def test_a_lost_track_stops_asks_one_redetect_and_ends_target_lost_when_it_finds_nothing():
    robot = Robot2D((2.0, 0.0))
    robot.hidden = [(2.5, 99.0)]

    def nothing(beh, r, t):
        beh.redetected(False, "no detection of 'red box' in view", t)
    beh, robot, asked = run(robot, redetect=nothing)
    assert beh.status == core.FAILED and beh.reason.startswith("target_lost") and len(asked) == 1
    assert robot.cmd == (0.0, 0.0)


def test_a_redetect_that_reseeds_the_track_carries_on_to_the_stop():
    robot = Robot2D((2.0, 0.0))
    robot.hidden = [(2.5, 3.5)]

    def reseed(beh, r, t):
        r.hidden = []
        beh.redetected(True, "track on d2-0", t)
    beh, robot, asked = run(robot, redetect=reseed)
    assert beh.status == core.SUCCEEDED and beh.redetects == 1 and len(asked) == 1
    assert robot.range() <= 0.45


def test_lost_odometry_stops_it():
    beh, robot, _ = run(Robot2D((2.0, 0.0)), vo_lost_at=2.5)
    assert beh.status == core.FAILED and beh.reason == "vo_lost" and robot.cmd == (0.0, 0.0)


def test_a_stop_under_the_depths_minimum_range_rests_on_the_last_range_and_vo():
    c = cfg()
    c["bumper"] = {**c["bumper"], "margin_m": 0.05}   # the policy's 5 cm (B4)
    robot = Robot2D((1.2, 0.1), min_range=0.18)
    beh, robot, _ = run(robot, c, stop_m=0.15)
    assert robot.closest < 0.18 and robot.closest >= 0.15 - 0.03, robot.closest   # under min range, not into it
    assert beh.last_range is not None and robot.range() <= 0.15 + 0.03
    assert beh.reason.startswith("tolerance: range None")   # no range to judge there: never a success


def test_a_pivot_creeps_forward_and_clears_the_bumpers_memory():
    robot = Robot2D((0.3, 1.0))          # 73 deg to the left: it pivots first
    beh, robot, _ = run(robot, cfg(), until=1.6)
    assert beh is not None and beh.phase == core.CRUISE
    v, w = robot.cmd
    assert w > 0 and v == pytest.approx(abs(w) * cfg()["wheel_base_m"] / 2) and len(beh.seen) <= 1


@pytest.mark.parametrize("obj", [(1.2, 0.1), (0.9, -0.5), (1.6, 0.6)])   # (1.6, 0.6): float-drifted stamps
def test_in_pulses_it_still_stops_stop_m_from_the_object_facing_it(obj):
    c = cfg()
    c["policy"] = {**c["policy"], "behavior.pulse_s": 0.3}   # B3: the real camera car loses VO moving continuously
    beh, robot, _ = run(Robot2D(obj), c, until=90.0)
    assert beh.status == core.SUCCEEDED, (beh.status, beh.reason)
    assert beh.pulses >= 2 and beh.corrections <= 1
    assert abs(robot.range() - 0.35) <= 0.10 and abs(robot.bearing()) <= 10.0


@pytest.mark.parametrize("frame_s", [0.25, 0.28])
def test_in_pulses_it_comes_to_rest_with_frames_0_2_to_0_3_s_apart(frame_s):
    """B4's laptop gate: a loaded laptop's emulated camera came every 0.2-0.3 s (B3's Behavior, same window)."""
    c = cfg()
    c["policy"] = {**c["policy"], "behavior.pulse_s": 0.3}
    beh, robot, _ = run(Robot2D((1.2, 0.1)), c, until=120.0, frame_s=frame_s)
    assert beh.status == core.SUCCEEDED, (beh.status, beh.reason)
    assert abs(robot.range() - 0.35) <= 0.10 and abs(robot.bearing()) <= 10.0


@pytest.mark.parametrize("pulse_s", [None, 0.3])
@pytest.mark.parametrize("rng", [0.6, 1.5, 3.0])
def test_the_agents_wait_covers_the_approachs_own_timeout(pulse_s, rng):
    from hive_agent.agent.runtime import CarRuntime
    c = cfg()
    if pulse_s:
        c["policy"] = {**c["policy"], "behavior.pulse_s": pulse_s}
    robot = Robot2D((rng, 0.0))
    node = core.start_approach(0.35, "red box", c, 0.1, robot.vo(0.0), robot.percept(0.0, 0.1),
                               robot.track(0.0, 0.1), "idle", "b1")
    assert CarRuntime(None, c, None)._approach_timeout(rng, 0.35) >= node.timeout_s


def test_a_pulsed_approach_held_by_what_the_depth_does_not_see_stops_stalled():
    """B4's laptop gate: a crate corner beside the car's front held it; the depth saw 2.3 m clear and the approach
    pulsed against it until its 210 s timeout. approach.stall_pulses pulses in a row that neither moved the robot
    behavior.rest_m nor turned it behavior.rest_deg stop it: stopped, stalled."""
    c = cfg()
    c["policy"] = {**c["policy"], "behavior.pulse_s": 0.3}
    beh, robot, _ = run(Robot2D((2.0, 0.1), held_after=4.0), c, until=200.0)
    assert (beh.status, beh.reason) == (core.STOPPED, "stalled")
    assert robot.hist[-1][0] < 4.0 + 20.0                      # seconds after the hold, not the node's timeout


def test_a_pulsed_approach_that_moves_is_never_stalled():
    c = cfg()
    c["policy"] = {**c["policy"], "behavior.pulse_s": 0.3}
    beh, _, _ = run(Robot2D((1.6, 0.3)), c, until=120.0)
    assert beh.status == core.SUCCEEDED and beh.stalled == 0, (beh.status, beh.reason)


def _vo_at(stamp, d=0.0):
    return core.Vo(stamp, stamp + 0.06, tuple(rot_about(UP, 0.0).ravel()), tuple(d * FWD), False)


def _seen_at(now, frame_t, rng=1.5, ok=True):
    track = core.Track(now, "tracking", 0.0, rng, frame_t, "d1-0")
    clear = rng if ok else None
    return core.Percept(now, frame_t, 0.1, clear, "view", ok, None if ok else "no floor fit"), track


def test_a_state_without_a_floor_fit_before_any_usable_one_leaves_the_bumper_blind():
    """Behavior._bumper_check, which the approach borrows, reads last_ok (the newest usable state); the approach never
    set it, so a first forward step on a state without a floor fit raised AttributeError. As in drive: with no usable
    state yet the bumper is blind; a usable one stands in for a later state without a fit."""
    percept, track = _seen_at(1.0, 1.0)
    beh = core.start_approach(0.35, "red box", cfg(), 1.0, _vo_at(1.0), percept, track, "idle", "b1")
    no_fit, _ = _seen_at(1.05, 1.0, ok=False)
    assert beh.step(1.05, _vo_at(1.0), no_fit, track, "idle") == core.STOP
    assert (beh.status, beh.reason) == (core.FAILED, "bumper_blind")

    beh = core.start_approach(0.35, "red box", cfg(), 1.0, _vo_at(1.0), percept, track, "idle", "b1")
    assert beh.step(1.05, _vo_at(1.0), percept, track, "idle") not in (None, core.STOP)
    no_fit, track = _seen_at(1.10, 1.05, ok=False)
    assert beh.step(1.10, _vo_at(1.0), no_fit, track, "nav") not in (None, core.STOP)
    assert beh.status == core.RUNNING


def test_each_pulse_reads_its_own_vo_rate():
    """B3's median VO rate (Behavior._rate, borrowed) reads the newest pairs of the current leg (leg_readings, reset
    at each of Behavior's pulses). The approach never counted them (AttributeError); counted from its start, a pulse's
    first moving reading sat among the rest's pairs and read 0, and the bumper's stop left out the coast."""
    c = cfg()
    c["policy"] = {**c["policy"], "behavior.pulse_s": 0.3}
    percept, track = _seen_at(1.0, 1.0)
    beh = core.start_approach(0.35, "red box", c, 1.0, _vo_at(1.0), percept, track, "idle", "b1")
    assert beh.step(1.05, _vo_at(1.0), percept, track, "idle") not in (None, core.STOP)   # the pulse starts
    frame, resumed = 1.2, False
    while frame < 4.0 and not resumed:        # the robot never moves: the pulse ends, it rests, the next one starts
        now = frame + 0.15
        percept, track = _seen_at(now, frame)
        beh.step(now, _vo_at(frame), percept, track, "nav" if beh.phase == core.CRUISE else "idle")
        resumed = beh.phase == core.CRUISE and beh.pulses == 1
        frame += 0.2
    assert resumed, (beh.phase, beh.pulses, beh.status, beh.reason)
    now = frame + 0.15
    percept, track = _seen_at(now, frame)
    assert beh.step(now, _vo_at(frame, d=0.03), percept, track, "idle") not in (None, core.STOP)
    rate = 0.03 / 0.2
    assert beh.bumper["stop_m"] == pytest.approx(c["bumper"]["margin_m"] + rate * 0.40, abs=2e-3)

