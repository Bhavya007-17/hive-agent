"""Tests for scripts/a0e_quirks.py: the A0E quirk demonstrations and their judges (emulated cars only).

Falsification first: every judge is shown REJECTING hand-made bad traces (and every strict prefix of a good
trace) before it accepts a good one. Then the drivers run against a contract-4 fake built on the real World
(pure Python, no ROS, no network) and against deliberately broken fakes, which the judges must fail.
"""
import copy
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest

import a0e_quirks as q
import emulator_config
from a0e_quirks import Event, Sample, Trace
from hive_car_emulator.drive import twist_to_serial
from hive_car_emulator.world import World

REPO = Path(__file__).resolve().parents[2]

PERIOD = 0.1
LIDAR_CAR, GRIPPER_CAR, BLOCK = "lidar_01", "gripper_01", "red_block_1"
JAW_CENTRE_M = 0.17


class Hand:
    """A hand-made trace: one car driving along x, sampled every 0.1 s of simulated time."""

    def __init__(self, quirk, car=LIDAR_CAR, pwm=153, block=None, x=0.55, y=1.5):
        self.trace = Trace(quirk=quirk, car=car, pwm=pwm, block=block)
        self.state = dict(t=0.0, x=x, y=y, yaw=0.0, left_pwm=0, right_pwm=0, commands=0, faults=())
        if block:
            self.state = {**self.state, "block_x": x + JAW_CENTRE_M, "block_y": y, "held_by": None, "jaws_open": True}
        self.v = self.spin = self.slip = self.slip_total = 0.0
        self.carry = False
        self.sample()

    def sample(self):
        self.trace = self.trace.with_sample(Sample(**self.state))

    def set(self, v=None, spin=None, pwm=None, carry=None, slip=None, **fields):
        self.v = self.v if v is None else v
        self.spin = self.spin if spin is None else spin
        self.carry = self.carry if carry is None else carry
        self.slip = self.slip if slip is None else slip
        if pwm is not None:
            fields = {"left_pwm": pwm, "right_pwm": pwm, **fields}
        self.state = {**self.state, **fields}
        return self

    def bump(self):
        return self.set(commands=self.state["commands"] + 1)

    def run(self, seconds, record=True):
        for _ in range(round(seconds / PERIOD)):
            x = self.state["x"] + self.v * PERIOD
            update = {"t": round(self.state["t"] + PERIOD, 6), "x": x, "yaw": self.state["yaw"] + self.spin * PERIOD}
            if self.carry:
                self.slip_total += self.slip
                update["block_x"] = x + JAW_CENTRE_M + self.slip_total
            self.state = {**self.state, **update}
            if record:
                self.sample()
        return self

    def event(self, label, value=None):
        samples = self.trace.samples
        self.trace = self.trace.with_event(Event(label=label, t=samples[-1].t, index=len(samples),
                                                 detail="hand-made", value=value))
        return self


def primed(hand):
    """After the reset: stand still 0.5 s, one counted priming zero Twist, 1.5 s settle (as the driver does)."""
    return hand.run(0.5).event("prime").bump().run(1.5)


# Good traces are built with exactly the windows the drivers watch, so any shorter trace must fail.

def hold_trace(defect=""):
    h = primed(Hand("hold"))
    if defect == "no_go":
        return h.trace
    h.event("go").run(PERIOD)
    h.set(pwm=153, v=0.2, commands=h.state["commands"] + (0 if defect == "go_not_counted" else 1))
    if defect == "short_window":
        h.run(1.9)
    elif defect == "sparse":
        h.run(1.0).run(1.2, record=False).run(1.7)
    else:
        h.run(1.9)
        h.set(**{"stops_moving": {"v": 0.0}, "pwm_changes": {"pwm": 120},
                 "counted_twice": {"commands": h.state["commands"] + 1}}.get(defect, {}))
        h.run(2.0)
    h.event("stop").run(PERIOD)
    if defect == "pwm_stays":
        h.bump().set(v=0.0)
    elif defect == "keeps_moving":
        h.bump().set(pwm=0)
    elif defect != "stop_not_counted":
        h.bump().set(pwm=0, v=0.0)
    h.run(0.4 if defect == "short_after_stop" else 1.9)
    return h.trace


def deadband_trace(defect=""):
    h = primed(Hand("deadband", pwm=25))
    if defect == "no_go":
        return h.trace
    h.event("go").run(PERIOD)
    if defect != "not_counted":
        h.bump()
    h.set(pwm=25, v={"creeps": 0.001}.get(defect, 0.0), spin={"spins": 0.05}.get(defect, 0.0))
    if defect == "pwm_mismatch":
        h.set(right_pwm=26)
    if defect == "two_counted":
        h.run(1.0).bump().run(1.9)
    else:
        h.run(0.9 if defect == "short" else 2.9)
    return h.trace


def link_drop_trace(defect=""):
    h = primed(Hand("link_drop"))
    h.event("go").run(PERIOD).bump().set(pwm=153, v=0.2).run(0.9)
    until = h.state["t"] + 3.0
    h.event("drop", value=None if defect == "no_until" else until).run(PERIOD)
    if defect != "fault_never_active":
        h.set(faults=("link_drop",))
    h.run(0.9).event("stop_in_drop").run(PERIOD)
    if defect == "zero_counted":
        h.bump().set(pwm=0, v=0.0)
    elif defect == "stopped_in_drop":
        h.set(v=0.0)
    h.run(1.9)
    if defect != "fault_never_ends":
        h.set(faults=())
    h.run(0.3 if defect == "stop_early" else 1.0)
    h.event("stop").run(PERIOD)
    if defect == "keeps_moving":
        h.bump().set(pwm=0)
    elif defect != "stop_not_counted":
        h.bump().set(pwm=0, v=0.0)
    h.run(1.9)
    return h.trace


def gripper_trace(defect=""):
    h = Hand("gripper", car=GRIPPER_CAR, block=None if defect == "no_block" else BLOCK, x=3.23, y=2.4)
    if defect == "already_held":
        h.set(held_by=GRIPPER_CAR)
    h.event("set_pose").run(0.2).event("prime").bump().run(1.5)
    h.event("close").run(0.4)
    holder = {"never_held": None, "other_car": "camera_01"}.get(defect, GRIPPER_CAR)
    if h.trace.block and defect != "no_block":
        h.set(held_by=holder, jaws_open=False, carry=holder is not None, slip=0.0005 if defect == "slips" else 0.0)
    h.run(0.5)
    h.event("back_closed").run(PERIOD).bump().set(v=-0.02 if defect == "short_closed_drive" else -0.2).run(1.9)
    h.event("stop_closed").run(PERIOD).bump().set(v=0.0).run(0.4)
    if defect == "no_open":
        return h.trace
    h.event("open").run(0.4)
    if h.trace.block and defect != "no_block":
        h.set(held_by=GRIPPER_CAR if defect == "still_held" else None, jaws_open=defect == "still_held",
              carry=defect in ("still_held", "dragged"), slip=0.0)
    h.run(0.5)
    h.event("back_open").run(PERIOD).bump().set(v=-0.02 if defect == "short_open_drive" else -0.2).run(1.9)
    h.event("stop_open").run(PERIOD).bump().set(v=0.0).run(0.4)
    trace = h.trace
    return replace(trace, block=BLOCK) if defect == "no_block" else trace


GOOD = {"hold": hold_trace, "deadband": deadband_trace, "link_drop": link_drop_trace, "gripper": gripper_trace}


def prefix(trace, k):
    return replace(trace, samples=trace.samples[:k], events=tuple(e for e in trace.events if e.index <= k))


def assert_rejected(quirk, trace, expect):
    verdict = q.JUDGES[quirk](trace)
    print(f"REJECTED {quirk}: {verdict.reason}")
    assert verdict.passed is False, f"bad {quirk} trace was ACCEPTED: {verdict.reason}"
    assert expect in verdict.reason, f"reason does not mention {expect!r}: {verdict.reason}"


# ---------------------------------------------------------------- judges: rejections (hand-made bad traces)

def empty(quirk, car=LIDAR_CAR, block=None):
    return lambda: Trace(quirk=quirk, car=car, pwm=153, block=block)


HOLD_BAD = [
    pytest.param(empty("hold"), "no truth samples", id="empty"),
    pytest.param(lambda: hold_trace("no_go"), "'go'", id="driver_stopped_before_go"),
    pytest.param(lambda: hold_trace("go_not_counted"), "never counted", id="command_not_counted"),
    pytest.param(lambda: hold_trace("counted_twice"), "counted 2 commands", id="two_commands_counted"),
    pytest.param(lambda: hold_trace("short_window"), "watched only", id="window_too_short"),
    pytest.param(lambda: hold_trace("stops_moving"), "moved 0.0000 m", id="car_stops_while_held"),
    pytest.param(lambda: hold_trace("pwm_changes"), "120/120", id="pwm_changes_while_held"),
    pytest.param(lambda: hold_trace("sparse"), "too sparse", id="gap_in_samples"),
    pytest.param(lambda: hold_trace("stop_not_counted"), "never counted the stop", id="stop_not_counted"),
    pytest.param(lambda: hold_trace("pwm_stays"), "after the stop", id="pwm_stays_after_stop"),
    pytest.param(lambda: hold_trace("keeps_moving"), "last 1 s", id="moves_after_stop"),
    pytest.param(lambda: hold_trace("short_after_stop"), "after the stop", id="post_stop_window_too_short"),
    pytest.param(lambda: replace(hold_trace(), pwm=None), "which PWM", id="no_expected_pwm"),
]


@pytest.mark.parametrize("build, expect", HOLD_BAD)
def test_hold_judge_rejects(build, expect):
    assert_rejected("hold", build(), expect)


DEADBAND_BAD = [
    pytest.param(empty("deadband"), "no truth samples", id="empty"),
    pytest.param(lambda: deadband_trace("no_go"), "'go'", id="driver_stopped_before_go"),
    pytest.param(lambda: deadband_trace("not_counted"), "never counted", id="command_not_counted"),
    pytest.param(lambda: deadband_trace("two_counted"), "counted 2 commands", id="two_commands_counted"),
    pytest.param(lambda: deadband_trace("pwm_mismatch"), "25/26", id="pwm_not_25_on_both"),
    pytest.param(lambda: deadband_trace("creeps"), "moved 0.00", id="car_creeps"),
    pytest.param(lambda: deadband_trace("spins"), "yaw", id="car_spins_in_place"),
    pytest.param(lambda: deadband_trace("short"), "watched only", id="window_too_short"),
]


@pytest.mark.parametrize("build, expect", DEADBAND_BAD)
def test_deadband_judge_rejects(build, expect):
    assert_rejected("deadband", build(), expect)


LINK_DROP_BAD = [
    pytest.param(empty("link_drop"), "no truth samples", id="empty"),
    pytest.param(lambda: prefix(link_drop_trace(), 30), "'drop'", id="driver_stopped_before_drop"),
    pytest.param(lambda: link_drop_trace("no_until"), "until", id="fault_without_until"),
    pytest.param(lambda: link_drop_trace("fault_never_active"), "not active", id="fault_never_in_truth"),
    pytest.param(lambda: link_drop_trace("zero_counted"), "counted 2 commands", id="zero_twist_counted"),
    pytest.param(lambda: link_drop_trace("stopped_in_drop"), "moved 0.0000 m", id="car_stops_during_drop"),
    pytest.param(lambda: link_drop_trace("fault_never_ends"), "never showed the link_drop over", id="drop_never_ends"),
    pytest.param(lambda: link_drop_trace("stop_early"), "after the drop ended", id="second_stop_too_early"),
    pytest.param(lambda: link_drop_trace("stop_not_counted"), "never counted the second stop", id="stop_not_counted"),
    pytest.param(lambda: link_drop_trace("keeps_moving"), "last 1 s", id="moves_after_second_stop"),
]


@pytest.mark.parametrize("build, expect", LINK_DROP_BAD)
def test_link_drop_judge_rejects(build, expect):
    assert_rejected("link_drop", build(), expect)


GRIPPER_BAD = [
    pytest.param(empty("gripper", GRIPPER_CAR, BLOCK), "no truth samples", id="empty"),
    pytest.param(lambda: replace(gripper_trace(), block=None), "no block", id="trace_names_no_block"),
    pytest.param(lambda: gripper_trace("no_block"), "no block positions", id="samples_without_block"),
    pytest.param(lambda: gripper_trace("no_open"), "'open'", id="driver_stopped_before_open"),
    pytest.param(lambda: gripper_trace("already_held"), "already held", id="held_before_close"),
    pytest.param(lambda: gripper_trace("never_held"), "held by None", id="never_held"),
    pytest.param(lambda: gripper_trace("other_car"), "held by 'camera_01'", id="held_by_other_car"),
    pytest.param(lambda: gripper_trace("slips"), "offset changed", id="block_slips_in_jaws"),
    pytest.param(lambda: gripper_trace("short_closed_drive"), "moved only", id="closed_drive_too_short"),
    pytest.param(lambda: gripper_trace("still_held"), "still held", id="still_held_after_open"),
    pytest.param(lambda: gripper_trace("dragged"), "block moved", id="block_dragged_after_open"),
    pytest.param(lambda: gripper_trace("short_open_drive"), "moved only", id="open_drive_too_short"),
]


@pytest.mark.parametrize("build, expect", GRIPPER_BAD)
def test_gripper_judge_rejects(build, expect):
    assert_rejected("gripper", build(), expect)


@pytest.mark.parametrize("quirk", ["hold", "deadband", "link_drop", "gripper"])
def test_no_strict_prefix_of_a_good_trace_passes(quirk):
    good = GOOD[quirk]()
    passed = [k for k in range(len(good.samples)) if q.JUDGES[quirk](prefix(good, k)).passed]
    print(f"REJECTED {quirk}: all {len(good.samples)} strict prefixes of the good trace")
    assert passed == [], f"{quirk}: prefixes with these sample counts PASSED: {passed}"


# ---------------------------------------------------------------- judges: acceptance (after the rejections)

@pytest.mark.parametrize("quirk", ["hold", "deadband", "link_drop", "gripper"])
def test_judge_accepts_the_good_hand_made_trace(quirk):
    verdict = q.JUDGES[quirk](GOOD[quirk]())
    assert verdict.passed, verdict.reason
    print(f"ACCEPTED {quirk}: {verdict.reason}")


def test_judges_cover_exactly_the_quirks():
    assert q.QUIRKS == ("hold", "deadband", "link_drop", "gripper")
    assert set(q.JUDGES) == set(q.QUIRKS)


# ======================================================================================================
# Drivers against a contract-4 fake built on the real World: simulated time advances only in sleep(), the
# "rosbridge" applies the lid-bot bridge arithmetic. Broken fakes must make the matching judge FAIL.


class Refused(Exception):
    """The fake control channel's ok: false."""


class FakeEmulator:
    """COMMON2 contract 4 over a real World (no ROS); FakeLink stands in for each car's rosbridge."""

    DT = 0.01

    def __init__(self, config):
        self.world = World(config)
        self.facts = {car["id"]: car["facts"] for car in config["cars"]}
        self.counts = {car_id: 0 for car_id in self.facts}
        self.faults = ()
        self.closed = False

    def call(self, op, **arguments):
        handler = getattr(self, f"op_{op}", None)
        if handler is None:
            raise Refused(f"unknown op {op!r}")
        try:
            return handler(**arguments)
        except (ValueError, KeyError) as exc:
            raise Refused(str(exc)) from exc

    def op_ping(self):
        return {"cars": list(self.world.car_ids), "t": self.now()}

    def op_reset(self):
        self.world.reset()
        self.faults = ()
        return {}

    def op_set_pose(self, car, x, y, yaw):
        self.world.set_pose(car, x, y, yaw)
        return {}

    def op_fault(self, name, car, duration_s):
        until = self.now() + duration_s
        self.faults = self.faults + ({"name": name, "car": car, "until": until, "outbound": False},)
        return {"until": until}

    def now(self):
        return self.world.truth()["t"]

    def truth(self):
        bridges = {car: {"alive": True, "commands": n} for car, n in self.counts.items()}
        return {**self.world.truth(), "wall_time": 0.0, "faults": [dict(f) for f in self.faults],
                "bridges": bridges, "lidar_motors": {}}

    def sleep(self, seconds):
        for _ in range(max(1, round(seconds / self.DT))):
            self.world.step(self.DT)
            self.faults = tuple(f for f in self.faults if f["until"] > self.now())

    def dropped(self, car):
        return any(f["name"] == "link_drop" and f["car"] == car for f in self.faults)

    def deliver(self, car, topic, msg):
        facts = self.facts[car]
        if self.dropped(car):
            return
        if topic == facts["drive.cmd_topic"]["value"]:
            line = twist_to_serial(msg["linear"]["x"], msg["angular"]["z"], facts["drive.wheel_base_m"]["value"],
                                   facts["drive.pwm_full_scale_mps"]["value"], facts["drive.pwm_max"]["value"]).line
            self.world.apply_serial(car, line)
            self.counts = {**self.counts, car: self.counts[car] + 1}
        elif topic == facts.get("gripper.topic", {}).get("value"):
            self.world.command_gripper(car, msg["data"] == facts["gripper.open_value"]["value"])

    def close(self):
        self.closed = True


class FakeLink:
    def __init__(self, emulator, car):
        self.emulator, self.car = emulator, car

    def publish(self, topic, msg_type, msg):
        self.emulator.deliver(self.car, topic, msg)

    def close(self):
        pass


class WatchdogEmulator(FakeEmulator):
    """Breaks the hold quirk: the motors stop 1 s after the last serial line, as a firmware watchdog would."""

    def deliver(self, car, topic, msg):
        super().deliver(car, topic, msg)
        self.last_line_t = {**getattr(self, "last_line_t", {}), car: self.now()}

    def sleep(self, seconds):
        for _ in range(max(1, round(seconds / self.DT))):
            super().sleep(self.DT)
            for car, t in getattr(self, "last_line_t", {}).items():
                if self.now() - t >= 1.0:
                    self.world.apply_serial(car, "0,1,0,1\n")


class LeakyDropEmulator(FakeEmulator):
    """Breaks link_drop: commands still reach the bridge during the drop."""

    def dropped(self, car):
        return False


class LostJawsEmulator(FakeEmulator):
    """Breaks the gripper: jaw commands never arrive."""

    def deliver(self, car, topic, msg):
        if topic != self.facts[car].get("gripper.topic", {}).get("value"):
            super().deliver(car, topic, msg)


class DeafEmulator(FakeEmulator):
    """The rosbridge reaches no car: every published message is lost."""

    def deliver(self, car, topic, msg):
        pass


class FrozenEmulator(FakeEmulator):
    """Simulated time never advances."""

    def sleep(self, seconds):
        pass


class NoYawZeroEmulator(FakeEmulator):
    """The control channel refuses every pose at yaw 0."""

    def op_set_pose(self, car, x, y, yaw):
        if yaw == 0.0:
            raise ValueError(f"set_pose refused: car {car!r} at yaw 0 overlaps something")
        return super().op_set_pose(car, x, y, yaw)


class NoPoseEmulator(FakeEmulator):
    def op_set_pose(self, car, x, y, yaw):
        raise ValueError("set_pose refused: everything overlaps")


class WallClock:
    """Fake wall time: 0.05 s per reading."""

    def __init__(self):
        self.now = 0.0

    def __call__(self):
        self.now += 0.05
        return self.now


@pytest.fixture(scope="module")
def config():
    return emulator_config.build(REPO)


def without_dead_band(config):
    """The lidar car's motors turn at any PWM above 0 (pwm_start 1, pwm_dead 0)."""
    out = copy.deepcopy(config)
    for car in out["cars"]:
        if car["facts"].get("lidar.topic", {}).get("value") is not None:
            car["facts"]["drive.pwm_start"]["value"], car["facts"]["drive.pwm_dead"]["value"] = 1, 0
    return out


def env_on(emulator):
    links = {car: FakeLink(emulator, car) for car in emulator.facts}
    return q.Env(control=emulator, links=links, refusal=Refused, sleep=emulator.sleep, wall=WallClock())


def drive(emulator, quirk, config):
    return q.DRIVERS[quirk](env_on(emulator), q.cast_from_config(config))


BROKEN = [
    pytest.param(WatchdogEmulator, "hold", "0/0, not 153/153", id="watchdog_breaks_hold"),
    pytest.param(WatchdogEmulator, "link_drop", "0/0, not 153/153", id="watchdog_breaks_link_drop"),
    pytest.param(LeakyDropEmulator, "link_drop", "counted 2 commands", id="commands_leak_through_the_drop"),
    pytest.param(LostJawsEmulator, "gripper", "held by None", id="jaw_commands_lost"),
    pytest.param(lambda config: FakeEmulator(without_dead_band(config)), "deadband", "must stay below 0.001 m",
                 id="no_dead_band"),
]


@pytest.mark.parametrize("make, quirk, expect", BROKEN)
def test_driver_and_judge_fail_a_broken_emulator(config, make, quirk, expect):
    verdict = q.JUDGES[quirk](drive(make(config), quirk, config))
    print(f"REJECTED {quirk} on a broken fake: {verdict.reason}")
    assert verdict.passed is False
    assert expect in verdict.reason, verdict.reason


@pytest.mark.parametrize("make, expect", [
    pytest.param(DeafEmulator, "counted none of 5 zero Twists", id="rosbridge_reaches_no_car"),
    pytest.param(FrozenEmulator, "is the emulator stepping", id="simulated_time_frozen"),
])
def test_driver_error_fails_the_quirk_with_the_partial_trace(config, capsys, make, expect):
    passed = q.run_quirk(env_on(make(config)), q.cast_from_config(config), "hold")
    out = capsys.readouterr().out
    print(out.splitlines()[-1])
    assert passed is False
    assert out.splitlines()[-1].startswith("QUIRK hold: FAIL - emulated lidar_01: ")
    assert expect in out.splitlines()[-1]
    assert any(" t=" in line and "cmds=" in line for line in out.splitlines())  # the partial trace is printed


def test_gripper_driver_fails_when_every_pose_is_refused(config, capsys):
    assert q.run_quirk(env_on(NoPoseEmulator(config)), q.cast_from_config(config), "gripper") is False
    last = capsys.readouterr().out.splitlines()[-1]
    print(last)
    assert "refused set_pose" in last and "every yaw" in last


# ---------------------------------------------------------------- drivers: acceptance on a correct fake

@pytest.mark.parametrize("quirk", ["hold", "deadband", "link_drop", "gripper"])
def test_driver_on_a_correct_emulator_passes_its_judge(config, quirk):
    verdict = q.JUDGES[quirk](drive(FakeEmulator(config), quirk, config))
    print(f"ACCEPTED {quirk} on the World fake: {verdict.reason}")
    assert verdict.passed, verdict.reason


def test_gripper_driver_moves_to_another_yaw_when_yaw_0_is_refused(config):
    trace = drive(NoYawZeroEmulator(config), "gripper", config)
    labels = [e.label for e in trace.events]
    assert "set_pose refused" in labels and labels.index("set_pose refused") < labels.index("set_pose")
    assert "yaw=+0.0000" in trace.event("set_pose refused").detail
    assert "yaw=+0.0000" not in trace.event("set_pose").detail
    assert q.judge_gripper(trace).passed, q.judge_gripper(trace).reason


def test_hold_driver_primes_the_link_and_sends_exactly_the_spec_commands(config):
    trace = drive(FakeEmulator(config), "hold", config)
    assert [e.label for e in trace.events] == ["reset", "prime", "go", "stop"]
    assert [e.detail for e in trace.events[2:]] == ["/cmd_vel linear.x=0.3", "/cmd_vel zero Twist"]
    go, stop = trace.event("go"), trace.event("stop")
    assert stop.t - go.t >= q.HOLD_GO_S and trace.samples[-1].t - stop.t >= q.HOLD_STOP_S


def test_link_drop_driver_records_the_fault_until(config):
    trace = drive(FakeEmulator(config), "link_drop", config)
    drop = trace.event("drop")
    assert drop.value == pytest.approx(drop.t + q.DROP_S, abs=0.05)


# ---------------------------------------------------------------- config, truth and output


def test_cast_comes_from_the_facts_of_the_real_config(config):
    cast = q.cast_from_config(config)
    assert cast.lidar.ident == LIDAR_CAR and cast.gripper.ident == GRIPPER_CAR and cast.block == BLOCK
    assert cast.control_domain_id == config["control_domain_id"]
    assert cast.lidar.url == "ws://127.0.0.1:9092" and cast.gripper.url == "ws://127.0.0.1:9093"
    assert (cast.gripper.gripper_topic, cast.gripper.open_value, cast.gripper.actuation_s) == ("/gripper_open", True,
                                                                                               0.4)
    assert [q.expected_pwm(v, cast.lidar) for v in (0.3, 0.05, -0.3)] == [153, 25, 153]


def test_cast_has_no_lidar_car_when_no_car_has_a_lidar_topic(config):
    out = copy.deepcopy(config)
    for car in out["cars"]:
        car["facts"].pop("lidar.topic", None)
    cast = q.cast_from_config(out)
    assert cast.lidar is None
    with pytest.raises(q.QuirkError, match="lidar.topic"):
        q.drive_hold(None, cast)


def test_cast_refuses_an_unknown_fact(config):
    out = copy.deepcopy(config)
    out["cars"][1]["facts"]["drive.pwm_max"] = {"value": None, "evidence": "unknown", "source": None, "note": None}
    with pytest.raises(q.QuirkError, match="drive.pwm_max"):
        q.cast_from_config(out)


@pytest.mark.parametrize("damage", [
    pytest.param(lambda t: t.pop("bridges"), id="no_bridges"),
    pytest.param(lambda t: t["cars"][LIDAR_CAR].pop("wheel_cmd"), id="no_wheel_cmd"),
    pytest.param(lambda t: t.update(t=None), id="time_not_a_number"),
    pytest.param(lambda t: t["bridges"][LIDAR_CAR].update(commands="12"), id="count_not_an_int"),
])
def test_sample_from_truth_refuses_a_truth_outside_contract_4(config, damage):
    truth = FakeEmulator(config).truth()
    damage(truth)
    with pytest.raises(q.QuirkError, match="contract 4"):
        q.sample_from_truth(truth, LIDAR_CAR)


def test_sample_from_truth_reads_car_block_and_faults(config):
    emulator = FakeEmulator(config)
    emulator.op_fault("link_drop", LIDAR_CAR, 2.0)
    s = q.sample_from_truth(emulator.truth(), GRIPPER_CAR, BLOCK)
    assert (s.block_x, s.block_y, s.held_by, s.jaws_open, s.faults) == (3.4, 2.4, None, True, ())
    assert q.sample_from_truth(emulator.truth(), LIDAR_CAR).faults == ("link_drop",)


def test_trace_lines_say_emulated_and_interleave_steps(config):
    lines = q.trace_lines(gripper_trace())
    assert all(line.startswith(f"emulated {GRIPPER_CAR} t=") for line in lines)
    assert lines[1].endswith(">> set_pose: hand-made") and "block red_block_1 x=3.4000 y=2.4000" in lines[0]
    assert sum(">>" in line for line in lines) == len(gripper_trace().events)


# ---------------------------------------------------------------- CLI


def fake_open(make):
    def open_emulator(cars, control_domain_id, root):
        return env_on(make(emulator_config.build(REPO)))
    return open_emulator


def must_not_open(*_):
    raise AssertionError("the CLI opened the emulator although it should have refused first")


def test_cli_refuses_the_desktop_profile_before_connecting(monkeypatch, capsys):
    monkeypatch.setattr(q, "open_emulator", must_not_open)
    assert q.main(["hold"], environ={"HIVE_FLEET": "desktop"}) == 1
    out = capsys.readouterr().out
    print(out)
    assert out.splitlines() == [line for line in out.splitlines() if "emulated" in line]
    assert "QUIRK hold: FAIL - emulated cars: " in out and "'desktop'" in out


@pytest.mark.parametrize("argv", [["spin"], ["hold", "--frobnicate"]])
def test_cli_usage_errors_exit_2(monkeypatch, argv):
    monkeypatch.setattr(q, "open_emulator", must_not_open)
    with pytest.raises(SystemExit) as excinfo:
        q.main(argv, environ={"HIVE_FLEET": "laptop"})
    assert excinfo.value.code == 2


def test_cli_without_emulator_fails_every_requested_quirk(monkeypatch, capsys):
    def no_emulator(cars, control_domain_id, root):
        raise TimeoutError("no reply from the emulator control channel in domain 99: is the emulator running?")
    monkeypatch.setattr(q, "open_emulator", no_emulator)
    assert q.main(["hold", "gripper"], environ={"HIVE_FLEET": "laptop"}) == 1
    lines = capsys.readouterr().out.splitlines()
    print("\n".join(lines))
    assert [line.split(":")[0] for line in lines] == ["QUIRK hold", "QUIRK gripper"]
    assert all("FAIL - emulated cars: TimeoutError: no reply" in line for line in lines)


def test_cli_exit_1_when_a_quirk_fails(monkeypatch, capsys):
    monkeypatch.setattr(q, "open_emulator", fake_open(LeakyDropEmulator))
    assert q.main(["link_drop"], environ={"HIVE_FLEET": "laptop"}) == 1
    last = capsys.readouterr().out.splitlines()[-1]
    print(last)
    assert last.startswith("QUIRK link_drop: FAIL - emulated lidar_01: the bridge counted 2 commands")


def test_cli_runs_every_quirk_on_a_correct_fake_and_every_line_says_emulated(monkeypatch, capsys):
    monkeypatch.setattr(q, "open_emulator", fake_open(FakeEmulator))
    assert q.main([], environ={"HIVE_FLEET": "laptop"}) == 0
    lines = capsys.readouterr().out.splitlines()
    assert [line for line in lines if not line.startswith("emulated ")] == [
        line for line in lines if line.startswith(("== emulated quirk", "QUIRK "))]
    assert all("emulated" in line for line in lines)
    assert [line for line in lines if line.startswith("QUIRK ")] == [
        f"QUIRK {name}: PASS (emulated {car})" for name, car in
        (("hold", LIDAR_CAR), ("deadband", LIDAR_CAR), ("link_drop", LIDAR_CAR), ("gripper", GRIPPER_CAR))]


def test_module_import_loads_neither_the_control_client_nor_tornado():
    code = "import sys, a0e_quirks; print(sorted(m for m in sys.modules if m.startswith(('hive_car_emulator', " \
           "'tornado', 'rosbridge_probe', 'rclpy'))))"
    result = subprocess.run([sys.executable, "-c", code], cwd=REPO / "scripts", capture_output=True, text=True,
                            timeout=60)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "[]"
