"""Tests for scripts/measure_deadband.py: the deadband sweep, its answer sources and the overlay it writes.

Falsification first: every refusal (non-monotonic or missing answers, caps, a floor, a step the guard did not run
plainly, mixed evidence classes, a missing "go", an overlay that does not validate) is shown before a run that
writes. No ROS and no emulator: the guard and the client are stand-ins (FakeGuard), the emulator truth is a scripted
control (FakeControl), the operator is a text stream. Overlays are written into temp copies of the real robots/.
"""
import io
import json
import shutil
from pathlib import Path

import anyio
import pytest
import yaml

import body
import car_params
import measure_deadband as md
from hive_agent.act import agenticros as ar

REPO = Path(__file__).resolve().parents[2]
CAR = "lidar_01"
KEYS = ("deadband.v_start_mps", "deadband.w_start_radps", "deadband.wheel_start_mps")
DATE = "2026-11-17"
CAPS = {"v_max_mps": 0.30, "w_max_radps": 2.0}


@pytest.fixture
def anyio_backend():
    return "asyncio"


# ---------------------------------------------------------------------------------------------- helpers


def cmd_record(seq, v, w, source="timed", accepted=True, reason=None, lifted=False, capped=False):
    return {"source": source, "seq": seq, "accepted": accepted, "reason": reason, "v_req": v, "w_req": w,
            "v_out": v if accepted else None, "w_out": w if accepted else None,
            "capped": capped if accepted else None, "lifted": lifted if accepted else None}


def guard_doc(mode="idle", cmd=None, timed=None, floor=None):
    return {"mode": mode, "last": {"cmd": cmd, "timed": timed}, "foreign_pubs": 0, "ts": 1.0, "floor_mps": floor}


def completed(seq, status="completed", reason=None):
    return {"seq": seq, "status": status, "reason": reason}


STEP = md.Step(axis="v", v=0.15, w=0.0, seq=41)
GOOD_DOC = guard_doc(cmd=cmd_record(41, 0.15, 0.0), timed=completed(41))


class Out:
    """The write seam: collects lines; text() joins them."""

    def __init__(self):
        self.lines = []

    def __call__(self, line):
        self.lines.append(line)

    def text(self):
        return "\n".join(self.lines)


class FakeClock:
    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now


class FakeGuard:
    """Stand-in for a car's client and its cmd guard (floor off unless given): publish() and read() as AgenticRos.

    A timed move completes at once. modes: the mode of the first reads, then idle. lose: how many publishes vanish
    (a message lost while a rosbridge publisher is still being matched). lifted / capped / status: what the guard
    reports for every move."""

    def __init__(self, floor=None, modes=(), lose=0, lifted=False, capped=False, status="completed", clock=None,
                 refuse_stops=None, fail_stops=False, read_as=None, active_reads=0, refuse_moves=None):
        self.floor, self.modes, self.lose = floor, list(modes), lose
        self.lifted, self.capped, self.status = lifted, capped, status
        self.refuse_stops, self.fail_stops, self.read_as = refuse_stops, fail_stops, read_as
        self.active_reads, self.refuse_moves, self.pending = active_reads, refuse_moves, 0
        self.clock = clock or FakeClock()
        self.published, self.reads = [], 0
        self.cmd, self.timed = None, None

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc_info):
        return None

    async def read(self, topic, type, timeout_ms):
        assert (topic, type) == (md.STATE_TOPIC, md.STATE_TYPE)
        self.reads += 1
        self.clock.now += 0.5
        if self.read_as is not None:
            return self.read_as
        if self.pending:
            self.pending -= 1
            if not self.pending:
                self.timed = {**self.timed, "status": self.status}
        mode = self.modes.pop(0) if self.modes else "idle"
        doc = guard_doc(mode, self.cmd, self.timed, self.floor)
        return ar.ReadResult(topic=topic, message={"data": json.dumps(doc)}, truncated=False, original_size=None)

    async def publish(self, topic, type, msg):
        assert (topic, type) == (ar.GUARD_TIMED_TOPIC, ar.GUARD_TIMED_TYPE)
        move = json.loads(msg["data"])
        stop = not (move["v"] or move["w"])
        if stop and self.fail_stops and self.moves():
            raise ar.AgenticRosError(ar.SERVICE_UNAVAILABLE, "ros2_publish", "Not connected to rosbridge server")
        self.published.append(move)
        if self.lose:
            self.lose -= 1
            return
        refusal = self.refuse_stops if stop else self.refuse_moves
        if refusal:
            self.cmd = cmd_record(move["seq"], move["v"], move["w"], accepted=False, reason=refusal)
            return
        self.cmd = cmd_record(move["seq"], move["v"], move["w"], lifted=self.lifted, capped=self.capped)
        if not stop:
            self.pending = self.active_reads
            self.timed = completed(move["seq"], "active" if self.pending else self.status)

    def moves(self):
        return [(m["v"], m["w"]) for m in self.published if m["v"] or m["w"]]


def model_answer(step):
    """The emulated cars' expected answer: the wheels turn from v 0.15 m/s or w 1.2 rad/s on."""
    return step.v >= 0.15 or step.w >= 1.2


class FakeSource:
    def __init__(self, evidence="emulated", answer=model_answer, approve=True):
        self.evidence, self.method = evidence, f"{evidence} test answers"
        self._answer, self._approve = answer, approve
        self.calls = []

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        self.calls.append("close")

    def approve(self, request):
        self.calls.append(("approve", request))
        if not self._approve:
            raise md.Refused("the test operator said no")

    def begin(self, step):
        self.calls.append(("begin", step.seq))

    def answer(self, step):
        self.calls.append(("answer", step.seq))
        return self._answer(step), "test answer"


class Seqs:
    def __init__(self, start=1000):
        self.last = start

    def next(self):
        self.last += 1
        return self.last


def run_sweep(guard, source=None, wheel_base=0.2032, out=None):
    source = source or FakeSource()
    out = out if out is not None else Out()

    async def go():
        return await md.run_sweep(guard, source, Seqs(), "robot_a", wheel_base, out, guard.clock)

    return anyio.run(go)


def answers_of(axis_turned):
    """StepAnswer tuples for a sweep given as {axis: [(value, turned), ...]}."""
    out, seq = [], 0
    for axis, pairs in axis_turned.items():
        for value, turned in pairs:
            seq += 1
            step = md.Step(axis, value if axis == "v" else 0.0, value if axis == "w" else 0.0, seq)
            out.append(md.StepAnswer(step, turned, "emulated", "test"))
    return tuple(out)


EXPECTED_ANSWERS = answers_of({"v": [(0.05, False), (0.1, False), (0.15, True), (0.2, True)],
                               "w": [(round(0.1 * k, 1), k >= 12) for k in range(3, 14)]})


def result(evidence="emulated", answers=EXPECTED_ANSWERS, v=0.15, w=1.2, wheel_base=0.2032, date=DATE):
    answers = tuple(md.StepAnswer(a.step, a.turned, evidence, a.detail) for a in answers)
    return md.Commissioning(robot_id=CAR, evidence=evidence, method=f"{evidence} test answers", v_start=v, w_start=w,
                            wheel_start=md.wheel_floor(v, w, wheel_base), wheel_base=wheel_base, answers=answers,
                            date=date)


def file_bytes(path):
    """The bytes of a file, None when it does not exist (B1: the real cars have a measured overlay of observed facts)."""
    return Path(path).read_bytes() if Path(path).exists() else None


def robots_copy(tmp_path):
    folder = tmp_path / "robots"
    shutil.copytree(REPO / "robots", folder)
    for path in folder.glob("*.emulated.yaml"):  # a commissioning run may have written a block already
        text = path.read_text(encoding="utf-8")
        if md.BEGIN_MARK in text:
            path.write_text(text[: text.index(md.BEGIN_MARK)], encoding="utf-8")
    return folder


# ------------------------------------------------------------------------------------- the sweep values


def test_the_sweep_values_are_the_phase_text_steps():
    assert md.V_STEPS == (0.05, 0.1, 0.15, 0.2, 0.25, 0.3)
    assert md.W_STEPS == tuple(round(0.3 + 0.1 * k, 1) for k in range(18)) and md.W_STEPS[-1] == 2.0
    assert md.MOVE_S == 1.0


# ------------------------------------------------------------------------------------- axis outcome: refusals

AXIS_REFUSED = [
    pytest.param((False, True, False), "non-monotonic", id="no_after_yes"),
    pytest.param((True, False), "non-monotonic", id="yes_then_no_at_the_start"),
    pytest.param((False,) * 6, "not found", id="no_yes_in_range"),
]


@pytest.mark.parametrize("answers, expect", AXIS_REFUSED)
def test_axis_outcome_refused(answers, expect):
    with pytest.raises(md.Refused, match=expect) as info:
        md.axis_outcome(md.V_STEPS, answers)
    print(f"REFUSED: {info.value}")


def test_axis_outcome_refuses_more_answers_than_values():
    with pytest.raises(ValueError, match="more answers"):
        md.axis_outcome((0.1, 0.2), (False, True, True))


def test_axis_outcome_needs_one_confirming_step():
    assert md.axis_outcome(md.V_STEPS, ()) is None
    assert md.axis_outcome(md.V_STEPS, (False, False)) is None
    assert md.axis_outcome(md.V_STEPS, (False, False, True)) is None  # the next value must also be yes
    assert md.axis_outcome(md.V_STEPS, (False, False, True, True)) == 0.15
    assert md.axis_outcome(md.V_STEPS, (True, True)) == 0.05


def test_axis_outcome_takes_a_yes_at_the_top_without_confirmation():
    assert md.axis_outcome(md.V_STEPS, (False,) * 5 + (True,)) == 0.3


# ------------------------------------------------------------------------------------- caps, floor, step docs


@pytest.mark.parametrize("caps, expect", [
    pytest.param({"v_max_mps": 0.25, "w_max_radps": 2.0}, "v 0.3 m/s is above the cap v_max_mps 0.25", id="v_cap"),
    pytest.param({"v_max_mps": 0.30, "w_max_radps": 1.5}, "w 2 rad/s is above the cap w_max_radps 1.5", id="w_cap"),
])
def test_check_caps_refuses_a_sweep_above_a_cap(caps, expect):
    with pytest.raises(md.Refused, match=expect) as info:
        md.check_caps(caps)
    print(f"REFUSED: {info.value}")


def test_check_caps_accepts_the_a1_caps():
    md.check_caps(CAPS)


def test_floor_problem():
    assert "floor_mps 0.15" in md.floor_problem(guard_doc(floor=0.15))
    assert md.floor_problem(guard_doc()) is None


STEP_REFUSED = [
    pytest.param(guard_doc(cmd=cmd_record(41, 0.15, 0.0), timed=completed(40)), "last.timed", id="other_seq"),
    pytest.param(guard_doc(cmd=cmd_record(41, 0.15, 0.0), timed=None), "last.timed", id="no_timed"),
    pytest.param(guard_doc(cmd=cmd_record(41, 0.15, 0.0), timed=completed(41, "cancelled", "estop")),
                 "ended cancelled (estop)", id="cancelled"),
    pytest.param(guard_doc(cmd=cmd_record(41, 0.15, 0.0), timed=completed(41, "replaced")), "ended replaced",
                 id="replaced"),
    pytest.param(guard_doc(cmd=cmd_record(41, 0.15, 0.0), timed=completed(41, "active")), "still active",
                 id="still_active"),
    pytest.param(guard_doc(cmd=cmd_record(41, 0.15, 0.0, accepted=False, reason="estop_latched"), timed=None),
                 "refused this step's timed move: estop_latched", id="refused"),
    pytest.param(guard_doc(cmd=cmd_record(None, 0.0, 0.0, source="direct"), timed=completed(41)),
                 "last.cmd is not this step's timed move", id="direct_zero_after"),
    pytest.param(guard_doc(cmd=cmd_record(41, 0.15, 0.0, lifted=True), timed=completed(41)), "lifted",
                 id="lifted"),
    pytest.param(guard_doc(cmd=cmd_record(41, 0.15, 0.0, capped=True), timed=completed(41)), "capped",
                 id="capped"),
    pytest.param(guard_doc(cmd={**cmd_record(41, 0.15, 0.0), "v_out": 0.2}, timed=completed(41)),
                 "v_out", id="shaped"),
    pytest.param(guard_doc(cmd=cmd_record(41, 0.15, 0.0), timed=completed(41), floor=0.15), "floor_mps",
                 id="floor_on"),
    pytest.param({"mode": "idle"}, "not a guard_state document", id="no_last"),
]


@pytest.mark.parametrize("doc, expect", STEP_REFUSED)
def test_step_problem_refuses_a_step_the_guard_did_not_run_plainly(doc, expect):
    problem = md.step_problem(doc, STEP)
    print(f"REFUSED: {problem}")
    assert problem is not None and expect in problem


def test_step_problem_accepts_a_plain_completed_move():
    assert md.step_problem(GOOD_DOC, STEP) is None


# ------------------------------------------------------------------------------------- result values


def test_wheel_floor_is_the_larger_of_v_start_and_the_spin_wheel_speed():
    assert md.wheel_floor(0.15, 1.2, 0.2032) == 0.15
    assert md.wheel_floor(0.1, 1.2, 0.2032) == 0.12192
    assert md.wheel_floor(0.05, 0.3, 0.2032) == 0.05


# ------------------------------------------------------------------------------------- truth: turned / standing


def sample(t, vl, vr, pwm=0):
    return md.TruthSample(t=t, v_left=vl, v_right=vr, left_pwm=pwm, right_pwm=pwm)


TURNED_REFUSED = [
    pytest.param([], "no truth sample", id="empty"),
    pytest.param([sample(0, 0.0, 0.0), sample(0.1, 0.05, 0.0, 76), sample(0.2, 0.0, 0.0)], "one wheel",
                 id="one_wheel_only"),
]


@pytest.mark.parametrize("samples, expect", TURNED_REFUSED)
def test_wheels_turned_refuses_an_answer_that_is_neither_yes_nor_no(samples, expect):
    with pytest.raises(md.SweepError, match=expect) as info:
        md.wheels_turned(samples)
    print(f"REFUSED: {info.value}")


def test_wheels_turned():
    moving = [sample(0, 0.0, 0.0), sample(0.1, -0.046, 0.045, 62), sample(0.2, -0.002, 0.002)]
    assert md.wheels_turned(moving) is True
    creeping = [sample(0, 0.0, 0.0, 25), sample(0.5, 0.0, 0.0, 25), sample(1.0, 9e-5, 9e-5)]
    assert md.wheels_turned(creeping) is False
    apart = [sample(0, 0.05, 0.0, 76), sample(0.1, 0.0, 0.05, 76)]  # never both at one sample
    with pytest.raises(md.SweepError, match="one wheel"):
        md.wheels_turned(apart)


def test_standing_needs_pwm_zero_and_both_wheels_slower_than_the_threshold():
    assert md.standing(sample(0, 5e-5, -5e-5)) is True
    assert md.standing(sample(0, 0.0, 0.0, pwm=25)) is False
    assert md.standing(sample(0, 2e-4, 0.0)) is False


def test_the_thresholds_separate_the_model_of_every_emulated_car():
    """The slowest turning wheel of each emulated car (steady state at pwm_start, its slower side) is far above
    TURNING_MPS, and TURNING_MPS is far above STANDING_MPS."""
    for robot_id in ("camera_01", "lidar_01", "gripper_01"):
        f = {k: v["value"] for k, v in body.resolve(REPO / "robots", robot_id, "laptop", for_emulator=True).items()}
        slowest = min(f["drive.left_gain"], f["drive.right_gain"]) * f["drive.top_speed_mps"] * (
            f["drive.pwm_start"] - f["drive.pwm_dead"]) / (f["drive.pwm_max"] - f["drive.pwm_dead"])
        print(f"{robot_id}: slowest turning wheel {slowest:.4f} m/s")
        assert slowest > 3 * md.TURNING_MPS
    assert md.TURNING_MPS >= 50 * md.STANDING_MPS


def truth(t, vl, vr, pwm, car=CAR, blocked=False):
    wheel_cmd = {"left_pwm": pwm, "right_pwm": pwm}
    return {"t": t, "cars": {car: {"v_left": vl, "v_right": vr, "blocked": blocked, "wheel_cmd": wheel_cmd}}}


class FakeControl:
    """Scripted emulator truth: one truth object per call, the last one repeated."""

    def __init__(self, truths, fail=None):
        self.truths, self.fail, self.calls, self.closed = list(truths), fail, [], False

    def call(self, op, **arguments):
        self.calls.append(op)
        if self.fail:
            raise TimeoutError(self.fail)
        return self.truths[0] if op == "truth" else {"cars": [CAR]}

    def truth(self):
        self.calls.append("truth")
        if self.fail:
            raise TimeoutError(self.fail)
        return self.truths.pop(0) if len(self.truths) > 1 else self.truths[0]

    def close(self):
        self.closed = True


def emulated_source(truths, **kwargs):
    return md.EmulatedSource(FakeControl(truths, **kwargs), CAR, period_s=0.001, stand_timeout_s=0.5)


def test_emulated_source_refuses_truth_of_another_shape():
    with md.EmulatedSource(FakeControl([{"t": 0.0, "cars": {}}]), CAR, period_s=0.001) as source:
        source.begin(STEP)
        with pytest.raises(md.SweepError, match="emulator truth"):
            source.answer(STEP)


def test_emulated_source_refuses_a_car_that_never_stands():
    with emulated_source([truth(0.0, 0.0, 0.0, 0), truth(0.1, 0.07, 0.07, 76)]) as source:
        source.begin(STEP)
        with pytest.raises(md.SweepError, match="did not stand still"):
            source.answer(STEP)


def test_emulated_source_refuses_a_step_on_which_the_car_was_blocked():
    """A blocked car has its wheel speeds zeroed by the emulator: that is not a "no"."""
    with emulated_source([truth(0.0, 0.0, 0.0, 0), truth(0.1, 0.0, 0.0, 76, blocked=True),
                          truth(1.2, 0.0, 0.0, 0)]) as source:
        source.begin(STEP)
        with pytest.raises(md.SweepError, match="blocked") as info:
            source.answer(STEP)
    print(f"REFUSED: {info.value}")


def test_emulated_source_refuses_when_the_emulator_does_not_answer():
    with pytest.raises(md.Refused, match="emulator") as info:
        emulated_source([truth(0.0, 0.0, 0.0, 0)], fail="no reply").approve("deadband sweep")
    print(f"REFUSED: {info.value}")


def test_emulated_source_refuses_a_car_that_moves_before_the_sweep():
    with pytest.raises(md.Refused, match="moving before the sweep"):
        emulated_source([truth(0.0, 0.07, 0.07, 76)]).approve("deadband sweep")


def test_emulated_source_answers_from_truth():
    truths = [truth(0.0, 0.0, 0.0, 0), truth(0.1, 0.03, 0.03, 76), truth(0.5, 0.075, 0.074, 76),
              truth(1.1, 0.01, 0.01, 0), truth(2.5, 5e-5, 5e-5, 0)]
    with emulated_source(truths) as source:
        source.approve("deadband sweep")
        source.begin(STEP)
        turned, detail = source.answer(STEP)
    assert turned is True
    assert "pwm 76/76" in detail and "0.0750/0.0740" in detail
    still = [truth(0.0, 0.0, 0.0, 0), truth(0.5, 0.0, 0.0, 25), truth(1.5, 0.0, 0.0, 0)]
    with emulated_source(still) as source:
        source.begin(STEP)
        assert source.answer(STEP)[0] is False
    assert source.evidence == "emulated" and source.method.startswith("emulated")


# ------------------------------------------------------------------------------------- the operator


def test_operator_source_needs_the_literal_go_line():
    for text in ("", "yes\n", "Go\n", " go\n", "go now\n"):
        out = Out()
        with pytest.raises(md.Refused, match="no 'go'") as info:
            md.OperatorSource(io.StringIO(text), out).approve("lidar_01 deadband sweep 0.30 m/s 1.0 s")
        print(f"REFUSED ({text!r}): {info.value}")
        assert out.lines[0] == "MOTION REQUEST: lidar_01 deadband sweep 0.30 m/s 1.0 s"
    md.OperatorSource(io.StringIO("go\n"), Out()).approve("x")
    md.OperatorSource(io.StringIO("go\r\n"), Out()).approve("x")


def test_operator_source_reads_y_or_n_after_each_step_and_refuses_anything_else():
    source = md.OperatorSource(io.StringIO("go\ny\nn\nmaybe\n"), io.StringIO().write)
    source.approve("x")
    assert source.answer(STEP) == (True, "operator: y")
    assert source.answer(STEP) == (False, "operator: n")
    with pytest.raises(md.Refused, match="y or n"):
        source.answer(STEP)
    with pytest.raises(md.Refused, match="y or n"):
        md.OperatorSource(io.StringIO("go\n"), io.StringIO().write).answer(STEP)  # EOF
    assert source.evidence == "measured"


def test_motion_request_names_the_car_the_fastest_wheel_and_the_move_time():
    assert md.motion_request("lidar_01", 0.2032).startswith("lidar_01 deadband sweep 0.30 m/s 1.0 s")


# ------------------------------------------------------------------------------------- which path a car takes


@pytest.mark.parametrize("profile, emulated, expect", [
    pytest.param("desktop", True, "emulated path does not exist on the desktop", id="desktop_emulated"),
    pytest.param("laptop", False, "the laptop profile has only emulated cars", id="laptop_real"),
])
def test_choose_evidence_refuses_a_mixed_profile(profile, emulated, expect):
    with pytest.raises(md.Refused, match=expect) as info:
        md.choose_evidence(profile, emulated)
    print(f"REFUSED: {info.value}")


def test_choose_evidence():
    assert md.choose_evidence("laptop", True) == "emulated"
    assert md.choose_evidence("desktop", False) == "measured"


# ------------------------------------------------------------------------------------- the driver: refusals


def test_run_sweep_refuses_a_guard_with_a_floor_before_anything_is_published():
    guard = FakeGuard(floor=0.15)
    with pytest.raises(md.Refused, match="floor_mps 0.15") as info:
        run_sweep(guard)
    print(f"REFUSED: {info.value}")
    assert guard.published == []


def test_run_sweep_refuses_a_guard_that_is_not_idle():
    guard = FakeGuard(modes=["override"] * 20)
    with pytest.raises(md.Refused, match="override"):
        run_sweep(guard)
    assert guard.published == []


def test_run_sweep_refuses_without_approval_and_publishes_nothing():
    guard = FakeGuard()
    with pytest.raises(md.Refused, match="said no"):
        run_sweep(guard, FakeSource(approve=False))
    assert guard.published == []


@pytest.mark.parametrize("read_as, expect", [
    pytest.param(ar.ReadResult(md.STATE_TOPIC, None, True, 9000), r"came back truncated \(9000 bytes\)",
                 id="truncated"),
    pytest.param(ar.ReadResult(md.STATE_TOPIC, {"data": "{mode: idle"}, False, None), "not a std_msgs/String of JSON",
                 id="not_json"),
    pytest.param(ar.ReadResult(md.STATE_TOPIC, {"data": "[]"}, False, None), "not a guard_state document",
                 id="not_g1"),
])
def test_run_sweep_refuses_a_guard_state_it_cannot_read(read_as, expect):
    guard = FakeGuard(read_as=read_as)
    with pytest.raises(md.SweepError, match=expect) as info:
        run_sweep(guard)
    print(f"REFUSED: {info.value}")
    assert guard.published == []


def test_run_sweep_refuses_a_guard_that_stays_busy():
    guard = FakeGuard(modes=["timed"] * 20)
    with pytest.raises(md.Refused, match="stayed in mode timed for 5 s") as info:
        run_sweep(guard)
    print(f"REFUSED: {info.value}")
    assert guard.published == [] and guard.reads == 11


def test_run_sweep_refuses_a_refused_priming_stop():
    guard = FakeGuard(refuse_stops="estop_latched")
    with pytest.raises(md.Refused, match="refused the priming stop: estop_latched"):
        run_sweep(guard)
    assert guard.moves() == []


def test_run_sweep_keeps_its_failure_when_the_stop_after_it_fails():
    guard, out = FakeGuard(lifted=True, fail_stops=True), Out()
    with pytest.raises(md.SweepError, match="lifted"):
        run_sweep(guard, out=out)
    assert guard.moves() == [(0.05, 0.0)] and guard.published[-1]["v"] == 0.05
    assert out.lines[-1].startswith("note: the stop after the failure was not sent: AgenticRosError(")


def test_run_sweep_refuses_a_guard_that_never_sees_the_priming_stop():
    guard = FakeGuard(lose=100)
    with pytest.raises(md.Refused, match="never showed"):
        run_sweep(guard)
    assert guard.moves() == []


@pytest.mark.parametrize("guard, expect", [
    pytest.param(lambda: FakeGuard(lifted=True), "lifted", id="lifted"),
    pytest.param(lambda: FakeGuard(capped=True), "capped", id="capped"),
    pytest.param(lambda: FakeGuard(status="cancelled"), "ended cancelled", id="cancelled"),
])
def test_run_sweep_refuses_a_step_the_guard_changed(guard, expect):
    guard = guard()
    with pytest.raises(md.Refused, match=expect):
        run_sweep(guard)
    assert guard.moves()[0] == (0.05, 0.0)
    assert guard.published[-1]["v"] == 0.0 and guard.published[-1]["w"] == 0.0  # the stop on the way out


def test_run_sweep_refuses_non_monotonic_answers():
    with pytest.raises(md.Refused, match="non-monotonic"):
        run_sweep(FakeGuard(), FakeSource(answer=lambda step: step.v == 0.15))


def test_run_sweep_refuses_an_axis_without_a_yes():
    guard = FakeGuard()
    with pytest.raises(md.Refused, match="not found") as info:
        run_sweep(guard, FakeSource(answer=lambda step: step.axis == "v" and step.v >= 0.15))
    print(f"REFUSED: {info.value}")
    assert len(guard.moves()) == 4 + 18


# ------------------------------------------------------------------------------------- the driver: a run


def test_run_sweep_waits_out_an_estop_then_primes_and_sweeps_in_order():
    guard, source, out = FakeGuard(modes=["estop", "estop"]), FakeSource(), Out()
    v_start, w_start, answers = run_sweep(guard, source, out=out)
    assert (v_start, w_start) == (0.15, 1.2)
    assert guard.published[0]["v"] == 0.0 and guard.published[0]["w"] == 0.0  # the priming stop comes first
    assert guard.moves() == [(v, 0.0) for v in (0.05, 0.1, 0.15, 0.2)] + [
        (0.0, round(0.1 * k, 1)) for k in range(3, 14)]
    seqs = [m["seq"] for m in guard.published]
    assert seqs == sorted(set(seqs))
    assert all(m["duration_s"] == 1.0 for m in guard.published[1:])
    assert [a.turned for a in answers] == [a.turned for a in EXPECTED_ANSWERS]
    assert [c[0] for c in source.calls if c != "close"][:2] == ["approve", "begin"]
    print(out.text())
    assert out.lines[2].startswith("step v=0.15 w=0 seq=") and out.lines[2].endswith(": yes - test answer")


def test_run_sweep_reads_until_the_guard_ends_the_move():
    guard = FakeGuard(active_reads=2)
    assert run_sweep(guard)[:2] == (0.15, 1.2)
    assert guard.reads == 1 + 1 + 2 * 15  # first read, the priming stop, two reads per step


def test_run_sweep_stops_waiting_when_the_guard_refuses_the_move():
    guard = FakeGuard(refuse_moves="estop_latched")
    with pytest.raises(md.SweepError, match="refused this step's timed move: estop_latched"):
        run_sweep(guard)
    assert guard.reads == 3 and guard.moves() == [(0.05, 0.0)]


def test_run_sweep_primes_again_after_a_lost_message():
    guard = FakeGuard(lose=1)
    assert run_sweep(guard)[:2] == (0.15, 1.2)
    assert [m["v"] for m in guard.published[:2]] == [0.0, 0.0]


# ------------------------------------------------------------------------------------- the overlay block


def test_with_block_refuses_malformed_markers_and_a_facts_mapping_that_is_not_last():
    lines = md.block_lines(md.deadband_facts(result()))
    base = "schema: hive.body-emulated.v1\nrobot_id: lidar_01\nfacts:\n  drive.pwm_start: {value: 60}\n"
    bad = {
        "begin_without_end": base + md.BEGIN_MARK + "\n",
        "two_blocks": base + "\n".join(lines * 2) + "\n",
        "facts_not_last": base + "notes: later\n",
        "no_facts": "schema: hive.body-emulated.v1\n",
    }
    for name, text in bad.items():
        with pytest.raises(md.Refused) as info:
            md.with_block(text, lines)
        print(f"REFUSED ({name}): {info.value}")


def test_with_block_appends_then_replaces_in_place():
    base = "schema: hive.body-emulated.v1\nrobot_id: lidar_01\nfacts:\n  drive.pwm_start: {value: 60}\n\n"
    first = md.with_block(base, md.block_lines(md.deadband_facts(result())))
    assert first.startswith(base.rstrip("\n") + "\n" + md.BEGIN_MARK + "\n")
    assert first.endswith(md.END_MARK + "\n")
    second = md.with_block(first, md.block_lines(md.deadband_facts(result(v=0.2, w=1.3))))
    assert second.count(md.BEGIN_MARK) == 1 and "value: 0.2\n" in second and "value: 0.15\n" not in second


def test_deadband_facts_notes():
    facts = md.deadband_facts(result())
    assert [facts[k]["value"] for k in KEYS] == [0.15, 1.2, 0.15]
    assert all(list(facts[k]) == ["value", "evidence"] for k in KEYS)  # hive.body.v1: nested evidence
    notes = {k: facts[k]["evidence"]["note"] for k in KEYS}
    assert all(facts[k]["evidence"]["class"] == "emulated" and notes[k].startswith("ASSUMED") for k in KEYS)
    assert all("source" not in facts[k]["evidence"] for k in KEYS)
    assert "v (m/s): 0.05 n, 0.1 n, 0.15 y, 0.2 y" in notes[KEYS[0]]
    assert "w (rad/s): 0.3 n," in notes[KEYS[1]] and "1.2 y, 1.3 y" in notes[KEYS[1]]
    assert "max(v_start 0.15, w_start 1.2 * wheel_base 0.2032 / 2 = 0.12192) = 0.15" in notes[KEYS[2]]
    assert all(DATE in notes[k] for k in KEYS)
    measured = md.deadband_facts(result("measured"))
    evidence = {k: measured[k]["evidence"] for k in KEYS}
    assert all(evidence[k]["class"] == "measured" and DATE in evidence[k]["source"] for k in KEYS)
    assert "operator answers v (m/s): 0.05 n" in evidence[KEYS[0]]["source"]


def test_block_lines_write_the_nested_evidence_of_hive_body_v1():
    lines = md.block_lines(md.deadband_facts(result("measured")))
    assert lines[0] == md.BEGIN_MARK and lines[-1] == md.END_MARK
    assert lines[1:5] == [f"  {KEYS[0]}:", "    value: 0.15", "    evidence:", "      class: measured"]
    assert lines[5] == "      source: >-" and lines[6].startswith("        scripts/measure_deadband.py, ")
    assert not any(line.startswith("    evidence: ") for line in lines)
    assert max(len(line) for line in lines) <= md.MAX_LINE


# ------------------------------------------------------------------------------------- writing: refusals


def mixed_result():
    operator_answer = md.StepAnswer(md.Step("w", 0.0, 1.2, 9), True, "measured", "x")
    return md.Commissioning(**{**result().__dict__, "answers": answers_of({"v": [(0.15, True)]}) + (operator_answer,)})


@pytest.mark.parametrize("make, profile, kind, expect", [
    pytest.param(lambda: result("emulated"), "desktop", "measured", "emulated answers are never written to "
                 "robots/lidar_01.measured.yaml", id="truth_to_measured"),
    pytest.param(lambda: result("measured"), "laptop", "emulated", "measured answers are never written to "
                 "robots/lidar_01.emulated.yaml", id="operator_to_emulated"),
    pytest.param(mixed_result, "laptop", "emulated", "mixes evidence classes", id="mixed_answers"),
    pytest.param(lambda: result("emulated"), "desktop", "emulated", "profile desktop writes "
                 "robots/lidar_01.measured.yaml, never robots/lidar_01.emulated.yaml", id="emulated_on_desktop"),
    pytest.param(lambda: result("measured"), "laptop", "measured", "profile laptop writes", id="measured_on_laptop"),
])
def test_overlay_update_refuses_mixed_evidence_classes(tmp_path, make, profile, kind, expect):
    folder = robots_copy(tmp_path)
    before = (folder / f"{CAR}.emulated.yaml").read_bytes()
    measured = file_bytes(folder / f"{CAR}.measured.yaml")
    with pytest.raises(md.Refused, match=expect) as info:
        md.overlay_update(folder, CAR, make(), profile, kind)
    print(f"REFUSED: {info.value}")
    assert (folder / f"{CAR}.emulated.yaml").read_bytes() == before
    assert file_bytes(folder / f"{CAR}.measured.yaml") == measured


def test_overlay_update_refuses_a_result_that_does_not_validate(tmp_path):
    folder = robots_copy(tmp_path)
    before = sorted((p.name, p.read_bytes()) for p in folder.iterdir() if p.is_file())
    bad = md.Commissioning(**{**result().__dict__, "wheel_start": -0.15})
    with pytest.raises(md.Refused, match=r"value must be > 0, got -0\.15") as info:
        md.overlay_update(folder, CAR, bad, "laptop", "emulated")
    print(f"REFUSED: {info.value}")
    assert sorted((p.name, p.read_bytes()) for p in folder.iterdir() if p.is_file()) == before


@pytest.mark.parametrize("change, expect", [
    pytest.param({"wheel_start": float("nan")}, r"would not validate: .*value must be a finite number, got str 'nan'",
                 id="nan_is_not_a_yaml_float"),
    pytest.param({"method": "emulated test\nanswers"}, "does not read back as written", id="note_does_not_fold_back"),
])
def test_overlay_update_refuses_text_that_does_not_validate_or_read_back(tmp_path, change, expect):
    folder = robots_copy(tmp_path)
    before = sorted((p.name, p.read_bytes()) for p in folder.iterdir() if p.is_file())
    with pytest.raises(md.Refused, match=expect) as info:
        md.overlay_update(folder, CAR, md.Commissioning(**{**result().__dict__, **change}), "laptop", "emulated")
    print(f"REFUSED: {info.value}")
    assert sorted((p.name, p.read_bytes()) for p in folder.iterdir() if p.is_file()) == before


def test_overlay_update_refuses_when_the_resolved_facts_are_not_the_block(tmp_path, monkeypatch):
    """The block must decide the facts on the profile it is read on; a resolve that gives anything else refuses."""
    folder = robots_copy(tmp_path)
    real = body.resolve

    def resolve(robots_dir, robot_id, profile, for_emulator=False):
        facts = real(robots_dir, robot_id, profile, for_emulator=for_emulator)
        return {**facts, KEYS[2]: {**facts[KEYS[2]], "value": 0.2}}

    monkeypatch.setattr(md.body, "resolve", resolve)
    with pytest.raises(md.Refused, match="another file decides deadband.wheel_start_mps") as info:
        md.overlay_update(folder, CAR, result(), "laptop", "emulated")
    print(f"REFUSED: {info.value}")


def test_overlay_update_refuses_a_floor_the_guard_would_refuse(tmp_path):
    folder = robots_copy(tmp_path)
    before = (folder / f"{CAR}.emulated.yaml").read_bytes()
    too_high = md.Commissioning(**{**result().__dict__, "wheel_start": 0.35})
    with pytest.raises(md.Refused, match="wheel_start_mps 0.35 is above v_max_mps 0.3") as info:
        md.overlay_update(folder, CAR, too_high, "laptop", "emulated", params=laptop_params())
    print(f"REFUSED: {info.value}")
    assert (folder / f"{CAR}.emulated.yaml").read_bytes() == before


def test_overlay_update_refuses_a_block_another_file_shadows(tmp_path):
    """B0: a self-measured floor of the laptop profile wins over the emulated block, which then decides nothing."""
    folder = robots_copy(tmp_path)
    floor = {"value": 0.12, "evidence": {"class": "self_measured", "method": "test sweep",
                                         "data": "runs/calib/test/floor.jsonl", "date": "2026-12-03T12:00:00Z",
                                         "by": CAR}}
    (folder / f"{CAR}.self.yaml").write_text(yaml.safe_dump(
        {"schema": "hive.body-self.v1", "robot_id": CAR, "profile": "laptop", "facts": {KEYS[2]: floor}},
        sort_keys=False), encoding="utf-8")
    with pytest.raises(md.Refused, match=f"on profile laptop another file decides {KEYS[2]}") as info:
        md.overlay_update(folder, CAR, result(), "laptop", "emulated")
    print(f"REFUSED: {info.value}")


def test_a_desktop_measured_block_and_a_laptop_emulated_block_never_meet(tmp_path):
    """B1: the measured overlay applies on the desktop only, the emulated one on the laptop only."""
    folder = robots_copy(tmp_path)
    path, text = md.overlay_update(folder, CAR, result("measured"), "desktop", "measured")
    md.write_atomic(path, text)
    path, text = md.overlay_update(folder, CAR, result(), "laptop", "emulated")
    md.write_atomic(path, text)
    assert [body.resolve(folder, CAR, p)[KEYS[2]]["evidence"] for p in ("desktop", "laptop")] == ["measured",
                                                                                               "emulated"]


# ------------------------------------------------------------------------------------- writing: a run


def test_overlay_update_validates_and_write_atomic_replaces_only_that_file(tmp_path):
    folder = robots_copy(tmp_path)
    others = {p.name: p.read_bytes() for p in folder.iterdir() if p.is_file() and p.name != f"{CAR}.emulated.yaml"}
    original = (folder / f"{CAR}.emulated.yaml").read_text(encoding="utf-8")
    path, text = md.overlay_update(folder, CAR, result(), "laptop", "emulated", params=laptop_params())
    assert path == folder / f"{CAR}.emulated.yaml"
    md.write_atomic(path, text)
    assert path.read_text(encoding="utf-8") == text and text.startswith(original.rstrip("\n") + "\n")
    assert {p.name: p.read_bytes() for p in folder.iterdir() if p.is_file() and p.name != path.name} == others
    facts = body.resolve(folder, CAR, "laptop")
    assert [(facts[k]["value"], facts[k]["evidence"]) for k in KEYS] == [(0.15, "emulated"), (1.2, "emulated"),
                                                                        (0.15, "emulated")]
    assert body.resolve(folder, CAR, "desktop")[KEYS[2]]["evidence"] == "unknown"
    assert max(len(line) for line in text.splitlines()) <= 120


def test_running_twice_gives_the_same_file_except_for_the_date(tmp_path):
    folder = robots_copy(tmp_path)
    path, first = md.overlay_update(folder, CAR, result(date="2026-11-17"), "laptop", "emulated")
    md.write_atomic(path, first)
    _, second = md.overlay_update(folder, CAR, result(date="2026-11-18"), "laptop", "emulated")
    assert first != second and second.replace("2026-11-18", "2026-11-17") == first


def test_overlay_update_adds_the_block_to_the_cars_observed_overlay(tmp_path):
    """B1: the real car's measured overlay already holds observed facts; the block is added, they are kept."""
    folder = robots_copy(tmp_path)
    original = (folder / f"{CAR}.measured.yaml").read_text(encoding="utf-8")
    path, text = md.overlay_update(folder, CAR, result("measured"), "desktop", "measured")
    assert path == folder / f"{CAR}.measured.yaml" and text.startswith(original.rstrip("\n") + "\n")
    md.write_atomic(path, text)
    facts = body.resolve(folder, CAR, "desktop")
    assert facts[KEYS[2]]["evidence"] == "measured" and facts["lidar.rate_hz"]["evidence"] == "observed"


def test_overlay_update_creates_a_measured_overlay(tmp_path):
    folder = robots_copy(tmp_path)
    (folder / f"{CAR}.measured.yaml").unlink(missing_ok=True)  # a car with no measured overlay yet
    path, text = md.overlay_update(folder, CAR, result("measured"), "desktop", "measured")
    assert path == folder / f"{CAR}.measured.yaml" and not path.exists()
    md.write_atomic(path, text)
    assert body.validate_measured(body.load_measured(folder, CAR), CAR) == []
    assert text.startswith(f"# Measured overlay (wins over the body file) of {CAR}, schema hive.body-measured.v1")
    facts = body.resolve(folder, CAR, "desktop")
    assert [(facts[k]["value"], facts[k]["evidence"]) for k in KEYS] == [(0.15, "measured"), (1.2, "measured"),
                                                                        (0.15, "measured")]


def test_write_atomic_leaves_no_temp_file(tmp_path):
    target = tmp_path / "x.yaml"
    md.write_atomic(target, "a: 1\n")
    target.chmod(0o640)
    md.write_atomic(target, "a: 2\n")
    assert [p.name for p in tmp_path.iterdir()] == ["x.yaml"] and target.read_text() == "a: 2\n"
    assert target.stat().st_mode & 0o777 == 0o640


def test_write_atomic_that_fails_leaves_the_file_and_no_temp_file(tmp_path, monkeypatch):
    target = tmp_path / "x.yaml"
    target.write_text("a: 1\n")

    def replace(src, dst):
        raise OSError("no space left on device")

    monkeypatch.setattr(md.os, "replace", replace)
    with pytest.raises(OSError, match="no space left"):
        md.write_atomic(target, "a: 2\n")
    assert [p.name for p in tmp_path.iterdir()] == ["x.yaml"] and target.read_text() == "a: 1\n"


# ------------------------------------------------------------------------------------- the CLI


def temp_root(tmp_path):
    """What main() reads: both fleet files (desktop: filled in, no placeholders), robots/ (the caps are in the
    bodies) and arena/ (A6: a slam car's goal fence is the arena boundary)."""
    root = tmp_path / "root"
    root.mkdir()
    shutil.copy(REPO / "fleet.laptop.yaml", root)
    shutil.copytree(REPO / "arena", root / "arena")
    desktop = yaml.safe_load((REPO / "fleet.desktop.yaml").read_text(encoding="utf-8"))
    for n, robot in enumerate(desktop["robots"]):
        robot.update({"ip": f"192.168.50.{11 + n}", "placeholder": False})
    (root / "fleet.desktop.yaml").write_text(yaml.safe_dump(desktop, sort_keys=False), encoding="utf-8")
    robots_copy(root)
    return root


def laptop_params():
    return car_params.resolve(REPO, CAR, "laptop")


def cli(root, argv, profile="laptop", guard=None, source=None):
    guard = guard or FakeGuard()
    source = source or FakeSource("emulated" if profile == "laptop" else "measured")
    out = Out()
    status = md.main([*argv, "--root", str(root)], environ={"HIVE_FLEET": profile}, make_client=lambda *_: guard,
                     make_source=lambda *_: source, stdin=io.StringIO(""), out=out, today=lambda: DATE)
    print(out.text())
    return status, out.text(), guard


def test_cli_usage_errors_exit_2(tmp_path):
    with pytest.raises(SystemExit) as info:
        md.main([], environ={})
    assert info.value.code == 2


@pytest.mark.parametrize("robot_id, expect", [("tank_07", "unknown robot id"), ("Lidar_01", "unknown robot id")])
def test_cli_refuses_an_unknown_robot(tmp_path, robot_id, expect):
    status, out, guard = cli(temp_root(tmp_path), [robot_id])
    assert status == 1 and expect in out and guard.published == []


def test_cli_refuses_a_guard_with_a_floor_and_writes_nothing(tmp_path):
    root = temp_root(tmp_path)
    before = (root / "robots" / f"{CAR}.emulated.yaml").read_bytes()
    status, out, guard = cli(root, [CAR, "--dry-run"], guard=FakeGuard(floor=0.1))
    assert status == 1 and f"DEADBAND {CAR}: REFUSED" in out and "floor_mps 0.1" in out
    assert guard.published == [] and (root / "robots" / f"{CAR}.emulated.yaml").read_bytes() == before


def test_cli_dry_run_writes_nothing(tmp_path):
    root = temp_root(tmp_path)
    before = (root / "robots" / f"{CAR}.emulated.yaml").read_bytes()
    status, out, _ = cli(root, [CAR, "--dry-run"])
    assert status == 0 and f"DEADBAND {CAR}: DRY RUN" in out
    assert (root / "robots" / f"{CAR}.emulated.yaml").read_bytes() == before


def test_cli_writes_the_emulated_overlay_on_the_laptop(tmp_path):
    root = temp_root(tmp_path)
    measured = file_bytes(root / "robots" / f"{CAR}.measured.yaml")
    status, out, guard = cli(root, [CAR])
    assert status == 0 and f"DEADBAND {CAR}: WRITTEN robots/{CAR}.emulated.yaml (emulated)" in out
    facts = body.resolve(root / "robots", CAR, "laptop")
    assert [facts[k]["value"] for k in KEYS] == [0.15, 1.2, 0.15]
    assert car_params.resolve(root, CAR, "laptop")["wheel_start_mps"] == {"value": 0.15, "evidence": "emulated"}
    assert file_bytes(root / "robots" / f"{CAR}.measured.yaml") == measured


def test_cli_reports_a_write_that_fails(tmp_path, monkeypatch):
    root = temp_root(tmp_path)

    def write_atomic(path, text):
        raise OSError("read-only file system")

    monkeypatch.setattr(md, "write_atomic", write_atomic)
    status, out, _ = cli(root, [CAR])
    assert status == 1 and f"REFUSED - cannot write robots/{CAR}.emulated.yaml: read-only file system" in out


def test_cli_writes_the_measured_overlay_on_the_desktop_from_operator_answers(tmp_path):
    root = temp_root(tmp_path)
    before = (root / "robots" / f"{CAR}.emulated.yaml").read_bytes()
    source = md.OperatorSource(io.StringIO("go\n" + "n\nn\ny\ny\n" + "n\n" * 9 + "y\ny\n"), io.StringIO().write)
    status, out, guard = cli(root, [CAR], profile="desktop", source=source)
    assert status == 0 and f"DEADBAND {CAR}: WRITTEN robots/{CAR}.measured.yaml (measured)" in out
    assert (root / "robots" / f"{CAR}.emulated.yaml").read_bytes() == before
    facts = body.resolve(root / "robots", CAR, "desktop")
    assert [(facts[k]["value"], facts[k]["evidence"]) for k in KEYS] == [(0.15, "measured"), (1.2, "measured"),
                                                                        (0.15, "measured")]


def test_cli_desktop_without_go_publishes_nothing(tmp_path):
    root = temp_root(tmp_path)
    measured = file_bytes(root / "robots" / f"{CAR}.measured.yaml")
    for stdin in ("", "no\n"):
        source = md.OperatorSource(io.StringIO(stdin), io.StringIO().write)
        status, out, guard = cli(root, [CAR], profile="desktop", source=source)
        assert status == 1 and guard.published == [] and "no 'go'" in out
    assert file_bytes(root / "robots" / f"{CAR}.measured.yaml") == measured


def test_cli_refuses_a_desktop_car_marked_emulated(tmp_path):
    root = temp_root(tmp_path)
    desktop = yaml.safe_load((root / "fleet.desktop.yaml").read_text(encoding="utf-8"))
    next(robot for robot in desktop["robots"] if robot["id"] == CAR)["emulated"] = True
    (root / "fleet.desktop.yaml").write_text(yaml.safe_dump(desktop, sort_keys=False), encoding="utf-8")
    status, out, guard = cli(root, [CAR], profile="desktop")
    assert status == 1 and guard.published == [] and "desktop robots must be emulated: false" in out


def test_cli_refuses_a_source_of_the_wrong_class_before_anything_moves(tmp_path):
    root = temp_root(tmp_path)
    measured = file_bytes(root / "robots" / f"{CAR}.measured.yaml")
    status, out, guard = cli(root, [CAR], source=FakeSource("measured"))
    assert status == 1 and guard.published == [] and "gives measured answers, the fleet entry needs emulated" in out
    assert file_bytes(root / "robots" / f"{CAR}.measured.yaml") == measured


def test_cli_refuses_caps_below_the_sweep_before_anything_moves(tmp_path):
    root = temp_root(tmp_path)
    body_path = root / "robots" / f"{CAR}.yaml"
    data = yaml.safe_load(body_path.read_text(encoding="utf-8"))
    body_path.write_text(yaml.safe_dump({**data, "safety": {**data["safety"], "w_max_radps": 1.5}}, sort_keys=False),
                         encoding="utf-8")
    status, out, guard = cli(root, [CAR])
    assert status == 1 and guard.published == [] and guard.reads == 0 and "above the cap w_max_radps 1.5" in out


def test_default_factories_build_the_real_client_and_sources(tmp_path, monkeypatch):
    node_dir = tmp_path / "bin"
    node_dir.mkdir()
    (node_dir / "node").write_text("#!/bin/sh\n", encoding="utf-8")
    (node_dir / "node").chmod(0o755)
    environ = {"PATH": str(node_dir), "AGENTICROS_HOME": str(tmp_path / "home")}
    params = car_params.resolve(REPO, CAR, "laptop")
    client = md.real_client(REPO, params, "laptop", tmp_path / "run", environ)
    assert isinstance(client, ar.AgenticRos) and client.robot_id == CAR
    assert md.agenticros_server(environ) == tmp_path / "home" / "synapse" / "packages" / "synapse-claude-code" / \
        "dist" / "index.js"
    operator = md.real_source("measured", CAR, REPO, io.StringIO(), io.StringIO().write)
    assert isinstance(operator, md.OperatorSource)
    control = FakeControl([truth(0.0, 0.0, 0.0, 0)])
    monkeypatch.setattr(md, "open_control", lambda root: control)
    with md.real_source("emulated", CAR, REPO, io.StringIO(), io.StringIO().write) as emulated:
        assert isinstance(emulated, md.EmulatedSource) and emulated.evidence == "emulated"
    assert control.closed


def test_real_client_refuses_without_node(tmp_path):
    with pytest.raises(md.Refused, match="node is not on PATH"):
        md.real_client(REPO, laptop_params(), "laptop", tmp_path / "run", {"PATH": str(tmp_path)})
