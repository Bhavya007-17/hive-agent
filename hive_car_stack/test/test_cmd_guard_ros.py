"""Integration tests of the cmd guard node (hive_car_stack.cmd_guard) in ROS domains 71 and 72.

The guard runs as a subprocess (`python -m hive_car_stack.cmd_guard --params <file>`): one guard for the whole
module in domain 71 with a hand-written params file (floor 0.15 m/s), and short-lived extra guards in domain 72.
A probe node in the same domain plays the car (it subscribes /cmd_vel) and the clients (it publishes the guard's
inputs); it is a test tool, not a car. Every process started here is stopped by a finalizer, also when a test
fails. Domains 71 and 72 belong to these tests; the guard binds no port.

The node's own decisions (when it ticks, when it owes exit zeros) are also checked without a ROS graph, on a
stand-in node that records what the guard publishes: a test double, not ROS.
"""
import importlib.util
import itertools
import json
import math
import os
import signal
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

import pytest

rclpy = pytest.importorskip("rclpy", reason="rclpy is not importable: source scripts/ros_local_env.sh first")

from geometry_msgs.msg import Twist  # noqa: E402
from rclpy.executors import SingleThreadedExecutor  # noqa: E402
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy  # noqa: E402
from std_msgs.msg import String  # noqa: E402

from hive_car_stack import cmd_guard  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
PACKAGE_ROOT = REPO / "hive_car_stack"
MAIN_DOMAIN, SIDE_DOMAIN = 71, 72
QOS = QoSProfile(reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.VOLATILE,
                 history=HistoryPolicy.KEEP_LAST, depth=10)
SEQ = itertools.count(1)  # the module guard remembers the last accepted seq across tests
ZERO = (0.0, 0.0)

# When the guard ends a motion. What keeps a mode ends at an exact time: the guard's receipt of the last direct
# message + the deadman time, of a timed command + its duration, of an estop + the latch time. The guard's 20 ms
# watch ticks at its first turn at or after that time, so the end goes out up to WATCH_S later; on top come two
# deliveries across the domain and the scheduling of both processes, DELIVERY_S together. An accepted timed move goes
# out at once, so it starts at its time too. Measured on this WSL2 laptop, 30 trials of each kind at random phase: an
# end arrived at most 0.022 s after its exact time, watch delay and deliveries together (0.421 s after the last
# direct message, 0.522 s after a 0.5 s timed command, latch 1.020 s), and a timed move's first message at most
# 0.002 s after the command, so DELIVERY_S leaves about 0.05 s of headroom for scheduling. Without the watch, ends
# came up to 0.101 s late.
DEADMAN_S, TIMED_S, LATCH_S, WATCH_S = 0.4, 0.5, 1.0, 0.02
DELIVERY_S = 0.05
# The probe reads its clock after publish() returns, so the guard may have received the message a little earlier.
CLOCK_SKEW_S = 0.02

# A guard whose nav callback raises: started with `python -c`, it shows what an exception in a callback does.
FAULTY_GUARD = """
import sys
from hive_car_stack import cmd_guard, guard_core

def on_nav(*_):
    raise RuntimeError("injected test fault in a callback")

guard_core.on_nav = on_nav
sys.exit(cmd_guard.main(sys.argv[1:]))
"""


# ------------------------------------------------------------------------------------------- helpers


def write_params(path, **changes):
    doc = {"schema": "hive.guard-params.v1", "robot_id": "robot_a", "cmd_vel_topic": "/cmd_vel", "v_max_mps": 0.30,
           "w_max_radps": 2.0, "wheel_base_m": 0.2032, "wheel_start_mps": 0.15}
    path.write_text(json.dumps({**doc, **changes}))
    return path


def wait_for(what, predicate, timeout):
    """Deadline loop: the first truthy value of predicate(), else a failure naming what was awaited."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        value = predicate()
        if value:
            return value
        time.sleep(0.02)
    raise AssertionError(f"timed out after {timeout} s waiting for {what}")


def pace_until(t):
    """Pacing for streams and observation windows (not a readiness check)."""
    while time.monotonic() < t:
        time.sleep(min(0.01, max(t - time.monotonic(), 0.0)))


def tail(path, lines=25):
    return "\n".join(Path(path).read_text(errors="replace").splitlines()[-lines:])


def is_zero(msg):
    return msg[1:] == (0.0, 0.0)


def moving(msgs):
    return [m for m in msgs if not is_zero(m)]


def twist_msg(v, w):
    msg = Twist()
    msg.linear.x, msg.angular.z = float(v), float(w)
    return msg


def timed_msg(v, w, duration_s, seq):
    return String(data=json.dumps({"v": v, "w": w, "duration_s": duration_s, "seq": seq}))


class Probe:
    """One rclpy context in one domain, spun by a background thread. Records /cmd_vel and /hive/guard_state with
    their arrival times (time.monotonic()) and publishes the guard's three inputs."""

    def __init__(self, domain):
        self.context = rclpy.Context()
        rclpy.init(context=self.context, domain_id=domain)
        self.node = rclpy.create_node("guard_test_probe", context=self.context, start_parameter_services=False)
        self._lock = threading.Lock()
        self._cmd, self._states = [], []
        self.node.create_subscription(Twist, "/cmd_vel", self._on_cmd, QOS)
        self.node.create_subscription(String, "/hive/guard_state", self._on_state, QOS)
        self._pubs = {
            "timed": self.node.create_publisher(String, "/hive/cmd_vel_timed", QOS),
            "direct": self.node.create_publisher(Twist, "/hive/cmd_vel_in", QOS),
            "nav": self.node.create_publisher(Twist, "/hive/cmd_vel_nav", QOS),
        }
        self._executor = SingleThreadedExecutor(context=self.context)
        self._executor.add_node(self.node)
        self._running = True
        self._thread = threading.Thread(target=self._spin, daemon=True)
        self._thread.start()

    def _spin(self):
        while self._running:
            self._executor.spin_once(timeout_sec=0.05)

    def _on_cmd(self, msg):
        with self._lock:
            self._cmd.append((time.monotonic(), msg.linear.x, msg.angular.z))

    def _on_state(self, msg):
        with self._lock:
            self._states.append((time.monotonic(), json.loads(msg.data)))

    def cmd(self, since=0.0):
        with self._lock:
            return [m for m in self._cmd if m[0] >= since]

    def states(self, since=0.0):
        with self._lock:
            return [s for s in self._states if s[0] >= since]

    def docs(self, since=0.0):
        return [doc for _, doc in self.states(since)]

    def timed(self, v, w, duration_s, seq):
        self._pubs["timed"].publish(timed_msg(v, w, duration_s, seq))
        return time.monotonic()

    def twist(self, topic, v, w):
        self._pubs[topic].publish(twist_msg(v, w))
        return time.monotonic()

    def graph(self):
        """(nodes named hive_cmd_guard, /cmd_vel publishers, /hive/guard_state publishers) as this probe sees them."""
        names = [name for name, _ in self.node.get_node_names_and_namespaces()]
        return (names.count("hive_cmd_guard"), self.node.count_publishers("/cmd_vel"),
                self.node.count_publishers("/hive/guard_state"))

    def close(self):
        self._running = False
        self._thread.join(timeout=5)
        self._executor.shutdown()
        self.node.destroy_node()
        self.context.try_shutdown()


@dataclass(frozen=True)
class Running:
    proc: subprocess.Popen
    log: Path
    started: float


def guard_env(domain):
    pythonpath = os.pathsep.join(p for p in (str(PACKAGE_ROOT), os.environ.get("PYTHONPATH", "")) if p)
    return {**os.environ, "ROS_DOMAIN_ID": str(domain), "PYTHONPATH": pythonpath}


def stop_process(proc, sig=signal.SIGINT):
    """Signal, then a bounded wait, then SIGKILL. Returns the exit status."""
    if proc.poll() is None:
        proc.send_signal(sig)
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=10)
    return proc.returncode


@contextmanager
def guard_process(domain, params_path, log_path, command=(sys.executable, "-m", "hive_car_stack.cmd_guard")):
    """A guard subprocess for the with-block, stopped on the way out whatever happened inside."""
    with open(log_path, "w") as log:
        proc = subprocess.Popen([*command, "--params", str(params_path)], env=guard_env(domain), cwd=REPO,
                                stdout=log, stderr=subprocess.STDOUT)
    try:
        yield Running(proc, Path(log_path), time.monotonic())
    finally:
        stop_process(proc)


def wait_ready(probe, running):
    """Up = its state document arrives; a guard that exits first fails at once with its log."""
    def ready():
        if running.proc.poll() is not None:
            raise AssertionError(f"guard exited {running.proc.returncode} before it was up:\n{tail(running.log)}")
        return probe.docs(running.started)
    return wait_for("the first /hive/guard_state", ready, timeout=20)


def quiet(probe):
    """Wait until the guard reports idle and /cmd_vel has been silent for 0.5 s."""
    def calm():
        docs = probe.docs(time.monotonic() - 0.6)
        return docs and docs[-1]["mode"] == "idle" and not probe.cmd(time.monotonic() - 0.5)
    wait_for("an idle, silent guard", calm, timeout=8)


def completed(probe, since, seq):
    return any(d["mode"] == "idle" and d["last"]["timed"] == {"seq": seq, "status": "completed", "reason": None}
               for d in probe.docs(since))


@dataclass(frozen=True)
class StandInPublisher:
    """What the guard publishes on one topic, in order (test double)."""

    messages: list

    def publish(self, msg):
        self.messages.append(msg)

    def get_subscription_count(self):
        return 1

    def wait_for_all_acked(self, _timeout):
        return True


@dataclass
class StandInNode:
    """A test double for the guard's rclpy node, without a ROS graph. count_publishers answers `publishers` (the
    guard's own publisher included); the tests run the subscription callbacks and the timers by hand."""

    publishers: int = 1
    sent: dict = field(default_factory=dict)
    callbacks: dict = field(default_factory=dict)
    timers: dict = field(default_factory=dict)
    logged: list = field(default_factory=list)

    def create_publisher(self, _type, topic, _qos):
        return StandInPublisher(self.sent.setdefault(topic, []))

    def create_subscription(self, _type, topic, callback, _qos):
        self.callbacks[topic] = callback

    def create_timer(self, period, callback):
        """No timer runs: the callback is kept by its period, and the tests call it themselves."""
        self.timers[period] = callback

    def count_publishers(self, _topic):
        if isinstance(self.publishers, Exception):
            raise self.publishers
        return self.publishers

    def get_logger(self):
        return self

    def info(self, text):
        self.logged.append(text)

    warning = error = info


@dataclass
class StepClock:
    """The guard's logic clock, set by hand (test double for time.monotonic)."""

    now: float = 100.0

    def __call__(self):
        return self.now


def stand_in_guard(tmp_path, clock=time.monotonic):
    """A started guard on a stand-in node, after its three start-up zeros and one silent tick."""
    node = StandInNode()
    guard = cmd_guard.Guard(node, cmd_guard.load_params(write_params(tmp_path / "p.json")), clock=clock)
    guard.start()
    for _ in range(4):
        guard.tick()
    return node, guard


def sent_twists(node):
    return [(m.linear.x, m.angular.z) for m in node.sent["/cmd_vel"]]


def sent_modes(node):
    return [json.loads(m.data)["mode"] for m in node.sent["/hive/guard_state"]]


# ------------------------------------------------------------------------------------------- fixtures


@pytest.fixture(scope="module")
def probe():
    p = Probe(MAIN_DOMAIN)
    yield p
    p.close()


@pytest.fixture(scope="module")
def side_probe():
    p = Probe(SIDE_DOMAIN)
    yield p
    p.close()


@pytest.fixture(scope="module")
def guard(probe, tmp_path_factory):
    tmp = tmp_path_factory.mktemp("guard71")
    with guard_process(MAIN_DOMAIN, write_params(tmp / "robot_a.guard.json"), tmp / "guard.log") as running:
        wait_ready(probe, running)
        yield running
        code = stop_process(running.proc)
    assert code == 0, f"the module guard exited {code}:\n{tail(running.log)}"


# ------------------------------------------------------------------------- refusals at start-up first


def test_bad_params_file_exits_2_before_anything_ros_exists(tmp_path):
    bad = write_params(tmp_path / "bad.json", wheel_start_mps=0.5)
    cases = [(bad, "lower wheel_start_mps or raise v_max_mps"), (tmp_path / "missing.json", "cannot read")]
    for path, expect in cases:
        result = subprocess.run([sys.executable, "-m", "hive_car_stack.cmd_guard", "--params", str(path)],
                                env=guard_env(SIDE_DOMAIN), cwd=REPO, capture_output=True, text=True, timeout=30)
        print(f"REJECTED (exit {result.returncode}): {result.stderr.strip()}")
        assert result.returncode == 2
        assert expect in result.stderr
        assert [line for line in result.stderr.splitlines() if line.strip()] == [result.stderr.strip()]  # no ROS log


def test_main_in_process_refuses_bad_params_and_usage(tmp_path, capsys):
    assert cmd_guard.main(["--params", str(write_params(tmp_path / "bad.json", v_max_mps=0))]) == 2
    assert "v_max_mps must be a finite number > 0" in capsys.readouterr().err
    assert cmd_guard.main(["--params", str(tmp_path / "missing.json")]) == 2
    with pytest.raises(SystemExit) as excinfo:
        cmd_guard.main([])
    assert excinfo.value.code == 2


def test_main_refuses_ros_arguments_and_an_unset_or_bad_domain(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(cmd_guard, "run", lambda *args: pytest.fail(f"the guard started with {args}"))
    good = str(write_params(tmp_path / "good.json"))
    monkeypatch.setenv("ROS_DOMAIN_ID", str(SIDE_DOMAIN))
    assert cmd_guard.main(["--params", good, "--ros-args", "-r", "/cmd_vel:=/elsewhere"]) == 2
    err = capsys.readouterr().err
    rejections = [f"REJECTED: {err.strip()}"]
    assert "takes no ROS arguments" in err
    for value in (None, "", "seventy", "-1", "7.1", "233"):
        if value is None:
            monkeypatch.delenv("ROS_DOMAIN_ID", raising=False)
        else:
            monkeypatch.setenv("ROS_DOMAIN_ID", value)
        assert cmd_guard.main(["--params", good]) == 2, value
        err = capsys.readouterr().err
        rejections.append(f"REJECTED (ROS_DOMAIN_ID {value!r}): {err.strip()}")
        assert "ROS_DOMAIN_ID must be the car's ROS domain" in err
    print("\n".join(rejections))


def test_split_ros_arguments_reads_them_as_rcl_does():
    split = cmd_guard.split_ros_arguments
    assert split(["--params", "p.json", "--ros-args"]) == (["--params", "p.json"], [])  # what launch_ros appends
    assert split(["--params", "p.json", "--ros-args", "-r", "__node:=x"]) == (["--params", "p.json"],
                                                                              ["-r", "__node:=x"])
    assert split(["--ros-args", "-r", "a:=b", "--", "--params", "p.json"]) == (["--params", "p.json"], ["-r", "a:=b"])


def test_describe_says_whether_the_floor_is_on(tmp_path):
    on = cmd_guard.load_params(write_params(tmp_path / "on.json"))
    off = cmd_guard.load_params(write_params(tmp_path / "off.json", wheel_start_mps=None))
    assert "floor on, 0.15 m/s per wheel" in cmd_guard.describe(on, 71)
    assert "floor off (wheel_start_mps null)" in cmd_guard.describe(off, 71)


# ------------------------------------------------------------------ the node's own decisions, stand-in node

STOPS = [
    pytest.param("/hive/cmd_vel_timed", timed_msg(0.2, 0.0, 2.0, 1), timed_msg(0.0, 0.0, 1.0, 2), "idle",
                 id="timed_stop"),
    pytest.param("/hive/cmd_vel_in", twist_msg(0.2, 0.0), twist_msg(0.0, 0.0), "estop", id="direct_estop"),
    pytest.param("/hive/cmd_vel_nav", twist_msg(0.2, 0.0), twist_msg(0.0, 0.0), "idle", id="nav_zero"),
]


@pytest.mark.parametrize("topic, move, stop, mode", STOPS)
def test_node_an_accepted_stop_goes_out_at_once(tmp_path, topic, move, stop, mode):
    node, guard = stand_in_guard(tmp_path)
    node.callbacks[topic](move)
    guard.tick()  # a 10 Hz tick while the motion lasts
    before = sent_twists(node)
    assert before[-1] == (0.2, 0.0), before
    node.callbacks[topic](stop)
    assert sent_twists(node) == before + [ZERO], "a stop must not wait for the timer"
    assert sent_modes(node)[-1] == mode


def test_node_an_accepted_timed_move_goes_out_at_once_and_nothing_else_ticks(tmp_path):
    node, guard = stand_in_guard(tmp_path)
    timed = node.callbacks["/hive/cmd_vel_timed"]
    timed(timed_msg(0.2, 0.0, 2.0, 1))
    assert sent_twists(node) == [ZERO] * 3 + [(0.2, 0.0)], "an accepted timed move must go out at once"
    assert sent_modes(node)[-1] == "timed"
    timed(timed_msg(0.2, 0.0, 2.0, 1))  # the same seq again: ignored
    timed(timed_msg(0.25, 0.0, 9.0, 2))  # refused: duration out of range
    timed(String(data="not json"))  # refused
    node.callbacks["/hive/cmd_vel_in"](twist_msg(0.1, 0.0))  # a direct pulse: waits for the 10 Hz timer
    node.callbacks["/hive/cmd_vel_nav"](twist_msg(0.1, 0.0))  # a nav twist: waits for the 10 Hz timer
    assert sent_twists(node) == [ZERO] * 3 + [(0.2, 0.0)], "only an accepted timed move or a stop ticks at once"
    assert (guard.state.last_cmd.source, guard.state.last_cmd.accepted) == ("nav", True)  # accepted, yet no tick
    timed(timed_msg(-0.25, 0.0, 1.0, 3))  # a new seq replaces the move, at once
    assert sent_twists(node) == [ZERO] * 3 + [(0.2, 0.0), (-0.25, 0.0)]


WATCHED = [
    pytest.param("/hive/cmd_vel_in", twist_msg(0.2, 0.0), DEADMAN_S, id="direct_deadman"),
    pytest.param("/hive/cmd_vel_nav", twist_msg(0.2, 0.0), DEADMAN_S, id="nav_deadman"),
    pytest.param("/hive/cmd_vel_timed", timed_msg(0.2, 0.0, TIMED_S, 1), TIMED_S, id="timed_end"),
]


@pytest.mark.parametrize("topic, move, lasts", WATCHED)
def test_node_the_watch_ends_a_motion_at_its_time_and_never_ticks_otherwise(tmp_path, topic, move, lasts):
    clock = StepClock()
    node, guard = stand_in_guard(tmp_path, clock)
    assert WATCH_S in node.timers, f"no {WATCH_S} s watch timer; timers: {sorted(node.timers)}"
    watch, start = node.timers[WATCH_S], clock.now
    node.callbacks[topic](move)
    guard.tick()  # a 10 Hz tick while the motion lasts
    before = sent_twists(node)
    assert before[-1] == (0.2, 0.0), before
    end = start + lasts  # as the core computes it: the time of the input + the deadman time or the duration
    for t in (start + 0.1, end - WATCH_S, math.nextafter(end, -math.inf)):
        clock.now = t
        watch()
    assert sent_twists(node) == before, "the watch must not tick while the motion lasts"
    clock.now = end
    watch()
    assert sent_twists(node) == before + [ZERO], "the watch must end the motion at its time"
    assert sent_modes(node)[-1] == "idle"
    watch()
    assert sent_twists(node) == before + [ZERO], "the other idle zeros keep the pace of the 10 Hz timer"


def test_node_refusals_and_repeats_do_not_tick(tmp_path):
    node, guard = stand_in_guard(tmp_path)
    node.callbacks["/hive/cmd_vel_timed"](timed_msg(0.2, 0.0, 2.0, 1))  # an accepted move: out at once
    node.callbacks["/hive/cmd_vel_timed"](timed_msg(0.0, 0.0, 1.0, 2))  # a stop: one zero at once
    node.callbacks["/hive/cmd_vel_timed"](timed_msg(0.0, 0.0, 1.0, 2))  # the same seq again: ignored
    node.callbacks["/hive/cmd_vel_timed"](String(data="not json"))  # refused
    node.callbacks["/hive/cmd_vel_in"](twist_msg(float("nan"), 0.0))  # refused
    assert sent_twists(node) == [ZERO] * 3 + [(0.2, 0.0), ZERO]


def test_node_exit_zeros_only_when_the_guard_was_not_silent_and_nobody_else_drives(tmp_path):
    node, guard = stand_in_guard(tmp_path)
    guard.send_exit_zeros()
    assert sent_twists(node) == [ZERO] * 3, "an idle, silent guard sends no exit zeros"
    node.callbacks["/hive/cmd_vel_timed"](timed_msg(0.2, 0.0, 2.0, 1))  # an accepted move: out at once
    node.publishers = 2
    guard.send_exit_zeros()
    assert sent_twists(node) == [ZERO] * 3 + [(0.2, 0.0)], "no exit zeros next to a manual operator"
    node.publishers = 1
    guard.send_exit_zeros()
    assert sent_twists(node) == [ZERO] * 3 + [(0.2, 0.0)] + [ZERO] * 3
    assert any("3 exit zeros sent on /cmd_vel" in line for line in node.logged), node.logged


def test_node_exit_zeros_go_out_when_the_publisher_count_fails(tmp_path):
    """A failed count (an rcl graph error) must not leave the car with the guard's last motion: the zeros go out as
    if nobody else drove the car."""
    node, guard = stand_in_guard(tmp_path)
    node.callbacks["/hive/cmd_vel_timed"](timed_msg(0.2, 0.0, 2.0, 1))
    node.publishers = RuntimeError("injected rcl graph error")
    guard.send_exit_zeros()
    assert sent_twists(node) == [ZERO] * 3 + [(0.2, 0.0)] + [ZERO] * 3
    assert any("publisher count failed" in line for line in node.logged), node.logged


# -------------------------------------------------------------------------- the module guard, domain 71


def test_startup_sends_three_zeros_then_silence(probe, guard):
    wait_for("three start-up zeros", lambda: len(probe.cmd(guard.started)) >= 3, timeout=5)
    pace_until(time.monotonic() + 1.0)  # observation window
    assert [m[1:] for m in probe.cmd(guard.started)] == [(0.0, 0.0)] * 3


def test_timed_move_then_exactly_three_zeros_then_silence(probe, guard):
    quiet(probe)
    seq = next(SEQ)
    t0 = probe.timed(0.2, 0.0, TIMED_S, seq)
    wait_for("the move to complete", lambda: completed(probe, t0, seq), timeout=5)
    pace_until(time.monotonic() + 1.5)  # observation window: the last zeros, then silence
    msgs = probe.cmd(t0)
    motion = moving(msgs)
    # The accepted move goes out at once, then each 10 Hz tick before its end: 6 messages, or 5 when the 5th tick
    # falls at or after the end (a phase near 0.1 s plus the executor's delay).
    assert 5 <= len(motion) <= 6 and {m[1:] for m in motion} == {(0.2, 0.0)}, motion
    gaps = sorted(b[0] - a[0] for a, b in zip(motion, motion[1:]))
    assert 0.06 <= gaps[len(gaps) // 2] <= 0.14, gaps  # about 10 Hz
    after = msgs[msgs.index(motion[-1]) + 1:]
    assert [m[1:] for m in after] == [(0.0, 0.0)] * 3
    first, last, first_zero = motion[0][0] - t0, motion[-1][0] - t0, after[0][0] - t0
    print(f"timed {TIMED_S} s: first nonzero {first:.3f} s, last nonzero {last:.3f} s and first zero "
          f"{first_zero:.3f} s after the command; {len(motion)} nonzero")
    assert first <= DELIVERY_S, first
    assert last <= TIMED_S + DELIVERY_S, last
    # The car moves for the full duration; only a late first message can make the motion look shorter.
    assert TIMED_S - DELIVERY_S <= first_zero - first <= TIMED_S + WATCH_S + DELIVERY_S, first_zero - first
    assert TIMED_S - CLOCK_SKEW_S <= first_zero <= TIMED_S + WATCH_S + DELIVERY_S, first_zero
    assert time.monotonic() - after[-1][0] >= 1.0
    modes = [d["mode"] for d in probe.docs(t0)]
    assert "idle" in modes[modes.index("timed"):]
    assert probe.docs(t0)[-1]["last"]["timed"] == {"seq": seq, "status": "completed", "reason": None}


def test_floor_lifts_a_slow_command_and_a_null_floor_does_not(probe, side_probe, guard, tmp_path):
    quiet(probe)
    seq = next(SEQ)
    t0 = probe.timed(0.05, 0.0, 0.3, seq)
    wait_for("the slow move to complete", lambda: completed(probe, t0, seq), timeout=5)
    assert moving(probe.cmd(t0)) and {m[1:] for m in moving(probe.cmd(t0))} == {(0.15, 0.0)}
    with guard_process(SIDE_DOMAIN, write_params(tmp_path / "nofloor.json", wheel_start_mps=None),
                       tmp_path / "nofloor.log") as running:
        assert wait_ready(side_probe, running)[-1]["floor_mps"] is None
        t1 = side_probe.timed(0.05, 0.0, 0.3, 1)
        wait_for("the slow move to complete", lambda: completed(side_probe, t1, 1), timeout=5)
        assert {m[1:] for m in moving(side_probe.cmd(t1))} == {(0.05, 0.0)}
        assert stop_process(running.proc) == 0


def test_direct_stream_ends_with_a_zero_one_deadman_after_the_last_message(probe, guard):
    quiet(probe)
    t0 = time.monotonic()
    last = t0
    for k in range(10):
        pace_until(t0 + k / 10)
        last = probe.twist("direct", 0.2, 0.0)
    wait_for("a zero after the stream", lambda: [m for m in probe.cmd(last) if is_zero(m)], timeout=3)
    msgs = probe.cmd(t0)
    motion = moving(msgs)
    assert motion and {m[1:] for m in motion} == {(0.2, 0.0)}
    follower = msgs[msgs.index(motion[-1]) + 1]
    gap = follower[0] - last
    print(f"the zero came {gap:.3f} s after the last direct message")
    assert is_zero(follower) and DEADMAN_S - CLOCK_SKEW_S <= gap <= DEADMAN_S + WATCH_S + DELIVERY_S, gap
    assert "direct" in [d["mode"] for d in probe.docs(t0)]


def test_estop_during_a_timed_move_latches_for_a_second(probe, guard):
    quiet(probe)
    seq = next(SEQ)
    t0 = probe.timed(0.2, 0.0, 2.0, seq)
    wait_for("motion", lambda: len(moving(probe.cmd(t0))) >= 2, timeout=3)
    te = probe.twist("direct", 0.0, 0.0)
    first_zero = wait_for("a zero after the estop", lambda: [m for m in probe.cmd(te) if is_zero(m)], timeout=2)[0]
    assert first_zero[0] - te <= 0.15, first_zero[0] - te
    wait_for("mode estop", lambda: "estop" in [d["mode"] for d in probe.docs(te)], timeout=2)
    pace_until(te + 0.5)
    refused = next(SEQ)
    probe.timed(0.2, 0.0, 1.0, refused)
    wait_for("the refusal inside the latch", lambda: any(
        d["last"]["cmd"] == {"source": "timed", "seq": refused, "accepted": False, "reason": "estop_latched",
                             "v_req": 0.2, "w_req": 0.0, "v_out": None, "w_out": None, "capped": None,
                             "lifted": None} for d in probe.docs(te)), timeout=2)
    idle_at = wait_for("idle after the latch", lambda: [t for t, d in probe.states(te) if d["mode"] == "idle"], 3)[0]
    estop_at = next(t for t, d in probe.states(te) if d["mode"] == "estop")
    print(f"the latch held {idle_at - estop_at:.3f} s (estop document to idle document)")
    # Both ends are arrivals at the probe: only a late estop document can make the latch look shorter.
    assert LATCH_S - DELIVERY_S <= idle_at - estop_at <= LATCH_S + WATCH_S + DELIVERY_S, idle_at - estop_at
    pace_until(t0 + 2.5)  # the move would have run until t0 + 2.0
    assert not moving(probe.cmd(te + 0.05)), "the move came back after the estop"
    assert probe.docs(te)[-1]["last"]["timed"] == {"seq": seq, "status": "cancelled", "reason": "estop"}


def test_manual_override_silences_the_guard_then_zeros_follow_and_nothing_resumes(probe, guard):
    """The operator's publisher never publishes, like a teleop node waiting for a key: once it leaves, the car must
    not keep the guard's last motion."""
    quiet(probe)
    seq = next(SEQ)
    t0 = probe.timed(0.2, 0.0, 2.5, seq)
    wait_for("motion", lambda: len(moving(probe.cmd(t0))) >= 2, timeout=3)
    operator = rclpy.create_node("guard_test_manual_operator", context=probe.context, start_parameter_services=False)
    try:
        operator.create_publisher(Twist, "/cmd_vel", QOS)
        t_on = time.monotonic()
        wait_for("override", lambda: any(d["mode"] == "override" and d["foreign_pubs"] == 1
                                         for d in probe.docs(t_on)), timeout=2)
        pace_until(t_on + 0.8)
        assert not probe.cmd(t_on + 0.3), "the guard published during the override"
    finally:
        operator.destroy_node()
    t_off = time.monotonic()
    wait_for("idle after the override", lambda: "idle" in [d["mode"] for d in probe.docs(t_off)], timeout=3)
    pace_until(t0 + 3.0)  # the old move would have lasted until t0 + 2.5
    after = probe.cmd(t_on + 0.3)
    assert len(after) == 3 and all(is_zero(m) for m in after), f"after the override exactly 3 zeros: {after}"
    assert all(m[0] >= t_off - CLOCK_SKEW_S for m in after), f"a zero came during the override: {after}"
    assert probe.docs(t_off)[-1]["last"]["timed"] == {"seq": seq, "status": "cancelled", "reason": "override"}
    assert probe.docs(t_off)[-1]["foreign_pubs"] == 0


def test_nav_stream_is_forwarded_a_timed_move_takes_over_and_nav_comes_back(probe, guard):
    quiet(probe)
    timer = probe.node.create_timer(0.1, lambda: probe.twist("nav", 0.18, 0.0))
    try:
        t0 = time.monotonic()
        wait_for("nav forwarded", lambda: (0.18, 0.0) in [m[1:] for m in probe.cmd(t0)]
                 and "nav" in [d["mode"] for d in probe.docs(t0)], timeout=3)
        seq = next(SEQ)
        t1 = probe.timed(0.25, 0.0, 0.5, seq)
        wait_for("the timed move to complete", lambda: any(
            d["mode"] == "nav" and d["last"]["timed"]["status"] == "completed"
            for d in probe.docs(t1) if d["last"]["timed"]), timeout=3)
        pace_until(time.monotonic() + 0.3)
    finally:
        probe.node.destroy_timer(timer)
    msgs = [m[1:] for m in probe.cmd(t1)]
    last_timed = max(i for i, m in enumerate(msgs) if m == (0.25, 0.0))
    assert msgs[last_timed + 1:last_timed + 3] == [(0.18, 0.0)] * 2  # straight back to the stream, no zeros
    modes = [d["mode"] for d in probe.docs(t1)]
    assert "nav" in modes[modes.index("timed"):]
    t2 = time.monotonic()
    wait_for("zeros after the stream stopped", lambda: len([m for m in probe.cmd(t2) if is_zero(m)]) >= 3, 3)


def test_second_guard_in_the_domain_exits_3_and_the_first_keeps_working(probe, guard, tmp_path):
    quiet(probe)
    seq = next(SEQ)
    t0 = probe.timed(0.2, 0.0, 3.0, seq)
    wait_for("motion", lambda: len(moving(probe.cmd(t0))) >= 2, timeout=3)
    with guard_process(MAIN_DOMAIN, write_params(tmp_path / "second.json"), tmp_path / "second.log") as second:
        wait_for("the second guard to exit", lambda: second.proc.poll() is not None, timeout=15)
    print(f"REJECTED (exit {second.proc.returncode}): {tail(second.log, 3)}")
    assert second.proc.returncode == 3
    assert "another node named hive_cmd_guard" in second.log.read_text()
    assert all(d["foreign_pubs"] == 0 and d["mode"] != "override" for d in probe.docs(t0))
    wait_for("the move to complete", lambda: completed(probe, t0, seq), timeout=5)
    motion = moving(probe.cmd(t0))
    assert motion[-1][0] - motion[0][0] >= 2.5, "the first guard stopped moving while the second one lived"


@pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGINT], ids=["SIGTERM", "SIGINT"])
def test_signal_during_a_timed_move_sends_zeros_and_exits_0(side_probe, tmp_path, sig):
    with guard_process(SIDE_DOMAIN, write_params(tmp_path / "p.json"), tmp_path / "guard.log") as running:
        wait_ready(side_probe, running)
        t0 = side_probe.timed(0.2, 0.0, 3.0, 1)
        wait_for("motion", lambda: len(moving(side_probe.cmd(t0))) >= 2, timeout=3)
        t_sig = time.monotonic()
        running.proc.send_signal(sig)
        code = running.proc.wait(timeout=10)
    log = running.log.read_text()
    print(tail(running.log, 4))
    assert code == 0, log
    assert "Traceback" not in log
    wait_for("the exit zeros", lambda: len([m for m in side_probe.cmd(t_sig) if is_zero(m)]) >= 3, timeout=2)
    after = side_probe.cmd(t_sig)
    assert len([m for m in after if is_zero(m)]) == 3 and is_zero(after[-1])


def test_exception_in_a_callback_exits_1_after_zeros(side_probe, tmp_path):
    command = (sys.executable, "-c", FAULTY_GUARD)
    with guard_process(SIDE_DOMAIN, write_params(tmp_path / "p.json"), tmp_path / "guard.log", command) as running:
        wait_ready(side_probe, running)
        t0 = side_probe.timed(0.2, 0.0, 3.0, 1)
        wait_for("motion", lambda: len(moving(side_probe.cmd(t0))) >= 2, timeout=3)
        side_probe.twist("nav", 0.1, 0.0)
        wait_for("the guard to exit", lambda: running.proc.poll() is not None, timeout=10)
    log = running.log.read_text()
    print(tail(running.log, 6))
    assert running.proc.returncode == 1
    assert "injected test fault in a callback" in log and "Traceback" in log
    msgs = side_probe.cmd(t0)
    assert [m[1:] for m in msgs[msgs.index(moving(msgs)[-1]) + 1:]] == [(0.0, 0.0)] * 3


def test_isolation_nothing_of_the_guard_is_visible_in_domain_72(probe, guard):
    fresh71, fresh72 = Probe(MAIN_DOMAIN), Probe(SIDE_DOMAIN)
    try:
        wait_for("the guard, seen by a fresh probe in domain 71", lambda: fresh71.graph() == (1, 1, 1), timeout=5)
        watch_until = time.monotonic() + 1.5
        while time.monotonic() < watch_until:
            assert fresh72.graph() == (0, 0, 0)
            time.sleep(0.05)
        assert fresh71.docs() and not fresh72.docs() and not fresh72.cmd()
    finally:
        fresh71.close()
        fresh72.close()


# ------------------------------------------------------------------------------------- packaging


def test_launch_file_runs_the_console_script_with_a_params_argument():
    from launch.actions import DeclareLaunchArgument
    from launch_ros.actions import Node

    spec = importlib.util.spec_from_file_location("cmd_guard_launch", PACKAGE_ROOT / "launch" / "cmd_guard.launch.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    entities = module.generate_launch_description().entities
    assert [e.name for e in entities if isinstance(e, DeclareLaunchArgument)] == ["params"]
    assert [(n.node_package, n.node_executable) for n in entities if isinstance(n, Node)] == [
        ("hive_car_stack", "cmd_guard")]


def test_setup_and_package_declare_the_console_script_and_the_dependencies():
    assert "'cmd_guard = hive_car_stack.cmd_guard:main'" in (PACKAGE_ROOT / "setup.py").read_text()
    package_xml = (PACKAGE_ROOT / "package.xml").read_text()
    for dep in ("rclpy", "std_msgs", "geometry_msgs", "launch", "launch_ros"):
        assert f"<exec_depend>{dep}</exec_depend>" in package_xml
