"""The cmd guard node: the only publisher of ours on one car's /cmd_vel (contracts G1 and G2).

    python -m hive_car_stack.cmd_guard --params <guard-params.json>      (console script: cmd_guard)

ROS_DOMAIN_ID must name the car's ROS domain; it is never guessed. Everything else comes from the params file that
scripts/car_params.py guard <robot_id> writes. The behaviour is hive_car_stack.guard_core; this module wires it to
ROS: node hive_cmd_guard in the default context, reliable / volatile / depth 10 on every endpoint, inputs
/hive/cmd_vel_timed, /hive/cmd_vel_nav and /hive/cmd_vel_in, outputs the car's command topic and /hive/guard_state.
A 10 Hz timer counts the command topic's publishers, ticks the core and publishes what the tick returns. Three things
tick at once instead of waiting for it: an accepted stop (a zero twist on any input); an accepted timed move, so that
it starts at its time as it ends at its time and the car moves for its full duration; and the end of a motion (a
timed move's end, a deadman, the end of the latch), which a 20 ms watch finds with core.due, so that an end goes out
at its time plus at most 20 ms. Direct pulses and nav twists wait for the timer: they come as streams, and a tick on
each would raise the output rate, which stays 10 Hz. The state document goes out at 2 Hz and at once when the mode
changes. Logic time is time.monotonic(); the document's ts is time.time().

Start, in this order: the arguments, the params and ROS_DOMAIN_ID are checked before anything of ROS exists (exit 2).
The node then watches the graph for about 1 s, before it has any endpoint, and exits 3 when another node named
hive_cmd_guard is in the domain: two guards would see each other's publisher and both stay silent in override. The
start-up zeros wait, at most 1 s, for the car's subscription to match, so that they reach the car.

Way out: SIGINT, SIGTERM and an exception in a callback leave the loop the same way. When the guard was not silent
and no foreign publisher is present, it sends three zeros about 50 ms apart; then the node is destroyed. Exit 0 after
a signal, 1 after an exception, which is logged with its traceback: never a half-alive guard.
Not covered: after SIGKILL, a crash of the interpreter or a hung process the car keeps its last command, because the
car has no timeout and nothing on the car is changed.

Exit status: 0 stopped by a signal, 1 exception, 2 refused at start (arguments, params, ROS_DOMAIN_ID), 3 another
guard in the domain.
"""
import argparse
import json
import os
import signal
import sys
import time
import traceback
from contextlib import contextmanager
from pathlib import Path

import rclpy
from geometry_msgs.msg import Twist
from rclpy.duration import Duration
from rclpy.executors import SingleThreadedExecutor
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from rclpy.signals import SignalHandlerOptions
from std_msgs.msg import String

from hive_car_stack import guard_core as core

NODE_NAME = "hive_cmd_guard"
QOS = QoSProfile(reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.VOLATILE,
                 history=HistoryPolicy.KEEP_LAST, depth=10)
TICK_S = 0.1
WATCH_S = 0.02  # how late the end of a motion may go out
STATE_PERIOD_S = 0.5
SETTLE_S = 1.0  # graph watch for another guard, before any endpoint exists
MATCH_WAIT_S = 1.0  # longest wait for the car's subscription before the start-up zeros
POLL_S = 0.05
EXIT_ZERO_GAP_S = 0.05
ACK_WAIT_S = 1.0
DOMAIN_ID_MAX = 232
STOP_SIGNALS = (signal.SIGINT, signal.SIGTERM)


class StopRequest:
    """The first stop signal received. The handler only records it; the loop ends at its next turn."""

    def __init__(self):
        self.signal = None

    def __call__(self, signum, _frame):
        if self.signal is None:
            self.signal = signal.Signals(signum).name


# ---------------------------------------------------------------------------------- arguments and params


def split_ros_arguments(argv):
    """(our arguments, the ROS arguments) of argv. ROS arguments run from --ros-args to the next --, as rcl reads
    them; launch_ros appends a bare --ros-args to every node it starts."""
    ours, ros, inside = [], [], False
    for token in argv:
        if token == "--ros-args":
            inside = True
        elif inside and token == "--":
            inside = False
        else:
            (ros if inside else ours).append(token)
    return ours, ros


def load_params(path):
    """GuardParams from a guard params file. Raises GuardParamsError naming the file and what to fix."""
    try:
        text = Path(path).read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise core.GuardParamsError(f"cannot read the guard params file {path}: {exc}") from exc
    try:
        return core.params_from_json(text)
    except core.GuardParamsError as exc:
        raise core.GuardParamsError(f"{path}: {exc}") from exc


def domain_from_environ(environ):
    """The car's ROS domain from ROS_DOMAIN_ID. Raises ValueError: an unset domain is refused, never rcl's 0."""
    text = environ.get("ROS_DOMAIN_ID", "")
    if not (text.isascii() and text.isdigit() and int(text) <= DOMAIN_ID_MAX):
        raise ValueError(f"ROS_DOMAIN_ID must be the car's ROS domain, an integer 0..{DOMAIN_ID_MAX}, got {text!r}; "
                         "set it with: source scripts/fleet_env.sh <robot_id>")
    return int(text)


def describe(params, domain):
    """The start-up log line: what this guard runs with."""
    floor = ("floor off (wheel_start_mps null)" if params.wheel_start_mps is None
             else f"floor on, {params.wheel_start_mps:g} m/s per wheel")
    return (f"cmd guard of {params.robot_id} in ROS domain {domain} on {params.cmd_vel_topic}: "
            f"v_max {params.v_max_mps:g} m/s, w_max {params.w_max_radps:g} rad/s, "
            f"wheel base {params.wheel_base_m:g} m, {floor}; timed moves up to {params.timed_max_s:g} s, "
            f"deadman {params.deadman_s:g} s, estop latch {params.latch_s:g} s, "
            f"{params.idle_zeros} zeros when going idle")


# ---------------------------------------------------------------------------------------------- the node


def _twist(out):
    msg = Twist()
    msg.linear.x, msg.angular.z = float(out.v), float(out.w)
    return msg


def _ticks_at_once(cmd):
    """An input that does not wait for the 10 Hz timer: an accepted zero twist from any input (an estop, an explicit
    timed stop, the end of a nav stream), or an accepted timed move. Direct pulses and nav twists come as streams; a
    tick on each would raise the output rate."""
    if cmd is None or not cmd.accepted:
        return False
    return (cmd.v_req == 0 and cmd.w_req == 0) or cmd.source == core.TIMED


class Guard:
    """The ROS endpoints around one guard_core state. Every callback runs on the executor's thread (the main one).
    clock gives the logic time (monotonic seconds); a test passes its own."""

    def __init__(self, node, params, clock=time.monotonic):
        self.node, self.params, self.clock = node, params, clock
        self.state = core.initial_state(params)
        self.cmd_pub = node.create_publisher(Twist, params.cmd_vel_topic, QOS)
        self.state_pub = node.create_publisher(String, core.STATE_TOPIC, QOS)

    def wait_for_car(self, stop):
        """Up to MATCH_WAIT_S for the car's subscription, so that the start-up zeros reach it (volatile QoS)."""
        deadline = time.monotonic() + MATCH_WAIT_S
        while self.cmd_pub.get_subscription_count() == 0 and stop.signal is None:
            if time.monotonic() >= deadline:
                self.node.get_logger().warning(f"no subscriber on {self.params.cmd_vel_topic} after "
                                               f"{MATCH_WAIT_S:g} s: the start-up zeros may reach no car")
                return
            time.sleep(POLL_S)

    def start(self):
        """The inputs and the timers: from here on the guard ticks."""
        node = self.node
        node.create_subscription(String, core.TIMED_TOPIC, self._on_timed, QOS)
        node.create_subscription(Twist, core.NAV_TOPIC, self._on_nav, QOS)
        node.create_subscription(Twist, core.DIRECT_TOPIC, self._on_direct, QOS)
        node.create_timer(TICK_S, self.tick)
        node.create_timer(WATCH_S, self.watch)
        node.create_timer(STATE_PERIOD_S, self.publish_state)
        node.get_logger().info(f"up: inputs {core.TIMED_TOPIC}, {core.NAV_TOPIC}, {core.DIRECT_TOPIC}; "
                               f"state on {core.STATE_TOPIC}")

    def _on_timed(self, msg):
        self._take(core.on_timed(self.state, self.params, msg.data, self.clock()))

    def _on_nav(self, msg):
        self._take(core.on_nav(self.state, self.params, msg.linear.x, msg.angular.z, self.clock()))

    def _on_direct(self, msg):
        self._take(core.on_direct(self.state, self.params, msg.linear.x, msg.angular.z, self.clock()))

    def _take(self, state):
        """A state from an input. An accepted stop or timed move ticks at once instead of waiting up to TICK_S for
        the timer. A repeated seq returns the same state and never ticks; every other input sets last.cmd."""
        changed = state is not self.state
        self._commit(state)
        if changed and _ticks_at_once(state.last_cmd):
            self.tick()

    def watch(self):
        """Every WATCH_S: a tick as soon as the active mode's end has come (core.due), and nothing otherwise, so a
        motion ends at its time and the output rate stays the 10 Hz timer's."""
        if core.due(self.state, self.params, self.clock()):
            self.tick()

    def tick(self):
        count = self.node.count_publishers(self.params.cmd_vel_topic)
        state, out = core.tick(self.state, self.params, self.clock(), count)
        if out is not None:
            self.cmd_pub.publish(_twist(out))
        self._commit(state)

    def _commit(self, state):
        before, self.state = self.state, state
        if state.mode != before.mode:
            self.node.get_logger().info(f"mode {before.mode} -> {state.mode}")
            self.publish_state()

    def publish_state(self):
        document = core.snapshot(self.state, self.params, time.time())
        self.state_pub.publish(String(data=json.dumps(document, allow_nan=False)))

    def send_exit_zeros(self):
        """Best effort, on every way out: zeros when the guard was not silent and nobody else drives the car. A failed
        publisher count counts as nobody else: a zero too many stops the car, a missing one leaves it moving."""
        log, topic = self.node.get_logger(), self.params.cmd_vel_topic
        try:
            count = self.node.count_publishers(topic)
        except Exception as exc:  # noqa: BLE001 - the zeros must still go out; the failure is logged
            log.error(f"the publisher count failed ({exc!r}): exit zeros as if nobody else drove the car")
            count = 1
        try:
            if not core.needs_exit_zeros(self.state, count):
                log.info(f"no exit zeros needed: mode {self.state.mode}, {count} publishers on {topic}")
                return
            for k in range(self.params.idle_zeros):
                if k:
                    time.sleep(EXIT_ZERO_GAP_S)
                self.cmd_pub.publish(Twist())
            acked = self.cmd_pub.wait_for_all_acked(Duration(seconds=ACK_WAIT_S))
        except Exception as exc:  # noqa: BLE001 - the way out must finish; the failure is logged
            log.error(f"the exit zeros failed ({exc!r}): the car may keep its last command")
            return
        how = "acknowledged" if acked else f"NOT acknowledged within {ACK_WAIT_S:g} s"
        log.info(f"{self.params.idle_zeros} exit zeros sent on {topic}, {how}")


def _other_guards(node, stop):
    """How many nodes named hive_cmd_guard besides this one, after watching the graph for SETTLE_S (less when one
    shows up or a stop signal arrives). A node lists itself from its creation on."""
    deadline = time.monotonic() + SETTLE_S
    while True:
        others = [name for name, _ in node.get_node_names_and_namespaces() if name == NODE_NAME][1:]
        if others or stop.signal is not None or time.monotonic() >= deadline:
            return len(others)
        time.sleep(POLL_S)


def _serve(node, executor, params, domain, stop):
    """The start-up checks, then the loop until a stop signal or an exception. Returns the exit status."""
    log = node.get_logger()
    log.info(describe(params, domain))
    others = _other_guards(node, stop)
    if others:
        log.error(f"refused: another node named {NODE_NAME} is in ROS domain {domain} ({others} besides this one). "
                  "One guard per car: two would see each other's publisher and both stay silent; stop the other one")
        return 3
    if stop.signal is not None:
        log.info(f"{stop.signal} during start-up: stopped before anything was published")
        return 0
    guard = Guard(node, params)
    guard.wait_for_car(stop)
    guard.start()
    try:
        while stop.signal is None:
            executor.spin_once(timeout_sec=TICK_S)
        log.info(f"{stop.signal}: stopping")
        return 0
    except Exception:  # noqa: BLE001 - any failure in a callback ends the guard (module docstring)
        log.error(f"a callback raised, stopping the guard:\n{traceback.format_exc()}")
        return 1
    finally:
        guard.send_exit_zeros()


def run(params, domain, stop):
    """The guard in ROS domain `domain` until a stop signal or an exception. Returns the exit status."""
    rclpy.init(args=[], domain_id=domain, signal_handler_options=SignalHandlerOptions.NO)
    try:
        node = rclpy.create_node(NODE_NAME, start_parameter_services=False)
        executor = SingleThreadedExecutor()
        executor.add_node(node)
        try:
            return _serve(node, executor, params, domain, stop)
        finally:
            executor.shutdown()
            node.destroy_node()
    finally:
        rclpy.try_shutdown()


# -------------------------------------------------------------------------------------------- entry point


@contextmanager
def stop_signals():
    """SIGINT and SIGTERM recorded in a StopRequest, in place of rclpy's handlers (they shut the context down before
    the exit zeros could go out) and of Python's KeyboardInterrupt. The previous handlers come back on the way out."""
    stop = StopRequest()
    previous = {sig: signal.signal(sig, stop) for sig in STOP_SIGNALS}
    try:
        yield stop
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


def _parser():
    parser = argparse.ArgumentParser(prog="cmd_guard", description="The cmd guard of one car (contracts G1, G2).")
    parser.add_argument("--params", required=True, metavar="FILE",
                        help="guard params file (contract G2), written by scripts/car_params.py guard <robot_id>")
    return parser


def _refuse(message):
    print(f"cmd_guard: {message}", file=sys.stderr)
    return 2


def main(argv=None):
    """Entry point of the console script and of python -m. Returns the exit status (see the module docstring)."""
    ours, ros = split_ros_arguments(sys.argv[1:] if argv is None else list(argv))
    args = _parser().parse_args(ours)
    if ros:
        return _refuse(f"takes no ROS arguments, got {' '.join(ros)!r}: a renamed node or a remapped topic would "
                       "defeat the one-guard rule and the override rule; everything comes from the params file")
    try:
        params = load_params(args.params)
        domain = domain_from_environ(os.environ)
    except ValueError as exc:
        return _refuse(str(exc))
    with stop_signals() as stop:
        return run(params, domain, stop)


if __name__ == "__main__":
    sys.exit(main())
