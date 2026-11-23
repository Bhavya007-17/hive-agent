"""Client of the emulator's control channel (COMMON2 contract 4): for test scripts only, never for agents.

    with EmulatorControl(control_domain_id) as ctl:
        ctl.call("set_pose", car="...", x=1.0, y=1.0, yaw=0.0)
        truth = ctl.truth()

The client joins the control domain with its own rclpy Context (never the default one) and its own executor
thread. A request is sent again every RESEND_S with the same id until its reply arrives; the control node
answers a repeated id from its reply cache, so a resend never runs an operation twice. Nothing under
hive_agent/ or hive_car_stack/ may import this module: what it reads is emulator truth.

ROS is imported only when a client is built, so the module itself imports without ROS.
"""
from __future__ import annotations

import collections
import itertools
import json
import math
import os
import threading
import time
import uuid

from hive_car_emulator.control import REPLY_TOPIC, REQUEST_TOPIC, TRUTH_HZ, TRUTH_TOPIC, control_qos

RESEND_S = 0.5
POLL_S = 0.01
JOIN_TIMEOUT_S = 5.0
EPS = 1e-9
_SERIAL = itertools.count(1)


class EmulatorControlError(Exception):
    """The emulator turned a request down (ok: false); the message is its error text."""


def _is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


class EmulatorControl:
    """One client of the control channel in ROS domain `domain_id`; usable as a context manager."""

    def __init__(self, domain_id: int, timeout_s: float = 5.0):
        import rclpy
        from rclpy.context import Context
        from rclpy.executors import SingleThreadedExecutor
        from std_msgs.msg import String

        if isinstance(domain_id, bool) or not isinstance(domain_id, int) or domain_id < 0:
            raise ValueError(f"domain_id must be an integer >= 0 (the emulator control domain), got {domain_id!r}")
        if not (_is_number(timeout_s) and timeout_s > 0):
            raise ValueError(f"timeout_s must be a finite number > 0, got {timeout_s!r}")
        self._domain_id, self._timeout_s = domain_id, float(timeout_s)
        self._string = String
        self._condition = threading.Condition()
        self._pending, self._replies = frozenset(), {}
        self._truths = None  # a deque while watch() runs
        self._closed = False
        self._context = Context()
        rclpy.init(context=self._context, domain_id=domain_id, args=[])
        self._node = rclpy.create_node(f"emulator_control_client_{os.getpid()}_{next(_SERIAL)}",
                                       context=self._context, enable_rosout=False, start_parameter_services=False)
        qos = control_qos()
        self._publisher = self._node.create_publisher(String, REQUEST_TOPIC, qos)
        self._reply_subscription = self._node.create_subscription(String, REPLY_TOPIC, self._on_reply, qos)
        self._node.create_subscription(String, TRUTH_TOPIC, self._on_truth, qos)
        self._executor = SingleThreadedExecutor(context=self._context)
        self._executor.add_node(self._node)
        self._thread = threading.Thread(target=self._spin, name="emulator-control-client", daemon=True)
        self._thread.start()

    def __enter__(self) -> "EmulatorControl":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()

    # ----------------------------------------------------------------- executor thread

    def _spin(self) -> None:
        from rclpy.executors import ExternalShutdownException

        try:
            self._executor.spin()
        except ExternalShutdownException:
            pass

    def _on_reply(self, message) -> None:
        try:
            reply = json.loads(message.data)
        except ValueError:
            return  # not ours to judge: every client hears every reply
        request_id = reply.get("id") if isinstance(reply, dict) else None
        with self._condition:
            if request_id in self._pending:
                self._replies = {**self._replies, request_id: reply}
                self._condition.notify_all()

    def _on_truth(self, message) -> None:
        with self._condition:
            if self._truths is not None:
                self._truths.append(message.data)
                self._condition.notify_all()

    # ----------------------------------------------------------------- requests

    def _no_reply(self) -> TimeoutError:
        return TimeoutError(f"no reply from the emulator control channel in domain {self._domain_id}: "
                            "is the emulator running?")

    def _wait_matched(self, deadline: float) -> None:
        """Until the control node hears our requests and we hear its replies."""
        while not (self._publisher.get_subscription_count() >= 1
                   and self._reply_subscription.get_publisher_count() >= 1):
            if time.monotonic() >= deadline:
                raise self._no_reply()
            time.sleep(POLL_S)

    def _wait_reply(self, request_id: str, until: float):
        with self._condition:
            while request_id not in self._replies:
                remaining = until - time.monotonic()
                if remaining <= 0:
                    return None
                self._condition.wait(remaining)
            return self._replies[request_id]

    def call(self, op: str, **arguments) -> dict:
        """The result of one operation. EmulatorControlError when the emulator answers ok: false;
        TimeoutError when nothing answers within timeout_s."""
        if self._closed:
            raise RuntimeError("this control client is closed")
        if "id" in arguments:
            raise ValueError("'id' is the request id and is set by the client; name an obstacle or a block to "
                             "remove with 'obstacle_id' / 'block_id'")
        request_id = f"{os.getpid()}-{uuid.uuid4().hex}"
        payload = self._string(data=json.dumps({"id": request_id, "op": op, **arguments}, allow_nan=False))
        deadline = time.monotonic() + self._timeout_s
        with self._condition:
            self._pending = self._pending | {request_id}
        try:
            self._wait_matched(deadline)
            reply = None
            while reply is None:
                if time.monotonic() >= deadline:
                    raise self._no_reply()
                self._publisher.publish(payload)
                reply = self._wait_reply(request_id, min(deadline, time.monotonic() + RESEND_S))
        finally:
            with self._condition:
                self._pending = self._pending - {request_id}
                self._replies = {key: value for key, value in self._replies.items() if key != request_id}
        if reply.get("ok") is not True:
            raise EmulatorControlError(str(reply.get("error", f"the emulator refused {op!r} without an error text")))
        return reply.get("result", {})

    def truth(self) -> dict:
        """The truth object, once (emulator truth: for test scripts only)."""
        return self.call("truth")

    # ----------------------------------------------------------------- truth stream

    def _next_truth(self) -> dict:
        deadline = time.monotonic() + self._timeout_s
        with self._condition:
            while not self._truths:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(f"no truth from the emulator control channel in domain {self._domain_id} "
                                       f"for {self._timeout_s:g} s: is the emulator running?")
                self._condition.wait(remaining)
            return json.loads(self._truths.popleft())

    def watch(self, duration_s: float, hz: float) -> list:
        """Truth samples from the truth topic over `duration_s` of simulated time, at most `hz` per simulated
        second (the samples are at least 1 / hz apart), returned once the duration has passed. EmulatorControlError
        when simulated time runs backwards meanwhile (the world was reset); TimeoutError when the stream stops for
        timeout_s."""
        return list(self.stream(duration_s, hz))

    def stream(self, duration_s: float, hz: float):
        """The samples watch() returns, each yielded as it arrives (a caller that stamps arrival times needs this).
        The arguments are checked at the call; closing the iterator early stops the stream."""
        if self._closed:
            raise RuntimeError("this control client is closed")
        if not (_is_number(duration_s) and duration_s > 0):
            raise ValueError(f"duration_s must be a finite number > 0 of simulated seconds, got {duration_s!r}")
        if not (_is_number(hz) and 0 < hz <= TRUTH_HZ):
            raise ValueError(f"hz must be > 0 and at most {TRUTH_HZ:g} (the rate of {TRUTH_TOPIC}), got {hz!r}")
        return self._stream(duration_s, hz)

    def _stream(self, duration_s, hz):
        with self._condition:
            self._truths = collections.deque()
        first = kept = newest = None
        try:
            while newest is None or newest - first < duration_s - EPS:
                sample = self._next_truth()
                if newest is not None and sample["t"] < newest:
                    raise EmulatorControlError(f"simulated time ran backwards during watch ({newest:.2f} s -> "
                                               f"{sample['t']:.2f} s): the world was reset meanwhile")
                newest = sample["t"]
                if kept is None or newest >= kept + 1.0 / hz - EPS:
                    first = newest if first is None else first
                    kept = newest
                    yield sample
        finally:
            with self._condition:
                self._truths = None

    # ----------------------------------------------------------------- end

    def close(self) -> None:
        """Leave the control domain: shut the context down and join the executor thread (idempotent)."""
        if self._closed:
            return
        self._closed = True
        self._context.try_shutdown()
        self._thread.join(JOIN_TIMEOUT_S)
        self._node.destroy_node()
