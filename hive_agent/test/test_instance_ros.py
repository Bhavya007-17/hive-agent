"""The instance as an rclpy action server, in a private ROS domain, with a fake car (no MCP, nothing moves).

Covers: feedback order, terminal mapping and ROS status, cancel / reset / timeout / exit outcomes with the
safety stop, every rejection code with its stored reason, status shape (no battery_pct), describe."""
import itertools
import json
import random
import threading
import time

import pytest

rclpy = pytest.importorskip("rclpy")
from action_msgs.msg import GoalStatus  # noqa: E402
from rclpy.action import ActionClient  # noqa: E402
from rclpy.executors import SingleThreadedExecutor  # noqa: E402

from hive_interfaces.action import ExecuteSkill  # noqa: E402
from hive_interfaces.srv import FleetControl  # noqa: E402
from std_srvs.srv import Trigger  # noqa: E402

from agent_stubs import FakeCar, FakePeer, StubBody  # noqa: E402
from hive_agent.core.instance import Instance  # noqa: E402

ROBOT = "robot_t"
_ids = itertools.count(1)


class Harness:
    def __init__(self, body, *, conformance=True, skills=None, peer_factories=None):
        self.ctx = rclpy.Context()
        # 40-69: the DDS ports of high domains (Cyclone 7400 + 250 * id) fall in WSL's and, with mirrored
        # networking, Windows' dynamic port ranges, and node creation fails now and then (domain 192: 3 of 120)
        rclpy.init(context=self.ctx, domain_id=random.randint(40, 69))
        self.car = FakeCar()
        self.inst = Instance(robot_id=ROBOT, body=body, profile="laptop", car_factory=self.car,
                             conformance=conformance, context=self.ctx, skills=skills, peer_factories=peer_factories)
        self.inst.start()
        self.node = rclpy.create_node("test_client", context=self.ctx)
        self.action = ActionClient(self.node, ExecuteSkill, f"/{ROBOT}/execute_skill")
        self.control = self.node.create_client(FleetControl, f"/{ROBOT}/agent/control")
        self.describe = self.node.create_client(Trigger, f"/{ROBOT}/agent/describe")
        self.exe = SingleThreadedExecutor(context=self.ctx)
        self.exe.add_node(self.node)
        self.spin = threading.Thread(target=self.exe.spin, daemon=True)
        self.spin.start()
        assert self.action.wait_for_server(timeout_sec=10)
        assert self.control.wait_for_service(timeout_sec=10)
        wait_for(lambda: self.inst.health_view().ok, 10)
        self.run_id = ""

    def call(self, command, **args):
        req = FleetControl.Request()
        req.command, req.args_json = command, json.dumps(args)
        fut = self.control.call_async(req)
        wait_for(fut.done, 20)
        return fut.result().ok, json.loads(fut.result().result_json)

    def reset(self, run_id=None):
        self.run_id = run_id or f"run-{next(_ids)}"
        ok, res = self.call("reset", run_id=self.run_id)
        assert ok, res
        return res

    def goal(self, skill="conformance_hold", params=None, **over):
        attempt = over.pop("attempt_id", f"att-{next(_ids)}")
        env = {"schema_version": "hive.task-envelope.v1", "run_id": self.run_id, "mission_id": "m", "revision": 1,
               "task_id": "t1", "attempt_id": attempt, "robot_id": ROBOT, "skill": skill,
               "params": {"mode": "succeed", "seconds": 0.2} if params is None else params, "timeout_s": 30}
        env.update(over)
        g = ExecuteSkill.Goal()
        g.run_id, g.attempt_id, g.robot_id, g.skill = env["run_id"], attempt, env["robot_id"], skill
        g.envelope_json = json.dumps(env)
        return Goal(self, g)

    def close(self):
        self.inst.shutdown()
        self.exe.shutdown()
        self.spin.join(timeout=5)  # an executor thread still ending at process exit aborts pytest (as Instance)
        self.node.destroy_node()
        rclpy.shutdown(context=self.ctx)


class Goal:
    def __init__(self, h, goal):
        self.h, self.attempt = h, goal.attempt_id
        self.feedback = []
        fut = h.action.send_goal_async(goal, feedback_callback=lambda fb: self.feedback.append(
            (fb.feedback.phase, round(fb.feedback.progress, 3))))
        wait_for(fut.done, 10)
        self.handle = fut.result()
        self.accepted = self.handle.accepted
        self._result = self.handle.get_result_async() if self.accepted else None

    def result(self, timeout=20):
        wait_for(self._result.done, timeout)
        r = self._result.result()
        return r.status, r.result

    def cancel(self):
        fut = self.handle.cancel_goal_async()
        wait_for(fut.done, 10)


def wait_for(cond, timeout):
    end = time.monotonic() + timeout
    while not cond():
        if time.monotonic() > end:
            raise AssertionError(f"condition not met within {timeout} s")
        time.sleep(0.01)


@pytest.fixture
def h():
    harness = Harness(StubBody(ROBOT, skills={"scan_route": ["read"]}))
    yield harness
    harness.close()


def stops_after(h, mark):
    return [c[0] if c[0] == "estop" else ("zero" if c[2]["v"] == 0 and c[2]["w"] == 0 else "move")
            for c in h.car.client.stops()[mark:]]


# --------------------------------------------------------------------------- execution


def test_success_feedback_order_result_and_digest(h):
    h.reset()
    mark = len(h.car.client.stops())
    g = h.goal()
    assert g.accepted
    status, res = g.result()
    assert status == GoalStatus.STATUS_SUCCEEDED
    assert res.status == "succeeded" and res.error_code == ""
    assert json.loads(res.result_json) == {"mode": "succeed", "held_s": 0.2, "body_digest": "d" * 64}
    assert g.feedback[0] == ("accepted", 0.0)
    assert [p for p, _ in g.feedback[1:]] == ["running"] * 3
    assert json.loads(res.observations_json) == [] and res.energy_used_pct == 0.0
    assert stops_after(h, mark) == []  # a success sends no safety stop


def test_fail_aborts_and_stops(h):
    h.reset()
    mark = len(h.car.client.stops())
    status, res = h.goal(params={"mode": "fail", "seconds": 0.1}).result()
    assert status == GoalStatus.STATUS_ABORTED
    assert (res.status, res.error_code) == ("failed", "conformance_fail")
    assert "safety_stop" in json.loads(res.result_json)
    assert stops_after(h, mark) == ["estop", "zero"]


def test_cancel_before_effect_is_canceled_and_stops(h):
    h.reset()
    mark = len(h.car.client.stops())
    g = h.goal(params={"mode": "hang", "seconds": 1})
    time.sleep(0.3)
    g.cancel()
    status, res = g.result()
    assert status == GoalStatus.STATUS_CANCELED
    assert res.status == "canceled"
    out = json.loads(res.result_json)
    assert out["effect_committed"] is False and out["safety_stop"].startswith("estop sent")
    assert stops_after(h, mark) == ["estop", "zero"]


def test_reset_mid_goal_aborts_as_canceled_reset_and_clears_the_run(h):
    h.reset()
    g = h.goal(params={"mode": "hang", "seconds": 1})
    time.sleep(0.3)
    res_reset = h.reset()
    assert res_reset["settled"] is True
    status, res = g.result()
    assert status == GoalStatus.STATUS_ABORTED
    assert (res.status, res.error_code, res.error_message) == ("canceled", "reset", "coordinated reset")
    again = h.goal(attempt_id=g.attempt)  # the reset forgot the attempt: the same id is new in the new run
    assert again.accepted
    again.result()


def test_timeout_before_effect_is_failed_command_expired(h):
    h.reset()
    status, res = h.goal(params={"mode": "hang", "seconds": 1}, timeout_s=0.4).result()
    assert status == GoalStatus.STATUS_ABORTED
    assert (res.status, res.error_code) == ("failed", "COMMAND_EXPIRED")


# --------------------------------------------------------------------------- rejections


def rejected_code(h, g):
    assert not g.accepted
    ok, reason = h.call("rejection", attempt_id=g.attempt)
    assert ok
    return reason["code"]


def test_rejection_codes_are_stored(h):
    assert rejected_code(h, h.goal()) == "stale_run"  # no run before the first reset
    h.reset()
    assert rejected_code(h, h.goal(run_id="old")) == "stale_run"
    assert rejected_code(h, h.goal(robot_id="robot_x")) == "wrong_robot"
    assert rejected_code(h, h.goal(skill="fly")) == "unsupported_skill"
    assert rejected_code(h, h.goal(skill="scan_route", params={})) == "unsupported_skill"  # not implemented
    assert rejected_code(h, h.goal(params={"mode": "nap", "seconds": 1})) == "bad_params"
    busy = h.goal(params={"mode": "hang", "seconds": 1})
    assert busy.accepted
    assert rejected_code(h, h.goal()) == "robot_busy"
    assert rejected_code(h, h.goal(attempt_id=busy.attempt)) == "duplicate_attempt"
    busy.cancel()
    busy.result()
    assert h.call("rejection", attempt_id="never")[1] == {}


def test_manual_override_and_not_ready_from_the_cached_health(h):
    h.reset()
    h.car.client.guard_mode = "override"
    wait_for(lambda: h.inst.health_view().guard_mode == "override", 10)
    assert rejected_code(h, h.goal()) == "manual_override"
    assert h.call("status")[1]["available"] is False
    h.car.client.guard_mode = "idle"
    h.car.client.failing.add("/scan")
    wait_for(lambda: not h.inst.health_view().ok, 10)
    assert rejected_code(h, h.goal()) == "not_ready"
    status = h.call("status")[1]
    assert status["available"] is False and status["health"].startswith("not_ready")
    h.car.client.failing.clear()


def test_not_ready_when_required_evidence_is_unknown():
    body = StubBody(ROBOT, skills={"look": ["read", "scanner.range_m"]}, unknown={"look": ["scanner.range_m"]})
    async def never_runs(ctx, params):
        raise AssertionError("a not_ready goal must never execute")

    harness = Harness(body, skills={"look": (lambda params: None, never_runs)})
    try:
        harness.reset()
        g = harness.goal(skill="look", params={})
        assert rejected_code(harness, g) == "not_ready"
        assert "scanner.range_m" in harness.call("rejection", attempt_id=g.attempt)[1]["message"]
    finally:
        harness.close()


def test_conformance_skill_is_refused_without_the_flag():
    harness = Harness(StubBody(ROBOT), conformance=False)
    try:
        harness.reset()
        assert rejected_code(harness, harness.goal()) == "unsupported_skill"
    finally:
        harness.close()


# --------------------------------------------------------------------------- status, describe, exit


def test_status_shape_has_no_battery_pct(h):
    h.reset()
    ok, st = h.call("status")
    assert ok
    assert set(st) == {"robot_id", "location_id", "health", "available", "carried_object", "current_attempt_id",
                       "battery_measured", "capabilities"}
    assert st["capabilities"]["schema"] == "hive.capabilities.v1"  # the A9 fleet report (test_fleet_report.py)
    assert (st["robot_id"], st["location_id"], st["health"], st["available"]) == (ROBOT, "dock", "ok", True)
    assert st["battery_measured"] is False and st["current_attempt_id"] is None


def test_unknown_control_command_is_refused(h):
    ok, res = h.call("truth")
    assert not ok and "unknown command" in res["error"]


def test_describe_is_the_self_model(h):
    fut = h.describe.call_async(Trigger.Request())
    wait_for(fut.done, 10)
    model = json.loads(fut.result().message)
    assert model["robot_id"] == ROBOT and model["body_digest"] == "d" * 64
    assert model["conformance_enabled"] is True
    assert "conformance_hold" not in json.dumps(model["body"])  # never in a catalog
    assert model["health"]["problems"] == []


def test_exit_during_a_goal_reports_and_stops():
    harness = Harness(StubBody(ROBOT))
    harness.reset()
    g = harness.goal(params={"mode": "hang", "seconds": 1})
    time.sleep(0.3)
    mark = len(harness.car.client.stops())
    closer = threading.Thread(target=harness.inst.shutdown)
    closer.start()
    status, res = g.result()
    closer.join(15)
    assert status == GoalStatus.STATUS_ABORTED
    assert (res.status, res.error_code) == ("failed", "SERVICE_UNAVAILABLE")
    assert stops_after(harness, mark)[:2] == ["estop", "zero"] and len(stops_after(harness, mark)) == 4
    harness.inst.shutdown = lambda: None
    harness.close()


def test_shutdown_returns_after_the_ros_thread_has_ended():
    # Regression (2026-11-23): shutdown() returned while the executor thread was still ending; a process that then
    # exited aborted in rclpy ("terminate called without an active exception", 10 of 20 exits, 9 of 30 fleet runs)
    harness = Harness(StubBody(ROBOT))
    harness.inst.shutdown()
    assert not harness.inst.spinning()
    harness.inst.shutdown = lambda: None
    harness.close()


# --------------------------------------------------------------------------- the cancel finalizer (A7)


def finalizing(extra, seen):
    """A skill that sets a finalizer (returning extra, or raising it) and hangs until cancelled."""
    async def skill(ctx, params):
        import asyncio
        seen["seq"] = ctx.next_seq

        async def finalize(reason):
            ctx.client.calls.append(("finalize", reason))
            if isinstance(extra, BaseException):
                raise extra
            return extra
        ctx.on_interrupt = finalize
        while True:
            await asyncio.sleep(0.05)
    return skill


def finalizing_harness(extra, seen):
    body = StubBody(ROBOT, skills={"hold_map": ["read"]})
    return Harness(body, skills={"hold_map": (lambda params: None, finalizing(extra, seen))})


def test_a_cancel_runs_the_finalizer_after_the_safety_stop_and_keeps_the_outcomes_keys():
    seen = {}
    harness = finalizing_harness({"map_ref": {"id": "partial"}, "effect_committed": True}, seen)
    try:
        harness.reset()
        mark = len(harness.car.client.calls)
        g = harness.goal(skill="hold_map", params={})
        time.sleep(0.3)
        g.cancel()
        status, res = g.result()
        assert status == GoalStatus.STATUS_CANCELED and res.status == "canceled"
        out = json.loads(res.result_json)
        assert out["map_ref"] == {"id": "partial"} and out["effect_committed"] is False  # never overridden
        assert out["safety_stop"].startswith("estop sent")
        calls = [c[0] if c[0] != "publish" else "zero" for c in harness.car.client.calls[mark:] if c[0] != "read"]
        assert calls == ["estop", "zero", "finalize"]
        assert seen["seq"] == harness.inst._seq.next  # one seq source per car: the skill's and the safety stop's
    finally:
        harness.close()


@pytest.mark.parametrize("error, text", [(RuntimeError("no map"), "RuntimeError: no map"),
                                         (TimeoutError("save_map"), "TimeoutError: save_map")])
def test_a_finalizer_that_raises_is_reported_and_the_goal_still_ends_canceled(error, text):
    harness = finalizing_harness(error, {})
    try:
        harness.reset()
        g = harness.goal(skill="hold_map", params={})
        time.sleep(0.3)
        started = time.monotonic()
        g.cancel()
        status, res = g.result()
        assert status == GoalStatus.STATUS_CANCELED
        out = json.loads(res.result_json)
        assert out["finalize_error"] == text and out["effect_committed"] is False
        assert time.monotonic() - started < 10  # a TimeoutError of the finalizer is its end, not "not done yet"
    finally:
        harness.close()


def test_a_timeout_never_runs_the_finalizer():
    harness = finalizing_harness({"map_ref": {"id": "partial"}}, {})
    try:
        harness.reset()
        status, res = harness.goal(skill="hold_map", params={}, timeout_s=0.4).result()
        assert (res.status, res.error_code) == ("failed", "COMMAND_EXPIRED")
        assert "map_ref" not in json.loads(res.result_json)
        assert not [c for c in harness.car.client.calls if c[0] == "finalize"]
    finally:
        harness.close()


# --------------------------------------------------------------------------- the peer session (A11)


def test_a_skill_gets_the_peer_session_and_sets_the_carried_belief():
    from hive_agent.core.outcome import Outcome
    peer, seen = FakePeer("camera_t", peer_for=ROBOT), {}

    async def skill(ctx, params):
        seen["peer"], seen["other"] = ctx.peer("camera_t"), ctx.peer("lidar_t")
        ctx.set_carried("red_block_1")
        return Outcome("succeeded", {"object_id": "red_block_1", "held": True, "location_id": "dock"})
    body = StubBody(ROBOT, skills={"pick_t": ["read"]}, verification_sources=(("camera_t", "camera"),))
    harness = Harness(body, skills={"pick_t": (lambda params: None, skill)}, peer_factories={"camera_t": peer})
    try:
        harness.reset()
        wait_for(lambda: harness.inst.peer_session("camera_t") is peer, 10)
        status, res = harness.goal(skill="pick_t", params={}).result()
        assert res.status == "succeeded", res
        assert seen == {"peer": peer, "other": None}
        ok, st = harness.call("status")
        assert ok and st["carried_object"] == "red_block_1"
    finally:
        harness.close()
    assert (peer.sessions, peer.closed) == (1, 1)  # the exit closes the peer session


def test_a_skill_precheck_judges_the_beliefs_at_acceptance():
    """A11: pick/place prechecks read the carried and location beliefs (fake_world rejects already_holding at
    acceptance); the instance attaches them to the HealthView it judges, read under the run lock."""
    from hive_agent.core.outcome import Outcome

    async def skill(ctx, params):
        ctx.set_carried("red_block_1")
        return Outcome("succeeded", {"object_id": "red_block_1", "held": True, "location_id": "dock"})

    def precheck(params, health):
        if health.beliefs is None:
            return "not_ready", "beliefs unknown"
        if health.beliefs["carried_object"] is not None:
            return "already_holding", f"holding {health.beliefs['carried_object']}"
        return None
    body = StubBody(ROBOT, skills={"pick_t": ["read"]})
    harness = Harness(body, skills={"pick_t": (lambda params: None, skill, precheck)})
    try:
        harness.reset()
        assert harness.inst.health_view().beliefs == {"carried_object": None, "location_id": "dock"}
        status, res = harness.goal(skill="pick_t", params={}).result()
        assert res.status == "succeeded", res
        assert harness.inst.health_view().beliefs["carried_object"] == "red_block_1"
        second = harness.goal(skill="pick_t", params={})
        assert not second.accepted
        ok, st = harness.call("status")
        assert ok and st["carried_object"] == "red_block_1"
        ok, rej = harness.call("rejection", attempt_id=second.attempt)
        assert ok and rej["code"] == "already_holding", rej
    finally:
        harness.close()
