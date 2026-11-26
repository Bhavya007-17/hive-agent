"""The fleet supervisor: /hive/fleet_control over instances. Pure aggregator tests, then the rclpy node over two
instances with fake cars in a private domain (status, reset, rejection, simulation-only refusals, a dead instance)."""
import json
import random
import threading
import time

import pytest

from hive_agent.hive_side.fleet_supervisor import Aggregator, ControlError, unreachable_status

A, B = "robot_s1", "robot_s2"


def ok_status(rid, attempt=None):
    return {"robot_id": rid, "location_id": "dock", "health": "ok", "available": True, "carried_object": "blk",
            "current_attempt_id": attempt, "battery_measured": False}


# ------------------------------------------------------------------------------ pure


def test_status_aggregates_like_fake_fleet():
    agg = Aggregator([A, B])
    agg.run_id = "r1"
    out = agg.status({A: ok_status(A, "att-1"), B: ok_status(B)})
    assert out == {"run_id": "r1", "active": {A: "att-1"}, "robots": {A: ok_status(A, "att-1"), B: ok_status(B)}}


def test_an_unreachable_instance_keeps_beliefs_but_is_never_available():
    agg = Aggregator([A])
    agg.status({A: ok_status(A, "att-1")})
    out = agg.status({A: TimeoutError("no reply")})["robots"][A]
    assert out["available"] is False and out["health"] == "unreachable: no reply"
    assert out["carried_object"] == "blk" and out["current_attempt_id"] is None and "battery_pct" not in out
    assert unreachable_status(A, None, "x")["location_id"] is None


def test_reset_refuses_faults_and_needs_a_run_id():
    with pytest.raises(ControlError, match="simulation-only"):
        Aggregator.check_reset({"run_id": "r", "faults": ["route_blocked"]})
    with pytest.raises(ControlError, match="run_id"):
        Aggregator.check_reset({"faults": []})
    assert Aggregator.check_reset({"run_id": "r", "faults": []}) == "r"


@pytest.mark.parametrize("args, words", [
    ({"world": "random"}, "world 'random'"),
    ({"world": None}, "world None"),
    ({"world": "fixed", "seed": 7}, "seed 7"),
    ({"seed": 0}, "seed 0"),
    ({"scenario": "known"}, "reset arg scenario"),
    ({"world": "fixed", "seed": None, "speed": 2}, "reset arg speed"),
])
def test_reset_refuses_world_seed_and_unknown_args_as_simulation_only(args, words):
    """A9: an agent fleet runs the one physical arena: world fixed (or none), seed null, nothing else."""
    with pytest.raises(ControlError, match="^simulation-only") as err:
        Aggregator.check_reset({"run_id": "r", "faults": [], **args})
    assert words in str(err.value)


@pytest.mark.parametrize("args", [{}, {"world": "fixed"}, {"world": "fixed", "seed": None}, {"seed": None}])
def test_reset_accepts_the_fixed_world_or_none(args):
    assert Aggregator.check_reset({"run_id": "r", "faults": [], **args}) == "r"


def test_reset_is_settled_only_when_every_instance_settled():
    agg = Aggregator([A, B])
    assert agg.reset("r", {A: {"settled": True}, B: {"settled": True}}) == {"run_id": "r", "settled": True}
    assert agg.reset("r2", {A: {"settled": True}, B: TimeoutError()})["settled"] is False
    assert agg.run_id == "r2"


def test_rejection_first_non_empty():
    agg = Aggregator([A, B])
    assert agg.rejection({A: {}, B: {"code": "stale_run", "message": "m"}}) == {"code": "stale_run", "message": "m"}
    assert agg.rejection({A: {}, B: TimeoutError()}) == {}


def test_robot_ids_given_once():
    with pytest.raises(ValueError):
        Aggregator([])
    with pytest.raises(ValueError):
        Aggregator([A, A])


# ------------------------------------------------------------------------------ the node


rclpy = pytest.importorskip("rclpy")


@pytest.fixture
def fleet():
    from agent_stubs import FakeCar, StubBody
    from hive_agent.core.instance import Instance
    from hive_agent.hive_side.fleet_supervisor import Supervisor
    from hive_interfaces.srv import FleetControl
    from rclpy.executors import SingleThreadedExecutor

    ctx = rclpy.Context()
    rclpy.init(context=ctx, domain_id=random.randint(40, 69))  # below the dynamic port ranges: test_instance_ros
    insts = {rid: Instance(robot_id=rid, body=StubBody(rid), profile="laptop", car_factory=FakeCar(),
                           conformance=True, context=ctx) for rid in (A, B)}
    for inst in insts.values():
        inst.start()
    sup = Supervisor([A, B], context=ctx)
    sup.start()
    node = rclpy.create_node("test_fc", context=ctx)
    client = node.create_client(FleetControl, "/hive/fleet_control")
    exe = SingleThreadedExecutor(context=ctx)
    exe.add_node(node)
    spin = threading.Thread(target=exe.spin, daemon=True)
    spin.start()
    assert client.wait_for_service(timeout_sec=10)

    def call(command, **args):
        req = FleetControl.Request()
        req.command, req.args_json = command, json.dumps(args)
        fut = client.call_async(req)
        end = time.monotonic() + 30
        while not fut.done():
            assert time.monotonic() < end
            time.sleep(0.01)
        return fut.result().ok, json.loads(fut.result().result_json)

    end = time.monotonic() + 15
    while not all(r["available"] for r in call("status")[1]["robots"].values()):
        assert time.monotonic() < end, "instances never became healthy"
        time.sleep(0.1)
    yield call, insts
    sup.shutdown()
    for inst in insts.values():
        inst.shutdown()
    exe.shutdown()
    spin.join(timeout=5)  # an executor thread still ending at process exit aborts pytest (as Instance)
    node.destroy_node()
    rclpy.shutdown(context=ctx)


def test_node_status(fleet):
    call, insts = fleet
    ok, st = call("status")
    assert ok and st["run_id"] == "" and st["active"] == {} and set(st["robots"]) == {A, B}
    assert all("battery_pct" not in r for r in st["robots"].values())
    assert all(r["location_id"] == "dock" and r["battery_measured"] is False for r in st["robots"].values())


def test_node_refusals_and_reset(fleet):
    call, insts = fleet
    ok, res = call("reset", run_id="run-x", faults=["hang_scan"])
    assert not ok and res["error"].startswith("simulation-only")
    for command in ("inject_fault", "truth"):
        ok, res = call(command, fault="route_blocked")
        assert not ok and res["error"].startswith("simulation-only")
    ok, res = call("selfdestruct")
    assert not ok and "unknown command" in res["error"]
    for bad in ({"world": "random"}, {"seed": 3}, {"scenario": "known"}):  # A9: never reaches an instance
        ok, res = call("reset", run_id="run-z", faults=[], **bad)
        assert not ok and res["error"].startswith("simulation-only")
    assert all(inst.state.run_id != "run-z" for inst in insts.values())
    assert call("reset", run_id="run-y", faults=[], world="fixed", seed=None) == (True, {"run_id": "run-y",
                                                                                          "settled": True})
    assert call("status")[1]["run_id"] == "run-y"
    assert all(inst.state.run_id == "run-y" for inst in insts.values())


def test_node_rejection_reaches_the_rejecting_instance(fleet):
    call, insts = fleet
    call("reset", run_id="run-z", faults=[])
    from hive_agent.core.acceptance import GoalFields
    env = {"schema_version": "hive.task-envelope.v1", "run_id": "old", "mission_id": "m", "revision": 1,
           "task_id": "t1", "attempt_id": "att-r", "robot_id": B, "skill": "conformance_hold",
           "params": {"mode": "succeed", "seconds": 0.1}, "timeout_s": 5}
    goal = GoalFields("old", "att-r", B, "conformance_hold", json.dumps(env))
    insts[B]._on_goal(goal)
    assert call("rejection", attempt_id="att-r") == (True, {"code": "stale_run", "message": "run old != run-z"})
    assert call("rejection", attempt_id="none") == (True, {})


def test_node_marks_a_dead_instance_unavailable(fleet):
    call, insts = fleet
    call("reset", run_id="run-d", faults=[])
    insts[A].shutdown()
    insts[A].shutdown = lambda: None
    end = time.monotonic() + 20
    while call("status")[1]["robots"][A]["available"]:
        assert time.monotonic() < end, "a dead instance stayed available"
        time.sleep(0.2)
    st = call("status")[1]
    assert st["robots"][A]["health"].startswith("unreachable") and st["robots"][B]["available"] is True
    assert st["robots"][A]["location_id"] == "dock"
    ok, res = call("reset", run_id="run-e", faults=[])
    assert ok and res == {"run_id": "run-e", "settled": False}


def test_shutdown_returns_after_the_ros_thread_has_ended():
    # Regression (2026-11-23), as test_instance_ros: shutdown() returned while the executor thread was still ending,
    # and a process that exits then can abort in rclpy ("terminate called without an active exception")
    from hive_agent.hive_side.fleet_supervisor import Supervisor

    ctx = rclpy.Context()
    rclpy.init(context=ctx, domain_id=random.randint(40, 69))
    sup = Supervisor([A, B], context=ctx)
    sup.start()
    sup.shutdown()
    try:
        assert not sup.spinning()
    finally:
        rclpy.shutdown(context=ctx)
