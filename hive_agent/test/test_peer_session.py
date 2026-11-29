"""A11: the instance's read-only peer sessions (a body's verification sources) and the carried-object belief.

No ROS, no MCP: agent_stubs.FakePeer stands in for act/agenticros.PeerSensing (its own tests are in
test_agenticros_client.py; the ROS path, a skill reading ctx.peer, is in test_instance_ros.py)."""
import asyncio
import threading
import time

import pytest

from agent_stubs import FakeCar, FakePeer, StubBody
from hive_agent.core import instance
from hive_agent.core.instance import Instance
from hive_agent.core.runstate import RunState
from hive_agent.core.skills import SkillContext

ROBOT, SOURCE = "grip_t", "camera_t"


class Log:
    def __init__(self):
        self.lines = []

    def info(self, text):
        self.lines.append(text)


def make(peers=None, log=None, body=None):
    return Instance(robot_id=ROBOT, body=body or StubBody(ROBOT), profile="laptop", car_factory=FakeCar(),
                    peer_factories=peers, logger=log)


async def until(cond, timeout=3.0):
    loop = asyncio.get_running_loop()
    end = loop.time() + timeout
    while not cond():
        if loop.time() > end:
            raise AssertionError(f"condition not met within {timeout} s")
        await asyncio.sleep(0.01)


def run_peer(inst, factory, body):
    """inst._peer_main(SOURCE, factory) while the coroutine function body runs, then the stop."""
    async def main():
        inst._stop_loop = asyncio.Event()
        task = asyncio.create_task(inst._peer_main(SOURCE, factory))
        try:
            await body()
        finally:
            inst._stop_loop.set()
            await asyncio.wait_for(task, 5)
    asyncio.run(main())


# --------------------------------------------------------------------------- the carried belief


def test_the_carried_belief_is_an_object_id_or_none():
    state = RunState(location_id="dock")
    state.set_carried("red_block_1")
    assert state.beliefs() == {"carried_object": "red_block_1", "location_id": "dock"}
    state.complete_reset("run-2")
    assert state.beliefs()["carried_object"] == "red_block_1"  # a coordinated reset keeps the physical beliefs
    state.set_carried(None)
    assert state.beliefs()["carried_object"] is None
    for bad in ("", 3, True, ["red_block_1"]):
        with pytest.raises(ValueError):
            state.set_carried(bad)
    assert state.beliefs()["carried_object"] is None


def test_a_skill_context_has_no_peer_and_sets_no_belief_by_default():
    ctx = SkillContext(lambda fraction: None)
    assert ctx.peer(SOURCE) is None
    assert ctx.set_carried("red_block_1") is None


# --------------------------------------------------------------------------- the peer loop


def test_a_peer_session_is_served_while_it_runs_and_closed_at_the_stop():
    peer = FakePeer(SOURCE, peer_for=ROBOT)
    inst = make({SOURCE: peer})
    assert inst.peer_session(SOURCE) is None  # before the loop: no session

    async def body():
        await until(lambda: inst.peer_session(SOURCE) is peer)
        assert inst.peer_session("other_t") is None  # not a verification source of this body
        assert inst.describe()["agenticros"]["peers"] == {SOURCE: {"server_running": True}}
    run_peer(inst, peer, body)
    assert inst.peer_session(SOURCE) is None and (peer.sessions, peer.closed) == (1, 1)
    assert inst.describe()["agenticros"]["peers"] == {SOURCE: {"server_running": False}}


def test_a_peer_session_whose_server_died_is_never_handed_out_and_is_restarted(monkeypatch):
    monkeypatch.setattr(instance, "PEER_CHECK_S", 0.02)
    monkeypatch.setattr(instance, "PEER_RETRY_S", 0.02)
    peer = FakePeer(SOURCE, peer_for=ROBOT)
    inst = make({SOURCE: peer})

    async def body():
        await until(lambda: inst.peer_session(SOURCE) is peer)
        peer.pid = None  # the server died
        assert inst.peer_session(SOURCE) is None
        await until(lambda: peer.sessions == 2 and inst.peer_session(SOURCE) is peer)
    run_peer(inst, peer, body)
    assert peer.closed == 2


def test_a_peer_that_cannot_start_is_logged_and_retried(monkeypatch):
    monkeypatch.setattr(instance, "PEER_RETRY_S", 0.02)
    peer, log = FakePeer(SOURCE, peer_for=ROBOT, fail=True), Log()
    inst = make({SOURCE: peer}, log)

    async def body():
        await until(lambda: peer.sessions >= 3)
        assert inst.peer_session(SOURCE) is None
    run_peer(inst, peer, body)
    assert f"peer session to {SOURCE} ended: RuntimeError('peer server down')" in log.lines


def test_the_car_loop_runs_the_car_and_one_peer_task_per_source():
    peers = {SOURCE: FakePeer(SOURCE, peer_for=ROBOT), "lidar_t": FakePeer("lidar_t", peer_for=ROBOT)}
    inst = make(peers)
    inst._loop = asyncio.new_event_loop()
    thread = threading.Thread(target=inst._run_loop, daemon=True)
    thread.start()
    end = time.monotonic() + 5
    while not (inst._client is not None and all(inst.peer_session(s) is p for s, p in peers.items())):
        assert time.monotonic() < end, "the car and both peers did not come up within 5 s"
        time.sleep(0.01)
    inst._loop.call_soon_threadsafe(inst._stop_loop.set)
    thread.join(5)
    assert not thread.is_alive()
    assert [(p.sessions, p.closed) for p in peers.values()] == [(1, 1), (1, 1)]


def test_without_verification_sources_there_is_no_peer():
    inst = make()
    assert inst.peer_session(SOURCE) is None and inst.describe()["agenticros"]["peers"] == {}


# --------------------------------------------------------------------------- the default factories


def test_default_peer_factories_give_one_read_only_session_per_source(tmp_path, monkeypatch):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    node = bin_dir / "node"
    node.write_text("#!/bin/sh\n")
    node.chmod(0o755)
    made = []

    class Recorder:
        def __init__(self, robot_id, server, *, peer_for, log_path):
            made.append((robot_id, server.config_path, peer_for, log_path))
    monkeypatch.setattr(instance.ar, "PeerSensing", Recorder)
    environ = {"PATH": str(bin_dir), "HOME": str(tmp_path)}
    body = StubBody(ROBOT, verification_sources=((SOURCE, "camera"), (SOURCE, "lidar"), ("lidar_t", "lidar")))
    logs = tmp_path / "logs"
    factories = instance.default_peer_factories(tmp_path, ROBOT, "laptop", body, logs, environ)
    assert list(factories) == [SOURCE, "lidar_t"]  # one session per source robot, in file order
    assert made == []  # nothing starts before the loop calls a factory
    factories["lidar_t"]()
    factories[SOURCE]()
    configs = tmp_path.resolve() / "agenticros" / "configs" / "laptop"
    assert made == [("lidar_t", configs / "lidar_t.peer.json", ROBOT, logs / f"{ROBOT}.peer-lidar_t.agenticros.log"),
                    (SOURCE, configs / f"{SOURCE}.peer.json", ROBOT, logs / f"{ROBOT}.peer-{SOURCE}.agenticros.log")]
    assert instance.default_peer_factories(tmp_path, ROBOT, "laptop", StubBody(ROBOT), logs, environ) == {}
