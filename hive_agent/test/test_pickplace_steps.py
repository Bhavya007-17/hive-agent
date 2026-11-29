"""A11 primitives of pick_object / place_object: gripper_set through the car's own session, and the read-only peer
steps (peer_check_fresh, peer_snapshot) through ctx.peer(source). Real laptop bodies, fake clients: no MCP, no ROS."""
import asyncio
import dataclasses
import json
from pathlib import Path
from types import MappingProxyType

import pytest

from hive_agent.act.agenticros import COMMAND_EXPIRED, AgenticRosError, Snapshot
from hive_agent.body import load_body
from hive_agent.core.skills import SkillContext
from hive_agent.skills import base
from hive_agent.skills import step_plan as sp

REPO = Path(__file__).resolve().parents[2]
SOURCE = "camera_01"
CAMERA_TOPIC, CAMERA_TYPE = "/camera/camera/color/image_raw", "sensor_msgs/msg/Image"


@pytest.fixture(scope="module")
def gripper():
    return load_body(REPO / "robots", "gripper_01", "laptop")


@pytest.fixture(scope="module")
def desk_gripper():
    return load_body(REPO / "robots", "gripper_01", "desktop")


@dataclasses.dataclass(frozen=True)
class Read:
    topic: str
    message: object
    truncated: bool = False
    original_size: object = None


class Car:
    """The car's own session: records publishes."""

    def __init__(self):
        self.calls = []

    async def publish(self, topic, mtype, msg):
        self.calls.append((topic, mtype, msg))
        return True


class Peer:
    """A read-only peer session: read and snapshot only (the real one has no publish either)."""

    def __init__(self, *, reads=None, snaps=None):
        self.reads, self.snaps, self.calls = list(reads or []), list(snaps or []), []

    async def read(self, topic, mtype, timeout_ms):
        self.calls.append(("read", topic, mtype, timeout_ms))
        answer = self.reads.pop(0)
        if isinstance(answer, BaseException):
            raise answer
        return answer

    async def snapshot(self, *, timeout_ms=10000):
        self.calls.append(("snapshot", timeout_ms))
        answer = self.snaps.pop(0)
        if isinstance(answer, BaseException):
            raise answer
        return answer


def make_run(body, tmp_path, car=None, peers=None):
    env = base.SkillEnv(robot_id="gripper_01", body=body, profile="laptop", root=REPO, runs_dir=tmp_path)
    log = base.AttemptLog(tmp_path / "attempt.jsonl")
    peers = peers or {}
    ctx = SkillContext(lambda fraction: None, peer=lambda source: peers.get(source))
    return base.Run(env, {}, "1.t1.a1-test", "run-test", None, log, base.RecordingClient(car, log), ctx=ctx)


def log_lines(tmp_path):
    return [json.loads(line) for line in (tmp_path / "attempt.jsonl").read_text().splitlines()]


def step(primitive, **args):
    return sp.Step(id=primitive.replace("peer_", "p")[:32], primitive=primitive, args=args)


def peer_args(timeout_ms=700):
    return {"robot": SOURCE, "sensor": "camera", "timeout_ms": timeout_ms}


def with_fact(body, key, fact):
    return dataclasses.replace(body, facts=MappingProxyType({**body.facts, key: fact}))


# ------------------------------------------------------------------ gripper_set


@pytest.mark.parametrize("open_, data", [(False, False), (True, True)])
def test_gripper_set_publishes_the_open_value_on_the_gripper_topic(gripper, tmp_path, open_, data):
    car = Car()
    assert asyncio.run(base.run_primitive(make_run(gripper, tmp_path, car), step("gripper_set", open=open_))) is True
    assert car.calls == [("/gripper_open", "std_msgs/msg/Bool", {"data": data})]
    assert [line["tool"] for line in log_lines(tmp_path) if line["kind"] == "mcp"] == ["ros2_publish"]


def test_gripper_set_follows_the_bodys_open_value(gripper, tmp_path):
    closed_true = gripper.facts["gripper.open_value"].model_copy(update={"value": False})
    car = Car()
    run = make_run(with_fact(gripper, "gripper.open_value", closed_true), tmp_path, car)
    asyncio.run(base.run_primitive(run, step("gripper_set", open=True)))
    asyncio.run(base.run_primitive(run, step("gripper_set", open=False)))
    assert [c[2] for c in car.calls] == [{"data": False}, {"data": True}]


@pytest.mark.parametrize("key", ["gripper.topic", "gripper.type", "gripper.open_value"])
def test_gripper_set_with_an_unknown_gripper_fact_sends_nothing(gripper, desk_gripper, tmp_path, key):
    unknown = desk_gripper.facts["gripper.starts_open"]
    assert not unknown.known
    fact = gripper.facts[key].model_copy(update={"evidence": unknown.evidence})
    car = Car()
    with pytest.raises(base.StepFailure) as err:
        asyncio.run(base.run_primitive(make_run(with_fact(gripper, key, fact), tmp_path, car),
                                       step("gripper_set", open=False)))
    assert err.value.code == "not_ready" and key in err.value.message
    assert car.calls == []


def test_gripper_set_without_a_car_is_service_unavailable(gripper, tmp_path):
    with pytest.raises(base.StepFailure) as err:
        asyncio.run(base.run_primitive(make_run(gripper, tmp_path, None), step("gripper_set", open=False)))
    assert err.value.code == "SERVICE_UNAVAILABLE"


# ------------------------------------------------------------------ the source's sensor


def test_the_source_sensor_comes_from_the_source_robots_own_body(gripper, tmp_path):
    env = make_run(gripper, tmp_path).env
    sid, topic, mtype, rate = env.source_sensor(SOURCE, "camera")
    assert (sid, topic, mtype) == ("camera", CAMERA_TOPIC, CAMERA_TYPE) and rate > 0
    assert env.source_sensor("lidar_01", "lidar") is None  # not a verification source of this body
    assert env.source_sensor(SOURCE, "lidar") is None  # the pair is not listed


# ------------------------------------------------------------------ peer_check_fresh / peer_snapshot


def test_peer_steps_read_through_the_sources_peer_session_and_log_as_peer(gripper, tmp_path):
    snap = Snapshot(CAMERA_TOPIC, 640, 480, "image/png", b"png-bytes")
    peer, car = Peer(reads=[Read(CAMERA_TOPIC, None, True, 1228800)], snaps=[snap]), Car()
    run = make_run(gripper, tmp_path, car, {SOURCE: peer})
    assert asyncio.run(base.run_primitive(run, step("peer_check_fresh", **peer_args()))) is True
    assert asyncio.run(base.run_primitive(run, step("peer_snapshot", **peer_args(5000)))) is snap
    (read, *_, read_ms), snapshot = peer.calls
    assert read == "read" and peer.calls[0][1:3] == (CAMERA_TOPIC, CAMERA_TYPE) and 0 < read_ms <= 700
    assert snapshot == ("snapshot", 5000)
    assert car.calls == []  # nothing goes through the car's own session
    peer_lines = [line for line in log_lines(tmp_path) if line["kind"] == "peer"]
    assert [(line["source"], line["tool"], line["ok"]) for line in peer_lines] == [
        (SOURCE, "ros2_subscribe_once", True), (SOURCE, "ros2_camera_snapshot", True)]
    assert not [line for line in log_lines(tmp_path) if line["kind"] == "mcp"]


def test_a_peer_step_without_a_peer_session_is_service_unavailable(gripper, tmp_path):
    for primitive in ("peer_check_fresh", "peer_snapshot"):
        with pytest.raises(base.StepFailure) as err:
            asyncio.run(base.run_primitive(make_run(gripper, tmp_path), step(primitive, **peer_args())))
        assert err.value.code == "SERVICE_UNAVAILABLE" and SOURCE in err.value.message


def test_a_peer_snapshot_without_image_data_is_stale(gripper, tmp_path):
    peer = Peer(snaps=[Snapshot(CAMERA_TOPIC, 640, 480, "image/png", b"")])
    with pytest.raises(base.StepFailure) as err:
        asyncio.run(base.run_primitive(make_run(gripper, tmp_path, peers={SOURCE: peer}),
                                       step("peer_snapshot", **peer_args())))
    assert err.value.code == "SENSOR_STALE"


def test_a_silent_peer_camera_is_stale(gripper, tmp_path):
    peer = Peer(reads=[AgenticRosError(COMMAND_EXPIRED, "ros2_subscribe_once", "Timeout waiting for message")])
    with pytest.raises(base.StepFailure) as err:
        asyncio.run(base.run_primitive(make_run(gripper, tmp_path, peers={SOURCE: peer}),
                                       step("peer_check_fresh", **peer_args())))
    assert err.value.code == "SENSOR_STALE"
    assert [line["ok"] for line in log_lines(tmp_path) if line["kind"] == "peer"] == [False]


def test_a_peer_step_for_a_pair_that_is_not_a_source_reads_nothing(gripper, tmp_path):
    peer = Peer()
    run = make_run(gripper, tmp_path, peers={SOURCE: peer, "lidar_01": peer})
    with pytest.raises(base.StepFailure) as err:
        asyncio.run(base.run_primitive(run, step("peer_check_fresh", robot="lidar_01", sensor="lidar",
                                                 timeout_ms=700)))
    assert err.value.code == "not_ready" and peer.calls == []


def test_peer_steps_count_their_timeout(gripper):
    assert base.step_seconds({"primitive": "peer_snapshot", "args": peer_args(5000)}) == 5.0
    assert base.step_seconds({"primitive": "gripper_set", "args": {"open": False}}) == 0
