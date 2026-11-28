"""A10: the observer lease. While the peer localizer tracks a car, it publishes /hive/observer_lease in the
observer's domain; the observer's instance reads it with its health (only a robot some body names as its
localization observer reads it). While a lease is fresh, or while the instance cannot tell (unreadable, stale,
server down), the observer's motion skills (navigate_to, map_area) are rejected observer_lease and show ready false
in the fleet report; scan_route stays available. A lease is never a health problem. Refusals first."""
import asyncio
import json
import math
from pathlib import Path

import pytest

from agent_stubs import FakeCar, FakeClient
from hive_agent.act.agenticros import COMMAND_EXPIRED, SERVICE_UNAVAILABLE, AgenticRosError
from hive_agent.body import load_body
from hive_agent.body.loader import tracked_by
from hive_agent.core import health as hl
from hive_agent.core.health import HealthView, LocalizationState
from hive_agent.core.instance import Instance
from hive_agent.skills import base, registry
from hive_agent.teach import store
from teach_builders import place_entry, route_entry

REPO = Path(__file__).resolve().parents[2]
LIDAR, CAMERA, GRIPPER = "lidar_01", "camera_01", "gripper_01"
EPOCH = 3
READY = {"ready": True, "code": None, "reason": None}
NO_MESSAGE = AgenticRosError(COMMAND_EXPIRED, "ros2_subscribe_once",
                             "Timeout waiting for message on /hive/observer_lease")


def lease(tracked="gripper_01", epoch=EPOCH, since=1764300000.5):
    return json.dumps({"tracked": tracked, "epoch": epoch, "since": since})


# ------------------------------------------------------------------ the lease message (refusals first)


@pytest.mark.parametrize("text", [
    "not json", json.dumps([1]), json.dumps({"tracked": "gripper_01", "epoch": 3}),
    json.dumps({"tracked": "gripper_01", "epoch": 3, "since": 1.0, "x": 1}), lease(tracked=""),
    lease(tracked="Gripper"), lease(tracked=3), lease(epoch=-1), lease(epoch=2.0), lease(epoch=True),
    lease(since="1.0"), lease(since=math.inf), lease(since=-1.0), lease(since=True),
])
def test_a_malformed_lease_raises(text):
    with pytest.raises(ValueError):
        hl.lease_of({"data": text})


@pytest.mark.parametrize("message", [None, "text", {"ranges": []}, {"data": 3}])
def test_a_lease_message_without_json_text_raises(message):
    with pytest.raises(ValueError):
        hl.lease_of(message)


def test_a_lease_parses():
    assert hl.lease_of({"data": lease()}) == hl.Lease("gripper_01", EPOCH, 1764300000.5)


# ------------------------------------------------------------------ the lease in the cached health


class LeaseClient(FakeClient):
    """answer: lease text, an exception to raise, or None (a truncated read: no message data)."""

    def __init__(self, answer):
        super().__init__()
        self.answer = answer

    async def read(self, topic, mtype, timeout_ms):
        if topic != hl.LEASE_TOPIC:
            return await super().read(topic, mtype, timeout_ms)
        self.calls.append(("read", topic))
        assert mtype == hl.LEASE_TYPE
        if isinstance(self.answer, BaseException):
            raise self.answer
        message = None if self.answer is None else {"data": self.answer}
        return type("R", (), {"message": message, "truncated": self.answer is None})()


def poll(client, lease=True):
    return asyncio.run(hl.poll_once(client, (), guarded=True, lease=lease, clock=lambda: 100.0))


@pytest.mark.parametrize("answer, words", [
    ("garbage", "unknown"),                                                        # malformed: unknown = held
    (None, "unknown"),                                                             # truncated: no data
    (AgenticRosError(SERVICE_UNAVAILABLE, "ros2_subscribe_once", "not connected to rosbridge"), "unknown"),
    (AgenticRosError(COMMAND_EXPIRED, "ros2_subscribe_once", "no answer within 4.5 s"), "unknown"),  # MCP deadline
    (TimeoutError("no message"), "unknown"),                                       # not the server's timeout
])
def test_an_unreadable_lease_is_unknown_and_unknown_holds_the_robot(answer, words):
    view = hl.evaluate(poll(LeaseClient(answer)), 101.0)
    assert view.observer_lease and words in view.observer_lease, view.observer_lease
    assert view.ok  # never a health problem: the robot can still scan


def test_a_fresh_lease_holds_the_robot_and_names_the_tracked_car():
    snap = poll(LeaseClient(lease()))
    view = hl.evaluate(snap, 101.0)
    assert view.ok and "gripper_01" in view.observer_lease and f"epoch {EPOCH}" in view.observer_lease
    assert snap.as_dict(101.0)["observer_lease"] == {
        "ok": True, "error": "", "lease": {"tracked": "gripper_01", "epoch": EPOCH, "since": 1764300000.5}}


def test_no_lease_message_within_the_read_is_no_lease():
    snap = poll(LeaseClient(NO_MESSAGE))
    view = hl.evaluate(snap, 101.0)
    assert view.ok and view.observer_lease == ""
    assert snap.as_dict(101.0)["observer_lease"] == {"ok": True, "error": "", "lease": None}


def test_a_stale_snapshot_or_a_dead_server_holds_an_observer():
    stale = hl.evaluate(poll(LeaseClient(NO_MESSAGE)), 100.0 + hl.MAX_AGE_S + 1)
    assert "unknown" in stale.observer_lease and "stale" in stale.observer_lease
    dead = hl.evaluate(poll(None), 101.0)
    assert "unknown" in dead.observer_lease
    view = hl.evaluate(poll(LeaseClient(NO_MESSAGE)), 101.0)
    import dataclasses
    down = hl.evaluate(dataclasses.replace(poll(LeaseClient(NO_MESSAGE)), mcp_alive=False), 101.0)
    assert view.observer_lease == "" and "unknown" in down.observer_lease


def test_a_robot_that_observes_nobody_never_reads_the_lease():
    client = LeaseClient(lease())
    snap = poll(client, lease=False)
    assert ("read", hl.LEASE_TOPIC) not in client.calls and snap.lease is None
    assert hl.evaluate(snap, 101.0).observer_lease == "" and "observer_lease" not in snap.as_dict(101.0)
    assert hl.evaluate(poll(None, lease=False), 101.0).observer_lease == ""


def test_the_lease_read_bound_spans_several_lease_periods():
    assert hl.READ_TIMEOUT_MS / 1000 >= 3 / hl.LEASE_RATE_HZ


# ------------------------------------------------------------------ who is an observer: the robot data


def test_the_observer_is_named_by_the_tracked_bodys_localization():
    robots = REPO / "robots"
    assert tracked_by(robots, LIDAR) == (GRIPPER,)
    assert tracked_by(robots, CAMERA) == () and tracked_by(robots, GRIPPER) == ()


def test_a_body_file_that_does_not_validate_names_no_observer(tmp_path):
    robots = tmp_path / "robots"
    robots.mkdir()
    for name in (f"{GRIPPER}.yaml", f"{LIDAR}.yaml", f"{GRIPPER}.emulated.yaml"):
        (robots / name).write_text((REPO / "robots" / name).read_text(encoding="utf-8"), encoding="utf-8")
    assert tracked_by(robots, LIDAR) == (GRIPPER,)
    (robots / f"{GRIPPER}.yaml").write_text("schema: hive.body.v1\nrobot_id: [\n", encoding="utf-8")
    assert tracked_by(robots, LIDAR) == ()  # its peer localizer cannot start: scripts/track_params.py loads it
    assert tracked_by(tmp_path / "nothing", LIDAR) == ()


# ------------------------------------------------------------------ the observer's skills


@pytest.fixture
def root(tmp_path):
    r = tmp_path / "repo"
    (r / "arena").mkdir(parents=True)
    text = (REPO / "arena" / "arena.laptop.yaml").read_text(encoding="utf-8").split("\n# ---- teach:")[0]
    (r / "arena" / "arena.laptop.yaml").write_text(text.rstrip("\n") + "\n", encoding="utf-8")
    store.write_entry(r, "laptop", "routes", "pickup_corridor", LIDAR, route_entry())
    store.write_entry(r, "laptop", "places", "dropoff_zone", LIDAR, place_entry(epoch=EPOCH))
    return r


def env_of(root, robot=LIDAR):
    body = load_body(REPO / "robots", robot, "laptop")
    return base.SkillEnv(robot_id=robot, body=body, profile="laptop", root=root)


def health(held=""):
    return HealthView((), "idle", frozenset({"lidar"}), LocalizationState(True, EPOCH, 0.05), "", held)


HELD = "gripper_01 holds this robot's observer lease (epoch 3)"
GOALS = {"navigate_to": {"location_id": "dropoff_zone", "route_id": None}, "map_area": {"area_id": "arena"},
         "scan_route": {"route_id": "pickup_corridor"}}


@pytest.mark.parametrize("skill", ["navigate_to", "map_area"])
def test_a_held_lease_rejects_the_observers_motion_skills(root, skill):
    table = registry.table(env_of(root))
    problem = table[skill][2](GOALS[skill], health(HELD))
    assert problem == (base.OBSERVER_LEASE, HELD), problem
    assert base.OBSERVER_LEASE in registry.SKILLS[skill].failure_codes
    assert table[skill][2](GOALS[skill], health()) is None  # the same goal without the lease passes


def test_scan_route_stays_available_under_a_lease(root):
    assert registry.table(env_of(root))["scan_route"][2](GOALS["scan_route"], health(HELD)) is None


def test_the_fleet_report_shows_the_motion_skills_not_ready_observer_lease(root):
    env = env_of(root)
    inst = Instance(robot_id=LIDAR, body=env.body, profile="laptop", car_factory=FakeCar(), root=root,
                    skills=registry.table(env), lease=True)
    skills = inst.capabilities(health(HELD))["skills"]
    for name in ("navigate_to", "map_area"):
        assert skills[name] == {"ready": False, "code": "observer_lease", "reason": HELD}, skills[name]
    assert skills["scan_route"] == READY
    free = inst.capabilities(health())
    assert free["skills"] == {"map_area": READY, "navigate_to": READY, "scan_route": READY}
    assert free["places"] == ["dropoff_zone"] and inst.capabilities(health(HELD))["places"] == ["dropoff_zone"]


def test_the_instance_reads_the_lease_only_as_an_observer(root):
    env = env_of(root)
    for lease_flag in (True, False):
        car = FakeCar()
        inst = Instance(robot_id=LIDAR, body=env.body, profile="laptop", car_factory=car, root=root,
                        skills=registry.table(env), lease=lease_flag)
        client = LeaseClient(NO_MESSAGE)

        async def once():
            inst._stop_loop = asyncio.Event()
            inst._stop_loop.set()
            await inst._poll(client)

        asyncio.run(once())
        assert (("read", hl.LEASE_TOPIC) in client.calls) is lease_flag
        assert (inst._snapshot.lease is not None) is lease_flag
