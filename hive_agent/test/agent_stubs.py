"""Test stand-ins: a body with the LoadedBody contract and a fake car client (no MCP, no ROS of a car).

Not a test module (no test_ prefix). Robot ids here are test ids, never a fleet's."""
import json
from dataclasses import dataclass

from hive_agent.body import schema


@dataclass(frozen=True)
class StubFact:
    value: object
    evidence_class: str = "declared"


class StubBody:
    """skills: {name: requires}; unknown: {name: unknown keys}; one lidar-like sensor and a guarded base."""

    def __init__(self, robot_id, *, skills=None, unknown=None, primitives=("read", "check_fresh", "timed_move",
                                                                            "stop", "wait"),
                 sensors=(("scanner", "/scan", "sensor_msgs/msg/LaserScan"),), parked_at="dock", localization="none",
                 observer=None, verification_sources=()):
        self.robot_id = robot_id
        self.profile = "laptop"
        self.digest = "d" * 64
        self.skills = {k: tuple(v) for k, v in (skills or {}).items()}
        self._unknown = unknown or {}
        self.primitives = tuple(primitives)
        self.parked_at = parked_at
        self._sensors = sensors
        self.localization = localization
        self.observer = observer
        self.verification_sources = tuple(verification_sources)
        self.facts = {}
        for sid, topic, mtype in sensors:
            self.facts[f"{sid}.topic"] = StubFact(topic)
            self.facts[f"{sid}.type"] = StubFact(mtype)

    def pose_sensors(self):
        return schema.POSE_SENSORS[self.localization]

    def unknown_requirements(self, skill):
        if skill not in self.skills:
            raise KeyError(skill)
        return tuple(self._unknown.get(skill, ()))

    def summary(self):
        return {"robot_id": self.robot_id, "digest": self.digest,
                "sensors": [{"id": sid, "kind": sid} for sid, _, _ in self._sensors],
                "skills": {k: {"requires": list(v), "unknown": list(self._unknown.get(k, ()))}
                           for k, v in self.skills.items()}}


@dataclass(frozen=True)
class Read:
    topic: str
    message: object
    truncated: bool = False
    original_size: object = None


class FakeClient:
    """Records every call. guard_mode is what /hive/guard_state reports; failing names topics whose read fails."""

    def __init__(self):
        self.pid = 4242
        self.guard_mode = "idle"
        self.failing = set()
        self.calls = []

    async def capabilities(self):
        return ()

    async def read(self, topic, mtype, timeout_ms):
        self.calls.append(("read", topic))
        if topic in self.failing:
            raise TimeoutError(f"no message on {topic}")
        if topic == "/hive/guard_state":
            return Read(topic, {"data": json.dumps({"mode": self.guard_mode, "foreign_pubs": 0})})
        return Read(topic, {"ranges": []})

    async def estop(self):
        self.calls.append(("estop",))

    async def publish(self, topic, mtype, msg):
        self.calls.append(("publish", topic, json.loads(msg["data"]) if "data" in msg else msg))

    def stops(self):
        return [c for c in self.calls if c[0] in ("estop", "publish")]


class FakeCar:
    """car_factory for Instance: every session yields the same FakeClient."""

    def __init__(self, client=None):
        self.client = client or FakeClient()
        self.sessions = 0

    def __call__(self):
        return self

    async def __aenter__(self):
        self.sessions += 1
        return self.client

    async def __aexit__(self, *exc):
        return False


class FakePeer:
    """peer factory for Instance (A11): a stand-in for act/agenticros.PeerSensing with a pid; fail: never starts."""

    def __init__(self, source, *, peer_for, fail=False):
        self.robot_id, self.peer_for = source, peer_for
        self.fail = fail
        self.pid = None
        self.sessions = 0
        self.closed = 0

    def __call__(self):
        return self

    async def __aenter__(self):
        self.sessions += 1
        if self.fail:
            raise RuntimeError("peer server down")
        self.pid = 5000 + self.sessions
        return self

    async def __aexit__(self, *exc):
        self.pid = None
        self.closed += 1
        return False
