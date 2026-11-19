"""The cached health of one robot: a background poller takes a snapshot every POLL_PERIOD_S through the car's
AgenticROS server (MCP alive, /hive/guard_state, one fresh message per body sensor); the goal callback only
judges the last snapshot (evaluate), it never calls MCP."""
import asyncio
import json
import time
from dataclasses import dataclass, field

GUARD_STATE_TOPIC = "/hive/guard_state"
GUARD_STATE_TYPE = "std_msgs/msg/String"
GUARD_MODES = ("idle", "timed", "nav", "direct", "estop", "override")
POLL_PERIOD_S = 2.0
READ_TIMEOUT_MS = 1500
MAX_AGE_S = 3 * POLL_PERIOD_S  # a snapshot older than this is stale: the poller is stuck


@dataclass(frozen=True)
class Check:
    ok: bool
    error: str = ""


@dataclass(frozen=True)
class HealthSnapshot:
    taken_at: float  # time.monotonic()
    mcp_alive: bool
    guard: object = None  # Check with .mode, or None when the body has no guarded base
    guard_mode: object = None
    sensors: dict = field(default_factory=dict)  # sensor id -> Check

    def as_dict(self, now):
        return {"age_s": round(now - self.taken_at, 3), "mcp_alive": self.mcp_alive,
                "guard": None if self.guard is None else {"ok": self.guard.ok, "mode": self.guard_mode,
                                                          "error": self.guard.error},
                "sensors": {sid: {"ok": c.ok, "error": c.error} for sid, c in sorted(self.sensors.items())}}


@dataclass(frozen=True)
class HealthView:
    """What acceptance judges: the problems of the cached snapshot (empty = healthy) and the guard's mode."""

    problems: tuple
    guard_mode: object = None
    sensors_ok: frozenset = frozenset()  # sensor ids whose check passed in a snapshot that is not stale

    @property
    def ok(self):
        return not self.problems


def evaluate(snapshot, now, *, shutting_down=False, max_age_s=MAX_AGE_S):
    """The HealthView of the cached snapshot at time now (monotonic). No snapshot yet is a problem, not health."""
    problems = ["the instance is shutting down"] if shutting_down else []
    if snapshot is None:
        return HealthView(tuple(problems + ["no health snapshot yet"]), None)
    age = now - snapshot.taken_at
    stale = age > max_age_s
    if stale:
        problems.append(f"health snapshot is {age:.1f} s old (stale, limit {max_age_s:g} s)")
    if not snapshot.mcp_alive:
        problems.append("AgenticROS server not running")
    if snapshot.guard is not None and not snapshot.guard.ok:
        problems.append(f"guard_state: {snapshot.guard.error}")
    problems += [f"sensor {sid}: {c.error}" for sid, c in sorted(snapshot.sensors.items()) if not c.ok]
    fresh = frozenset() if stale or not snapshot.mcp_alive else \
        frozenset(sid for sid, c in snapshot.sensors.items() if c.ok)
    return HealthView(tuple(problems), snapshot.guard_mode, fresh)


def guard_mode_of(message):
    """The mode of one /hive/guard_state message ({"data": JSON text}); raises ValueError when malformed."""
    data = json.loads(message["data"]) if isinstance(message, dict) else None
    mode = data.get("mode") if isinstance(data, dict) else None
    if mode not in GUARD_MODES:
        raise ValueError(f"guard_state mode {mode!r} is not one of {', '.join(GUARD_MODES)}")
    return mode


async def _read_check(client, topic, mtype):
    try:
        await client.read(topic, mtype, READ_TIMEOUT_MS)  # a truncated answer still proves a fresh message
    except Exception as exc:  # noqa: BLE001 - any failure is a failed check, reported with its text
        return Check(False, _short(exc))
    return Check(True)


async def _guard_check(client):
    try:
        read = await client.read(GUARD_STATE_TOPIC, GUARD_STATE_TYPE, READ_TIMEOUT_MS)
        return Check(True), guard_mode_of(read.message)
    except Exception as exc:  # noqa: BLE001
        return Check(False, _short(exc)), None


async def poll_once(client, sensors, *, guarded, clock=time.monotonic):
    """One HealthSnapshot. sensors: (sensor id, topic, type) of the body; guarded: the body has a guarded base."""
    if client is None or client.pid is None:
        return HealthSnapshot(clock(), False, Check(False, "no AgenticROS server") if guarded else None, None,
                              {sid: Check(False, "no AgenticROS server") for sid, _, _ in sensors})
    jobs = [_read_check(client, topic, mtype) for _, topic, mtype in sensors]
    if guarded:
        jobs.append(_guard_check(client))
    results = await asyncio.gather(*jobs)
    guard, mode = results[-1] if guarded else (None, None)
    checks = {sid: result for (sid, _, _), result in zip(sensors, results)}
    return HealthSnapshot(clock(), client.pid is not None, guard, mode, checks)


def _short(exc, limit=200):
    text = f"{type(exc).__name__}: {exc}"
    return text if len(text) <= limit else text[: limit - 3] + "..."
