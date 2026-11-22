"""The cached health of one robot: a background poller takes a snapshot every POLL_PERIOD_S through the car's
AgenticROS server (MCP alive, /hive/guard_state, one fresh message per body sensor, and on a body with
localization the nav stack's /hive/localization_state); the goal callback only judges the last snapshot (evaluate),
it never calls MCP. Lost localization is reported (HealthView.localization_error), never a health problem: a car
that cannot navigate can still scan."""
import asyncio
import json
import math
import time
from dataclasses import dataclass, field

GUARD_STATE_TOPIC = "/hive/guard_state"
GUARD_STATE_TYPE = "std_msgs/msg/String"
GUARD_MODES = ("idle", "timed", "nav", "direct", "estop", "override")
POLL_PERIOD_S = 2.0
READ_TIMEOUT_MS = 1500
MAX_AGE_S = 3 * POLL_PERIOD_S  # a snapshot older than this is stale: the poller is stuck
LOCALIZATION_KEYS = frozenset({"ok", "epoch", "age_s"})  # hive_car_stack pose_publisher STATE_KEYS


@dataclass(frozen=True)
class Check:
    ok: bool
    error: str = ""


@dataclass(frozen=True)
class LocalizationState:
    """One /hive/localization_state: ok, the SLAM session's epoch (bumped on every reset), the pose's age."""

    ok: bool
    epoch: int
    age_s: object  # float, or None when there is no pose

    def as_dict(self):
        return {"ok": self.ok, "epoch": self.epoch, "age_s": self.age_s}


@dataclass(frozen=True)
class HealthSnapshot:
    taken_at: float  # time.monotonic()
    mcp_alive: bool
    guard: object = None  # Check with .mode, or None when the body has no guarded base
    guard_mode: object = None
    sensors: dict = field(default_factory=dict)  # sensor id -> Check
    localization: object = None  # Check, or None when the body has no localization
    localization_state: object = None  # LocalizationState of a passed check

    def as_dict(self, now):
        loc = self.localization
        return {"age_s": round(now - self.taken_at, 3), "mcp_alive": self.mcp_alive,
                "guard": None if self.guard is None else {"ok": self.guard.ok, "mode": self.guard_mode,
                                                          "error": self.guard.error},
                "sensors": {sid: {"ok": c.ok, "error": c.error} for sid, c in sorted(self.sensors.items())},
                "localization": None if loc is None else {
                    "ok": loc.ok, "error": loc.error,
                    "state": None if self.localization_state is None else self.localization_state.as_dict()}}


@dataclass(frozen=True)
class HealthView:
    """What acceptance judges: the problems of the cached snapshot (empty = healthy) and the guard's mode."""

    problems: tuple
    guard_mode: object = None
    sensors_ok: frozenset = frozenset()  # sensor ids whose check passed in a snapshot that is not stale
    localization: object = None  # LocalizationState of a snapshot that is not stale, else None
    localization_error: str = ""  # why localization is None

    @property
    def ok(self):
        return not self.problems


def evaluate(snapshot, now, *, shutting_down=False, max_age_s=MAX_AGE_S):
    """The HealthView of the cached snapshot at time now (monotonic). No snapshot yet is a problem, not health."""
    problems = ["the instance is shutting down"] if shutting_down else []
    if snapshot is None:
        return HealthView(tuple(problems + ["no health snapshot yet"]), None,
                          localization_error="no health snapshot yet")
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
    loc, why = _localization(snapshot, stale)
    return HealthView(tuple(problems), snapshot.guard_mode, fresh, loc, why)


def _localization(snapshot, stale):
    check = snapshot.localization
    if check is None:
        return None, "the body has no localization"
    if stale:
        return None, "health snapshot is stale"
    if not snapshot.mcp_alive:
        return None, "AgenticROS server not running"
    if not check.ok or snapshot.localization_state is None:
        return None, f"localization_state: {check.error or 'no state'}"
    return snapshot.localization_state, ""


def localization_of(message):
    """The LocalizationState of one /hive/localization_state message ({"data": JSON text} of exactly ok, epoch,
    age_s); raises ValueError when malformed."""
    text = message.get("data") if isinstance(message, dict) else None
    data = json.loads(text) if isinstance(text, str) else None
    if not isinstance(data, dict) or set(data) != LOCALIZATION_KEYS:
        raise ValueError(f"localization_state must be a JSON object of exactly {sorted(LOCALIZATION_KEYS)}")
    ok, epoch, age = data["ok"], data["epoch"], data["age_s"]
    if not isinstance(ok, bool):
        raise ValueError(f"localization_state ok {ok!r} is not a boolean")
    if not isinstance(epoch, int) or isinstance(epoch, bool) or epoch < 0:
        raise ValueError(f"localization_state epoch {epoch!r} is not a non-negative integer")
    if age is not None and (not isinstance(age, (int, float)) or isinstance(age, bool) or not math.isfinite(age)
                            or age < 0):
        raise ValueError(f"localization_state age_s {age!r} is not null or a finite age")
    return LocalizationState(ok, epoch, None if age is None else float(age))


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


async def _localization_check(client, topic, mtype):
    try:
        read = await client.read(topic, mtype, READ_TIMEOUT_MS)
        return Check(True), localization_of(read.message)
    except Exception as exc:  # noqa: BLE001
        return Check(False, _short(exc)), None


async def _nothing():
    return None, None


async def poll_once(client, sensors, *, guarded, localization=None, clock=time.monotonic):
    """One HealthSnapshot. sensors: (sensor id, topic, type) of the body; guarded: the body has a guarded base;
    localization: (topic, type) of the body's localization state, None when it has no localization."""
    if client is None or client.pid is None:
        dead = Check(False, "no AgenticROS server")
        return HealthSnapshot(clock(), False, dead if guarded else None, None,
                              {sid: dead for sid, _, _ in sensors}, dead if localization else None)
    jobs = [_read_check(client, topic, mtype) for _, topic, mtype in sensors]
    loc_job = _localization_check(client, *localization) if localization else _nothing()
    guard_job = _guard_check(client) if guarded else _nothing()
    *results, (loc, state), (guard, mode) = await asyncio.gather(*jobs, loc_job, guard_job)
    checks = {sid: result for (sid, _, _), result in zip(sensors, results)}
    return HealthSnapshot(clock(), client.pid is not None, guard, mode, checks, loc, state)


def _short(exc, limit=200):
    text = f"{type(exc).__name__}: {exc}"
    return text if len(text) <= limit else text[: limit - 3] + "..."
