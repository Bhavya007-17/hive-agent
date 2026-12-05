"""The cached health of one robot: a background poller takes a snapshot every POLL_PERIOD_S through the car's
AgenticROS server (MCP alive, /hive/guard_state, one fresh message per body sensor, and on a body with
localization the nav stack's /hive/localization_state); the goal callback only judges the last snapshot (evaluate),
it never calls MCP. Lost localization is reported (HealthView.localization_error), never a health problem: a car
that cannot navigate can still scan.

B4 (desktop gate, 2026-12-05): an image sensor's passing check counts for IMAGE_CHECK_PERIOD_S; its topic is read
again after that, or at the next poll when its check failed. Every read is a new rosbridge subscription, and the
real camera car's RealSense publishes RELIABLE + TRANSIENT_LOCAL, so each read made the car resend its image history
reliably over the lab Wi-Fi; read every POLL_PERIOD_S, that load stopped the best-effort depth frames perception
reads. The guard state and small sensor topics (a laser scan) are still read every poll.

A10: an observer (a robot some body names as its localization observer) also reads /hive/observer_lease, which the
peer localizer publishes in its domain at LEASE_RATE_HZ while it tracks. HealthView.observer_lease says why the
robot must stand still ("" = it need not): a fresh lease, or a lease the instance cannot judge (unreadable, a stale
snapshot, the server down). No message within the read is no lease. Like lost localization, it is never a health
problem: an observer that must stand still can still scan.

A10: a tracked body also reads /hive/track_state (the peer localizer's ok rule and its reason, in the body's own
domain). HealthView.track lets navigate_to tell an unconfirmed track (its plan starts with the confirm drive) from a
lost or ambiguous one (refused). Never a health problem either."""
import asyncio
import json
import math
import re
import time
from dataclasses import dataclass, field

from hive_agent.act.agenticros import COMMAND_EXPIRED, AgenticRosError

GUARD_STATE_TOPIC = "/hive/guard_state"
GUARD_STATE_TYPE = "std_msgs/msg/String"
GUARD_MODES = ("idle", "timed", "nav", "direct", "estop", "override")
POLL_PERIOD_S = 2.0
READ_TIMEOUT_MS = 1500
MAX_AGE_S = 3 * POLL_PERIOD_S  # a snapshot older than this is stale: the poller is stuck
IMAGE_TYPES = frozenset({"sensor_msgs/msg/Image", "sensor_msgs/msg/CompressedImage", "sensor_msgs/msg/PointCloud2"})
IMAGE_CHECK_PERIOD_S = 30.0  # a passing image-sensor check counts this long (module doc, B4 desktop gate)
LOCALIZATION_KEYS = frozenset({"ok", "epoch", "age_s"})  # hive_car_stack pose_publisher STATE_KEYS
LEASE_TOPIC = "/hive/observer_lease"  # hive_car_stack peer_localizer, in the observer's domain (volatile QoS)
LEASE_TYPE = "std_msgs/msg/String"
LEASE_KEYS = frozenset({"tracked", "epoch", "since"})  # hive_car_stack localizer_core lease_doc
LEASE_RATE_HZ = 2.0  # hive_car_stack peer_localizer LEASE_RATE_HZ: READ_TIMEOUT_MS spans 3 of its periods
_NO_MESSAGE = ("timeout waiting", "timed out waiting")  # the server's subscribe_once timeouts (skills/base.py)
_ID = re.compile(r"[a-z][a-z0-9_]*")
TRACK_STATE_SCHEMA = "hive.track-state.v1"  # hive_car_stack localizer_core TRACK_STATE_SCHEMA
TRACK_KEYS = frozenset({"schema", "tracked", "ok", "reason", "epoch", "confirmed", "strip_free", "confirm"})
TRACK_REASONS = ("observer_lost", "observer_epoch", "observer_moving", "ambiguous", "lost", "sigma",
                 "unconfirmed")  # hive_car_stack track_core ok_rule, first failing row first (docs/TRACKING.md)
UNCONFIRMED = "unconfirmed"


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
class Lease:
    """One /hive/observer_lease: the car this robot tracks, the observer epoch of the track, its start (wall s)."""

    tracked: str
    epoch: int
    since: float

    def as_dict(self):
        return {"tracked": self.tracked, "epoch": self.epoch, "since": self.since}


@dataclass(frozen=True)
class TrackState:
    """What the agent judges of one /hive/track_state: the tracked car, ok and the first failing row's reason (None
    when ok), the observer epoch, confirmed, the confirm strip being free, the last confirm episode (dict or None)."""

    tracked: str
    ok: bool
    reason: object
    epoch: int
    confirmed: bool
    strip_free: bool
    confirm: object = None

    def as_dict(self):
        return {"tracked": self.tracked, "ok": self.ok, "reason": self.reason, "epoch": self.epoch,
                "confirmed": self.confirmed, "strip_free": self.strip_free, "confirm": self.confirm}


@dataclass(frozen=True)
class HealthSnapshot:
    taken_at: float  # time.monotonic()
    mcp_alive: bool
    guard: object = None  # Check with .mode, or None when the body has no guarded base
    guard_mode: object = None
    sensors: dict = field(default_factory=dict)  # sensor id -> Check
    localization: object = None  # Check, or None when the body has no localization
    localization_state: object = None  # LocalizationState of a passed check
    lease: object = None  # Check of the observer lease read, or None when the robot observes nobody
    lease_state: object = None  # the Lease of a passed check, None when no lease came within the read
    track: object = None  # Check of the track state read, or None when the body is not tracked
    track_state: object = None  # TrackState of a passed check
    sensor_read_at: dict = field(default_factory=dict)  # sensor id -> clock() when its check last read the topic

    def as_dict(self, now):
        loc = self.localization
        out = {"age_s": round(now - self.taken_at, 3), "mcp_alive": self.mcp_alive,
               "guard": None if self.guard is None else {"ok": self.guard.ok, "mode": self.guard_mode,
                                                         "error": self.guard.error},
               "sensors": {sid: {"ok": c.ok, "error": c.error} for sid, c in sorted(self.sensors.items())},
               "localization": None if loc is None else {
                   "ok": loc.ok, "error": loc.error,
                   "state": None if self.localization_state is None else self.localization_state.as_dict()}}
        if self.lease is not None:
            out["observer_lease"] = {"ok": self.lease.ok, "error": self.lease.error,
                                     "lease": None if self.lease_state is None else self.lease_state.as_dict()}
        if self.track is not None:
            out["track"] = {"ok": self.track.ok, "error": self.track.error,
                            "state": None if self.track_state is None else self.track_state.as_dict()}
        return out


@dataclass(frozen=True)
class HealthView:
    """What acceptance judges: the problems of the cached snapshot (empty = healthy) and the guard's mode."""

    problems: tuple
    guard_mode: object = None
    sensors_ok: frozenset = frozenset()  # sensor ids whose check passed in a snapshot that is not stale
    localization: object = None  # LocalizationState of a snapshot that is not stale, else None
    localization_error: str = ""  # why localization is None
    observer_lease: str = ""  # why the robot must stand still (a fresh or unknown observer lease); "" = it need not
    track: object = None  # TrackState of a snapshot that is not stale (a tracked body), else None
    track_error: str = ""  # why track is None
    beliefs: object = None  # A11: the instance's beliefs {carried_object, location_id} at judgment time; None = unknown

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
    track, track_why = _track(snapshot, stale)
    return HealthView(tuple(problems), snapshot.guard_mode, fresh, loc, why, _lease(snapshot, stale), track,
                      track_why)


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


def _track(snapshot, stale):
    check = snapshot.track
    if check is None:
        return None, "the body is not tracked"
    if stale:
        return None, "health snapshot is stale"
    if not snapshot.mcp_alive:
        return None, "AgenticROS server not running"
    if not check.ok or snapshot.track_state is None:
        return None, f"track_state: {check.error or 'no state'}"
    return snapshot.track_state, ""


def _lease(snapshot, stale):
    """Why the robot must stand still now ("" = it need not): a fresh lease, or one that cannot be judged."""
    check = snapshot.lease
    if check is None:
        return ""
    unknown = "the observer lease is unknown, so the robot stands still as if it held one"
    if stale:
        return f"{unknown}: health snapshot is stale"
    if not snapshot.mcp_alive:
        return f"{unknown}: AgenticROS server not running"
    if not check.ok:
        return f"{unknown}: {check.error}"
    lease = snapshot.lease_state
    if lease is None:
        return ""
    return (f"{lease.tracked} holds this robot's observer lease (epoch {lease.epoch}): this robot tracks it and must "
            f"stand still; the lease ends with scripts/track_down.sh {lease.tracked}")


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


def lease_of(message):
    """The Lease of one /hive/observer_lease message ({"data": JSON text} of exactly tracked, epoch, since); raises
    ValueError when malformed."""
    text = message.get("data") if isinstance(message, dict) else None
    data = json.loads(text) if isinstance(text, str) else None
    if not isinstance(data, dict) or set(data) != LEASE_KEYS:
        raise ValueError(f"observer_lease must be a JSON object of exactly {sorted(LEASE_KEYS)}")
    tracked, epoch, since = data["tracked"], data["epoch"], data["since"]
    if not isinstance(tracked, str) or not _ID.fullmatch(tracked):
        raise ValueError(f"observer_lease tracked {tracked!r} is not a robot id")
    if not isinstance(epoch, int) or isinstance(epoch, bool) or epoch < 0:
        raise ValueError(f"observer_lease epoch {epoch!r} is not a non-negative integer")
    if not isinstance(since, (int, float)) or isinstance(since, bool) or not math.isfinite(since) or since < 0:
        raise ValueError(f"observer_lease since {since!r} is not a finite time")
    return Lease(tracked, epoch, float(since))


def track_state_of(message):
    """The TrackState of one /hive/track_state message ({"data": JSON text} of hive.track-state.v1); raises
    ValueError when malformed or inconsistent (ok with a reason, a reason outside TRACK_REASONS, ok unconfirmed)."""
    text = message.get("data") if isinstance(message, dict) else None
    data = json.loads(text) if isinstance(text, str) else None
    if not isinstance(data, dict) or data.get("schema") != TRACK_STATE_SCHEMA:
        raise ValueError(f"track_state must be a JSON object of schema {TRACK_STATE_SCHEMA}")
    missing = sorted(TRACK_KEYS - set(data))
    if missing:
        raise ValueError(f"track_state misses {missing}")
    tracked, ok, reason, epoch = data["tracked"], data["ok"], data["reason"], data["epoch"]
    confirmed, strip, confirm = data["confirmed"], data["strip_free"], data["confirm"]
    if not isinstance(tracked, str) or not _ID.fullmatch(tracked):
        raise ValueError(f"track_state tracked {tracked!r} is not a robot id")
    for name, value in (("ok", ok), ("confirmed", confirmed), ("strip_free", strip)):
        if not isinstance(value, bool):
            raise ValueError(f"track_state {name} {value!r} is not a boolean")
    if not isinstance(epoch, int) or isinstance(epoch, bool) or epoch < 0:
        raise ValueError(f"track_state epoch {epoch!r} is not a non-negative integer")
    if ok != (reason is None) or (reason is not None and reason not in TRACK_REASONS) or (ok and not confirmed):
        raise ValueError(f"track_state ok {ok} with reason {reason!r} (confirmed {confirmed}) is not a state of the "
                         f"ok rule")
    if confirm is not None and not isinstance(confirm, dict):
        raise ValueError(f"track_state confirm {confirm!r} is not null or an object")
    return TrackState(tracked, ok, reason, epoch, confirmed, strip, confirm)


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


def _no_message(exc):
    """The server's own subscribe_once timeout: no message within the read (not the MCP call's deadline)."""
    if not isinstance(exc, AgenticRosError) or exc.code != COMMAND_EXPIRED:
        return False
    text = (exc.message or "").lower()
    return any(t in text for t in _NO_MESSAGE)


async def _lease_check(client):
    try:
        read = await client.read(LEASE_TOPIC, LEASE_TYPE, READ_TIMEOUT_MS)
    except Exception as exc:  # noqa: BLE001 - no message is no lease; anything else leaves the lease unknown
        return (Check(True), None) if _no_message(exc) else (Check(False, _short(exc)), None)
    try:
        return Check(True), lease_of(read.message)
    except ValueError as exc:  # a malformed or truncated lease is unknown, never "no lease"
        return Check(False, _short(exc)), None


async def _track_check(client, topic, mtype):
    try:
        read = await client.read(topic, mtype, READ_TIMEOUT_MS)
        return Check(True), track_state_of(read.message)
    except Exception as exc:  # noqa: BLE001 - unreadable or malformed: no track state
        return Check(False, _short(exc)), None


async def _nothing():
    return None, None


async def poll_once(client, sensors, *, guarded, localization=None, lease=False, track=None, clock=time.monotonic,
                    previous=None):
    """One HealthSnapshot. sensors: (sensor id, topic, type) of the body; guarded: the body has a guarded base;
    localization: (topic, type) of the body's localization state, None when it has no localization; lease: the
    robot is an observer (it reads /hive/observer_lease); track: (topic, type) of a tracked body's track state;
    previous: the last snapshot, whose passing image-sensor checks younger than IMAGE_CHECK_PERIOD_S are kept
    instead of read again (module doc)."""
    if client is None or client.pid is None:
        dead = Check(False, "no AgenticROS server")
        return HealthSnapshot(clock(), False, dead if guarded else None, None,
                              {sid: dead for sid, _, _ in sensors}, dead if localization else None,
                              lease=dead if lease else None, track=dead if track else None)
    now = clock()
    kept = _kept_image_checks(sensors, previous, now)
    read = [(sid, topic, mtype) for sid, topic, mtype in sensors if sid not in kept]
    jobs = [_read_check(client, topic, mtype) for _, topic, mtype in read]
    loc_job = _localization_check(client, *localization) if localization else _nothing()
    guard_job = _guard_check(client) if guarded else _nothing()
    lease_job = _lease_check(client) if lease else _nothing()
    track_job = _track_check(client, *track) if track else _nothing()
    *results, (loc, state), (guard, mode), (held, leased), (tracked, track_state) = await asyncio.gather(
        *jobs, loc_job, guard_job, lease_job, track_job)
    fresh = {sid: result for (sid, _, _), result in zip(read, results)}
    checks = {sid: kept[sid][0] if sid in kept else fresh[sid] for sid, _, _ in sensors}
    read_at = {sid: kept[sid][1] if sid in kept else now for sid, _, _ in sensors}
    return HealthSnapshot(clock(), client.pid is not None, guard, mode, checks, loc, state, held, leased, tracked,
                          track_state, read_at)


def _kept_image_checks(sensors, previous, now):
    """sensor id -> (Check, read_at) of the previous snapshot's passing image-sensor checks still in their period."""
    if previous is None or not previous.mcp_alive:
        return {}
    kept = {}
    for sid, _, mtype in sensors:
        check, at = previous.sensors.get(sid), previous.sensor_read_at.get(sid)
        if mtype in IMAGE_TYPES and check is not None and check.ok and at is not None \
                and now - at < IMAGE_CHECK_PERIOD_S:
            kept[sid] = (check, at)
    return kept


def _short(exc, limit=200):
    text = f"{type(exc).__name__}: {exc}"
    return text if len(text) <= limit else text[: limit - 3] + "..."
