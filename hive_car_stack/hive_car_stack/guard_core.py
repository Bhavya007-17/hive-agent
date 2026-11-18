"""The cmd guard's whole behaviour as pure functions on frozen values (contracts G1 and G2).

One guard per car is the only publisher of ours on the car's /cmd_vel. The car holds its last command for
ever, so every motion the guard sends is bounded: a timed move ends after its duration, a direct pulse and a
nav stream end when they are not refreshed within the deadman time, a zero on the direct input latches an
estop, and every return to idle is followed by `idle_zeros` zero twists. A second /cmd_vel publisher (a manual
operator) makes the guard silent (mode override) and drops what it was doing; nothing resumes afterwards. When the
override cut a motion of ours short, the `idle_zeros` zeros go out as soon as no foreign publisher is left: an
operator who never publishes must not leave the car with our last command. While one stays, the car is theirs.

Nothing here reads a clock, does I/O or imports ROS: `now` (monotonic seconds) and `wall_time` are arguments,
so every rule is testable without ROS. hive_car_stack.cmd_guard wires this module to ROS.

    params_from_dict(data), params_from_json(text) -> GuardParams    contract G2; GuardParamsError says what to fix
    initial_state(params) -> GuardState                               owes idle_zeros zeros once (start-up)
    on_timed(state, params, text, now) -> GuardState                  text: the /hive/cmd_vel_timed payload
    on_direct(state, params, v, w, now), on_nav(state, params, v, w, now) -> GuardState
    tick(state, params, now, publisher_count) -> (GuardState, Twist2D | None)   None: publish nothing
    due(state, params, now) -> bool                                   a tick now ends the active mode (20 ms watch)
    snapshot(state, params, wall_time) -> dict                        the /hive/guard_state document
    shape(params, v, w) -> Shaped                                     caps, then the per-wheel floor
    needs_exit_zeros(state, publisher_count) -> bool                  zeros owed before the process exits
"""
import json
import math
import re
from dataclasses import asdict, dataclass, replace

PARAMS_SCHEMA = "hive.guard-params.v1"
PARAMS_KEYS = ("schema", "robot_id", "cmd_vel_topic", "v_max_mps", "w_max_radps", "wheel_base_m", "wheel_start_mps")
TIMED_KEYS = ("v", "w", "duration_s", "seq")

TIMED_TOPIC = "/hive/cmd_vel_timed"
NAV_TOPIC = "/hive/cmd_vel_nav"
DIRECT_TOPIC = "/hive/cmd_vel_in"
STATE_TOPIC = "/hive/guard_state"
GUARD_TOPICS = (TIMED_TOPIC, NAV_TOPIC, DIRECT_TOPIC, STATE_TOPIC)

IDLE, TIMED, DIRECT, NAV, ESTOP, OVERRIDE = "idle", "timed", "direct", "nav", "estop", "override"
ACTIVE_MODES = (TIMED, DIRECT, NAV, ESTOP)
MOTION_MODES = (TIMED, DIRECT, NAV)  # the active modes whose output moves the car (estop sends zeros)
PRECEDENCE = (ESTOP, TIMED, DIRECT, NAV)  # the active modes, highest first
ACTIVE, COMPLETED, REPLACED, CANCELLED = "active", "completed", "replaced", "cancelled"

ZERO_SPEED_MPS = 1e-6  # a wheel slower than this stands still and is never lifted
ROBOT_ID_PATTERN = r"[a-z][a-z0-9_]*"  # as in scripts/fleet.py
TOPIC_PATTERN = r"/[A-Za-z0-9_]+(/[A-Za-z0-9_]+)*"


class GuardParamsError(ValueError):
    """A guard params file that must be refused; the message says what to fix."""


@dataclass(frozen=True)
class GuardParams:
    """Contract G2, plus the timing of contract G1, which a params file cannot change."""

    robot_id: str
    cmd_vel_topic: str
    v_max_mps: float
    w_max_radps: float
    wheel_base_m: float
    wheel_start_mps: float | None  # None: the floor is unknown or switched off
    timed_max_s: float = 3.0
    deadman_s: float = 0.4
    latch_s: float = 1.0
    idle_zeros: int = 3


@dataclass(frozen=True)
class Twist2D:
    v: float
    w: float


ZERO_TWIST = Twist2D(0.0, 0.0)


@dataclass(frozen=True)
class Shaped:
    v: float
    w: float
    capped: bool
    lifted: bool


@dataclass(frozen=True)
class TimedMove:
    seq: int
    v: float
    w: float
    until: float
    status: str = ACTIVE
    reason: str | None = None


@dataclass(frozen=True)
class Motion:
    """A direct pulse or the latest nav twist; valid while now < until."""

    v: float
    w: float
    until: float


@dataclass(frozen=True)
class CmdRecord:
    """last.cmd of the state document: one input event, accepted or refused."""

    source: str
    seq: int | None
    accepted: bool
    reason: str | None
    v_req: float | None
    w_req: float | None
    v_out: float | None = None
    w_out: float | None = None
    capped: bool | None = None
    lifted: bool | None = None


@dataclass(frozen=True)
class GuardState:
    mode: str
    zeros_owed: int
    zeros_from_startup: bool  # the owed zeros are the start-up ones, which an override does not drop either
    foreign_pubs: int = 0
    timed: TimedMove | None = None  # the most recent accepted timed move
    ended: TimedMove | None = None  # the most recent timed move that ended, with its final status
    pulse: Motion | None = None
    stream: Motion | None = None
    latch_until: float | None = None
    last_seq: int | None = None
    last_cmd: CmdRecord | None = None


@dataclass(frozen=True)
class _DuplicateKeys:
    """What a JSON object with a repeated key parses to: never a dict, so it cannot pass as one."""

    key: str


# ----------------------------------------------------------------------------------- values


def _is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _finite(value):
    """True for an int or float (not bool) that is a finite float."""
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return False
    try:
        return math.isfinite(float(value))
    except OverflowError:
        return False


def _positive(value):
    return _finite(value) and value > 0


def _float_or_none(value):
    return float(value) if _finite(value) else None


def _got(value):
    return "got null" if value is None else f"got {type(value).__name__} {value!r}"


def _json_object(pairs):
    seen = set()
    for key, _ in pairs:
        if key in seen:
            return _DuplicateKeys(key)
        seen.add(key)
    return dict(pairs)


def _loads(text):
    """The parsed JSON text; raises ValueError (also for nesting too deep to parse)."""
    try:
        return json.loads(text, object_pairs_hook=_json_object)
    except RecursionError as exc:
        raise ValueError(f"nested too deeply ({exc})") from exc


# ----------------------------------------------------------------------------------- params


def _consistency_problems(data):
    v_max, w_max, base, floor = (data.get(k) for k in ("v_max_mps", "w_max_radps", "wheel_base_m", "wheel_start_mps"))
    if not all(_positive(x) for x in (v_max, w_max, base, floor)):
        return []
    problems = []
    if floor > v_max:
        problems.append(f"wheel_start_mps {floor} is above v_max_mps {v_max}; lower wheel_start_mps or raise v_max_mps")
    spin = 2 * floor / base
    if spin > w_max:
        problems.append(
            f"a pure spin at the floor turns at 2 * wheel_start_mps / wheel_base_m = {spin:.4g} rad/s, above "
            f"w_max_radps {w_max}; lower wheel_start_mps or raise w_max_radps"
        )
    return problems


def _params_problems(data):
    if not isinstance(data, dict):
        return [f"the guard params must be a JSON object (contract G2), {_got(data)}"]
    problems = [
        f"unknown key {key!r}: a {PARAMS_SCHEMA} file has exactly the keys {', '.join(PARAMS_KEYS)}"
        for key in sorted(set(data) - set(PARAMS_KEYS), key=str)
    ]
    for key in (k for k in PARAMS_KEYS if k not in data):
        hint = "give the floor in m/s, or null to switch the floor off" if key == "wheel_start_mps" else (
            "write the file with scripts/car_params.py guard <robot_id>")
        problems.append(f"missing key {key!r}: {hint}")
    if "schema" in data and data["schema"] != PARAMS_SCHEMA:
        problems.append(f"schema must be {PARAMS_SCHEMA!r}, {_got(data['schema'])}")
    rid = data.get("robot_id")
    if "robot_id" in data and not (isinstance(rid, str) and re.fullmatch(ROBOT_ID_PATTERN, rid)):
        problems.append(f"robot_id must be a robot id matching ^{ROBOT_ID_PATTERN}$, {_got(rid)}")
    topic = data.get("cmd_vel_topic")
    if "cmd_vel_topic" in data and not (isinstance(topic, str) and re.fullmatch(TOPIC_PATTERN, topic)):
        problems.append(f"cmd_vel_topic must be an absolute ROS topic name such as '/cmd_vel', {_got(topic)}")
    elif topic in GUARD_TOPICS:
        problems.append(f"cmd_vel_topic {topic!r} is one of the guard's own topics; name the car's command topic")
    for key, unit in (("v_max_mps", "m/s"), ("w_max_radps", "rad/s"), ("wheel_base_m", "m")):
        if key in data and not _positive(data[key]):
            problems.append(f"{key} must be a finite number > 0 ({unit}), {_got(data[key])}")
    floor = data.get("wheel_start_mps")
    if floor is not None and not _positive(floor):
        problems.append(f"wheel_start_mps must be a finite number > 0 (m/s) or null (floor off), {_got(floor)}")
    return problems + _consistency_problems(data)


def params_from_dict(data):
    """GuardParams from a parsed contract G2 document. Raises GuardParamsError naming every problem."""
    problems = _params_problems(data)
    if problems:
        raise GuardParamsError(f"guard params refused ({len(problems)} problems): " + "; ".join(problems))
    floor = data["wheel_start_mps"]
    return GuardParams(
        robot_id=data["robot_id"],
        cmd_vel_topic=data["cmd_vel_topic"],
        v_max_mps=float(data["v_max_mps"]),
        w_max_radps=float(data["w_max_radps"]),
        wheel_base_m=float(data["wheel_base_m"]),
        wheel_start_mps=None if floor is None else float(floor),
    )


def params_from_json(text):
    """GuardParams from the text of a guard params file; a repeated key is refused. Raises GuardParamsError."""
    try:
        data = _loads(text)
    except ValueError as exc:
        raise GuardParamsError(f"guard params refused: not valid JSON ({exc})") from exc
    if isinstance(data, _DuplicateKeys):
        raise GuardParamsError(f"guard params refused: duplicate key {data.key!r}; give each key once")
    return params_from_dict(data)


# ------------------------------------------------------------------------------------ shape


def lift_wheel(speed, floor):
    """The per-wheel deadband floor: a moving wheel slower than `floor` is lifted to it, keeping its sign. A wheel
    slower than ZERO_SPEED_MPS stands still and stays as it is."""
    if ZERO_SPEED_MPS <= abs(speed) < floor:
        return math.copysign(floor, speed)
    return speed


def _clamp(value, limit):
    return max(-limit, min(limit, value))


def shape(params, v, w):
    """Cap each axis, then lift slow wheels to the floor. The floor has the last word: a lifted twist may exceed a
    cap (by up to wheel_start / 2 in v and wheel_start / wheel_base in w) and is not clamped again."""
    v_c, w_c = _clamp(v, params.v_max_mps), _clamp(w, params.w_max_radps)
    capped = (v_c, w_c) != (v, w)
    if params.wheel_start_mps is None:
        return Shaped(v_c, w_c, capped, lifted=False)
    half = params.wheel_base_m / 2
    left, right = v_c - w_c * half, v_c + w_c * half
    new_left, new_right = lift_wheel(left, params.wheel_start_mps), lift_wheel(right, params.wheel_start_mps)
    if (new_left, new_right) == (left, right):
        return Shaped(v_c, w_c, capped, lifted=False)
    return Shaped((new_left + new_right) / 2, (new_right - new_left) / params.wheel_base_m, capped, lifted=True)


def _shaped_twist(params, motion):
    out = shape(params, motion.v, motion.w)
    return Twist2D(out.v, out.w)


# ------------------------------------------------------------------------------------ inputs


def initial_state(params):
    """The state at start-up: idle, owing idle_zeros zeros (the car may still hold someone's last command)."""
    return GuardState(mode=IDLE, zeros_owed=params.idle_zeros, zeros_from_startup=True)


def _is_zero(v, w):
    return v == 0 and w == 0


def _latched(state, now):
    return state.latch_until is not None and now < state.latch_until


def _fresh(motion, now):
    return motion is not None and now < motion.until


def _end_active(state, status, reason=None):
    """The state with its active timed move ended (status, reason); unchanged when no move is active."""
    if state.timed is None or state.timed.status != ACTIVE:
        return state
    ended = replace(state.timed, status=status, reason=reason)
    return replace(state, timed=ended, ended=ended)


def _settle_timed(state, now):
    """A move whose time is over is completed, also when no tick ran since it ended."""
    if state.timed is not None and state.timed.status == ACTIVE and now >= state.timed.until:
        return _end_active(state, COMPLETED)
    return state


def _accepted(params, source, seq, v, w):
    out = shape(params, v, w)
    return CmdRecord(source, seq, True, None, float(v), float(w), out.v, out.w, out.capped, out.lifted)


def _refuse(state, source, v, w, reason, seq=None):
    """Record a refusal in last.cmd; motion is never changed by a refusal."""
    return replace(state, last_cmd=CmdRecord(source, seq, False, reason, _float_or_none(v), _float_or_none(w)))


def _motion_refusal(state, now):
    """Why no motion command can be accepted now; None when one can."""
    if state.mode == OVERRIDE:
        return "override"
    if _latched(state, now):
        return "estop_latched"
    return None


def _parse_timed(text, timed_max_s):
    """(reason, seq, v, w, duration_s) of a timed payload; reason is None when it is valid. seq, v and w are
    given whenever they could be read, for the record of a refusal."""
    try:
        data = _loads(text) if isinstance(text, str) else None
    except ValueError:
        data = None
    if isinstance(data, _DuplicateKeys):
        return "bad_keys", None, None, None, None
    if not isinstance(data, dict):
        return "bad_json", None, None, None, None
    if set(data) != set(TIMED_KEYS):
        return "bad_keys", None, None, None, None
    v, w, duration, seq = (data[key] for key in TIMED_KEYS)
    seq_read, v_read, w_read = (seq if _is_int(seq) else None), _float_or_none(v), _float_or_none(w)
    if None in (seq_read, v_read, w_read) or seq_read < 1 or not _finite(duration):
        return "bad_value", seq_read, v_read, w_read, None
    if not 0 < duration <= timed_max_s:
        return "duration_out_of_range", seq_read, v_read, w_read, None
    return None, seq_read, v_read, w_read, float(duration)


def on_timed(state, params, text, now):
    """A /hive/cmd_vel_timed payload: a bounded move, an explicit stop (v == w == 0: ends the move and the direct
    pulse, no latch), a re-send of the last accepted seq (ignored, no change at all) or a refusal."""
    reason, seq, v, w, duration = _parse_timed(text, params.timed_max_s)
    if reason is None and seq == state.last_seq:
        return state
    if reason is None and state.last_seq is not None and seq < state.last_seq:
        reason = "stale_seq"
    reason = reason or _motion_refusal(state, now)
    if reason is not None:
        return _refuse(state, TIMED, v, w, reason, seq)
    state = replace(_settle_timed(state, now), last_seq=seq, last_cmd=_accepted(params, TIMED, seq, v, w))
    if _is_zero(v, w):
        return replace(_end_active(state, CANCELLED, "stop"), pulse=None)
    return replace(_end_active(state, REPLACED), timed=TimedMove(seq, v, w, until=now + duration))


def on_direct(state, params, v, w, now):
    """The AgenticROS cmd_vel binding. Zero: emergency stop (cancels the timed move, clears pulse and stream,
    latches for latch_s; also during an override). Nonzero: a pulse valid for deadman_s."""
    if not (_finite(v) and _finite(w)):
        return _refuse(state, DIRECT, v, w, "bad_value")
    if _is_zero(v, w):
        stopped = _end_active(_settle_timed(state, now), CANCELLED, "estop")
        return replace(stopped, pulse=None, stream=None, latch_until=now + params.latch_s,
                       last_cmd=_accepted(params, DIRECT, None, v, w))
    reason = _motion_refusal(state, now)
    if reason is not None:
        return _refuse(state, DIRECT, v, w, reason)
    return replace(state, pulse=Motion(v, w, now + params.deadman_s), last_cmd=_accepted(params, DIRECT, None, v, w))


def on_nav(state, params, v, w, now):
    """The latest twist of a nav stream, valid for deadman_s. A zero twist asks for no motion: it ends the stream
    instead of keeping the guard active."""
    if not (_finite(v) and _finite(w)):
        return _refuse(state, NAV, v, w, "bad_value")
    reason = _motion_refusal(state, now)
    if reason is not None:
        return _refuse(state, NAV, v, w, reason)
    stream = None if _is_zero(v, w) else Motion(v, w, now + params.deadman_s)
    return replace(state, stream=stream, last_cmd=_accepted(params, NAV, None, v, w))


# -------------------------------------------------------------------------------------- tick


def _enter(state, mode):
    return replace(state, mode=mode, zeros_owed=0, zeros_from_startup=False)


def _override(state, params, foreign):
    """A manual operator drives: everything of ours is dropped and nothing goes out. The latch keeps its end time.
    What the guard owes the car waits for the first tick without a foreign publisher: the start-up zeros, and
    idle_zeros when the override cut a motion of ours short, because the car keeps our last nonzero command for as
    long as the operator does not publish. Idle zeros still owed after a motion's end are dropped: the guard's last
    output was a zero already."""
    dropped = _end_active(state, CANCELLED, "override")
    if state.mode in MOTION_MODES:
        owed = params.idle_zeros
    elif state.mode == OVERRIDE or state.zeros_from_startup:
        owed = state.zeros_owed
    else:
        owed = 0
    return replace(dropped, mode=OVERRIDE, foreign_pubs=foreign, pulse=None, stream=None, zeros_owed=owed)


def _keeps(mode, state, now):
    """True while what keeps the guard in the active `mode` lasts at `now`: the estop latch, the active timed move,
    a fresh direct pulse, a fresh nav stream. Every end is exclusive, as for the inputs."""
    if mode == ESTOP:
        return _latched(state, now)
    if mode == TIMED:
        return state.timed is not None and state.timed.status == ACTIVE and now < state.timed.until
    return _fresh(state.pulse if mode == DIRECT else state.stream, now)


def _select(state, now):
    """The mode the inputs ask for at `now` when nobody else drives: the first active mode by precedence whose
    keeper lasts, else idle. The override rule, which depends on the publisher count, comes before it in tick."""
    return next((mode for mode in PRECEDENCE if _keeps(mode, state, now)), IDLE)


def tick(state, params, now, publisher_count):
    """One step: the 10 Hz tick, and the node's extra tick when due(). publisher_count counts every /cmd_vel
    publisher, the guard's own included. Returns the new state and the twist to publish (None: nothing). Override
    first, then estop latch > timed > direct > nav."""
    state = _settle_timed(state, now)
    foreign = max(publisher_count - 1, 0)
    if foreign > 0:
        return _override(state, params, foreign), None
    state = replace(state, foreign_pubs=0)
    mode = _select(state, now)
    if mode == ESTOP:
        return _enter(state, ESTOP), ZERO_TWIST
    if mode != IDLE:
        motion = {TIMED: state.timed, DIRECT: state.pulse, NAV: state.stream}[mode]
        return _enter(state, mode), _shaped_twist(params, motion)
    owed = params.idle_zeros if state.mode in ACTIVE_MODES else state.zeros_owed
    if owed > 0:
        return replace(state, mode=IDLE, zeros_owed=owed - 1), ZERO_TWIST
    return replace(state, mode=IDLE, zeros_owed=0), None


def due(state, params, now):
    """True when the guard is in an active mode and what keeps it there is over at `now` (the timed move's end, a
    stale pulse or stream, the end of the latch): a tick now ends the mode. The node's 20 ms watch ticks on it, so a
    motion ends at its time and not up to one 10 Hz tick late. A new motion of higher precedence is not due: like
    one from idle, it starts at the next 10 Hz tick. False while idle (owed zeros keep the timer's pace) and in
    override (the publisher count decides there). Every end is in the state; params keeps the signature of tick."""
    return state.mode in ACTIVE_MODES and not _keeps(state.mode, state, now)


def needs_exit_zeros(state, publisher_count):
    """True when the guard must send zeros before its process ends: it was not silent (motion, estop zeros or
    owed zeros) and no foreign publisher is present."""
    return publisher_count <= 1 and (state.mode in ACTIVE_MODES or state.zeros_owed > 0)


# ---------------------------------------------------------------------------------- snapshot


def snapshot(state, params, wall_time):
    """The /hive/guard_state document (contract G1). It never holds NaN or infinity: refused values are null."""
    move = state.timed
    return {
        "mode": state.mode,
        "last": {
            "cmd": None if state.last_cmd is None else asdict(state.last_cmd),
            "timed": None if move is None else {"seq": move.seq, "status": move.status, "reason": move.reason},
        },
        "foreign_pubs": state.foreign_pubs,
        "ts": wall_time,
        "floor_mps": params.wheel_start_mps,
    }
