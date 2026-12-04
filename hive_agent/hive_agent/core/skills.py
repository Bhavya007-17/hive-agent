"""The skill context, the catalog acceptance judges, and the conformance skill.

The real skills live in hive_agent/skills (registry.table: params check, coroutine, precheck); the instance serves
those its body declares. A declared skill without an implementation is rejected unsupported_skill. The
conformance skill conformance_hold exists only when the instance runs with --conformance; it is never part of
a body, a catalog or the self-model's skill list, and it never sends anything to the car (nothing moves)."""
import asyncio
import math
import threading
from types import MappingProxyType

from hive_agent.act.agenticros import SeqSource

from .outcome import Outcome

CONFORMANCE_SKILL = "conformance_hold"
CONFORMANCE_MODES = ("succeed", "fail", "hang")
CONFORMANCE_MAX_S = 600.0
CONFORMANCE_STEPS = 4

# skill name -> (params check: params -> problem text or None, coroutine function (ctx, params) -> Outcome).
# Real skills arrive in later phases.
REGISTRY = MappingProxyType({})
IMPLEMENTED = MappingProxyType({name: check for name, (check, _) in REGISTRY.items()})


class SkillContext:
    """What a running skill gets from the instance: progress reports, the cancel event, the effect flag.

    A skill calls mark_effect() BEFORE the first command that could change the world; an interruption or an error
    after that is reported as uncertain, never as a clean failure. next_seq gives the cmd guard's timed-input seq
    (the instance's own source, which its safety stop also uses: one increasing sequence per car). A skill may set
    on_interrupt to an async callable(reason) -> dict: on a cancel the instance awaits it after the safety stop
    and adds the keys the outcome does not already have (map_area saves its partial map there)."""

    def __init__(self, progress, client=None, *, attempt_id="", run_id="", publish_plan=None, health=None,
                 beliefs=None, set_location=None, next_seq=None, peer=None, set_carried=None):
        self._progress = progress
        self.client = client
        self.attempt_id, self.run_id = attempt_id, run_id
        self.publish_plan = publish_plan or (lambda plan: None)  # plan JSON -> /<robot_id>/agent/plan
        self.health = health or (lambda: {})  # the cached health as JSON (never an MCP call)
        self.beliefs = beliefs or (lambda: {"carried_object": None, "location_id": None})  # the instance's beliefs
        # location_id -> the instance's location belief (None: unknown, e.g. once a nav goal may have moved the car)
        self.set_location = set_location or (lambda location_id: None)
        self.next_seq = next_seq or SeqSource().next
        # A11: source robot id -> its read-only peer session (act/agenticros.PeerSensing) while it runs, else None
        self.peer = peer or (lambda source: None)
        # object id -> the carried belief, only once a verifier showed it held (None: shown released)
        self.set_carried = set_carried or (lambda object_id: None)
        self.on_interrupt = None
        self.cancel_event = threading.Event()
        self._effect = False

    def progress(self, fraction):
        self._progress(float(min(max(fraction, 0.0), 1.0)))

    def mark_effect(self):
        self._effect = True

    @property
    def effect_possible(self):
        return self._effect


class Catalog:
    """The skills of one instance: the body's declared skills, plus conformance_hold when enabled."""

    def __init__(self, body, *, conformance, implemented=None, prechecks=None, reports=None, by_capability=()):
        self._body = body
        self._by_capability = tuple(by_capability)   # B4: skills the body's capabilities give (not in its list)
        self._conformance = bool(conformance)
        self._implemented = IMPLEMENTED if implemented is None else MappingProxyType(dict(implemented))
        self._prechecks = MappingProxyType(dict(prechecks or {}))
        self._reports = MappingProxyType(dict(reports or {}))

    def report(self, skill, health):
        """(param-free precheck (code, message) or None, {report list: ids}) for the A9 fleet report. Cached health
        only, never MCP; a report that cannot judge is not ready."""
        check = None if self._is_conformance(skill) else self._reports.get(skill)
        if check is None:
            return None, {}
        try:
            return check(health)
        except Exception as exc:  # noqa: BLE001 - a report that cannot judge is not a pass
            return ("not_ready", f"{skill} readiness failed: {type(exc).__name__}: {str(exc)[:120]}"), {}

    def precheck(self, skill, params, health):
        """(code, message) of the skill's own precheck (taught? sensor fresh?), else None. Cached health only."""
        check = None if self._is_conformance(skill) else self._prechecks.get(skill)
        if check is None:
            return None
        try:
            return check(params, health)
        except Exception as exc:  # noqa: BLE001 - a precheck that cannot judge is not a pass
            return "not_ready", f"{skill} precheck failed: {type(exc).__name__}: {str(exc)[:200]}"

    def has(self, skill):
        return skill in self._body.skills or skill in self._by_capability or             (self._conformance and skill == CONFORMANCE_SKILL)

    def skills(self):
        """The body's listed skills, then those its capabilities give (B4); never conformance_hold."""
        return tuple(self._body.skills) + tuple(s for s in self._by_capability if s not in self._body.skills)

    def implemented(self, skill):
        return skill == CONFORMANCE_SKILL if self._is_conformance(skill) else skill in self._implemented

    def params_problem(self, skill, params):
        if self._is_conformance(skill):
            return conformance_params_problem(params)
        return self._implemented[skill](params)

    def unknown_evidence(self, skill):
        if self._is_conformance(skill) or (skill in self._by_capability and skill not in self._body.skills):
            return ()   # a capability skill's numbers are checked by its own precheck (calibration, limits)
        return tuple(self._body.unknown_requirements(skill))

    def _is_conformance(self, skill):
        return self._conformance and skill == CONFORMANCE_SKILL and skill not in self._body.skills


def conformance_params_problem(params):
    """None when params are exactly {mode: succeed|fail|hang, seconds: number in (0, 600]}, else the problem."""
    extra = sorted(set(params) - {"mode", "seconds"})
    if extra:
        return f"unknown param {extra[0]} (params are mode, seconds)"
    if params.get("mode") not in CONFORMANCE_MODES:
        return f"mode must be one of {', '.join(CONFORMANCE_MODES)}, got {params.get('mode')!r}"
    seconds = params.get("seconds")
    if isinstance(seconds, bool) or not isinstance(seconds, (int, float)) or not math.isfinite(seconds) \
            or not 0 < seconds <= CONFORMANCE_MAX_S:
        return f"seconds must be a number in (0, {CONFORMANCE_MAX_S:g}], got {seconds!r}"
    return None


async def _hold(ctx, seconds):
    """Sleep seconds unless the cancel event is set first; True when the hold ran to its end."""
    end = asyncio.get_running_loop().time() + seconds
    while not ctx.cancel_event.is_set():
        left = end - asyncio.get_running_loop().time()
        if left <= 0:
            return True
        await asyncio.sleep(min(left, 0.02))
    return False


async def conformance_hold(ctx, params):
    """succeed / fail: hold `seconds` in CONFORMANCE_STEPS steps with progress after each but the last, then end.
    hang: no progress, never ends by itself (cancel, reset, timeout_s or exit end it); seconds is not used."""
    mode, seconds = params["mode"], float(params["seconds"])
    if mode == "hang":
        while True:
            await asyncio.sleep(3600)
    step = seconds / CONFORMANCE_STEPS
    for i in range(1, CONFORMANCE_STEPS + 1):
        if not await _hold(ctx, step):
            raise asyncio.CancelledError()
        if i < CONFORMANCE_STEPS:
            ctx.progress(i / CONFORMANCE_STEPS)
    if mode == "fail":
        return Outcome("failed", error={"code": "conformance_fail", "message": "conformance_hold mode fail"})
    return Outcome("succeeded", result={"mode": mode, "held_s": params["seconds"]})
