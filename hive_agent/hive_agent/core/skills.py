"""Skills the core can run, the catalog acceptance judges, and the conformance skill.

No real skill is implemented in this phase: a skill the body declares is reported as not implemented. The
conformance skill conformance_hold exists only when the instance runs with --conformance; it is never part of
a body, a catalog or the self-model's skill list, and it never sends anything to the car (nothing moves)."""
import asyncio
import math
import threading
from types import MappingProxyType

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
    after that is reported as uncertain, never as a clean failure."""

    def __init__(self, progress, client=None):
        self._progress = progress
        self.client = client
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

    def __init__(self, body, *, conformance, implemented=None):
        self._body = body
        self._conformance = bool(conformance)
        self._implemented = IMPLEMENTED if implemented is None else MappingProxyType(dict(implemented))

    def has(self, skill):
        return skill in self._body.skills or (self._conformance and skill == CONFORMANCE_SKILL)

    def implemented(self, skill):
        return skill == CONFORMANCE_SKILL if self._is_conformance(skill) else skill in self._implemented

    def params_problem(self, skill, params):
        if self._is_conformance(skill):
            return conformance_params_problem(params)
        return self._implemented[skill](params)

    def unknown_evidence(self, skill):
        return () if self._is_conformance(skill) else tuple(self._body.unknown_requirements(skill))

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
