"""Terminal outcomes of a goal and their ExecuteSkill result fields (shapes as hive fake_fleet.py _result).

Interruptions (cancel, coordinated reset, timeout_s, process exit) before any possible effect end cleanly:
canceled {"effect_committed": false} as fake_fleet reports it, or failed COMMAND_EXPIRED / SERVICE_UNAVAILABLE.
After a possible effect nobody knows what the car did: the outcome is uncertain."""
import json
from dataclasses import dataclass, field, replace

from hive_agent.act.agenticros import COMMAND_EXPIRED, SERVICE_UNAVAILABLE, AgenticRosError

STATUSES = ("succeeded", "failed", "uncertain", "canceled")
REASONS = ("cancel", "reset", "timeout", "exit")


@dataclass(frozen=True)
class Outcome:
    status: str
    result: dict = field(default_factory=dict)
    error: object = None  # {"code", "message"} or None
    observations: list = field(default_factory=list)
    energy_used_pct: float = 0.0

    def __post_init__(self):
        if self.status not in STATUSES:
            raise ValueError(f"status must be one of {', '.join(STATUSES)}, got {self.status!r}")


_CLEAN = {
    "cancel": ("canceled", None),
    "reset": ("canceled", {"code": "reset", "message": "coordinated reset"}),
    "timeout": ("failed", {"code": COMMAND_EXPIRED, "message": "timeout_s ran out before any effect"}),
    "exit": ("failed", {"code": SERVICE_UNAVAILABLE, "message": "the agent instance is shutting down"}),
}
_AFTER_EFFECT = {
    "cancel": {"code": "canceled_after_effect", "message": "canceled after a possible effect"},
    "reset": {"code": "reset", "message": "coordinated reset after a possible effect"},
    "timeout": {"code": COMMAND_EXPIRED, "message": "timeout_s ran out after a possible effect"},
    "exit": {"code": SERVICE_UNAVAILABLE, "message": "the agent instance shut down after a possible effect"},
}


def interrupted(reason, *, effect_possible):
    """The Outcome of a goal ended by reason (cancel, reset, timeout, exit)."""
    if reason not in REASONS:
        raise ValueError(f"reason must be one of {', '.join(REASONS)}, got {reason!r}")
    if effect_possible:
        return Outcome("uncertain", error=dict(_AFTER_EFFECT[reason]))
    status, error = _CLEAN[reason]
    return Outcome(status, result={"effect_committed": False}, error=None if error is None else dict(error))


def from_exception(exc, *, effect_possible):
    """The Outcome of a skill that raised: the client's code when it has one, else skill_error."""
    code = exc.code if isinstance(exc, AgenticRosError) else "skill_error"
    error = {"code": code, "message": f"{type(exc).__name__}: {exc}"[:300]}
    return Outcome("uncertain" if effect_possible else "failed", error=error)


def with_safety_stop(outcome, stop):
    """The outcome with result.safety_stop: what became of the estop + zero timed_move sent after it."""
    return replace(outcome, result={**outcome.result, "safety_stop": stop})


def terminal_call(status, cancel_requested):
    """The goal handle method that ends a goal: succeed, canceled (only for a requested cancel) or abort."""
    if status == "succeeded":
        return "succeed"
    if status == "canceled" and cancel_requested:
        return "canceled"
    return "abort"


def result_fields(outcome, body_digest):
    """The ExecuteSkill.Result fields (all but run_id and attempt_id) of an outcome. Every result names the body."""
    error = outcome.error or {}
    return {
        "status": outcome.status,
        "result_json": json.dumps({**outcome.result, "body_digest": body_digest}, allow_nan=False),
        "error_code": error.get("code", ""),
        "error_message": error.get("message", ""),
        "observations_json": json.dumps(list(outcome.observations), allow_nan=False),
        "energy_used_pct": float(outcome.energy_used_pct),
    }
