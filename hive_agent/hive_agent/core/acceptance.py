"""Whether an ExecuteSkill goal is accepted: one pure function, called from the action server's goal callback.

It never calls MCP and never waits: the health it judges is the cached snapshot of the background poller.
Rules, in this order (the first that applies decides):

    bad_envelope        envelope_json is not a hive.task-envelope.v1 object        (fake_fleet.py on_goal)
    stale_run           envelope or goal run_id is not the current run; no run before the first reset (ours)
    wrong_robot         envelope (or goal) robot_id is not this robot              (fake_fleet.py on_goal)
    bad_envelope        goal attempt_id / skill disagree with the envelope         (ours)
    duplicate_attempt   attempt_id already seen in this run                        (fake_fleet.py on_goal)
    robot_busy          another attempt is active                                  (fake_fleet.py on_goal)
    unsupported_skill   the skill is not in the body (conformance_hold: not enabled)
    unsupported_skill   declared by the body, no implementation in this core yet
    bad_params          the skill's params are refused
    manual_override     the cmd guard reports mode override
    not_ready           a required evidence is unknown
    <skill precheck>    the skill's own: ROUTE_NOT_TAUGHT, AREA_NOT_TAUGHT, not_observable, SENSOR_STALE (its sensor
                        failed in the cached snapshot), not_ready (no arena perception / sensor rate)
    not_ready           a cached health check fails (or the snapshot is stale)
"""
from dataclasses import dataclass

from .envelope import EnvelopeError, parse_envelope


@dataclass(frozen=True)
class GoalFields:
    """The routing fields of an ExecuteSkill goal (hive_interfaces/action/ExecuteSkill.action)."""

    run_id: str
    attempt_id: str
    robot_id: str
    skill: str
    envelope_json: str


@dataclass(frozen=True)
class RunView:
    """What acceptance needs of the run state: the current run, attempts seen in it, the active attempt."""

    run_id: str
    seen: frozenset
    active: object  # the active attempt id, or None


@dataclass(frozen=True)
class Rejection:
    code: str
    message: str

    def as_dict(self):
        return {"code": self.code, "message": self.message}


def decide(goal, *, robot_id, run, catalog, health):
    """None to accept the goal, else the Rejection (code, message)."""
    try:
        env = parse_envelope(goal.envelope_json)
    except EnvelopeError as exc:
        return Rejection("bad_envelope", str(exc))
    if not run.run_id:
        return Rejection("stale_run", f"run {env.run_id} != {run.run_id!r}: no run yet, waiting for a coordinated reset")
    if env.run_id != run.run_id or goal.run_id != run.run_id:
        stale = env.run_id if env.run_id != run.run_id else goal.run_id
        return Rejection("stale_run", f"run {stale} != {run.run_id}")
    if env.robot_id != robot_id or goal.robot_id != robot_id:
        other = env.robot_id if env.robot_id != robot_id else goal.robot_id
        return Rejection("wrong_robot", f"envelope for {other}")
    if goal.attempt_id != env.attempt_id or goal.skill != env.skill:
        return Rejection("bad_envelope", "goal attempt_id / skill disagree with envelope_json")
    if env.attempt_id in run.seen:
        return Rejection("duplicate_attempt", "attempt already submitted")
    if run.active is not None:
        return Rejection("robot_busy", f"busy with {run.active}")
    return _skill_rejection(env, catalog, health)


def _skill_rejection(env, catalog, health):
    skill = env.skill
    if not catalog.has(skill):
        return Rejection("unsupported_skill", f"{skill} is not a skill of this body")
    if not catalog.implemented(skill):
        return Rejection("unsupported_skill", f"{skill} is declared by the body but not implemented in this core yet")
    problem = catalog.params_problem(skill, env.params)
    if problem:
        return Rejection("bad_params", f"{skill}: {problem}")
    if health.guard_mode == "override":
        return Rejection("manual_override", "the cmd guard reports a manual override (another /cmd_vel publisher)")
    unknown = catalog.unknown_evidence(skill)
    if unknown:
        return Rejection("not_ready", f"{skill} needs evidence that is unknown: {', '.join(unknown)}")
    pre = catalog.precheck(skill, env.params, health)
    if pre is not None:
        return Rejection(*pre)
    if health.problems:
        return Rejection("not_ready", "health: " + "; ".join(health.problems))
    return None


def readiness(skill, *, catalog, health, precheck=None):
    """The Rejection every goal of skill gets now whatever its params, else None (the A9 fleet report's ready).

    _skill_rejection's rules in its order, without bad_params; precheck is the skill's param-free precheck result
    ((code, message) or None, from Catalog.report). Keep the two in step."""
    if not catalog.has(skill):
        return Rejection("unsupported_skill", f"{skill} is not a skill of this body")
    if not catalog.implemented(skill):
        return Rejection("unsupported_skill", f"{skill} is declared by the body but not implemented in this core yet")
    if health.guard_mode == "override":
        return Rejection("manual_override", "the cmd guard reports a manual override (another /cmd_vel publisher)")
    unknown = catalog.unknown_evidence(skill)
    if unknown:
        return Rejection("not_ready", f"{skill} needs evidence that is unknown: {', '.join(unknown)}")
    if precheck is not None:
        return Rejection(*precheck)
    if health.problems:
        return Rejection("not_ready", "health: " + "; ".join(health.problems))
    return None
