"""Acceptance of an ExecuteSkill goal: fake_fleet's rules and codes (hive ros/hive_fake_robots/fake_fleet.py
on_goal), in its order, plus the agent's own unsupported_skill, bad_params, manual_override and not_ready.

Pure: no ROS, no MCP. The body is a stand-in with the LoadedBody contract (skills, unknown_requirements)."""
import json

import pytest

from hive_agent.core import acceptance as acc
from hive_agent.core.envelope import EnvelopeError, parse_envelope
from hive_agent.core.health import HealthView
from hive_agent.core.skills import CONFORMANCE_SKILL, Catalog

ROBOT = "robot_a"
RUN = "run-1"


class StubBody:
    """The two LoadedBody members the catalog reads."""

    def __init__(self, skills, unknown=None):
        self.skills = {name: tuple(req) for name, req in skills.items()}
        self._unknown = unknown or {}

    def unknown_requirements(self, skill):
        if skill not in self.skills:
            raise KeyError(skill)
        return tuple(self._unknown.get(skill, ()))


def envelope(**over):
    env = {"schema_version": "hive.task-envelope.v1", "run_id": RUN, "mission_id": "m", "revision": 1,
           "task_id": "t1", "attempt_id": "att-1", "robot_id": ROBOT, "skill": CONFORMANCE_SKILL,
           "params": {"mode": "succeed", "seconds": 1.0}, "timeout_s": 30}
    env.update(over)
    return env


def goal(env=None, *, text=None, **over):
    env = envelope() if env is None else env
    fields = {"run_id": env.get("run_id", RUN), "attempt_id": env.get("attempt_id", "att-1"),
              "robot_id": env.get("robot_id", ROBOT), "skill": env.get("skill", CONFORMANCE_SKILL),
              "envelope_json": json.dumps(env) if text is None else text}
    fields.update(over)
    return acc.GoalFields(**fields)


HEALTHY = HealthView(problems=(), guard_mode="idle")


def catalog(body=None, *, conformance=True, implemented=None):
    body = StubBody({}) if body is None else body
    return Catalog(body, conformance=conformance, implemented=implemented)


def decide(g, *, run=None, cat=None, health=HEALTHY):
    run = acc.RunView(run_id=RUN, seen=frozenset(), active=None) if run is None else run
    return acc.decide(g, robot_id=ROBOT, run=run, catalog=catalog() if cat is None else cat, health=health)


def code(rejection):
    return None if rejection is None else rejection.code


# ---------------------------------------------------------------------------------- envelope


def test_parse_envelope_accepts_the_hive_shape():
    env = parse_envelope(json.dumps(envelope()))
    assert (env.run_id, env.attempt_id, env.robot_id, env.skill, env.timeout_s) == (RUN, "att-1", ROBOT,
                                                                                    CONFORMANCE_SKILL, 30.0)
    assert dict(env.params) == {"mode": "succeed", "seconds": 1.0}


@pytest.mark.parametrize("text, needle", [
    ("not json", "not JSON"),
    ("[1]", "must be a JSON object"),
    (json.dumps(envelope(schema_version="hive.task-envelope.v2")), "schema_version"),
    (json.dumps({k: v for k, v in envelope().items() if k != "task_id"}), "missing task_id"),
    (json.dumps(envelope(extra=1)), "unknown field extra"),
    (json.dumps(envelope(revision=True)), "revision"),
    (json.dumps(envelope(revision=1.5)), "revision"),
    (json.dumps(envelope(params=[1])), "params"),
    (json.dumps(envelope(timeout_s=0)), "timeout_s"),
    (json.dumps(envelope(timeout_s=601)), "timeout_s"),
    (json.dumps(envelope(timeout_s=True)), "timeout_s"),
    (json.dumps(envelope(run_id=7)), "run_id"),
])
def test_parse_envelope_refuses(text, needle):
    with pytest.raises(EnvelopeError, match=needle):
        parse_envelope(text)


def test_parse_envelope_refuses_nan_timeout():
    with pytest.raises(EnvelopeError, match="not JSON"):  # NaN is not JSON; Python's json would accept it
        parse_envelope(json.dumps(envelope()).replace('"timeout_s": 30', '"timeout_s": NaN'))


# -------------------------------------------------------------------------- fake_fleet rules


def test_a_good_goal_is_accepted():
    assert decide(goal()) is None


def test_bad_envelope():
    rejection = decide(goal(text="{"))
    assert (rejection.code, rejection.message) == ("bad_envelope", "envelope_json is not JSON")


def test_stale_run_on_envelope_or_goal_run_id():
    assert code(decide(goal(envelope(run_id="old")))) == "stale_run"
    assert decide(goal(envelope(run_id="old"))).message == f"run old != {RUN}"
    assert code(decide(goal(run_id="old"))) == "stale_run"


def test_stale_run_before_any_reset():
    rejection = decide(goal(), run=acc.RunView(run_id="", seen=frozenset(), active=None))
    assert rejection.code == "stale_run" and "coordinated reset" in rejection.message


def test_wrong_robot():
    rejection = decide(goal(envelope(robot_id="robot_b")))
    assert (rejection.code, rejection.message) == ("wrong_robot", "envelope for robot_b")
    assert code(decide(goal(robot_id="robot_b"))) == "wrong_robot"


def test_goal_fields_must_match_the_envelope():
    assert code(decide(goal(attempt_id="other"))) == "bad_envelope"
    assert code(decide(goal(skill="other"))) == "bad_envelope"


def test_duplicate_attempt():
    run = acc.RunView(run_id=RUN, seen=frozenset({"att-1"}), active=None)
    assert code(decide(goal(), run=run)) == "duplicate_attempt"


def test_robot_busy():
    run = acc.RunView(run_id=RUN, seen=frozenset(), active="att-0")
    rejection = decide(goal(), run=run)
    assert (rejection.code, rejection.message) == ("robot_busy", "busy with att-0")


def test_fake_fleet_order_stale_before_wrong_robot_before_duplicate_before_busy():
    run = acc.RunView(run_id=RUN, seen=frozenset({"att-1"}), active="att-0")
    assert code(decide(goal(envelope(run_id="old", robot_id="robot_b")), run=run)) == "stale_run"
    assert code(decide(goal(envelope(robot_id="robot_b")), run=run)) == "wrong_robot"
    assert code(decide(goal(), run=run)) == "duplicate_attempt"


# ------------------------------------------------------------------------------ agent rules


def test_unsupported_skill_not_in_the_body():
    rejection = decide(goal(envelope(skill="fly")))
    assert rejection.code == "unsupported_skill" and "fly" in rejection.message


def test_conformance_skill_only_with_the_flag():
    assert code(decide(goal(), cat=catalog(conformance=False))) == "unsupported_skill"
    assert decide(goal(), cat=catalog(conformance=True)) is None


def test_declared_but_not_implemented_is_unsupported():
    body = StubBody({"scan_route": ["read"]})
    rejection = decide(goal(envelope(skill="scan_route", params={})), cat=catalog(body))
    assert rejection.code == "unsupported_skill" and "not implemented" in rejection.message


@pytest.mark.parametrize("params", [
    {}, {"mode": "succeed"}, {"seconds": 1}, {"mode": "jump", "seconds": 1}, {"mode": "succeed", "seconds": 0},
    {"mode": "succeed", "seconds": -1}, {"mode": "succeed", "seconds": 601}, {"mode": "succeed", "seconds": True},
    {"mode": "succeed", "seconds": "1"}, {"mode": "succeed", "seconds": 1, "x": 1},
])
def test_bad_params_of_conformance_hold(params):
    assert code(decide(goal(envelope(params=params)))) == "bad_params"


def test_manual_override():
    health = HealthView(problems=("guard mode override",), guard_mode="override")
    assert code(decide(goal(), health=health)) == "manual_override"


def test_not_ready_when_required_evidence_is_unknown():
    body = StubBody({"look": ["snapshot", "camera.hfov_deg"]}, unknown={"look": ["camera.hfov_deg"]})
    cat = catalog(body, implemented={"look": lambda params: None})
    rejection = decide(goal(envelope(skill="look", params={})), cat=cat)
    assert rejection.code == "not_ready" and "camera.hfov_deg" in rejection.message


def test_known_evidence_and_health_is_accepted_for_an_implemented_skill():
    body = StubBody({"look": ["snapshot", "camera.hfov_deg"]})
    cat = catalog(body, implemented={"look": lambda params: None})
    assert decide(goal(envelope(skill="look", params={})), cat=cat) is None


def test_not_ready_when_a_cached_health_check_fails():
    health = HealthView(problems=("sensor lidar: no message within 1.5 s",), guard_mode="idle")
    rejection = decide(goal(), health=health)
    assert rejection.code == "not_ready" and "sensor lidar" in rejection.message


def test_override_wins_over_not_ready():
    health = HealthView(problems=("mcp server not running",), guard_mode="override")
    assert code(decide(goal(), health=health)) == "manual_override"
