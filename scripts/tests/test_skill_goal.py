"""scripts/skill_goal.py (Phase A5): the envelope it sends and the label it prints, judged on bad cases first."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import skill_goal  # noqa: E402


@pytest.mark.parametrize("robot, expect", [
    ({"id": "sim_amr_01", "emulated": False, "sim": True}, "SIM"),
    ({"id": "lidar_01", "emulated": True}, "EMULATED"),
    ({"id": "lidar_01", "emulated": False}, "HARDWARE"),
])
def test_label_never_calls_a_sim_or_emulated_robot_hardware(robot, expect):
    label = skill_goal.evidence_label(robot)
    assert label.split()[0] == expect, label
    if expect != "HARDWARE":
        assert "not hardware" in label


def test_envelope_is_the_task_envelope_v1_for_one_attempt():
    env = skill_goal.envelope("sim_amr_01", "scan_route", {"route_id": "pickup_corridor"}, "run-1", "att-1", 60)
    assert env == {"schema_version": "hive.task-envelope.v1", "run_id": "run-1", "mission_id": "skill-goal",
                   "revision": 1, "task_id": "t1", "attempt_id": "att-1", "robot_id": "sim_amr_01",
                   "skill": "scan_route", "params": {"route_id": "pickup_corridor"}, "timeout_s": 60}
    json.dumps(env, allow_nan=False)


@pytest.mark.parametrize("text", ["[1]", "not json", '"x"'])
def test_params_must_be_a_json_object(text):
    with pytest.raises(ValueError):
        skill_goal.parse_params(text)
    assert skill_goal.parse_params('{"area_id": "work_area"}') == {"area_id": "work_area"}


class _CancelResponse:
    def __init__(self, return_code, goals):
        self.return_code = return_code
        self.goals_canceling = goals


@pytest.mark.parametrize("response, accepted", [
    (_CancelResponse(0, ["g1"]), True),   # ERROR_NONE, the goal is canceling
    (_CancelResponse(0, []), False),      # nothing was canceling
    (_CancelResponse(1, ["g1"]), False),  # ERROR_REJECTED
    (_CancelResponse(3, []), False),      # ERROR_GOAL_TERMINATED: it ended first
    (None, False),                        # no response in time
])
def test_cancel_record_accepts_only_a_canceling_goal(response, accepted):
    record = skill_goal.cancel_record(1000.25, response)
    assert record == {"sent_ts": 1000.25, "accepted": accepted,
                      "return_code": None if response is None else response.return_code}


@pytest.mark.parametrize("argv, problem", [
    (["--cancel-after", "0"], "--cancel-after must be"),
    (["--cancel-after", "-1"], "--cancel-after must be"),
    (["--cancel-after", "nan"], "--cancel-after must be"),
    (["--cancel-after", "70"], "before the --timeout"),
])
def test_cancel_after_must_be_a_time_inside_the_timeout(argv, problem, capsys):
    code = skill_goal.main(["lidar_01", "navigate_to", '{"location_id": "pickup_zone", "route_id": null}', *argv])
    err = capsys.readouterr().err
    print("REJECTED:", err.strip())
    assert code == 2 and problem in err


@pytest.mark.parametrize("cancel_after, status, code", [
    (None, "succeeded", 0), (None, "canceled", 1), (2.0, "canceled", 0), (2.0, "succeeded", 1), (2.0, "failed", 1),
])
def test_exit_status_is_the_expected_outcome(cancel_after, status, code):
    assert skill_goal.exit_code(status, cancel_after) == code


def test_cancel_when_and_cancel_after_are_one_or_the_other(tmp_path, capsys):
    code = skill_goal.main(["lidar_01", "map_area", '{"area_id": "arena"}', "--cancel-after", "5",
                            "--cancel-when", str(tmp_path / "go")])
    err = capsys.readouterr().err
    print("REJECTED:", err.strip())
    assert code == 2 and "not both" in err


def test_cancel_when_refuses_a_trigger_file_that_already_exists(tmp_path, capsys):
    trigger = tmp_path / "go"
    trigger.write_text("")
    code = skill_goal.main(["lidar_01", "map_area", '{"area_id": "arena"}', "--cancel-when", str(trigger)])
    err = capsys.readouterr().err
    print("REJECTED:", err.strip())
    assert code == 2 and "already exists" in err


def test_cancel_when_a_new_file_is_no_problem(tmp_path):
    assert skill_goal.cancel_when_problem(str(tmp_path / "go"), None) is None
    assert skill_goal.cancel_when_problem(None, 5.0) is None


def test_cancel_when_expects_a_canceled_outcome():
    assert skill_goal.exit_code("canceled", "/tmp/go") == 0
    assert skill_goal.exit_code("succeeded", "/tmp/go") == 1


class _Control:  # a FleetControl response
    def __init__(self, ok, result_json):
        self.ok, self.result_json = ok, result_json


@pytest.mark.parametrize("response", [None, _Control(False, '{"error": "boom"}'), _Control(True, "{}"),
                                      _Control(True, "null"), _Control(True, "not json"),
                                      _Control(True, '{"message": "no code"}'), _Control(True, '["observer_lease"]')])
def test_a_rejection_without_the_instances_code_is_none(response):
    # A10: a rejected goal names why only through /<id>/agent/control rejection (the action's reject carries no
    # text); an unknown or unreadable answer stays None, never a made-up code
    assert skill_goal.rejection_record(response) is None


def test_a_rejection_record_is_the_instances_code_and_message():
    text = json.dumps({"code": "observer_lease", "message": "gripper_01 holds this robot's observer lease"})
    assert skill_goal.rejection_record(_Control(True, text)) == {
        "code": "observer_lease", "message": "gripper_01 holds this robot's observer lease"}
