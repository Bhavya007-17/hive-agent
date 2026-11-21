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
