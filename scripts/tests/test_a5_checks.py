"""scripts/a5_checks.py (Phase A5): every judge refuses its bad case, then accepts a good one."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import a5_checks as a5  # noqa: E402


@pytest.mark.parametrize("path", ["hive_agent/hive_agent/skills/base.py", "CLAUDE.md", "hive_agent/test/x.py",
                                  "fleet.yaml", "robotsx/a.yaml"])
def test_paths_refuse_core_and_outside_paths(path):
    assert a5.path_problems([path])


def test_paths_accept_the_phase_directories():
    assert a5.path_problems(["robots/sim_amr_01.yaml", "fleet.laptop.yaml", "agenticros/configs/laptop/x.json",
                             "arena/arena.laptop.yaml", "knowledge/fetch.py", "docs/ADD_A_ROBOT.md",
                             "scripts/sim_up.sh", "DECISIONS.md", "KNOWN_FLAKES.md"]) == []


GOOD_DESCRIBE = {"robot_id": "sim_amr_01", "health": {"problems": []},
                 "body": {"evidence": {"declared": 21}, "skills": {"scan_route": {"unknown": []}}}}


@pytest.mark.parametrize("change, expect", [
    ({"robot_id": "lidar_01"}, "robot_id"),
    ({"health": {"problems": ["camera: stale"]}}, "health problems"),
    ({"body": {"evidence": {"declared": 0}, "skills": {"scan_route": {"unknown": []}}}}, "declared"),
    ({"body": {"evidence": {"declared": 3}, "skills": {"scan_route": {"unknown": ["lidar.rate_hz"]}}}}, "unknown"),
])
def test_describe_refuses_bad_cases(change, expect):
    problems = a5.describe_problems({**GOOD_DESCRIBE, **change}, "sim_amr_01")
    assert any(expect in p for p in problems), problems
    assert a5.describe_problems(GOOD_DESCRIBE, "sim_amr_01") == []


def test_check_real_needs_eight_of_eight_and_no_fail():
    assert a5.check_real_problems("PASS  a\nFAIL  b\n7/8 checks passed (mode checks)\n")
    assert a5.check_real_problems("PASS  a\n")
    assert a5.check_real_problems("PASS  a\n8/8 checks passed (mode checks)\n") == []


def test_outcome_needs_the_sim_label_and_each_expectation():
    good = {"label": "SIM (Gazebo simulation, not hardware)", "status": "succeeded",
            "result": {"status": "clear"}, "observations": [{"kind": "route_clear"}]}
    expect = [("status", "succeeded"), ("result.status", "clear"), ("observations.0.kind", "route_clear")]
    assert any("not SIM" in p for p in a5.outcome_problems({**good, "label": "HARDWARE"}, expect))
    assert any("result.status" in p for p in a5.outcome_problems({**good, "result": {"status": "blocked"}}, expect))
    assert a5.outcome_problems(good, expect) == []
