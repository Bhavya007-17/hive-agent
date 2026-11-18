"""The A2 self-check judges, each shown refusing a bad case before it passes a good one."""
import json

import pytest

import a2_checks as ac

INFO_OK = "Action: /robot_a/execute_skill\nAction clients: 1\nAction servers: 1\n"
ROBOTS = ["robot_a", "robot_b"]


def test_action_info_refuses_zero_two_and_wrong_output():
    assert ac.action_info_problems("robot_a", INFO_OK.replace("servers: 1", "servers: 0"))
    assert ac.action_info_problems("robot_a", INFO_OK.replace("servers: 1", "servers: 2"))
    assert ac.action_info_problems("robot_a", INFO_OK.replace("robot_a", "robot_b"))
    assert ac.action_info_problems("robot_a", "Action: /robot_a/execute_skill\n")
    assert ac.action_info_problems("robot_a", INFO_OK) == []


def agent(health="ok", available=True, **extra):
    return {"robot_id": "x", "location_id": "dock", "health": health, "available": available,
            "carried_object": None, "current_attempt_id": None, "battery_measured": False, **extra}


def state_doc(kind="synapse", connected=True, run="run-1", robots=None):
    robots = robots or {rid: agent() for rid in ROBOTS}
    return {"run_id": run, "gateway": {"kind": kind, "connected": connected},
            "robots": [{"id": rid, "state": {"robot_id": rid, "battery_pct": 80.0, **{k: v for k, v in st.items()
                                                                                    if k in ("health", "available")}}}
                       for rid, st in robots.items()]}


def fleet_doc(run="run-1", robots=None):
    return {"run_id": run, "active": {}, "robots": robots or {rid: agent() for rid in ROBOTS}}


@pytest.mark.parametrize("state, fleet, log, needle", [
    (state_doc(kind="fake"), fleet_doc(), "", "gateway kind"),
    (state_doc(connected=False), fleet_doc(), "", "not connected"),
    (state_doc(run="run-0"), fleet_doc(), "", "run"),
    (state_doc(), fleet_doc(robots={"robot_a": agent()}), "", "missing"),
    (state_doc(robots={"robot_a": agent()}), fleet_doc(), "", "Executive robots"),
    (state_doc(), fleet_doc(robots={"robot_a": agent(health="not_ready: x"), "robot_b": agent()}), "", "health"),
    (state_doc(), fleet_doc(robots={"robot_a": agent(available=False), "robot_b": agent()}), "", "available"),
    (state_doc(), fleet_doc(robots={"robot_a": agent(battery_pct=None), "robot_b": agent()}), "", "battery_pct"),
    (state_doc(), fleet_doc(), "Traceback\nTypeError: float() argument must be ... 'NoneType'", "TypeError"),
])
def test_exec_state_refuses(state, fleet, log, needle):
    problems = ac.exec_state_problems(state, fleet, log, ROBOTS)
    assert any(needle in p for p in problems), problems


def test_exec_state_health_prefix():
    robots = {"robot_a": agent(health="not_ready: sensor lidar"), "robot_b": agent()}
    good = (state_doc(robots=robots), fleet_doc(robots=robots), "")
    assert ac.exec_state_problems(*good, ROBOTS, {"robot_a": "not_ready: sensor"}) == []
    assert ac.exec_state_problems(state_doc(), fleet_doc(), "", ROBOTS, {"robot_a": "not_ready"})


def test_exec_state_passes_a_good_case():
    assert ac.exec_state_problems(state_doc(), fleet_doc(), "INFO all fine", ROBOTS) == []


def test_cli(tmp_path, capsys):
    (tmp_path / "a.txt").write_text(INFO_OK)
    (tmp_path / "b.txt").write_text(INFO_OK.replace("robot_a", "robot_b").replace("servers: 1", "servers: 0"))
    assert ac.main(["action-info", f"robot_a={tmp_path / 'a.txt'}"]) == 0
    assert ac.main(["action-info", f"robot_a={tmp_path / 'a.txt'}", f"robot_b={tmp_path / 'b.txt'}"]) == 1
    (tmp_path / "s.json").write_text(json.dumps(state_doc()))
    (tmp_path / "f.json").write_text(json.dumps(fleet_doc()))
    (tmp_path / "log").write_text("ok\n")
    base = ["exec-state", "--state", str(tmp_path / "s.json"), "--fleet", str(tmp_path / "f.json"),
            "--log", str(tmp_path / "log"), "--robots", ",".join(ROBOTS)]
    assert ac.main(base) == 0
    assert ac.main(base + ["--health", "robot_a=not_ready"]) == 1
    (tmp_path / "g").write_text("")
    assert ac.main(["grep-empty", str(tmp_path / "g")]) == 0
    (tmp_path / "g").write_text("hive_agent/x.py:1:robot_a\n")
    assert ac.main(["grep-empty", str(tmp_path / "g")]) == 1
    assert ac.main(["grep-empty", str(tmp_path / "missing")]) == 2
    assert "PASS" in capsys.readouterr().out
