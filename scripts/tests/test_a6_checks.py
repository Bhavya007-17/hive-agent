"""Tests for scripts/a6_checks.py, the Phase A6 judges. Falsification first: each judge refuses recorded and
hand-made bad evidence before it passes the real one.

fixtures/a6/cancel_v1only is the cancel probe against the AgenticROS build WITHOUT agent patch v2 (2026-11-21:
mission_cancel found nothing, the stub goal ran 15 s to SUCCEEDED); fixtures/a6/cancel_v2 is the same probe with it.
"""
import copy
import json
import shutil
from pathlib import Path

import pytest

import a6_checks

FIX = Path(__file__).resolve().parent / "fixtures" / "a6"


def load(name):
    folder = FIX / name
    return tuple(a6_checks.read_jsonl(folder / f"{part}.jsonl")[0] for part in ("control", "probe", "stub"))


def problems_of(control, probe, stub):
    found = a6_checks.cancel_probe_problems(control, probe, stub)
    print("REJECTED: " + " | ".join(found))
    return found


def edited(name, part, change):
    traces = [copy.deepcopy(t) for t in load(name)]
    index = ("control", "probe", "stub").index(part)
    traces[index] = change(traces[index])
    return traces


def _drop(event):
    return lambda events: [e for e in events if e.get("event") != event]


def _set(event, **fields):
    return lambda events: [{**e, **fields} if e.get("event") == event else e for e in events]


def _late_cancel(events):
    out = []
    for e in events:
        out.append({**e, "ts": e["ts"] + 2.0} if e.get("event") == "cancel_requested" and out.count(e) == 0
                   and sum(1 for x in out if x.get("event") == "goal_executing") == 2 else e)
    return out


# ---------------------------------------------------------------- refusals first


def test_the_recorded_run_without_patch_v2_is_refused():
    found = problems_of(*load("cancel_v1only"))
    assert any("did not find the running mission" in p for p in found)
    assert any("never saw a cancel of the probe's goal" in p for p in found)
    assert any("ended SUCCEEDED" in p for p in found)


BREAKS = [
    pytest.param("control", _set("control", ok=False), "positive control", id="control_failed"),
    pytest.param("probe", _drop("run_mission_result"), "no run_mission result", id="no_result"),
    pytest.param("probe", _drop("mission_cancel_sent"), "never sent mission_cancel", id="no_cancel_sent"),
    pytest.param("probe", lambda ev: [{**e, "answer": {**e["answer"], "found": False}}
                                      if e.get("event") == "mission_cancel_answer" else e for e in ev],
                 "did not find the running mission", id="not_found"),
    pytest.param("probe", _set("run_mission_result", status="ok"), "run_mission ended 'ok'", id="mission_ok"),
    pytest.param("stub", _drop("cancel_requested"), "never saw a cancel", id="stub_no_cancel"),
    pytest.param("stub", lambda ev: [{**e, "state": "SUCCEEDED"} if e.get("event") == "goal_end" else e for e in ev],
                 "ended SUCCEEDED", id="goal_succeeded"),
    pytest.param("stub", _late_cancel, "limit 1.0 s", id="cancel_too_late"),
    pytest.param("stub", lambda ev: [e for e in ev if e.get("event") != "goal_executing"][:2],
                 "goal(s), the control's and the probe's", id="one_goal_only"),
]


@pytest.mark.parametrize("part, change, expect", BREAKS)
def test_hand_made_bad_traces_are_refused(part, change, expect):
    found = problems_of(*edited("cancel_v2", part, change))
    assert any(expect in p for p in found), found


def test_missing_files_and_bad_lines_fail(tmp_path, capsys):
    (tmp_path / "probe.jsonl").write_text("not json\n", encoding="utf-8")
    assert a6_checks.main(["cancel-probe", str(tmp_path)]) == 1
    out = capsys.readouterr().out
    assert "control.jsonl: cannot read" in out and "probe.jsonl:1: not JSON" in out and "CANCEL PROBE: FAIL" in out


# ---------------------------------------------------------------- the real run


def test_the_recorded_run_with_patch_v2_passes(tmp_path, capsys):
    assert problems_of(*load("cancel_v2")) == []
    capsys.readouterr()
    folder = tmp_path / "run"
    shutil.copytree(FIX / "cancel_v2", folder)
    assert a6_checks.main(["cancel-probe", str(folder)]) == 0
    out = capsys.readouterr().out
    assert out.startswith("CANCEL PROBE: PASS (cancel reached the action server ")
    stub = [json.loads(line) for line in (folder / "stub.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [e["state"] for e in stub if e["event"] == "goal_end"] == ["CANCELED", "CANCELED"]
