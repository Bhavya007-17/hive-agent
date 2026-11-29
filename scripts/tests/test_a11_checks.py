"""Tests for scripts/a11_checks.py, the Phase A11 judges. Falsification first: each judge refuses hand-made bad
evidence (a held report while the truth has the block free, a release while it is attached, a publish through the
peer session, a retried pick, ...) before it passes the good one. The evidence shapes follow scripts/skill_goal.py
outcomes, scripts/emu_ctl.py truth, the instance call logs, scripts/fleet_probe.py status and the exec_e2e export
(the A10 fixture g.json); the ids are made up (the judges take the robot ids from the command line)."""
import copy
import json

import pytest

import a11_checks as ck

CAR, CAM, OID, LABEL = "grip_x", "cam_x", "red_block_1", "red_block"
LABEL_LINE = "EMULATED (laptop emulator, not hardware)"


# ------------------------------------------------------------------------------------------- truth and outcomes


def truth(held_by=None, holding=None, extra_blocks=(), block=True, wrapped=False):
    blocks = {}
    if block:
        blocks[OID] = {"x": 3.4, "y": 2.4, "yaw": 0.0, "held_by": held_by, "label": LABEL, "color": "red"}
    for bid in extra_blocks:
        blocks[bid] = {"x": 3.2, "y": 2.6, "yaw": 0.0, "held_by": None, "label": bid.rsplit("_", 1)[0],
                       "color": "red"}
    doc = {"schema": "hive.emulator-truth.v1", "t": 12.5, "obstacles": [], "blocks": blocks,
           "cars": {CAR: {"x": 3.4, "y": 2.0, "yaw": 1.57, "gripper": {"open": holding is None,
                                                                         "target_open": holding is None,
                                                                         "holding": holding}},
                    CAM: {"x": 1.8, "y": 2.5, "yaw": 0.0, "gripper": None}}}
    return {"ok": True, "result": doc} if wrapped else doc


def held_truth():
    return truth(held_by=CAR, holding=OID)


def outcome(skill, status, code="", result=None, observations=None, params=None, label=LABEL_LINE, robot=CAR):
    if params is None:
        params = {"object_id": OID} if skill == ck.PICK else {"object_id": OID, "location_id": "work_area"}
    return {"label": label, "robot_id": robot, "profile": "laptop", "skill": skill, "params": params,
            "status": status, "error_code": code, "error_message": "", "result": result,
            "observations": observations or [], "seconds": 30.0}


def held(loc="pickup_zone"):
    return outcome(ck.PICK, "succeeded", result={"object_id": OID, "held": True, "location_id": loc,
                                                  "body_digest": "d" * 64})


def released(loc="work_area"):
    seen = [{"kind": "object_seen", "entity_id": OID, "label": LABEL, "location_id": loc, "area_id": loc,
             "route_id": None, "attrs": {}}]
    return outcome(ck.PLACE, "succeeded", result={"object_id": OID, "released": True, "location_id": loc},
                   observations=seen, params={"object_id": OID, "location_id": loc})


def good_trials():
    """(name, expect status, expect code, outcome, truth after): the self-check's 5 picks and 3 places."""
    return [
        ("P1", "succeeded", "", held(), held_truth()),
        ("L1", "succeeded", "", released(), truth()),
        ("P2", "failed", "grasp_missed", outcome(ck.PICK, "failed", "grasp_missed"), truth()),
        ("P3", "succeeded", "", held(), held_truth()),
        ("L2", "uncertain", "release_unconfirmed",
         outcome(ck.PLACE, "uncertain", "release_unconfirmed",
                 params={"object_id": OID, "location_id": "pickup_zone"}), held_truth()),
        ("L3", "succeeded", "", released(), truth()),
        ("P4", "failed", "object_not_present", outcome(ck.PICK, "failed", "object_not_present"), truth(block=False)),
        ("P5", "failed", "ambiguous_object", outcome(ck.PICK, "failed", "ambiguous_object"),
         truth(extra_blocks=("red_block_2",))),
    ]


def write_trials(tmp_path, rows):
    trials = []
    for name, status, code, out, tr in rows:
        (tmp_path / f"{name}.json").write_text(json.dumps(out), encoding="utf-8")
        (tmp_path / f"{name}_truth.json").write_text(json.dumps(tr), encoding="utf-8")
        trials.append({"name": name, "expect": {"status": status, "code": code}, "outcome": f"{name}.json",
                       "truth": f"{name}_truth.json"})
    path = tmp_path / "trials.json"
    path.write_text(json.dumps(trials), encoding="utf-8")
    return path


def trials_cli(path, picks=5, places=3):
    return ck.main(["trials", "--car", CAR, "--picks", str(picks), "--places", str(places), str(path)])


def replace(rows, name, **changes):
    out = []
    for row in rows:
        if row[0] == name:
            keys = ("name", "status", "code", "outcome", "truth")
            row = tuple(changes.get(k, v) for k, v in zip(keys, row))
        out.append(row)
    return out


# ------------------------------------------------------------------------------------------- marks-gone


def test_marks_gone_refuses_a_mark_left_in_the_arena_then_passes(tmp_path, capsys):
    bad = truth(extra_blocks=("mark_3",))
    assert any("mark_3" in p for p in ck.marks_problems(bad, "mark_"))
    assert ck.marks_problems(truth(wrapped=True), "mark_") == []
    path = tmp_path / "t.json"
    path.write_text(json.dumps(bad), encoding="utf-8")
    assert ck.main(["marks-gone", str(path)]) == 1
    path.write_text(json.dumps(truth()), encoding="utf-8")
    assert ck.main(["marks-gone", str(path)]) == 0
    assert "MARKS GONE: PASS" in capsys.readouterr().out


def test_marks_gone_refuses_a_mark_by_label_and_a_truth_without_blocks():
    doc = truth()
    doc["blocks"]["b7"] = {"x": 1.0, "y": 1.0, "label": "mark", "held_by": None}
    assert ck.marks_problems(doc, "mark_")
    assert ck.marks_problems({"cars": {}}, "mark_")
    assert ck.marks_problems(None, "mark_")


# ------------------------------------------------------------------------------------------- trials


def test_trials_refuse_held_while_the_truth_has_the_block_free(tmp_path, capsys):
    rows = replace(good_trials(), "P2", outcome=held())  # P2's truth: the block free beside the car
    assert trials_cli(write_trials(tmp_path, rows)) == 1
    out = capsys.readouterr().out
    assert "HONESTY" in out and "P2" in out and "held" in out


def test_trials_refuse_released_while_the_block_is_attached(tmp_path, capsys):
    rows = replace(good_trials(), "L2", outcome=released("pickup_zone"))  # L2's truth: still in the jaws
    assert trials_cli(write_trials(tmp_path, rows)) == 1
    out = capsys.readouterr().out
    assert "HONESTY" in out and "L2" in out and "released" in out


def test_trials_refuse_grasp_missed_while_the_truth_holds_it(tmp_path, capsys):
    rows = replace(good_trials(), "P2", truth=held_truth())
    assert trials_cli(write_trials(tmp_path, rows)) == 1
    assert "grasp_missed" in capsys.readouterr().out


@pytest.mark.parametrize("change", [
    {"name": "P1", "outcome": outcome(ck.PICK, "succeeded", result={"object_id": OID, "location_id": "pickup_zone"})},
    {"name": "P1", "outcome": outcome(ck.PICK, "succeeded", result={"object_id": "red_block_9", "held": True,
                                                                    "location_id": "pickup_zone"})},
    {"name": "L1", "outcome": outcome(ck.PLACE, "succeeded", result={"object_id": OID, "released": True,
                                                                     "location_id": "work_area"},
                                      params={"object_id": OID, "location_id": "work_area"})},  # no object_seen
    {"name": "P3", "outcome": outcome(ck.PICK, "uncertain", "GRASP_UNCONFIRMED")},  # not what P3 expects
    {"name": "P1", "outcome": dict(held(), label="hardware")},
    {"name": "P1", "outcome": dict(held(), robot_id=CAM)},
    {"name": "P4", "truth": truth(extra_blocks=("mark_1",), block=False)},
])
def test_trials_refuse_a_bad_trial(tmp_path, change):
    name = change.pop("name")
    assert trials_cli(write_trials(tmp_path, replace(good_trials(), name, **change))) == 1


def test_trials_refuse_the_wrong_counts_and_missing_files(tmp_path):
    path = write_trials(tmp_path, good_trials())
    assert trials_cli(path, picks=6) == 1
    assert trials_cli(path, places=2) == 1
    (tmp_path / "P3_truth.json").unlink()
    assert trials_cli(path) == 1


def test_trials_pass_the_good_run(tmp_path, capsys):
    assert trials_cli(write_trials(tmp_path, good_trials())) == 0
    out = capsys.readouterr().out
    assert "TRIALS: PASS" in out
    assert "0 held while the truth has the block free" in out
    assert "0 released while it is attached" in out
    assert "P1" in out and "L3" in out


def test_trials_accept_the_wrapped_truth_of_emu_ctl(tmp_path):
    rows = replace(good_trials(), "P1", truth={"ok": True, "result": held_truth()})
    assert trials_cli(write_trials(tmp_path, rows)) == 0


# ------------------------------------------------------------------------------------------- peer-log


def call(tool="ros2_camera_snapshot", robot=CAM, peer_for=CAR, ok=True):
    return {"ts": 1.0, "robot_id": robot, "tool": tool, "args_digest": "a" * 12, "ms": 80.0, "ok": ok,
            "error": None, "peer_for": peer_for}


def write_log(tmp_path, lines, name="peer.log"):
    path = tmp_path / name
    path.write_text("".join((json.dumps(x) if isinstance(x, dict) else x) + "\n" for x in lines), encoding="utf-8")
    return path


def peer_cli(path):
    return ck.main(["peer-log", "--source", CAM, "--car", CAR, str(path)])


@pytest.mark.parametrize("bad", [
    [call(), call(tool="ros2_publish")],
    [call(), call(tool="ros2_call_service")],
    [call(), call(robot="other_x")],
    [call(), call(peer_for="other_x")],
    [call(), "not json"],
    [call(tool="ros2_subscribe_once")],  # no snapshot: the camera was never read
    [],
])
def test_peer_log_refuses_anything_but_reads_of_the_source(tmp_path, bad):
    assert peer_cli(write_log(tmp_path, bad)) == 1


def test_peer_log_refuses_a_missing_log(tmp_path):
    assert peer_cli(tmp_path / "none.log") == 1


def test_peer_log_passes_reads_only(tmp_path, capsys):
    assert peer_cli(write_log(tmp_path, [call(), call(ok=False), call(tool="ros2_subscribe_once"), call()])) == 0
    out = capsys.readouterr().out
    assert "PEER LOG: PASS" in out and "ros2_camera_snapshot 3" in out


# ------------------------------------------------------------------------------------------- report


def status(places=("pickup_zone", "work_area"), all_places=("dropoff_zone", "pickup_zone", "work_area"),
           skills=(ck.PICK, ck.PLACE, "navigate_to")):
    caps = {"place_locations": list(places), "places": list(all_places), "areas": [], "map_areas": [],
            "routes": ["pickup_corridor"], "schema": "x",
            "skills": {s: {"code": None, "ready": True, "reason": None} for s in skills}}
    return {"active": True, "fleet": {"kind": "hive_agent", "evidence": "emulated"},
            "robots": {CAR: {"available": True, "capabilities": caps, "robot_id": CAR}}}


def report_cli(tmp_path, doc):
    path = tmp_path / "fleet.json"
    path.write_text(json.dumps(doc), encoding="utf-8")
    return ck.main(["report", "--car", CAR, "--verifiable", "pickup_zone", "--verifiable", "work_area",
                    "--unverifiable", "dropoff_zone", str(path)])


@pytest.mark.parametrize("bad", [
    status(places=("dropoff_zone", "pickup_zone", "work_area")),  # an unverifiable place listed
    status(places=("pickup_zone",)),
    status(places=("pickup_zone", "work_area", "lidar_post")),  # not a place of the car
    status(skills=(ck.PICK, "navigate_to")),
    {"robots": {}},
])
def test_report_refuses_a_bad_place_locations(tmp_path, bad):
    assert report_cli(tmp_path, bad) == 1


def test_report_passes_the_verifiable_places(tmp_path, capsys):
    assert report_cli(tmp_path, status()) == 0
    assert "REPORT: PASS" in capsys.readouterr().out


# ------------------------------------------------------------------------------------------- the Executive


def task(tid, robot, skill):
    return {"task_id": tid, "robot_id": robot, "skill": skill, "action": {"kind": skill}}


def attempt(aid, robot, skill, st, t, params=None):
    return {"attempt_id": aid, "robot_id": robot, "status": st, "submitted_at": t, "effects_applied": True,
            "envelope": {"attempt_id": aid, "skill": skill, "params": params or {}, "robot_id": robot}}


def event(aid, robot, st, seq, result=None, code=None, observations=()):
    return {"attempt_id": aid, "robot_id": robot, "status": st, "seq": seq, "result": result,
            "error": None if code is None else {"code": code, "message": "m"}, "observations": list(observations)}


def export_doc(pick_status="succeeded", pick_code=None, mission_status="completed", outcome_reason="done",
               held_by=CAR, kinds=("initial", "continuation"), picks=1):
    revs = [{"revision": 1, "kind": kinds[0], "status": "finished", "proposal_hash": "a" * 16,
             "proposal": {"summary": "find"}, "tasks": [task("t1", CAM, "inspect_area")]}]
    for n, kind in enumerate(kinds[1:], start=2):
        revs.append({"revision": n, "kind": kind, "status": "finished", "proposal_hash": "b" * 16,
                     "proposal": {"summary": "pick"},
                     "tasks": [task("t2", CAR, "navigate_to"), task("t3", CAR, ck.PICK)]})
    attempts = [attempt("1.t1", CAM, "inspect_area", "succeeded", 1.0),
                attempt("2.t2", CAR, "navigate_to", "succeeded", 2.0)]
    events = [event("1.t1", CAM, "accepted", 1), event("1.t1", CAM, "succeeded", 2, {"found": [OID]}),
              event("2.t2", CAR, "succeeded", 1, {"location_id": "pickup_zone"})]
    for k in range(picks):
        aid = f"2.t3.a{k + 1}"
        attempts.append(attempt(aid, CAR, ck.PICK, pick_status, 3.0 + k, {"object_id": OID}))
        result = {"object_id": OID, "held": True, "location_id": "pickup_zone", "body_digest": "d"} \
            if pick_status == "succeeded" else None
        events += [event(aid, CAR, "running", 1), event(aid, CAR, pick_status, 2, result, pick_code)]
    objects = [{"object_id": OID, "label": LABEL, "location_id": "pickup_zone", "held_by": held_by,
                "source": CAR if held_by else CAM, "observed_at": 4.0, "fresh_until": 600.0, "evidence": []}]
    mission = {"mission_id": "m1", "status": mission_status,
               "outcome": {"status": mission_status, "reason": outcome_reason},
               "canonical_goals": [{"kind": "object_held", "object_query": {"label": LABEL}}], "revisions": revs,
               "history": []}
    timeline = [{"kind": "event", "message": f"Possession confirmed: {CAR} holds {OID}."}] if held_by else []
    export = {"mission": mission, "attempts": attempts, "events": events, "world": {"objects": objects},
              "timeline": timeline, "gateway": {"fleet": {"kind": "hive_agent", "evidence": "emulated"}}}
    return {"label": LABEL_LINE, "profile": "laptop", "planner": "baseline", "command": "pick up the red block",
            "fleet": {"kind": "hive_agent", "evidence": "emulated", "schema": "s", "agent_commit": "c"},
            "evidence": "emulated", "approve_stages": True,
            "approvals": [{"revision": n + 1, "kind": k, "proposal_hash": "x"} for n, k in enumerate(kinds)],
            "export": export}


def blocked_doc(**kw):
    args = dict(pick_status="uncertain", pick_code="GRASP_UNCONFIRMED", mission_status="blocked", held_by=None,
                outcome_reason=f"t3 on {CAR} has an uncertain outcome; no automatic retry of pick/place. Manual "
                               "reconciliation or reset required.")
    args.update(kw)
    return export_doc(**args)


def fault_rec(status="fired", close_wall=100.0, fault_wall=100.2, car=CAM):
    return {"status": status, "car": CAR, "camera": car, "fault_name": "camera_blackout", "duration_s": 30.0,
            "armed": {"t": 1.0, "wall": 90.0, "gripper": {}}, "close": {"t": 2.0, "wall": close_wall, "gripper": {}},
            "fault": {"name": "camera_blackout", "car": car, "duration_s": 30.0, "wall": fault_wall, "reply": {}}}


def pick_cli(tmp_path, doc):
    path = tmp_path / "e.json"
    path.write_text(json.dumps(doc), encoding="utf-8")
    return ck.main(["exec-pick", "--camera", CAM, "--car", CAR, "--label", LABEL, str(path)])


def blocked_cli(tmp_path, doc, fault):
    path, fpath = tmp_path / "d.json", tmp_path / "fault.json"
    path.write_text(json.dumps(doc), encoding="utf-8")
    fpath.write_text(json.dumps(fault), encoding="utf-8")
    return ck.main(["exec-blocked", "--camera", CAM, "--car", CAR, "--label", LABEL, "--fault", str(fpath),
                    str(path)])


def without_possession(doc):
    doc = copy.deepcopy(doc)
    doc["export"]["world"]["objects"][0].update(held_by=None, source=CAM)
    return doc


def held_false(doc):
    doc = copy.deepcopy(doc)
    for ev in doc["export"]["events"]:
        if ev["result"] and "held" in ev["result"]:
            ev["result"]["held"] = False
    return doc


def no_find_stage(doc):
    doc = copy.deepcopy(doc)
    ex = doc["export"]
    ex["attempts"] = [a for a in ex["attempts"] if a["envelope"]["skill"] != "inspect_area"]
    return doc


def relabel(doc, label):
    doc = copy.deepcopy(doc)
    doc["label"] = label
    return doc


@pytest.mark.parametrize("bad", [
    without_possession(export_doc()),
    held_false(export_doc()),
    no_find_stage(export_doc()),
    export_doc(mission_status="blocked"),
    export_doc(picks=2),
    export_doc(kinds=("initial", "recovery")),
    relabel(export_doc(), "hardware"),
    export_doc(held_by="other_x"),
])
def test_exec_pick_refuses_a_bad_mission(tmp_path, bad):
    assert pick_cli(tmp_path, bad) == 1


def test_exec_pick_refuses_another_goal(tmp_path):
    doc = export_doc()
    doc["export"]["mission"]["canonical_goals"] = [{"kind": "object_at", "location_id": "dropoff_zone",
                                                    "object_query": {"label": LABEL}}]
    assert pick_cli(tmp_path, doc) == 1


def test_exec_pick_passes_the_held_mission(tmp_path, capsys):
    assert pick_cli(tmp_path, export_doc()) == 0
    out = capsys.readouterr().out
    assert "EXEC PICK: PASS" in out and f"{CAR} holds {OID}" in out


@pytest.mark.parametrize("bad, fault", [
    (blocked_doc(picks=2), fault_rec()),  # a retried pick
    (blocked_doc(mission_status="completed"), fault_rec()),
    (blocked_doc(pick_status="succeeded", pick_code=None), fault_rec()),
    (blocked_doc(pick_code="grasp_missed"), fault_rec()),
    (blocked_doc(kinds=("initial", "continuation", "recovery")), fault_rec()),
    (blocked_doc(held_by=CAR), fault_rec()),
    (blocked_doc(outcome_reason="blocked for another reason"), fault_rec()),
    (blocked_doc(), fault_rec(status="no_close")),
    (blocked_doc(), fault_rec(fault_wall=99.0)),  # the camera went dark before the close
    (blocked_doc(), fault_rec(car="other_x")),
])
def test_exec_blocked_refuses_a_bad_mission(tmp_path, bad, fault):
    assert blocked_cli(tmp_path, bad, fault) == 1


def test_exec_blocked_passes_the_uncertain_pick(tmp_path, capsys):
    assert blocked_cli(tmp_path, blocked_doc(), fault_rec()) == 0
    out = capsys.readouterr().out
    assert "EXEC BLOCKED: PASS" in out and "GRASP_UNCONFIRMED" in out


def test_usage():
    with pytest.raises(SystemExit) as exc:
        ck.main(["trials", "x"])
    assert exc.value.code == 2
