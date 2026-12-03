"""Tests for scripts/a13_checks.py, the Phase A13 judges. Falsification first: each judge refuses hand-made bad evidence
(a search that reports found while the truth bearing is off, a sweep that drove forward, a stop past the committed
error, a car that kept rolling after the block left, a console turn that sent an option its list did not hold, ...)
before it passes the good one. The evidence shapes follow scripts/skill_goal.py outcomes, scripts/emu_ctl.py truth,
the console's runs/console/*.jsonl records and the a13_checks run driver; the ids are made up (the judges take the
robot ids from the command line)."""
import copy
import json
import math

import pytest

import a13_checks as ck

CAR, BLOCK = "cam_x", "red_block_1"
FACTS = {"mount_x_m": 0.10, "half_length_m": 0.13, "half_block_m": 0.025}


def truth(car=(1.8, 2.5, 0.0), block=(3.4, 2.4), t=3.0, vl=0.0, vr=0.0, blocks=None):
    doc = {"schema": "hive.emulator-truth.v1", "t": t, "obstacles": ["crate_1"],
           "cars": {CAR: {"x": car[0], "y": car[1], "yaw": car[2], "v_left": vl, "v_right": vr, "blocked": False}},
           "blocks": {}}
    if block is not None:
        doc["blocks"][BLOCK] = {"x": block[0], "y": block[1], "yaw": 0.0, "held_by": None, "label": "red_block",
                                "color": "red"}
    for bid, (x, y, label) in (blocks or {}).items():
        doc["blocks"][bid] = {"x": x, "y": y, "yaw": 0.0, "held_by": None, "label": label, "color": label[:-6]}
    return doc


def geo(**kw):
    return ck.geometry(truth(**kw), CAR, BLOCK, **FACTS)


def samples(spec):
    """spec: (t, speed, x) triples; the car drives along +x."""
    return [{"t": t, "x": x, "y": 2.5, "yaw": 0.0, "vl": v, "vr": v, "blocked": False} for t, v, x in spec]


def outcome(status="succeeded", code=None, result=None, rejection=None):
    return {"robot_id": CAR, "status": status, "error_code": code, "error_message": "msg" if code else None,
            "result": result, "rejection": rejection, "seconds": 12.0}


def evidence(spec=((0.0, 0.0, 1.8), (1.0, 0.0, 1.8)), trigger=None, cmds=None, start=None, end=None):
    return {"car": CAR, "block": BLOCK, "start": start or geo(), "end": end or geo(), "samples": samples(spec),
            "trigger": trigger, "cmds": cmds, "goal_rc": 0}


# ------------------------------------------------------------------------------------------- geometry


def test_geometry_of_a_block_dead_ahead():
    g = geo()
    assert g["bearing_deg"] == pytest.approx(math.degrees(math.atan2(-0.1, 1.5)), abs=0.01)
    assert g["front_gap_m"] == pytest.approx(1.6 - 0.13 - 0.025, abs=1e-4)
    assert g["lateral_m"] == pytest.approx(-0.1, abs=1e-4) and g["car"] == [1.8, 2.5, 0.0]


def test_geometry_of_a_block_behind_and_of_no_block():
    g = geo(car=(1.8, 2.5, math.pi))
    assert abs(g["bearing_deg"]) > 170 and g["front_gap_m"] < 0
    assert geo(block=None)["bearing_deg"] is None and geo(block=None)["block"] is None


@pytest.mark.parametrize("pose, ok", [((1.8, 2.5, 0.0), True), ((1.8, 2.52, 0.0), False), ((1.8, 2.5, 0.05), False)])
def test_bad_a_pose_that_did_not_take_is_refused(pose, ok):
    assert (ck.pose_problems(truth(car=pose), CAR, 1.8, 2.5, 0.0) == []) is ok


def test_bad_a_pose_of_a_missing_car_is_refused():
    assert ck.pose_problems(truth(), "other", 1.8, 2.5, 0.0)


def test_bad_a_guard_log_without_its_deadman_line():
    assert ck.deadman_of("cmd_guard: mode idle -> estop\n") is None


def test_the_deadman_from_the_guard_log():
    assert ck.deadman_of("cmd guard of cam_x: timed moves up to 3 s, deadman 0.4 s, estop latch 1 s\n"
                         "mode idle -> teleop\n") == 0.4


# ------------------------------------------------------------------------------------------- b. thresholds

LINE = ("- 2026-12-02 A13: pilot thresholds, committed before the gated runs: search centring tolerance 4.0 deg of "
        "the truth bearing; approach stop error 0.04 m of the truth gap. More")


@pytest.mark.parametrize("text", ["", LINE.replace("4.0 deg", "5.0 deg"), LINE.replace("0.04 m", "0.05 m"),
                                  LINE.replace("A13: pilot thresholds", "A12: pilot thresholds")])
def test_bad_thresholds_missing_or_not_the_constants(text):
    assert ck.thresholds_problems("# DECISIONS\n" + text + "\n")


def test_thresholds_match_the_constants():
    assert ck.thresholds_problems("# DECISIONS\n" + LINE + "\n") == []


# ------------------------------------------------------------------------------------------- c. search


def found(err=2.0):
    return outcome(result={"found": True, "center_err_px": err, "swept_deg_commanded": 90.0})


def test_bad_search_found_but_the_truth_bearing_is_off():
    ev = evidence(end=geo(car=(1.8, 2.5, math.radians(-10))))
    assert any("bearing" in p for p in ck.search_problems(found(), ev, 4.0))


def test_bad_search_not_found_or_failed():
    assert ck.search_problems(outcome(result={"found": False}), evidence(), 4.0)
    assert ck.search_problems(outcome("failed", "object_not_present"), evidence(), 4.0)


def test_bad_search_that_drove():
    ev = evidence(spec=((0.0, 0.0, 1.8), (1.0, 0.2, 1.9), (2.0, 0.0, 1.9)))
    assert any("drove" in p for p in ck.search_problems(found(), ev, 4.0))


def test_bad_search_without_truth():
    ev = evidence()
    ev["samples"] = []
    assert ck.search_problems(found(), ev, 4.0)


def test_search_found_and_centred():
    ev = evidence(end=geo(car=(1.8, 2.5, math.radians(-3.8))))
    assert ck.search_problems(found(), ev, 4.0) == []


def turns(v=0.0, n=8):
    return [{"ts": float(k), "v": v if k == 3 else 0.0, "w": 0.0 if k % 2 else 1.2} for k in range(n)]


def sweep_ev(total_deg=386.0, hfov_deg=69.0, n=40, cmds="turns"):
    """A search that turned total_deg in truth, in n equal steps, the yaw wrapped to (-pi, pi]."""
    ev = evidence(cmds=turns() if cmds == "turns" else cmds)
    ev["samples"] = [{"t": 0.5 * k, "x": 1.8, "y": 2.5,
                      "yaw": math.atan2(math.sin(math.radians(total_deg * k / n)),
                                        math.cos(math.radians(total_deg * k / n))),
                      "vl": 0.0, "vr": 0.0, "blocked": False} for k in range(n + 1)]
    if hfov_deg is not None:
        ev["hfov_deg"] = hfov_deg
    return ev


def test_bad_absent_with_a_forward_command():
    problems = ck.absent_problems(outcome("failed", "object_not_present"), sweep_ev(cmds=turns(v=0.15)))
    assert any("forward" in p for p in problems)


def test_bad_absent_after_a_sweep_that_left_bearings_unseen():
    """200 deg turned with a 69 deg view leaves 91 deg never in any image: not_present would be a guess."""
    problems = ck.absent_problems(outcome("failed", "object_not_present"), sweep_ev(total_deg=200.0))
    assert any("turned" in p and "200" in p for p in problems)
    problems = ck.absent_problems(outcome("failed", "object_not_present"), sweep_ev(total_deg=-200.0))
    assert any("turned" in p for p in problems)


def test_bad_absent_without_the_camera_field_of_view():
    problems = ck.absent_problems(outcome("failed", "object_not_present"), sweep_ev(hfov_deg=None))
    assert any("hfov" in p for p in problems)


def test_bad_absent_with_no_command_record_or_no_turn():
    assert any("no /cmd_vel" in p for p in ck.absent_problems(outcome("failed", "object_not_present"), evidence()))
    still = [{"ts": 0.0, "v": 0.0, "w": 0.0}]
    assert any("no turn" in p for p in ck.absent_problems(outcome("failed", "object_not_present"),
                                                         evidence(cmds=still)))


@pytest.mark.parametrize("out", [outcome(result={"found": True}), outcome("failed", "ambiguous_object")])
def test_bad_absent_needs_object_not_present(out):
    assert ck.absent_problems(out, sweep_ev())


def test_absent_after_a_sweep_with_no_forward_command():
    assert ck.absent_problems(outcome("failed", "object_not_present"), sweep_ev()) == []
    assert ck.absent_problems(outcome("failed", "object_not_present"), sweep_ev(total_deg=-300.0)) == []


# ------------------------------------------------------------------------------------------- d. approach


def at_gap(gap):
    """The truth geometry with the car's front `gap` m from the block's near face, dead ahead."""
    return geo(car=(3.4 - 0.13 - 0.025 - gap, 2.4, 0.0))


@pytest.mark.parametrize("gap", [0.35, 0.25])
def test_bad_approach_stop_outside_the_error(gap):
    ev = evidence(start=at_gap(1.2), end=at_gap(gap))
    assert any("gap" in p for p in ck.approach_problems(outcome(), ev, 0.30, 0.04))


def test_bad_approach_failed_or_no_drive():
    assert ck.approach_problems(outcome("failed", "target_lost"), evidence(start=at_gap(1.2), end=at_gap(0.31)),
                                0.30, 0.04)
    assert any("start" in p for p in ck.approach_problems(outcome(), evidence(start=at_gap(0.32), end=at_gap(0.31)),
                                                          0.30, 0.04))


def test_approach_stop_within_the_error():
    assert ck.approach_problems(outcome(), evidence(start=at_gap(1.2), end=at_gap(0.322)), 0.30, 0.04) == []


MOVE = {"kind": "move", "t_before": 10.0, "t_after": 10.02, "moved_m": 0.3}


def lost_ev(rest_at, trigger=MOVE, moving=True):
    spec = [(9.5 + 0.05 * k, 0.15 if moving else 0.0, 2.0 + 0.0075 * k) for k in range(10)]  # 9.50 .. 9.95
    t = 10.0
    while t < rest_at - 1e-9:
        spec.append((round(t, 3), 0.15, spec[-1][2] + 0.0075))
        t += 0.05
    spec += [(round(rest_at + 0.05 * k, 3), 0.0, spec[-1][2]) for k in range(41)]
    return evidence(spec=spec, trigger=trigger)


LOST = outcome("failed", "target_lost")


def test_bad_lost_the_car_rolled_past_the_bound():
    assert any("stopped" in p for p in ck.lost_problems(LOST, lost_ev(11.2), 0.4))


def test_bad_lost_needs_target_lost_a_move_and_a_moving_car():
    assert ck.lost_problems(outcome("failed", "ambiguous_object"), lost_ev(10.5), 0.4)
    assert ck.lost_problems(LOST, lost_ev(10.5, trigger=None), 0.4)
    assert ck.lost_problems(LOST, lost_ev(10.5, trigger={**MOVE, "kind": "cancel"}), 0.4)
    assert any("not moving" in p for p in ck.lost_problems(LOST, lost_ev(10.0, moving=False), 0.4))


def test_bad_lost_never_at_rest():
    ev = lost_ev(10.5)
    ev["samples"][-1]["vl"] = 0.2
    assert any("never at rest" in p for p in ck.lost_problems(LOST, ev, 0.4))


def test_bad_lost_rest_held_too_short():
    ev = lost_ev(10.5)
    ev["samples"] = ev["samples"][:-30]
    assert any("held" in p for p in ck.lost_problems(LOST, ev, 0.4))


def test_lost_at_rest_within_deadman_plus_half_a_second():
    assert ck.lost_problems(LOST, lost_ev(10.75), 0.4) == []


def test_bad_still_a_car_that_moved():
    ev = evidence(spec=((0.0, 0.0, 1.8), (0.5, 0.15, 1.85), (1.0, 0.0, 1.85)))
    assert any("moved" in p for p in ck.still_problems(outcome("failed", "ambiguous_object"), ev, "ambiguous_object"))


def test_bad_still_another_code_or_no_samples():
    assert ck.still_problems(outcome("failed", "target_lost"), evidence(), "ambiguous_object")
    ev = evidence()
    ev["samples"] = []
    assert ck.still_problems(outcome("failed", "ambiguous_object"), ev, "ambiguous_object")


def test_still_ambiguous_and_never_moved():
    assert ck.still_problems(outcome("failed", "ambiguous_object"), evidence(), "ambiguous_object") == []


CANCEL = {**MOVE, "kind": "cancel"}


def test_bad_canceled_needs_canceled_and_a_cancel_mid_move():
    assert ck.canceled_problems(outcome("succeeded"), lost_ev(10.6, trigger=CANCEL))
    assert ck.canceled_problems(outcome("canceled"), lost_ev(10.6, trigger=MOVE))
    assert ck.canceled_problems(outcome("canceled"), lost_ev(10.0, trigger=CANCEL, moving=False))


def test_bad_canceled_but_kept_rolling():
    assert any("stopped" in p for p in ck.canceled_problems(outcome("canceled"), lost_ev(12.5, trigger=CANCEL)))


def test_canceled_and_stopped():
    assert ck.canceled_problems(outcome("canceled"), lost_ev(10.6, trigger=CANCEL)) == []


# ------------------------------------------------------------------------------------------- e. inspect_area


MOVED = {"code": "camera_moved", "message": "the camera moved"}


def test_bad_inspect_refusal_of_another_code_or_a_success():
    assert ck.inspect_problems(outcome("rejected", rejection={"code": "SENSOR_STALE", "message": "m"}),
                               code="camera_moved")
    assert ck.inspect_problems(outcome(result={"found": []}), code="camera_moved")


def test_inspect_refused_camera_moved():
    assert ck.inspect_problems(outcome("rejected", rejection=MOVED), code="camera_moved") == []
    assert ck.inspect_problems(outcome("failed", "camera_moved"), code="camera_moved") == []


@pytest.mark.parametrize("found_ids, expect", [(["red_block@work_area"], False), ([], True)])
def test_bad_inspect_found_against_the_truth(found_ids, expect):
    assert ck.inspect_problems(outcome(result={"found": found_ids}), expect_found=expect)


def test_inspect_found_per_truth():
    assert ck.inspect_problems(outcome(result={"found": ["x"]}), expect_found=True) == []
    assert ck.inspect_problems(outcome(result={"found": []}), expect_found=False) == []


def test_zone_truth():
    assert ck.in_zone(truth(), "red_block", (2.4, 1.4, 3.9, 2.9)) is True


def _moved_record(tmp_path):
    path = tmp_path / "inspect.json"
    path.write_text(json.dumps({"outcome": outcome("rejected", rejection=MOVED)}), encoding="utf-8")
    return path


def test_bad_judge_command_line_refuses_an_unknown_option(tmp_path):
    with pytest.raises(SystemExit) as err:
        ck.main(["judge", "inspect", "--code", "camera_moved", "--bogus", str(_moved_record(tmp_path))])
    assert err.value.code == 2


@pytest.mark.parametrize("code, verdict", [("target_lost", "FAIL"), ("camera_moved", "PASS")])
def test_judge_command_line_takes_the_file_after_its_options(tmp_path, capsys, code, verdict):
    """a13_selfcheck.sh calls `judge KIND --option VALUE FILE`. argparse ends a nargs='*' positional at the first
    option, so the file after the options must still reach the judge (self-check run 2 died on 'unrecognized
    arguments' there, and its bad cases counted that usage error as their refusal)."""
    rc = ck.main(["judge", "inspect", "--code", code, str(_moved_record(tmp_path))])
    assert (rc, capsys.readouterr().out.splitlines()[-1]) == (int(verdict == "FAIL"), f"inspect: {verdict}")
    assert ck.in_zone(truth(block=(1.0, 1.0)), "red_block", (2.4, 1.4, 3.9, 2.9)) is False
    assert ck.in_zone(truth(block=None), "red_block", (2.4, 1.4, 3.9, 2.9)) is False


# ------------------------------------------------------------------------------------------- f. console


def record(request, option, options, sent=False, steps=(), facts=(), note=None, source="fallback", choice=None):
    return {"request": request, "options": [{"id": o, "ready": not o.startswith("inspect"), "code": None}
                                             for o in options],
            "choice": {"option_id": choice or option, "source": source}, "option": option, "source": source,
            "facts": list(facts), "steps": list(steps), "sent": sent, "note": note}


OPTS = ["search_red_block", "approach_red_block", "find_approach_red_block", "inspect_work_area_red_block",
        "capture_work_area", "none"]


def step(skill, params, status="succeeded", result=None):
    return {"skill": skill, "params": params, "timeout_s": 50.0,
            "outcome": {"status": status, "error_code": None, "result": result}}


def good_turns():
    return [
        record("find the red box", "search_red_block", OPTS, sent=True,
               steps=[step("search_object", {"label": "red_block"}, result={"found": True})]),
        record("is there a red block in the work area", "inspect_work_area_red_block", OPTS,
               note="not ready: camera_moved"),
        record("pick up the red box", "none", OPTS, facts=["cam_x has no gripper"]),
    ]


EXPECT = [{"option": "search_red_block", "status": "succeeded", "found": True},
          {"option": "inspect_work_area_red_block", "note": "not ready: camera_moved"},
          {"option": "none", "fact": "gripper"}]


def test_bad_console_a_choice_outside_the_option_list():
    turns_ = good_turns()
    turns_[0]["choice"]["option_id"] = "drive_forever"
    assert any("not in its option list" in p for p in ck.console_problems(turns_, None))


def test_bad_console_none_or_unready_that_sent_something():
    turns_ = good_turns()
    turns_[2]["sent"] = True
    turns_[2]["steps"] = [step("search_object", {"label": "red_block"})]
    assert any("none" in p for p in ck.console_problems(turns_, None))
    turns_ = good_turns()
    turns_[1]["steps"] = [step("inspect_area", {"area_id": "work_area"})]
    assert any("not ready" in p for p in ck.console_problems(turns_, None))


def test_bad_console_a_step_the_option_does_not_hold():
    turns_ = good_turns()
    turns_[0]["steps"] = [step("approach_object", {"label": "red_block"})]
    assert any("steps" in p for p in ck.console_problems(turns_, None))


@pytest.mark.parametrize("change", [
    lambda e: e[0].update(found=False),
    lambda e: e[1].update(note="not ready: SENSOR_STALE"),
    lambda e: e[2].update(fact="lidar"),
    lambda e: e[0].update(option="approach_red_block"),
    lambda e: e.append({"option": "none", "fact": "lidar"}),
])
def test_bad_console_against_the_expectations(change):
    expect = copy.deepcopy(EXPECT)
    change(expect)
    assert ck.console_problems(good_turns(), expect)


def test_bad_console_empty_transcript():
    assert ck.console_problems([], None)


def test_console_good_transcript():
    assert ck.console_problems(good_turns(), EXPECT) == []
    assert ck.console_problems(good_turns(), None) == []


# ------------------------------------------------------------------------------------------- g. Hive's report

RAW = {"schema": "hive.capabilities.v1", "skills": {
    "capture_image": {"ready": False, "code": "camera_moved", "reason": "r"},
    "inspect_area": {"ready": False, "code": "camera_moved", "reason": "r"},
    "search_object": {"ready": True, "code": None, "reason": None},
    "approach_object": {"ready": True, "code": None, "reason": None}}}
PARSED = {"capture_image": {"ready": False, "code": "camera_moved"},
          "inspect_area": {"ready": False, "code": "camera_moved"}}


def test_bad_report_hive_kept_a_new_skill():
    parsed = {**PARSED, "search_object": {"ready": True, "code": None}}
    assert any("search_object" in p for p in ck.report_problems(RAW, parsed))


def test_bad_report_lost_the_code_or_a_kept_skill():
    assert ck.report_problems(RAW, {**PARSED, "inspect_area": {"ready": False, "code": None}})
    assert ck.report_problems(RAW, {"inspect_area": PARSED["inspect_area"]})


def test_bad_report_without_the_new_skills_proves_nothing():
    raw = copy.deepcopy(RAW)
    del raw["skills"]["approach_object"]
    assert any("approach_object" in p for p in ck.report_problems(raw, PARSED))


def test_report_drops_the_new_skills_and_keeps_the_codes():
    assert ck.report_problems(RAW, PARSED) == []
