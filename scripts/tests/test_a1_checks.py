"""Tests for scripts/a1_checks.py: the judges of the Phase A1 laptop gate, their hand-made traces, the drivers.

Falsification first: every judge is shown rejecting its deliberately bad traces (the ones the self-check also runs
through `a1_checks.py bad <case>`) and an empty one before it passes a good one. The drivers run on FakeWorld: a
cmd guard (contract G1, simplified), a car with the emulated motor model and a gripper on one fake clock, so no ROS,
emulator or MCP server is needed. Car ids here are test data (robot_a); the real fleet is read only where a test
says so.
"""
import json
import math
import re
import time
import types
from pathlib import Path

import anyio
import pytest

import a1_checks as a1
import body
import car_params
import gen_agenticros_config
import measure_deadband as md
from hive_agent.act import agenticros as ar

REPO = Path(__file__).resolve().parents[2]
CAR = "robot_a"


@pytest.fixture
def anyio_backend():
    return "asyncio"


class Out:
    def __init__(self):
        self.lines = []

    def __call__(self, line):
        self.lines.append(line)

    def text(self):
        return "\n".join(self.lines)


def rejected(verdict, *fragments):
    assert not verdict.passed, verdict.reason
    for fragment in fragments:
        assert fragment in verdict.reason, verdict.reason
    return verdict.reason


def passed(verdict):
    assert verdict.passed, verdict.reason
    return verdict.reason


def replace_doc(state, change):
    return a1.State(state.t, change(json.loads(json.dumps(state.doc))))


# =============================================================================================== b. capabilities


def test_capabilities_rejects_drive_base():
    listing = a1.example_listing(("base", "lidar"))
    bad = a1.Listing(CAR, listing.features, listing.ids + ("drive_base",), "hand-made")
    rejected(a1.judge_capabilities(bad), "drive_base")


def test_capabilities_rejects_gripper_set_on_a_car_without_a_gripper():
    listing = a1.example_listing(("base", "lidar"))
    bad = a1.Listing(CAR, listing.features, listing.ids + ("gripper_set",), "hand-made")
    rejected(a1.judge_capabilities(bad), "gripper_set", "gripper")


@pytest.mark.parametrize("ids, fragment", [
    pytest.param((), "no capability", id="empty"),
    pytest.param(("list_topics", "subscribe_once"), "timed_move", id="missing_timed_move"),
    pytest.param(("list_topics", "subscribe_once", "timed_move", "publish_topic"), "publish_topic", id="publish_topic"),
    pytest.param(("list_topics", "list_topics", "subscribe_once", "timed_move"), "twice", id="twice"),
    pytest.param(("list_topics", "subscribe_once", "timed_move", "take_snapshot"), "camera", id="snapshot_no_camera"),
])
def test_capabilities_rejects(ids, fragment):
    rejected(a1.judge_capabilities(a1.Listing(CAR, ("base", "lidar"), ids, "hand-made")), fragment)


@pytest.mark.parametrize("features, want", [
    (("base", "camera"), {"list_topics", "subscribe_once", "timed_move", "take_snapshot"}),
    (("base", "lidar"), {"list_topics", "subscribe_once", "timed_move"}),
    (("base", "gripper"), {"list_topics", "subscribe_once", "timed_move", "gripper_set"}),
])
def test_capabilities_pass_what_each_profile_allows(features, want):
    assert a1.expected_capabilities(features) == want
    reason = passed(a1.judge_capabilities(a1.Listing(CAR, features, tuple(sorted(want)), "hand-made")))
    assert "timed_move" in reason


# =============================================================================================== b. reads, snapshot


def test_read_rejects_a_truncated_read_without_its_size():
    rejected(a1.judge_read(a1.BAD_CASES["read_truncated_without_size"][1]()), "truncated", "size")


@pytest.mark.parametrize("read, fragment", [
    pytest.param(a1.Read(CAR, "/scan", a1.LASER, False, None, None, "hand-made"), "no message", id="nothing"),
    pytest.param(a1.Read(CAR, "/scan", a1.LASER, True, 9000, "[truncated]", "hand-made"), "carries", id="data"),
    pytest.param(a1.Read(CAR, "/scan", a1.LASER, False, None, {"header": {}}, "hand-made"), "ranges", id="fields"),
    pytest.param(a1.Read(CAR, "/scan", a1.LASER, False, None,
                         {"header": {}, "angle_min": 0, "angle_max": 1, "ranges": []}, "hand-made"), "empty",
                 id="no_ranges"),
])
def test_read_rejects(read, fragment):
    rejected(a1.judge_read(read), fragment)


def test_read_reports_a_truncated_read_as_truncated_with_its_size_never_as_data():
    read = a1.Read(CAR, "/camera/raw", a1.IMAGE, True, 1228867, None, "hand-made")
    reason = passed(a1.judge_read(read))
    assert "truncated" in reason and "1228867" in reason and "no data" in reason


def test_read_passes_a_scan_and_an_image():
    reason = passed(a1.judge_read(a1.example_read()))
    assert "360 ranges" in reason
    image = {"header": {"frame_id": "camera"}, "width": 4, "height": 2, "encoding": "rgb8", "data": [0] * 24}
    assert "4x2 rgb8" in passed(a1.judge_read(a1.Read(CAR, "/camera/raw", a1.IMAGE, False, None, image, "x")))


def test_snapshot_rejects_bytes_that_are_not_a_png():
    rejected(a1.judge_snapshot(a1.BAD_CASES["snapshot_not_png"][1]()), "not a PNG")


@pytest.mark.parametrize("change, fragment", [
    pytest.param({"data": b""}, "no bytes", id="empty"),
    pytest.param({"mime_type": "image/jpeg"}, "image/jpeg", id="mime"),
    pytest.param({"width": 320}, "says", id="reported_size"),
    pytest.param({"want_width": 320}, "publishes", id="camera_size"),
])
def test_snapshot_rejects(change, fragment):
    good = a1.example_shot()
    rejected(a1.judge_snapshot(a1.Shot(**{**good.__dict__, **change})), fragment)


def test_snapshot_passes_a_png_of_the_camera_size():
    assert a1.png_size(a1.png_header(640, 480)) == (640, 480)
    assert a1.png_size(b"\x89PNG") is None
    assert "PNG 640x480" in passed(a1.judge_snapshot(a1.example_shot()))


# =============================================================================================== b. jaws


def test_jaws_rejects_a_trace_where_the_jaws_did_not_change():
    rejected(a1.judge_jaws(a1.example_jaws(changes=False)), "did not change")


def test_jaws_rejects_missing_samples_and_failed_missions():
    good = a1.example_jaws()
    rejected(a1.judge_jaws(a1.Trace("jaws", CAR)), "'open'")
    sparse = a1.Trace("jaws", CAR, "hand-made", good.events, tuple(s for s in good.truth if s.t < 1.5), (), (),
                      good.facts)
    rejected(a1.judge_jaws(sparse), "no truth sample")
    failed = tuple(a1.Event(e.label, e.t, e.detail, "error") if e.label == "close" else e for e in good.events)
    rejected(a1.judge_jaws(a1.Trace("jaws", CAR, "hand-made", failed, good.truth, (), (), good.facts)), "error")
    shut = tuple(a1.Truth(**{**s.__dict__, "jaws_open": False}) for s in good.truth)
    rejected(a1.judge_jaws(a1.Trace("jaws", CAR, "hand-made", good.events, shut, (), (), good.facts)), "closed")


def test_jaws_pass_open_then_closed():
    reason = passed(a1.judge_jaws(a1.example_jaws()))
    assert "open" in reason and "closed" in reason


# =============================================================================================== c. timed, floor


def test_timed_rejects_a_trace_that_never_goes_back_to_idle():
    rejected(a1.judge_timed(a1.example_timed(ends=False)), "idle")


def _without(trace, **fields):
    return a1.Trace(**{**trace.__dict__, **fields})


def test_timed_rejects_each_broken_part_of_a_good_trace():
    good = a1.example_timed()
    rejected(a1.judge_timed(a1.Trace("timed", CAR)), "'move'")
    rejected(a1.judge_timed(_without(good, truth=())), "no truth")
    mission = tuple(a1.Event(e.label, e.t, e.detail, "error") if e.label == "mission" else e for e in good.events)
    rejected(a1.judge_timed(_without(good, events=mission)), "not ok")
    cancelled = tuple(replace_doc(s, lambda d: {**d, "last": {**d["last"], "timed": {**d["last"]["timed"],
                                                                                     "status": "cancelled"}}})
                      if a1.mode_of(s.doc) == "idle" and s.t > 1.0 else s for s in good.states)
    rejected(a1.judge_timed(_without(good, states=cancelled)), "cancelled")
    rejected(a1.judge_timed(_without(good, cmds=())), "nonzero /cmd_vel")
    no_zero = tuple(c for c in good.cmds if not c.zero)
    rejected(a1.judge_timed(_without(good, cmds=no_zero)), "zero /cmd_vel")
    late = good.cmds + (a1.Cmd(3.0, 0.15, 0.0),)
    rejected(a1.judge_timed(_without(good, cmds=late)), "after its zero")
    still = a1.example_timed(moves=False)
    rejected(a1.judge_timed(still), "did not move")
    pwm = tuple(a1.Truth(**{**s.__dict__, "left_pwm": 76}) if s.t > 3.0 else s for s in good.truth)
    rejected(a1.judge_timed(_without(good, truth=pwm)), "PWM 76/0")
    rolling = tuple(a1.Truth(**{**s.__dict__, "x": s.x + 0.01 * s.t}) if s.t > 3.0 else s for s in good.truth)
    rejected(a1.judge_timed(_without(good, truth=rolling)), "still")
    short = tuple(s for s in good.truth if s.t < 2.3)
    rejected(a1.judge_timed(_without(good, truth=short)), "watched only")
    early = tuple(s for s in good.truth if s.t > 1.0)
    rejected(a1.judge_timed(_without(good, truth=early)), "before the move")


def test_timed_passes_the_plans_command():
    reason = passed(a1.judge_timed(a1.example_timed()))
    assert "timed -> idle" in reason and "completed" in reason and "PWM 0/0" in reason


def test_floor_lift_rejects_a_slow_move_the_guard_did_not_lift_because_the_car_did_not_move():
    reason = rejected(a1.judge_floor_lift(a1.BAD_CASES["floor_not_lifted"][1]()), "did not move")
    assert "PWM at most 25/25" in reason


def test_floor_lift_rejects_a_move_that_moved_without_a_lift():
    rejected(a1.judge_floor_lift(a1.example_timed(v=a1.LIFT_V, check="floor_lift")), "did not lift")


def test_floor_lift_passes_a_lifted_move():
    trace = a1.example_timed(v=a1.LIFT_V, v_out=0.15, lifted=True, check="floor_lift")
    assert "lifted" in passed(a1.judge_floor_lift(trace))


# =============================================================================================== d. kill


def test_kill_rejects_a_first_zero_later_than_half_a_second():
    rejected(a1.judge_kill(a1.example_kill(zero_after_s=0.7)), "0.700 s after the kill", "0.5 s")


def test_kill_rejects_a_trace_without_any_zero():
    rejected(a1.judge_kill(a1.example_kill(zero=False)), "no zero /cmd_vel")


def test_kill_rejects_each_broken_part_of_a_good_trace():
    good = a1.example_kill()
    rejected(a1.judge_kill(a1.Trace("kill", CAR)), "'stream'")
    alive = tuple(a1.Event(e.label, e.t, e.detail, False) if e.label == "gone" else e for e in good.events)
    rejected(a1.judge_kill(_without(good, events=alive)), "still running")
    rejected(a1.judge_kill(_without(good, cmds=tuple(c for c in good.cmds if c.t > 2.0))), "never drove")
    stood = tuple(a1.Truth(**{**s.__dict__, "v_left": 0.0, "v_right": 0.0}) if s.t <= 2.0 else s for s in good.truth)
    rejected(a1.judge_kill(_without(good, truth=stood)), "moving")
    again = good.cmds + (a1.Cmd(4.0, 0.2, 0.0),)
    rejected(a1.judge_kill(_without(good, cmds=again)), "after its zero")
    short = tuple(s for s in good.truth if s.t < 3.0)
    rejected(a1.judge_kill(_without(good, truth=short)), "watched only")


def test_kill_passes_a_zero_within_half_a_second():
    assert "0.420 s after the kill" in passed(a1.judge_kill(a1.example_kill()))


# =============================================================================================== e. override


def test_override_rejects_a_trace_that_never_shows_override():
    rejected(a1.judge_override(a1.example_override(override=False)), "never showed mode override")


def test_override_rejects_each_broken_part_of_a_good_trace():
    good = a1.example_override()
    rejected(a1.judge_override(a1.Trace("override", CAR)), "'fault'")
    none = tuple(replace_doc(s, lambda d: {**d, "foreign_pubs": 0}) for s in good.states)
    rejected(a1.judge_override(_without(good, states=none)), "foreign_pubs 0")
    accepted = tuple(replace_doc(s, lambda d: {**d, "last": {**d["last"], "cmd": {**d["last"]["cmd"],
                                                                                 "accepted": True, "reason": None}}})
                     if a1.cmd_of(s.doc).get("seq") == 3 else s for s in good.states)
    rejected(a1.judge_override(_without(good, states=accepted)), "not refused")
    unseen = tuple(s for s in good.states if a1.cmd_of(s.doc).get("seq") != 3)
    rejected(a1.judge_override(_without(good, states=unseen)), "never showed the move")
    stuck = tuple(s for s in good.states if a1.mode_of(s.doc) != "idle" or s.t < 1.0)
    rejected(a1.judge_override(_without(good, states=stuck)), "back to idle")
    rejected(a1.judge_override(_without(good, cmds=(a1.Cmd(2.5, 0.0, 0.0),))), "published 1 /cmd_vel")
    moved = tuple(a1.Truth(**{**s.__dict__, "x": s.x + 0.01 * s.t}) for s in good.truth)
    rejected(a1.judge_override(_without(good, truth=moved)), "moved")
    early = tuple(a1.Event(e.label, 0.9, e.detail, e.value) if e.label == "move" else e for e in good.events)
    rejected(a1.judge_override(_without(good, events=early)), "during the override")


def test_override_passes_a_suppressed_move_and_a_return_to_idle():
    reason = passed(a1.judge_override(a1.example_override()))
    assert "override" in reason and "foreign_pubs 1" in reason and "idle" in reason


# =============================================================================================== every judge


@pytest.mark.parametrize("name", sorted(a1.BAD_CASES))
def test_every_built_in_bad_case_is_rejected_by_its_judge(name):
    check, factory = a1.BAD_CASES[name]
    assert not a1.JUDGES[check](factory()).passed


@pytest.mark.parametrize("check", ["jaws", "timed", "floor_lift", "kill", "override"])
def test_every_trace_judge_rejects_an_empty_trace(check):
    assert not a1.JUDGES[check](a1.Trace(check, CAR)).passed


def test_trace_lines_say_where_each_line_comes_from_and_keep_time_order():
    lines = a1.trace_lines(a1.example_timed())
    assert all(line.startswith(f"hand-made {CAR} t=") for line in lines)
    times = [float(line.split("t=")[1].split()[0]) for line in lines]
    assert times == sorted(times)
    text = "\n".join(lines)
    assert ">> move:" in text and "guard_state mode=timed" in text and "/cmd_vel v=0.150" in text
    assert "pwm=76/76" in text
    assert any("jaws=open" in line for line in a1.trace_lines(a1.example_jaws()))


def test_subject_lines_describe_listings_reads_and_shots():
    assert "capabilities:" in a1.subject_lines(a1.example_listing(("base", "lidar")))[0]
    assert "originalSize 9000" in a1.subject_lines(a1.Read(CAR, "/x", a1.LASER, True, 9000, None, "e"))[0]
    assert "360 ranges" in a1.subject_lines(a1.example_read())[0]
    assert "640x480" in a1.subject_lines(a1.example_shot())[0]


# =============================================================================================== bad <case> CLI


def test_bad_cli_rejects_a_case_prints_its_trace_and_exits_1():
    out = Out()
    assert a1.main(["bad", "kill_zero_late"], out=out) == 1
    assert f"CHECK kill {CAR}: REJECTED - " in out.text() and "hand-made" in out.text()


def test_bad_cli_lists_the_cases_and_refuses_an_unknown_one():
    out = Out()
    assert a1.main(["bad", "--list"], out=out) == 0
    assert out.lines == sorted(a1.BAD_CASES)
    assert a1.main(["bad", "no_such_case"], out=Out()) == 2
    assert a1.main(["bad"], out=Out()) == 2


def test_bad_cli_exits_0_when_a_judge_accepts_its_bad_case(monkeypatch):
    monkeypatch.setitem(a1.BAD_CASES, "accepted", ("timed", a1.example_timed))
    out = Out()
    assert a1.main(["bad", "accepted"], out=out) == 0
    assert "PASS" in out.text()


# =============================================================================================== a. core falsification


def test_mutate_replaces_exactly_one_anchor_and_refuses_otherwise():
    assert a1.mutate("a = 1\nb = 2\n", "b = 2", "b = 3") == "a = 1\nb = 3\n"
    with pytest.raises(a1.CheckError, match="found 0 times"):
        a1.mutate("a = 1\n", "b = 2", "b = 3")
    with pytest.raises(a1.CheckError, match="found 2 times"):
        a1.mutate("b = 2\nb = 2\n", "b = 2", "b = 3")


def test_every_mutant_anchor_is_found_once_in_the_real_guard_core():
    source = (REPO / a1.CORE_FILE).read_text(encoding="utf-8")
    for mutant in a1.MUTANTS + (a1.NOOP,):
        assert source.count(mutant.anchor) == 1, mutant.name
        assert a1.mutate(source, mutant.anchor, mutant.replacement) != source or mutant is a1.NOOP
    assert {m.name for m in a1.MUTANTS} == {"cap_clamp", "deadman", "estop_latch", "override", "precedence"}


JUNIT = """<?xml version="1.0" encoding="utf-8"?><testsuites><testsuite name="pytest" errors="{e}" failures="{f}"
skipped="0" tests="{n}">{cases}</testsuite></testsuites>"""


def junit(path, passed_names=(), failed=(), errors=(), skipped=()):
    cases = "".join(f'<testcase classname="t" name="{n}"/>' for n in passed_names)
    cases += "".join(f'<testcase classname="t" name="{n}"><failure message="x"/></testcase>' for n in failed)
    cases += "".join(f'<testcase classname="t" name="{n}"><error message="x"/></testcase>' for n in errors)
    cases += "".join(f'<testcase classname="t" name="{n}"><skipped message="x"/></testcase>' for n in skipped)
    total = len(passed_names) + len(failed) + len(errors) + len(skipped)
    path.write_text(JUNIT.format(e=len(errors), f=len(failed), n=total, cases=cases), encoding="utf-8")
    return path


def test_junit_counts_reads_names_and_outcomes(tmp_path):
    counts = a1.junit_counts(junit(tmp_path / "j.xml", ("t1",), ("t2",), ("t3",), ("t4",)))
    assert (counts.tests, counts.failures, counts.errors, counts.skipped) == (4, 1, 1, 1)
    assert counts.names == ("t1", "t2", "t3", "t4") and counts.failed == ("t2",)
    assert a1.junit_counts(tmp_path / "missing.xml") is None


def counts(tests, failures=0, errors=0, skipped=0):
    return a1.Counts(tests, failures, errors, skipped, tuple(f"t{k}" for k in range(tests)),
                     tuple(f"t{k}" for k in range(failures)))


@pytest.mark.parametrize("mutant_rc, mutant, real_rc, real, fragment", [
    pytest.param(0, counts(3), 0, counts(3), "survived", id="survived"),
    pytest.param(1, counts(3, 1, 1), 0, counts(3), "errors", id="mutant_errors"),
    pytest.param(1, counts(0), 0, counts(0), "no test", id="nothing_selected"),
    pytest.param(1, None, 0, counts(3), "no junit", id="no_report"),
    pytest.param(1, counts(3, 2), 1, counts(3, 1), "real core", id="real_fails"),
    pytest.param(1, counts(3, 2), 0, counts(2), "real core", id="counts_differ"),
    pytest.param(1, counts(3, 2), 0, counts(3, 0, 0, 1), "real core", id="real_skips"),
])
def test_falsification_problem_rejects(mutant_rc, mutant, real_rc, real, fragment):
    assert fragment in a1.falsification_problem(mutant_rc, mutant, real_rc, real)


def test_falsification_problem_accepts_a_killed_mutant_and_a_passing_core():
    assert a1.falsification_problem(1, counts(3, 2), 0, counts(3)) is None


def fake_pytest(outcomes):
    """A pytest runner: (args, env, junit path) -> exit code, writing a junit report of the three tests ok1, ok2 and
    t_bad in which the names `outcomes`(mutated, selection) gives failed."""
    calls = []

    def run(args, env, report):
        mutated = "-o" in args
        calls.append((mutated, args[args.index("-k") + 1], env.get("PYTHONPATH", "")))
        failed = tuple(outcomes(mutated, args[args.index("-k") + 1]))
        junit(Path(report), tuple(n for n in ("ok1", "ok2", "t_bad") if n not in failed), failed)
        return 1 if failed else 0

    return run, calls


def test_core_falsify_rejects_a_mutant_that_changes_nothing(tmp_path):
    run, calls = fake_pytest(lambda mutated, select: ())
    out = Out()
    assert a1.core_falsify(REPO, (a1.NOOP,), run=run, write=out, tmp_root=tmp_path) == 1
    assert "CHECK core_falsify: REJECTED - mutant noop survived" in out.text()
    assert calls[0][0] is True and calls[0][2].startswith(str(tmp_path))


def test_core_falsify_passes_when_every_mutant_is_killed_and_the_core_passes(tmp_path):
    run, calls = fake_pytest(lambda mutated, select: ("t_bad",) if mutated else ())
    out = Out()
    assert a1.core_falsify(REPO, a1.MUTANTS, run=run, write=out, tmp_root=tmp_path) == 0
    assert "CHECK core_falsify: PASS - 5 mutants" in out.text()
    assert [select for _, select, _ in calls] == [s for m in a1.MUTANTS for s in (m.select, m.select)]
    assert [mutated for mutated, _, _ in calls] == [True, False] * len(a1.MUTANTS)
    assert "MUTANT deadman: killed" in out.text()
    assert "-    return motion is not None and now < motion.until" in out.text()


def test_core_falsify_is_an_error_when_an_anchor_is_gone(tmp_path):
    root = tmp_path / "root"
    (root / a1.CORE_FILE).parent.mkdir(parents=True)
    (root / a1.CORE_FILE).write_text("nothing to mutate\n", encoding="utf-8")
    run, _ = fake_pytest(lambda mutated, select: ())
    out = Out()
    assert a1.core_falsify(root, a1.MUTANTS[:1], run=run, write=out, tmp_root=tmp_path) == 3
    assert "CHECK core_falsify: ERROR - " in out.text() and "found 0 times" in out.text()


def test_core_falsify_runs_one_real_mutant_against_the_real_guard_tests(tmp_path):
    out = Out()
    precedence = next(m for m in a1.MUTANTS if m.name == "precedence")
    assert a1.core_falsify(REPO, (precedence,), write=out, tmp_root=tmp_path) == 0, out.text()
    assert "MUTANT precedence: killed" in out.text()


# =============================================================================================== f. the model


def facts(pwm_start, base=0.2032):
    return {"drive.pwm_start": pwm_start, "drive.pwm_full_scale_mps": 0.5, "drive.pwm_max": 255,
            "drive.wheel_base_m": base}


@pytest.mark.parametrize("pwm_start, want", [
    (62, (0.15, 1.2, 0.15)), (60, (0.15, 1.2, 0.15)), (58, (0.15, 1.2, 0.15)),
    (77, (0.2, 1.5, 0.2)), (300, (None, None, None)),
])
def test_model_deadband_is_the_first_step_whose_pwm_reaches_the_start(pwm_start, want):
    assert a1.model_deadband(facts(pwm_start)) == want


def test_expected_matches_the_real_overlays_and_rejects_a_different_one(tmp_path, monkeypatch):
    out = Out()
    assert a1.main(["expected"], out=out) == 0, out.text()
    assert "CHECK expected: PASS" in out.text() and "v_start 0.15" in out.text()
    monkeypatch.setattr(a1, "model_deadband", lambda f: (0.2, 1.2, 0.2))
    out = Out()
    assert a1.main(["expected"], out=out) == 1
    assert "CHECK expected: REJECTED - " in out.text() and "differs" in out.text()


def test_expected_says_unknown_for_an_overlay_without_the_facts(monkeypatch):
    real = body.resolve
    monkeypatch.setattr(a1.body, "resolve", lambda *a, **k: {k2: v for k2, v in real(*a, **k).items()
                                                              if not k2.startswith("deadband.")})
    out = Out()
    assert a1.main(["expected"], out=out) == 1
    assert "unknown" in out.text()


# =============================================================================================== g. config root


def test_config_root_makes_a_root_whose_check_fails_on_the_hand_edited_config(tmp_path, capsys):
    out = Out()
    assert a1.main(["config-root", str(tmp_path / "g")], out=out) == 0
    root = tmp_path / "g" / "root"
    assert not (root / ".env").exists()
    assert "hand-edited" in out.text()
    code = gen_agenticros_config.main(["--root", str(root), "--profile", "laptop", "--check"])
    text = capsys.readouterr().out
    assert code == 1 and "FAIL  differs: agenticros/configs/laptop/" in text and "drive_base" in text


def test_config_root_refuses_a_directory_that_exists(tmp_path):
    (tmp_path / "g").mkdir()
    out = Out()
    assert a1.main(["config-root", str(tmp_path / "g")], out=out) == 3
    assert "ERROR" in out.text()


# =============================================================================================== f. floor stand-in


def test_floor_params_writes_guard_params_with_the_given_floor(tmp_path):
    target = tmp_path / "p.json"
    out = Out()
    car = a1.cast(REPO, "laptop")[0].ident
    assert a1.main(["floor-params", "0.1", "--root", str(REPO), "guard", car, "--out", str(target)],
                   environ={"HIVE_FLEET": "laptop"}, out=out) == 0
    doc = json.loads(target.read_text(encoding="utf-8"))
    assert doc["wheel_start_mps"] == 0.1 and doc["robot_id"] == car
    assert "TEST STAND-IN" in out.text()
    from hive_car_stack import guard_core
    assert guard_core.params_from_json(target.read_text(encoding="utf-8")).wheel_start_mps == 0.1


def test_floor_params_refuses_no_floor_and_a_floor_above_the_cap(tmp_path):
    car = a1.cast(REPO, "laptop")[0].ident
    args = ["floor-params", "0.1", "--root", str(REPO), "guard", car, "--out", str(tmp_path / "p.json")]
    assert a1.main(args + ["--no-floor"], environ={"HIVE_FLEET": "laptop"}, out=Out()) == 2
    out = Out()
    high = ["floor-params", "0.5"] + args[2:]
    assert a1.main(high, environ={"HIVE_FLEET": "laptop"}, out=out) == 1
    assert "above v_max_mps" in out.text() and not (tmp_path / "p.json").exists()


# =============================================================================================== the cars


def test_cast_reads_the_roles_from_the_fleet_and_the_body_facts():
    cars = a1.cast(REPO, "laptop")
    lidar, camera, gripper = (a1.role(cars, f) for f in ("lidar", "camera", "gripper"))
    assert lidar.sensors == (("/scan", a1.LASER),) and lidar.gripper is None and lidar.camera_size is None
    assert camera.sensors == (("/camera/camera/color/image_raw", a1.IMAGE),) and camera.camera_size == (640, 480)
    assert gripper.gripper == ("/gripper_open", "std_msgs/msg/Bool") and gripper.facts["gripper.actuation_s"] == 0.4
    assert a1.role(cars, "no_such_feature") is None


def test_roles_cli_prints_each_role():
    out = Out()
    assert a1.main(["roles"], environ={"HIVE_FLEET": "laptop"}, out=out) == 0
    assert {line.split()[1] for line in out.lines if line.startswith("role ")} == {"lidar", "camera", "gripper"}


def test_motion_checks_refuse_the_desktop_profile():
    out = Out()
    assert a1.main(["timed"], environ={"HIVE_FLEET": "desktop"}, out=out) == 3
    assert "laptop" in out.text()


# =============================================================================================== drivers (FakeWorld)


DT = 0.01
TAU = 0.15


class FakeWorld:
    """A cmd guard (G1, simplified: timed, direct with deadman, override, idle zeros, floor), one car with the
    emulated motor model (start PWM, first-order lag), a gripper and the control channel, on one fake clock. The
    first `lose` messages on the timed input are dropped, as on a fresh rosbridge publisher."""

    def __init__(self, *, floor=0.15, pwm_start=60, lose=1, override=True, deadman=True, jaws=True,
                 capability_ids=("list_topics", "subscribe_once", "timed_move")):
        self.now, self.floor, self.pwm_start, self.lose = 50.0, floor, pwm_start, lose
        self.override, self.deadman, self.jaws = override, deadman, jaws
        self.capability_ids = capability_ids
        self.mode, self.last_cmd, self.last_timed, self.foreign = "idle", None, None, 0
        self.timed_until = self.pulse_until = None
        self.out, self.zeros, self.sent = 0.0, 0, 0.0
        self.x, self.v = 0.55, 0.0
        self.faults, self.alive, self.pid = set(), True, 4242
        self.jaws_open, self.jaws_target, self.jaw_at = True, True, None
        self.next_tick = self.next_doc = self.next_sample = self.now
        self._states, self._cmds, self._samples, self.calls = [], [], [], []

    # clock, probe, recorder
    def clock(self):
        return self.now

    async def sleep(self, seconds):
        end = self.now + max(seconds, 0.0)
        while self.now < end - 1e-9:
            self._advance(min(DT, end - self.now))
        await anyio.lowlevel.checkpoint()

    def states(self):
        return tuple(self._states)

    def cmds(self):
        return tuple(self._cmds)

    def samples(self):
        return tuple(self._samples)

    def error(self):
        return None

    def kill(self, pid, sig):
        assert pid == self.pid
        self.alive = False

    # control channel
    def call(self, op, **arguments):
        self.calls.append((op, arguments))
        if op == "fault":
            self.faults.add(arguments["name"])
            return {"until": self.now + arguments.get("duration_s", 1e9)}
        if op == "clear_faults":
            self.faults.clear()
            return {}
        raise AssertionError(op)

    # the guard
    def _pwm(self, speed):
        return min(int(abs(speed) / 0.5 * 255), 255)

    def _doc(self):
        doc = {"mode": self.mode, "last": {"cmd": self.last_cmd, "timed": self.last_timed},
               "foreign_pubs": self.foreign, "ts": self.now, "floor_mps": self.floor}
        self._states.append(a1.State(self.now, json.loads(json.dumps(doc))))

    def _set_mode(self, mode):
        if mode == self.mode:
            return
        leaving = self.mode in ("timed", "direct")
        self.mode = mode
        self._doc()
        if mode == "idle" and leaving:
            self.zeros = 3
            self._output()

    def _output(self):
        if self.mode in ("timed", "direct"):
            self._cmds.append(a1.Cmd(self.now, self.out, 0.0))
            self.sent = self.out
        elif self.mode == "idle" and self.zeros > 0:
            self._cmds.append(a1.Cmd(self.now, 0.0, 0.0))
            self.zeros, self.sent = self.zeros - 1, 0.0

    def _shape(self, v):
        if self.floor is not None and 0 < abs(v) < self.floor:
            return math.copysign(self.floor, v), True
        return v, False

    def _record(self, source, seq, accepted, reason, v, out=None, lifted=False):
        self.last_cmd = {"source": source, "seq": seq, "accepted": accepted, "reason": reason, "v_req": v,
                         "w_req": 0.0, "v_out": out, "w_out": 0.0 if accepted else None, "capped": False,
                         "lifted": lifted}

    def deliver(self, topic, msg):
        if topic == ar.GUARD_TIMED_TOPIC:
            if self.lose > 0:
                self.lose -= 1
                return
            move = json.loads(msg["data"])
            if self.mode == "override":
                return self._record("timed", move["seq"], False, "override", move["v"])
            if move["v"] == 0 and move["w"] == 0:
                return self._record("timed", move["seq"], True, None, 0.0, 0.0)
            out, lifted = self._shape(move["v"])
            self._record("timed", move["seq"], True, None, move["v"], out, lifted)
            self.last_timed = {"seq": move["seq"], "status": "active", "reason": None}
            self.timed_until, self.out = self.now + move["duration_s"], out
            self._set_mode("timed")
            self._output()
        elif topic == ar.GUARD_DIRECT_TOPIC:
            if self.mode == "override":
                return self._record("direct", None, False, "override", msg["linear"]["x"])
            self.pulse_until, (self.out, lifted) = self.now + 0.4, self._shape(msg["linear"]["x"])
            self._record("direct", None, True, None, msg["linear"]["x"], self.out, lifted)
            self._set_mode("direct")
        elif topic == "/gripper_open" and self.jaws:
            self.jaws_target, self.jaw_at = msg["data"] is True, self.now + 0.4

    def _advance(self, dt):
        self.now += dt
        if self.mode == "timed" and self.now >= self.timed_until:
            self.last_timed = {**self.last_timed, "status": "completed"}
            self._set_mode("idle")
        if self.mode == "direct" and self.deadman and self.now >= self.pulse_until:
            self._set_mode("idle")
        manual = "manual_publisher" in self.faults and self.override
        if manual and self.mode != "override":
            self.foreign = 1
            self._set_mode("override")
        elif not manual and self.mode == "override":
            self.foreign = 0
            self._set_mode("idle")
        if self.now >= self.next_tick:
            self.next_tick += 0.1
            self._output()
        if self.now >= self.next_doc:
            self.next_doc += 0.5
            self._doc()
        if self.jaw_at is not None and self.now >= self.jaw_at:
            self.jaws_open, self.jaw_at = self.jaws_target, None
        pwm = self._pwm(self.sent)
        target = self.sent if pwm >= self.pwm_start else 0.0
        self.v += (target - self.v) * (1 - math.exp(-dt / TAU))
        self.x += self.v * dt
        if self.now >= self.next_sample:
            self.next_sample += 0.1
            self._samples.append(a1.Truth(t=self.now, sim_t=self.now - 50.0, x=self.x, y=1.5, yaw=0.0,
                                          v_left=self.v, v_right=self.v, left_pwm=pwm, right_pwm=pwm,
                                          jaws_open=self.jaws_open, target_open=self.jaws_target))


class FakeClient:
    """The AgenticRos calls the drivers make, delivered to a FakeWorld; dead once the world's server is killed."""

    def __init__(self, world, reads=None, shot=None):
        self.world, self.reads, self.shot = world, reads or {}, shot
        self.sent = []

    @property
    def pid(self):
        return self.world.pid if self.world.alive else None

    def _alive(self, tool):
        if not self.world.alive:
            raise ar.AgenticRosError(ar.SERVICE_UNAVAILABLE, tool, "the server is gone")

    async def capabilities(self):
        return tuple(types.SimpleNamespace(id=i) for i in self.world.capability_ids)

    async def read(self, topic, type, timeout_ms):
        return self.reads[topic]

    async def snapshot(self, *, timeout_ms):
        return self.shot

    async def publish(self, topic, type, msg):
        self._alive("ros2_publish")
        self.sent.append((topic, msg))
        self.world.deliver(topic, msg)

    async def mission(self, steps, *, name=None, timeout_s=None):
        self._alive("run_mission")
        topics = {"timed_move": ar.GUARD_TIMED_TOPIC, "gripper_set": "/gripper_open"}
        for step in steps:
            assert step["inputs"]["mode"] == "publish"
            self.sent.append((topics[step["capability"]], step["inputs"]["message"]))
            self.world.deliver(topics[step["capability"]], step["inputs"]["message"])
        return "m-1", types.SimpleNamespace(status="ok", summary=f"{len(steps)}/{len(steps)} steps ok")


class Seqs:
    def __init__(self):
        self.value = 100

    def next(self):
        self.value += 1
        return self.value


def rig(world, client=None):
    return a1.Rig(client=client or FakeClient(world), probe=world, truth=world, control=world, clock=world.clock,
                  sleep=world.sleep, kill=world.kill, seqs=Seqs())


def fake_car(features=("base", "lidar"), gripper=False):
    topics = {"cmd_vel": "/cmd_vel", "lidar": "/scan" if "lidar" in features else None,
              "camera": "/camera/raw" if "camera" in features else None,
              "gripper": "/gripper_open" if gripper else None}
    kinds = {"cmd_vel": "geometry_msgs/msg/Twist", "lidar": a1.LASER, "camera": a1.IMAGE,
             "gripper": "std_msgs/msg/Bool"}
    facts_ = {"gripper.open_value": True, "gripper.actuation_s": 0.4, "camera.width": 640, "camera.height": 480}
    return a1.Car(CAR, 1, tuple(features), topics, {k: (v if topics[k] else None) for k, v in kinds.items()}, facts_)


@pytest.mark.anyio
async def test_drive_timed_primes_through_a_lost_message_and_passes_the_judge():
    world = FakeWorld(lose=1)
    trace = await a1.drive_timed(rig(world), fake_car())
    labels = [e.label for e in trace.events]
    assert labels[:2] == ["idle", "prime"] and "move" in labels and "mission" in labels
    assert "attempt 2" in trace.event("prime").detail
    passed(a1.judge_timed(trace))


@pytest.mark.anyio
async def test_drive_timed_records_a_prime_the_guard_never_showed_and_the_judge_rejects():
    trace = await a1.drive_timed(rig(FakeWorld(lose=99)), fake_car())
    assert trace.event("prime_unseen") is not None
    rejected(a1.judge_timed(trace), "never showed mode timed")


@pytest.mark.anyio
async def test_drive_floor_lift_without_a_floor_is_the_bad_case_the_car_does_not_move():
    trace = await a1.drive_timed(rig(FakeWorld(floor=None)), fake_car(), v=a1.LIFT_V, check="floor_lift")
    rejected(a1.judge_floor_lift(trace), "did not move", "PWM at most 25/25")


@pytest.mark.anyio
async def test_drive_floor_lift_with_a_floor_passes():
    trace = await a1.drive_timed(rig(FakeWorld(floor=0.15)), fake_car(), v=a1.LIFT_V, check="floor_lift")
    passed(a1.judge_floor_lift(trace))


@pytest.mark.anyio
async def test_drive_kill_streams_kills_the_server_and_the_deadman_zero_passes():
    world = FakeWorld()
    client = FakeClient(world)
    trace = await a1.drive_kill(rig(world, client), fake_car())
    assert trace.event("kill").value == 4242 and trace.event("gone").value is True
    assert sum(1 for topic, _ in client.sent if topic == ar.GUARD_DIRECT_TOPIC) >= 5
    passed(a1.judge_kill(trace))


@pytest.mark.anyio
async def test_drive_kill_on_a_guard_without_deadman_gives_a_trace_the_judge_rejects():
    trace = await a1.drive_kill(rig(FakeWorld(deadman=False)), fake_car())
    rejected(a1.judge_kill(trace), "no zero /cmd_vel")


@pytest.mark.anyio
async def test_drive_kill_without_a_server_pid_records_it_and_the_judge_rejects():
    world = FakeWorld()
    world.alive = False
    trace = await a1.drive_kill(rig(world), fake_car())
    assert trace.event("no_server") is not None
    assert not a1.judge_kill(trace).passed


@pytest.mark.anyio
async def test_drive_override_faults_sends_a_refused_move_clears_and_passes():
    world = FakeWorld()
    trace = await a1.drive_override(rig(world), fake_car())
    assert [op for op, _ in world.calls] == ["fault", "clear_faults"]
    assert world.calls[0][1]["name"] == "manual_publisher" and "twist" not in world.calls[0][1]
    passed(a1.judge_override(trace))


@pytest.mark.anyio
async def test_drive_override_on_a_guard_that_ignores_the_fault_is_rejected():
    world = FakeWorld(override=False)
    trace = await a1.drive_override(rig(world), fake_car())
    assert trace.event("no_override") is not None
    rejected(a1.judge_override(trace), "never showed mode override")


@pytest.mark.anyio
async def test_drive_override_clears_the_fault_when_it_fails():
    world = FakeWorld()

    class Broken(FakeClient):
        async def publish(self, topic, type, msg):
            if json.loads(msg["data"])["v"] != 0:
                raise ar.AgenticRosError(ar.SERVICE_UNAVAILABLE, "ros2_publish", "broken")
            await super().publish(topic, type, msg)

    with pytest.raises(ar.AgenticRosError):
        await a1.drive_override(rig(world, Broken(world)), fake_car())
    assert [op for op, _ in world.calls] == ["fault", "clear_faults"]


@pytest.mark.anyio
async def test_drive_jaws_open_then_close_passes_and_stuck_jaws_are_rejected():
    car = fake_car(("base", "gripper"), gripper=True)
    passed(a1.judge_jaws(await a1.drive_jaws(rig(FakeWorld()), car)))
    rejected(a1.judge_jaws(await a1.drive_jaws(rig(FakeWorld(jaws=False)), car)), "did not change")


@pytest.mark.anyio
async def test_check_car_runs_every_part_of_item_b(tmp_path):
    car = fake_car(("base", "camera", "gripper"), gripper=True)
    car = a1.Car(car.ident, car.domain_id, car.features, {**car.topics, "camera": "/camera/raw"},
                 {**car.types, "camera": a1.IMAGE}, car.facts)
    world = FakeWorld(capability_ids=("gripper_set", "list_topics", "subscribe_once", "take_snapshot", "timed_move"))
    reads = {"/camera/raw": types.SimpleNamespace(truncated=True, original_size=1228867, message=None)}
    shot = types.SimpleNamespace(topic="/camera/raw", mime_type="image/png", width=640, height=480,
                                 data=a1.png_header(640, 480))
    results = await a1.check_car(rig(world, FakeClient(world, reads, shot)), car, tmp_path)
    assert [name for name, _, _ in results] == ["capabilities", "read", "snapshot", "jaws"]
    assert all(verdict.passed for _, _, verdict in results), [v.reason for _, _, v in results]
    assert (tmp_path / f"{CAR}.snapshot.png").read_bytes() == a1.png_header(640, 480)


# =============================================================================================== CLI with fake seams


class FakeWorldSeam:
    """make_world: a context manager around one FakeWorld, recording which car it was opened for."""

    def __init__(self, world):
        self.world, self.cars = world, []

    def __call__(self, root, car):
        self.cars.append(car.ident)
        return self

    def __enter__(self):
        return a1.World(control=self.world, recorder=self.world, probe=self.world)

    def __exit__(self, *exc_info):
        return None


class AsyncFakeClient(FakeClient):
    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc_info):
        return None


def run_cli(argv, world, monkeypatch, client=None):
    monkeypatch.setattr(a1, "_clock", world.clock)
    monkeypatch.setattr(a1, "_sleep", world.sleep)
    monkeypatch.setattr(a1, "_kill", world.kill)
    out = Out()
    seam = FakeWorldSeam(world)
    code = a1.main(argv, environ={"HIVE_FLEET": "laptop"}, make_world=seam,
                   make_client=lambda root, car, run_dir, environ: client or AsyncFakeClient(world), out=out)
    return code, out.text(), seam


def test_cli_timed_drives_the_lidar_car_and_passes(monkeypatch):
    code, text, seam = run_cli(["timed"], FakeWorld(), monkeypatch)
    lidar = a1.role(a1.cast(REPO, "laptop"), "lidar").ident
    assert code == 0, text
    assert seam.cars == [lidar] and f"CHECK timed {lidar}: PASS - " in text and "emulated " in text


def test_cli_floor_lift_without_a_floor_is_rejected_with_exit_1(monkeypatch):
    code, text, _ = run_cli(["floor-lift"], FakeWorld(floor=None), monkeypatch)
    assert code == 1 and "REJECTED - the car did not move" in text


def test_cli_kill_and_override_pass(monkeypatch):
    assert run_cli(["kill"], FakeWorld(), monkeypatch)[0] == 0
    assert run_cli(["override"], FakeWorld(), monkeypatch)[0] == 0


def test_cli_reports_an_error_with_exit_3_when_a_call_fails(monkeypatch):
    world = FakeWorld()

    class Dead(AsyncFakeClient):
        async def mission(self, steps, *, name=None, timeout_s=None):
            raise ar.AgenticRosError(ar.SERVICE_UNAVAILABLE, "run_mission", "no rosbridge")

    code, text, _ = run_cli(["timed"], world, monkeypatch, client=Dead(world))
    assert code == 3 and "ERROR - " in text and "no rosbridge" in text


def test_cli_cars_runs_item_b_for_every_car(monkeypatch, tmp_path):
    world = FakeWorld(capability_ids=("list_topics", "subscribe_once", "timed_move"))
    camera_topic = a1.role(a1.cast(REPO, "laptop"), "camera").sensors[0][0]  # the real camera car's body topic
    reads = {"/scan": types.SimpleNamespace(truncated=False, original_size=None, message=a1.example_read().message),
             camera_topic: types.SimpleNamespace(truncated=True, original_size=1228867, message=None)}
    shot = types.SimpleNamespace(topic=camera_topic, mime_type="image/png", width=640, height=480,
                                 data=a1.png_header(640, 480))
    code, text, seam = run_cli(["cars", "--evidence", str(tmp_path)], world, monkeypatch,
                               client=AsyncFakeClient(world, reads, shot))
    assert len(seam.cars) == 3  # the emulated cars only: the sim robot of the fleet is not driven here
    assert code == 1, text  # one capability list for three different cars: two of them are wrong
    assert "CHECK capabilities" in text and "CHECK snapshot" in text and "CHECK jaws" in text


def test_truth_sample_reads_contract_4_and_refuses_anything_else():
    truth = {"t": 3.5, "cars": {CAR: {"x": 1.0, "y": 2.0, "yaw": 0.1, "v_left": 0.01, "v_right": 0.02,
                                       "blocked": False, "wheel_cmd": {"left_pwm": 60, "right_pwm": 61},
                                       "gripper": {"open": True, "target_open": False, "holding": None}}}}
    sample = a1.truth_sample(truth, CAR, 9.0)
    assert (sample.t, sample.sim_t, sample.left_pwm, sample.jaws_open, sample.target_open) == (9.0, 3.5, 60, True,
                                                                                             False)
    no_jaws = {**truth, "cars": {CAR: {**truth["cars"][CAR], "gripper": None}}}
    assert a1.truth_sample(no_jaws, CAR, 9.0).jaws_open is None
    with pytest.raises(a1.CheckError, match="contract 4"):
        a1.truth_sample({"t": 1.0, "cars": {}}, CAR, 9.0)


def test_truth_recorder_samples_a_control_until_closed_and_keeps_its_error():
    class Control:
        def __init__(self, fail_after):
            self.n, self.fail_after = 0, fail_after

        def truth(self):
            self.n += 1
            if self.n > self.fail_after:
                raise TimeoutError("no reply")
            return {"t": float(self.n), "cars": {CAR: {"x": 0, "y": 0, "yaw": 0, "v_left": 0, "v_right": 0,
                                                       "blocked": False,
                                                       "wheel_cmd": {"left_pwm": 0, "right_pwm": 0}}}}

    recorder = a1.TruthRecorder(Control(3), CAR, period_s=0.001)
    for _ in range(2000):  # the recorder is a plain thread: a bounded wait for it to stop on the error
        if recorder.error() is not None:
            break
        time.sleep(0.001)
    recorder.close()
    assert len(recorder.samples()) == 3 and "no reply" in recorder.error()


def test_real_client_refuses_without_node(tmp_path):
    car = a1.role(a1.cast(REPO, "laptop"), "lidar")
    with pytest.raises(a1.CheckError, match="node"):
        a1.real_client(REPO, car, tmp_path, {"PATH": str(tmp_path), "HOME": str(tmp_path)})


def test_isolation_no_car_id_literal_in_the_script():
    text = (REPO / "scripts" / "a1_checks.py").read_text(encoding="utf-8")
    assert not re.search(r"(camera|lidar|gripper)_01", text)
    assert md.TURNING_MPS == a1.TURNING_MPS and car_params is not None
