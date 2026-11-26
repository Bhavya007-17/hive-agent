"""Tests for scripts/a7_checks.py, the Phase A7 judges. Falsification first: each judge refuses hand-made bad evidence
before it passes the real one.

fixtures/a7/mapped is the live map_area on EMULATED lidar_01 of 2026-11-24 (run skill-goal-1795498413644, choices by
the LLM, coverage 0.9742); fixtures/a7/canceled is the live cancel 15 s in (run skill-goal-1795498628179, partial
map 0.626). Their maps sit under runs/ as the outcome's map_ref paths name them; arena.laptop.yaml is the arena of
those runs. The cancel's watch is made by hand here (that live run had no a6_probe watch). The mapped outcome is A7's
shape (area_mapped in result_json); load() gives it A9's (area_mapped in observations_json), and A7's own is refused.
"""
import copy
import json
import shutil
from pathlib import Path

import pytest
import yaml

import a7_checks

FIX = Path(__file__).resolve().parent / "fixtures" / "a7"
ARENA = FIX / "arena.laptop.yaml"
MAPS = Path(__file__).resolve().parents[2] / "hive_agent" / "test" / "data" / "a7_maps"


def load(name, a7_shape=False):
    folder = FIX / name
    outcome = json.loads((folder / "outcome.json").read_text())
    if name == "mapped" and not a7_shape:  # A9: area_mapped moves from result_json to observations_json
        outcome["observations"] = [outcome["result"].pop("observation")]
    events = [json.loads(line) for line in (folder / "attempt.jsonl").read_text().splitlines() if line.strip()]
    truth = json.loads((folder / "truth.json").read_text())
    return outcome, events, truth


def arena():
    return yaml.safe_load(ARENA.read_text())


def refused(found):
    print("REJECTED: " + " | ".join(found))
    assert found
    return found


def mapped(outcome, events, truth, the_arena=None, root=FIX / "mapped", chooser="llm"):
    return a7_checks.mapped_problems(outcome, events, the_arena or arena(), truth, root, chooser=chooser)


def drives(events):
    return [e for e in events if e.get("kind") == "plan"
            and any(s["primitive"] == "nav_goal" for s in e["plan"]["steps"])]


def as_fallback(events):
    """The live LLM log as the fallback would have written it (its choices were the fallback's best)."""
    out = copy.deepcopy(events)
    for e in out:
        if e.get("kind") == "llm_call":
            e["option_id"], e["error"] = None, "POST /chat/completions returned HTTP 401"
        if e.get("kind") in ("explore_choice", "choice"):
            e["source"] = "fallback"
        if e.get("kind") == "plan":
            e["plan"]["planner"] = "template"
            for s in e["plan"]["steps"]:
                if s["primitive"] == "choose":
                    s["args"]["source"] = "fallback"
    return out


# ------------------------------------------------------------------------------------- map files and coverage


def test_a_map_file_reads_in_occupancy_grid_order():
    m, problems = a7_checks.read_map(MAPS / "m3.pgm")
    assert problems == []
    assert (m.width, m.height, m.res, m.ox, m.oy) == (86, 63, 0.05, -0.048, -0.1)
    assert m.data.shape == (63, 86)
    assert set(map(int, set(m.data.flat))) <= {a7_checks.UNKNOWN, a7_checks.FREE, a7_checks.OCCUPIED}


def test_a_missing_or_bad_map_file_is_a_problem(tmp_path):
    refused(a7_checks.read_map(tmp_path / "none.pgm")[1])
    shutil.copy(MAPS / "m3.yaml", tmp_path / "m3.yaml")
    (tmp_path / "m3.pgm").write_bytes(b"P2\n2 2\n255\n0 0 0 0\n")
    assert any("not a binary PGM" in p for p in refused(a7_checks.read_map(tmp_path / "m3.pgm")[1]))
    shutil.copy(MAPS / "m3.pgm", tmp_path / "m3.pgm")
    (tmp_path / "m3.yaml").write_text((MAPS / "m3.yaml").read_text().replace("trinary", "scale"))
    assert any("trinary" in p for p in refused(a7_checks.read_map(tmp_path / "m3.pgm")[1]))


def test_coverage_counts_known_cells_with_centres_in_the_area():
    m, _ = a7_checks.read_map(MAPS / "m3.pgm")
    whole = a7_checks.coverage_of(m, {"x_min": 0.0, "y_min": 0.0, "x_max": 4.0, "y_max": 3.0})
    assert 0.0 < whole < 1.0
    # an area off the map has no known cell: unknown is never known
    assert a7_checks.coverage_of(m, {"x_min": 10.0, "y_min": 10.0, "x_max": 11.0, "y_max": 11.0}) == 0.0


# ------------------------------------------------------------------------------------- mapped: refusals first


def test_an_outcome_that_did_not_succeed_is_refused():
    outcome, events, truth = load("mapped")
    bad = {**outcome, "status": "failed", "error_code": "COVERAGE_INCOMPLETE"}
    assert any("not succeeded" in p for p in refused(mapped(bad, events, truth)))


def test_an_outcome_not_labelled_emulated_is_refused():
    outcome, events, truth = load("mapped")
    assert any("EMULATED" in p for p in refused(mapped({**outcome, "label": "HARDWARE"}, events, truth)))


def test_a_coverage_the_saved_map_does_not_have_is_refused():
    outcome, events, truth = load("mapped")
    bad = copy.deepcopy(outcome)
    bad["result"]["coverage"] = 0.99
    bad["observations"][0]["attrs"]["coverage"] = 0.99
    assert any("the saved map's own" in p for p in refused(mapped(bad, events, truth)))


def test_a_coverage_below_the_target_is_refused():
    outcome, events, truth = load("mapped")
    strict = arena()
    strict["perception"]["map_area"]["coverage_target"] = 0.99
    assert any("below the target 0.99" in p for p in refused(mapped(outcome, events, truth, strict)))


def test_a_map_file_that_is_not_the_one_reported_is_refused(tmp_path):
    outcome, events, truth = load("mapped")
    shutil.copytree(FIX / "mapped" / "runs", tmp_path / "runs")
    pgm = tmp_path / outcome["result"]["map_ref"]["path"]
    data = bytearray(pgm.read_bytes())
    data[-1] ^= 0xFF
    pgm.write_bytes(bytes(data))
    assert any("sha256" in p for p in refused(mapped(outcome, events, truth, root=tmp_path)))


def test_a_missing_map_file_is_refused(tmp_path):
    outcome, events, truth = load("mapped")
    assert any("cannot read" in p or "no map" in p for p in refused(mapped(outcome, events, truth, root=tmp_path)))


def test_result_keys_must_be_exact():
    outcome, events, truth = load("mapped")
    extra = copy.deepcopy(outcome)
    extra["result"]["success"] = True
    assert any("result keys" in p for p in refused(mapped(extra, events, truth)))
    missing = copy.deepcopy(outcome)
    del missing["result"]["unknown_regions"]
    assert any("result keys" in p for p in refused(mapped(missing, events, truth)))


def test_a7s_own_output_with_area_mapped_in_result_json_is_refused():
    """The A9 flip: the live A7 outcome (passed by A7's rule) carries area_mapped in result_json and none in
    observations_json, which the A8 Executive would read second; refused on both counts."""
    outcome, events, truth = load("mapped", a7_shape=True)
    found = refused(mapped(outcome, events, truth))
    assert any("result keys" in p for p in found)
    assert any("area_mapped is in result_json" in p for p in found)
    assert any("observations_json has []" in p for p in found)


def test_a_wrong_observation_is_refused():
    outcome, events, truth = load("mapped")
    bad = copy.deepcopy(outcome)
    bad["observations"][0]["entity_id"] = "area:arena"
    assert any("observations_json has" in p for p in refused(mapped(bad, events, truth)))
    twice = copy.deepcopy(outcome)
    twice["observations"] = outcome["observations"] * 2
    assert any("observations_json has" in p for p in refused(mapped(twice, events, truth)))
    none = {**copy.deepcopy(outcome), "observations": []}
    assert any("observations_json has []" in p for p in refused(mapped(none, events, truth)))


def test_a_go_plan_without_its_path_check_is_refused():
    outcome, events, truth = load("mapped")
    bad = copy.deepcopy(events)
    plan = drives(bad)[1]["plan"]
    plan["steps"] = [s for s in plan["steps"] if s["primitive"] != "path_check"]
    assert any("path_check" in p for p in refused(mapped(outcome, bad, truth)))


def test_a_goal_elsewhere_than_its_path_check_is_refused():
    outcome, events, truth = load("mapped")
    bad = copy.deepcopy(events)
    go = next(s for s in drives(bad)[2]["plan"]["steps"] if s["primitive"] == "nav_goal")
    go["args"]["x"] += 0.5
    assert any("path_check" in p for p in refused(mapped(outcome, bad, truth)))


def test_a_go_plan_without_a_choice_step_is_refused():
    outcome, events, truth = load("mapped")
    bad = copy.deepcopy(events)
    plan = drives(bad)[0]["plan"]
    plan["steps"] = [s for s in plan["steps"] if s["primitive"] != "choose"]
    assert any("choose" in p for p in refused(mapped(outcome, bad, truth)))


def test_a_choice_that_was_not_offered_is_refused():
    outcome, events, truth = load("mapped")
    bad = copy.deepcopy(events)
    next(e for e in bad if e.get("kind") == "explore_choice")["option_id"] = "c9_9"
    assert any("not one of" in p for p in refused(mapped(outcome, bad, truth)))


def test_a_choice_without_a_rationale_is_refused():
    outcome, events, truth = load("mapped")
    bad = copy.deepcopy(events)
    next(e for e in bad if e.get("kind") == "explore_choice")["rationale"] = "  "
    assert any("rationale" in p for p in refused(mapped(outcome, bad, truth)))


def test_a_candidate_offered_without_a_path_length_is_refused():
    outcome, events, truth = load("mapped")
    bad = copy.deepcopy(events)
    options = next(e for e in bad if e.get("kind") == "explore_options")
    options["candidates"][0]["path_len_m"] = None
    assert any("path_len_m" in p for p in refused(mapped(outcome, bad, truth)))


def test_a_failed_goal_with_no_recorded_recovery_choice_is_refused():
    outcome, events, truth = load("mapped")
    bad = [e for e in events if e.get("kind") != "choice"]
    assert any("recovery" in p for p in refused(mapped(outcome, bad, truth)))


def test_failed_candidates_and_goals_sent_must_match_the_log():
    outcome, events, truth = load("mapped")
    bad = copy.deepcopy(outcome)
    bad["result"]["failed_candidates"] = []
    assert any("failed_candidates" in p for p in refused(mapped(bad, events, truth)))
    bad = copy.deepcopy(outcome)
    bad["result"]["goals_sent"] = 3
    assert any("goals_sent" in p for p in refused(mapped(bad, events, truth)))


def test_an_llm_run_whose_planner_says_template_is_refused():
    outcome, events, truth = load("mapped")
    bad = copy.deepcopy(events)
    drives(bad)[0]["plan"]["planner"] = "template"
    assert any("planner" in p for p in refused(mapped(outcome, bad, truth)))


def test_a_map_that_disagrees_with_the_true_arena_is_refused():
    outcome, events, truth = load("mapped")
    moved = arena()
    crate = next(o for o in moved["obstacles"] if o["id"] == "crate_1")
    crate["center"] = [1.0, 0.6]  # the map has the crate at (2.6, 2.05)
    found = refused(mapped(outcome, events, truth, moved))
    assert any("crate_1" in p for p in found)


def with_back_off(outcome, events, retry_dx=0.0):
    """The live run as if the recovery after c0_1 had been the back-off: a reverse timed_move, then c0_1's goal
    again (path_check and nav_goal moved by retry_dx), before round 1."""
    outcome, events = copy.deepcopy(outcome), copy.deepcopy(events)
    options = next(e for e in events if e.get("kind") == "options")
    options["options"].insert(1, {"option_id": a7_checks.BACK_OFF, "description": "back off 0.3 m, retry once"})
    choice = next(e for e in events if e.get("kind") == "choice")
    choice["option_id"] = a7_checks.BACK_OFF
    retry = copy.deepcopy(drives(events)[0])
    retry["plan"]["steps"] = [{"id": "back", "primitive": "timed_move", "args": {"v": -0.1, "w": 0.0, "duration_s": 3.0}},
                              *retry["plan"]["steps"][1:]]
    for s in retry["plan"]["steps"]:
        if s["primitive"] in ("path_check", "nav_goal"):
            s["args"]["x"] = round(s["args"]["x"] + retry_dx, 3)
    events.insert(events.index(choice) + 1, retry)
    outcome["result"]["goals_sent"] += 1
    return outcome, events


def test_a_back_off_retry_of_the_failed_goal_passes():
    outcome, events, truth = load("mapped")
    assert mapped(*with_back_off(outcome, events), truth) == []


def test_a_back_off_retry_to_another_pose_is_refused():
    outcome, events, truth = load("mapped")
    assert any("back-off retry" in p for p in refused(mapped(*with_back_off(outcome, events, 0.4), truth)))


def test_a_wall_the_map_shows_0_2_m_off_is_refused():
    outcome, events, truth = load("mapped")
    shifted = arena()
    divider = next(w for w in shifted["walls"] if w["id"] == "divider")
    divider["from"][0] += 0.2  # still seen (cells within 0.1 m) and 0.99 of all known cells agree: only the fit shows it
    divider["to"][0] += 0.2
    assert any("divider" in p and "true solid" in p for p in refused(mapped(outcome, events, truth, shifted)))


def test_free_cells_past_the_true_boundary_are_refused():
    outcome, events, truth = load("mapped")
    shrunk = arena()
    shrunk["boundary"]["x_max"] -= 0.3  # the map is free out to x = 4.0
    assert any("agrees with the true arena on" in p for p in refused(mapped(outcome, events, truth, shrunk)))


def test_an_obstacle_with_no_geometry_in_the_arena_is_refused():
    outcome, events, truth = load("mapped")
    bad = copy.deepcopy(truth)
    bad["obstacles"] = [*bad["obstacles"], "added_box"]
    assert any("added_box" in p for p in refused(mapped(outcome, events, bad)))


def test_the_live_llm_run_passes():
    outcome, events, truth = load("mapped")
    assert mapped(outcome, events, truth) == []
    lines = a7_checks.mapped_lines(outcome, events, arena(), truth, FIX / "mapped")
    text = "\n".join(lines)
    print(text)
    assert "coverage 0.9742" in text and "agreement" in text and "chosen by llm" in text


def test_an_llm_run_needs_at_least_one_llm_choice():
    outcome, events, truth = load("mapped")
    assert any("no choice by the LLM" in p for p in refused(mapped(outcome, as_fallback(events), truth)))


# ------------------------------------------------------------------------------------- fallback


def test_the_llm_run_judged_as_a_fallback_run_is_refused():
    outcome, events, truth = load("mapped")
    found = refused(mapped(outcome, events, truth, chooser="fallback"))
    assert any("source llm" in p for p in found) and any("planner llm" in p for p in found)


def test_a_fallback_choice_that_is_not_the_best_ratio_is_refused():
    outcome, events, truth = load("mapped")
    bad = as_fallback(events)
    choice = next(e for e in bad if e.get("kind") == "explore_choice" and e["round"] == 2)
    choice["option_id"] = "c2_2"
    for p in drives(bad):
        for s in p["plan"]["steps"]:
            if s["primitive"] == "choose" and s["args"]["candidate"] == "c2_1":
                s["args"]["candidate"] = "c2_2"
    assert any("best est_gain / (1 + path_len_m)" in p for p in refused(mapped(outcome, bad, truth, chooser="fallback")))


def test_a_fallback_recovery_that_is_not_the_offered_fallback_is_refused():
    outcome, events, truth = load("mapped")
    bad = as_fallback(events)
    next(e for e in bad if e.get("kind") == "choice")["option_id"] = "stop_and_report"
    assert any("fallback" in p for p in refused(mapped(outcome, bad, truth, chooser="fallback")))


def test_a_fallback_run_where_an_llm_answered_is_refused():
    outcome, events, truth = load("mapped")
    bad = as_fallback(events)
    call = next(e for e in bad if e.get("kind") == "llm_call")
    call["option_id"], call["error"] = "c0_1", None
    assert any("an LLM answered" in p for p in refused(mapped(outcome, bad, truth, chooser="fallback")))


def test_the_same_choices_written_by_the_fallback_pass_as_a_fallback_run():
    outcome, events, truth = load("mapped")
    assert mapped(outcome, as_fallback(events), truth, chooser="fallback") == []


# ------------------------------------------------------------------------------------- cancel


def watch(sent, moving=True, stops_after=0.4, hold=3.0, guard_before="nav", nav2_end=5):
    """A hand-made a6_probe.py watch around a cancel at `sent`."""
    events = []
    t = sent - 2.0
    while t <= sent + hold:
        speed = 0.15 if (moving and t < sent + stops_after) else 0.0
        events.append({"src": "truth", "ts": round(t, 3), "x": 1.0, "y": 1.5, "yaw": 0.0, "vl": speed, "vr": speed})
        t += 0.1
    events += [{"src": "guard", "ts": sent - 1.0, "mode": guard_before},
               {"src": "guard", "ts": sent + 0.2, "mode": "estop"},
               {"src": "nav2", "ts": sent - 0.5, "goals": [{"id": "g1", "status": 2}]},
               {"src": "nav2", "ts": sent + 0.3, "goals": [{"id": "g1", "status": nav2_end}]}]
    return sorted(events, key=lambda e: e["ts"])


def cancel(outcome, events, the_watch, root=FIX / "canceled"):
    return a7_checks.cancel_problems(outcome, events, the_watch, arena(), root)


def test_a_cancel_that_did_not_end_canceled_is_refused():
    outcome, events, _ = load("canceled")
    sent = outcome["cancel"]["sent_ts"]
    bad = {**outcome, "status": "succeeded"}
    assert any("not canceled" in p for p in refused(cancel(bad, events, watch(sent))))


def test_a_cancel_result_without_the_partial_map_is_refused():
    outcome, events, _ = load("canceled")
    sent = outcome["cancel"]["sent_ts"]
    bad = copy.deepcopy(outcome)
    del bad["result"]["map_ref"]
    assert any("result keys" in p for p in refused(cancel(bad, events, watch(sent))))
    committed = copy.deepcopy(outcome)
    committed["result"]["effect_committed"] = True
    assert any("effect_committed" in p for p in refused(cancel(committed, events, watch(sent))))


def test_a_cancel_whose_partial_map_file_differs_is_refused(tmp_path):
    outcome, events, _ = load("canceled")
    shutil.copytree(FIX / "canceled" / "runs", tmp_path / "runs")
    pgm = tmp_path / outcome["result"]["map_ref"]["path"]
    data = bytearray(pgm.read_bytes())
    data[-1] ^= 0xFF
    pgm.write_bytes(bytes(data))
    sent = outcome["cancel"]["sent_ts"]
    assert any("sha256" in p for p in refused(cancel(outcome, events, watch(sent), root=tmp_path)))


def test_a_cancel_with_no_partial_map_in_the_log_is_refused():
    outcome, events, _ = load("canceled")
    sent = outcome["cancel"]["sent_ts"]
    bad = [e for e in events if e.get("kind") != "partial_map"]
    assert any("partial_map" in p for p in refused(cancel(outcome, bad, watch(sent))))


def test_a_car_still_moving_after_the_cancel_is_refused():
    outcome, events, _ = load("canceled")
    sent = outcome["cancel"]["sent_ts"]
    assert any("stopped" in p or "still moving" in p
               for p in refused(cancel(outcome, events, watch(sent, stops_after=2.0))))


def test_a_car_that_was_not_moving_at_the_cancel_is_refused():
    outcome, events, _ = load("canceled")
    sent = outcome["cancel"]["sent_ts"]
    assert any("not moving" in p for p in refused(cancel(outcome, events, watch(sent, moving=False))))


def test_a_cancel_while_the_guard_was_idle_is_refused():
    outcome, events, _ = load("canceled")
    sent = outcome["cancel"]["sent_ts"]
    assert any("guard" in p for p in refused(cancel(outcome, events, watch(sent, guard_before="idle"))))


def test_a_nav2_goal_that_ran_on_after_the_cancel_is_refused():
    outcome, events, _ = load("canceled")
    sent = outcome["cancel"]["sent_ts"]
    assert any("Nav2 goal" in p for p in refused(cancel(outcome, events, watch(sent, nav2_end=4))))


def test_the_live_cancel_with_a_stopping_car_passes():
    outcome, events, _ = load("canceled")
    sent = outcome["cancel"]["sent_ts"]
    assert cancel(outcome, events, watch(sent)) == []
    text = "\n".join(a7_checks.cancel_lines(outcome, events, watch(sent), arena(), FIX / "canceled"))
    print(text)
    assert "map_partial" in text and "coverage 0.626" in text


# ------------------------------------------------------------------------------------- candidates on a saved grid


def candidates(planted=(), injected=()):
    return a7_checks.candidate_problems(MAPS / "m0.pgm", arena(), "arena", "lidar_01", planted, injected)


def test_a_planted_pose_inside_the_area_is_not_a_planted_outside_candidate():
    found = refused(candidates(planted=[(2.0, 1.5)]))
    assert any("inside the area minus" in p for p in found)


def test_an_injected_candidate_outside_the_boundary_is_refused():
    found = refused(candidates(planted=[(4.3, 1.5)], injected=[(4.3, 1.5)]))
    assert any("outside the area minus" in p for p in found)


def test_no_planted_pose_is_a_problem():
    assert any("planted" in p for p in refused(candidates()))


def test_the_saved_grid_candidates_pass_with_a_planted_pose_outside_rejected():
    assert candidates(planted=[(4.3, 1.5), (3.9, 1.5)]) == []
    text = "\n".join(a7_checks.candidate_lines(MAPS / "m0.pgm", arena(), "arena", "lidar_01", [(4.3, 1.5)]))
    print(text)
    assert "outside_boundary" in text
