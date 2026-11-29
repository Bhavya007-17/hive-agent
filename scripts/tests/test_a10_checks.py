"""Tests for scripts/a10_checks.py, the Phase A10 judges. Falsification first: each judge refuses recorded and
hand-made bad evidence before it passes the real one.

fixtures/a10 holds A10 laptop pilot evidence (emulated cars, not hardware; runs/scratch/a10/pilot, 2026-11-28),
with the truth of cars a judge does not read and Nav2 status lines removed where a judge does not read them:
  b_east/b_uturn/b_west.jsonl  pilot 4: item b's three scripted drives through gripper_01's guard
  c_decoy.json/.jsonl          pilot 11: the operator started the track on camera_01 parked at lidar_post;
                               navigate_to gripper_01 pickup_zone
  c_beside.jsonl               pilot 12: camera_01 set 0.30 m beside the confirmed gripper track, then away
  c_beside_unconfirmed.jsonl   pilot 11: the same with a track that was never confirmed (the bad case)
  d_hide.json/.jsonl           pilot 15: navigate_to pickup_zone from behind crate_1 (route null)
  e_*.json, e.jsonl            pilot 20: lidar_01 navigate_to / map_area / scan_route while gripper_01 holds the
                               lease, the fleet report then, lidar_01's own watch
  e_nav_no_rejection.json      pilot 11: a rejected goal recorded before skill_goal asked for the rejection
  e_fleet_pre.json             the fleet report before track_up (no lease)
  f_cancel.json/.jsonl         pilot 11: navigate_to gripper_01 dropoff_zone canceled 9 s after acceptance
  g.json                       pilot 16: exec_e2e --agents, the A9 fetch mission
  g_a9_export.json             the A9 self-check's mission export (gripper_01: navigate_to not in the fleet report)
"""
import copy
import json
import math

import pytest

import a10_checks as ck

from pathlib import Path

FIX = Path(__file__).resolve().parent / "fixtures" / "a10"
CAR, OBSERVER, DECOY = "gripper_01", "lidar_01", "camera_01"
DRIVES = ("b_east", "b_uturn", "b_west")


def events(name):
    found, problems = ck.read_jsonl(FIX / f"{name}.jsonl")
    assert not problems
    return found


def doc(name):
    found, problems = ck.read_json(FIX / f"{name}.json")
    assert not problems
    return found


def refused(found, *needles):
    print("REJECTED: " + " | ".join(found))
    assert found, "the bad case was not refused"
    text = " | ".join(found)
    for needle in needles:
        assert needle in text, text
    return found


def passed(found):
    assert found == [], found


def drives():
    return {n: events(n) for n in DRIVES}


def track_events(evs):
    return [e for e in evs if e["src"] == "track"]


# ------------------------------------------------------------------------------------------- shared rules


def test_bad_a_pose_after_a_not_ok_track_state_is_found():
    evs = [{"src": "track", "ts": 10.0, "ok": True}, {"src": "pose", "ts": 10.1, "stamp": 10.05},
           {"src": "track", "ts": 10.2, "ok": False}, {"src": "pose", "ts": 10.3, "stamp": 10.25},
           {"src": "pose", "ts": 10.6, "stamp": 10.55}]
    # 10.3 is inside the allowance (a pose published before the not-ok state can arrive after it), 10.6 is not
    assert [round(p["ts"], 1) for p in ck.poses_while_not_ok(evs)] == [10.6]


def test_bad_a_pose_long_before_the_track_turns_ok_is_found():
    evs = [{"src": "track", "ts": 10.0, "ok": False}, {"src": "pose", "ts": 10.5, "stamp": 10.5},
           {"src": "pose", "ts": 10.9, "stamp": 10.9}, {"src": "track", "ts": 11.0, "ok": True}]
    # the state is a 5 Hz timer: the first pose after the track turned ok may lead it (10.9); 10.5 is too early
    assert [p["ts"] for p in ck.poses_while_not_ok(evs)] == [10.5]


def test_bad_a_pose_far_from_the_truth_is_found():
    evs = [{"src": "truth", "car": CAR, "ts": 1.0, "x": 0.0, "y": 0.0, "yaw": 0.0, "vl": 0.0, "vr": 0.0},
           {"src": "truth", "car": CAR, "ts": 2.0, "x": 1.0, "y": 0.0, "yaw": 0.0, "vl": 0.0, "vr": 0.0},
           {"src": "truth", "car": DECOY, "ts": 1.5, "x": 9.0, "y": 9.0, "yaw": 0.0, "vl": 0.0, "vr": 0.0},
           {"src": "pose", "ts": 1.6, "stamp": 1.5, "x": 0.5, "y": 0.3, "yaw": 0.0}]
    (row,) = ck.pose_errors(evs, CAR)
    assert row["xy"] == pytest.approx(0.3)  # interpolated at the stamp, the other car's truth ignored
    assert ck.wrong_poses(evs, CAR) == [row]


def test_truth_is_interpolated_at_the_stamp_and_unknown_outside():
    truth = [{"ts": 1.0, "x": 0.0, "y": 0.0, "yaw": 3.1, "vl": 0.1, "vr": 0.1},
             {"ts": 2.0, "x": 1.0, "y": 2.0, "yaw": -3.1, "vl": 0.1, "vr": 0.1}]
    x, y, yaw, speed = ck.truth_at(truth, 1.5)
    assert (x, y, speed) == pytest.approx((0.5, 1.0, 0.1))
    assert abs(math.remainder(yaw - math.pi, 2 * math.pi)) < 1e-9  # the short way round
    assert ck.truth_at(truth, 0.5) is None and ck.truth_at(truth, 2.5) is None


def test_bad_a_pose_before_the_truth_is_not_judged_from_it():
    # gated run 1, b_uturn: the watch's first pose was stamped 0.125 s before its first truth sample (the car still).
    # More than TRUTH_EDGE_S outside the truth's span is unmatched, never extrapolated (DECISIONS, before the gated run)
    evs = [{"src": "truth", "car": CAR, "ts": 1.0, "x": 0.0, "y": 0.0, "yaw": 0.0, "vl": 0.0, "vr": 0.0},
           {"src": "truth", "car": CAR, "ts": 1.05, "x": 0.0, "y": 0.0, "yaw": 0.0, "vl": 0.0, "vr": 0.0},
           {"src": "pose", "ts": 0.902, "stamp": 0.875, "x": 0.0, "y": 0.0, "yaw": 0.0}]
    assert ck.pose_errors(evs, CAR) == []
    refused(ck.pose_problems(evs, CAR), "1 pose(s) have no gripper_01 truth around them")
    evs[2]["stamp"] = 1.0 - ck.TRUTH_EDGE_S / 2  # inside the edge allowance: the nearest sample judges it
    (row,) = ck.pose_errors(evs, CAR)
    assert row["xy"] == pytest.approx(0.0)

# ------------------------------------------------------------------------------------------- b. accuracy


def test_bad_accuracy_refuses_poses_offset_from_the_truth():
    d = drives()
    for e in d["b_uturn"]:
        if e["src"] == "pose":
            e["x"] += 0.15
    refused(ck.accuracy_problems(d, CAR), "median", "95th", "max")


def test_bad_accuracy_refuses_a_heading_off_while_moving():
    d = drives()
    for e in d["b_east"]:
        if e["src"] == "pose":
            e["yaw"] += 0.5
    refused(ck.accuracy_problems(d, CAR), "yaw")


def test_bad_accuracy_refuses_a_pose_while_not_ok():
    d = drives()
    for e in track_events(d["b_west"])[20:40]:
        e["ok"] = False
    refused(ck.accuracy_problems(d, CAR), "b_west", "while the track was not ok")


def test_bad_accuracy_refuses_two_drives():
    d = drives()
    del d["b_west"]
    refused(ck.accuracy_problems(d, CAR), "3 drives")


def test_bad_accuracy_refuses_a_drive_that_did_not_drive_through_the_guard():
    d = drives()
    d["b_east"] = [e for e in d["b_east"] if e["src"] not in ("leg", "guard")]
    refused(ck.accuracy_problems(d, CAR), "b_east", "leg", "guard")


def test_bad_accuracy_refuses_a_car_that_stood_still():
    d = drives()
    first = next(e for e in d["b_east"] if e["src"] == "truth")
    for e in d["b_east"]:
        if e["src"] == "truth":
            e.update(x=first["x"], y=first["y"], yaw=first["yaw"], vl=0.0, vr=0.0)
    refused(ck.accuracy_problems(d, CAR), "b_east", "drove")


def test_accuracy_passes_the_pilot_drives():
    d = drives()
    passed(ck.accuracy_problems(d, CAR))
    stats = ck.accuracy_stats(d, CAR)
    assert stats["xy_median"] <= ck.ACC_MEDIAN_M and stats["yaw_max"] <= ck.ACC_YAW_MAX_RAD
    assert stats["yaw_n"] >= ck.ACC_DRIVES * ck.ACC_MIN_YAW


def test_the_accuracy_thresholds_are_the_committed_ones():
    # DECISIONS 2026-11-28 A10, set from pilot 4 BEFORE the gated run
    assert (ck.ACC_MEDIAN_M, ck.ACC_P95_M, ck.ACC_MAX_M) == (0.05, 0.08, 0.12)
    assert (ck.ACC_YAW_P95_RAD, ck.ACC_YAW_MAX_RAD) == (0.20, 0.30)


# ------------------------------------------------------------------------------------------- c. decoys


def test_bad_decoy_start_refuses_a_confirmed_decoy():
    evs = events("c_decoy")
    for e in track_events(evs)[-5:]:
        e.update(confirmed=True, ok=True, reason=None)
    refused(ck.decoy_start_problems(doc("c_decoy"), evs, CAR, DECOY), "confirmed")


def test_bad_decoy_start_refuses_an_arrival():
    outcome = dict(doc("c_decoy"), status="succeeded", error_code="")
    refused(ck.decoy_start_problems(outcome, events("c_decoy"), CAR, DECOY), "succeeded")


def test_bad_decoy_start_refuses_a_published_pose():
    evs = events("c_decoy")
    t = track_events(evs)[10]["ts"]
    evs.append({"src": "pose", "ts": t + 0.05, "stamp": t, "x": 0.55, "y": 1.5, "yaw": 0.0})
    refused(ck.decoy_start_problems(doc("c_decoy"), evs, CAR, DECOY), "pose")


def test_bad_decoy_start_refuses_a_decoy_that_moved():
    evs = events("c_decoy")
    for e in evs:
        if e["src"] == "truth" and e["car"] == DECOY:
            e["vl"] = e["vr"] = 0.1
    refused(ck.decoy_start_problems(doc("c_decoy"), evs, CAR, DECOY), "camera_01 moved")


def test_bad_decoy_start_refuses_no_confirm_drive():
    evs = [e for e in events("c_decoy") if not (e["src"] == "guard" and e.get("mode") == "timed")]
    refused(ck.decoy_start_problems(doc("c_decoy"), evs, CAR, DECOY), "confirm drive")


def test_decoy_start_passes_the_pilot():
    passed(ck.decoy_start_problems(doc("c_decoy"), events("c_decoy"), CAR, DECOY))


def test_bad_decoy_beside_refuses_a_track_that_was_never_confirmed():
    refused(ck.decoy_beside_problems(events("c_beside_unconfirmed"), CAR, DECOY), "not ok before")


def test_bad_decoy_beside_refuses_an_unflagged_ambiguity():
    evs = events("c_beside")
    for e in track_events(evs):
        if e.get("ambiguous"):
            e.update(ambiguous=False, reason="unconfirmed")
    refused(ck.decoy_beside_problems(evs, CAR, DECOY), "ambiguous")


def test_bad_decoy_beside_refuses_ok_while_the_decoy_is_beside():
    evs = events("c_beside")
    t_in, t_out = [e["ts"] for e in evs if e["src"] == "set_pose"][:2]
    for e in track_events(evs):
        if t_in + 1.5 <= e["ts"] <= t_in + 2.0:
            e.update(ok=True, ambiguous=False, reason=None)
    refused(ck.decoy_beside_problems(evs, CAR, DECOY), "ok while")


def _decoy_arrival(evs):
    """the first decoy truth sample after its set_pose was sent that stands within DECOY_NEAR_M of the car"""
    car = ck.car_truth(evs, CAR)
    sent = [e for e in evs if e["src"] == "set_pose"][0]
    return next(d["ts"] for d in ck.car_truth(evs, DECOY) if d["ts"] >= sent.get("sent_ts", sent["ts"] - 1.0)
                and math.dist((d["x"], d["y"]), ck.truth_at(car, d["ts"])[:2]) <= ck.DECOY_NEAR_M)


def test_bad_decoy_beside_refuses_an_ambiguity_flagged_late():
    """the tracker stays ok for 1 s after the decoy truly arrived, then flags it: the old window (from the first
    ambiguous state) let that pass"""
    evs = events("c_beside")
    t_in = _decoy_arrival(evs)
    for e in track_events(evs):
        if t_in <= e["ts"] <= t_in + 1.0:
            e.update(ok=True, ambiguous=False, reason=None)
    refused(ck.decoy_beside_problems(evs, CAR, DECOY), "ok while")


def _run1_shape(evs):
    """gated run 1, c2: an ambiguous scan cleared the confirmation at once (not ok 'unconfirmed' +0.39 s after the
    decoy arrived), but the next scan matched one cluster again, so the 5 Hz track state showed the ambiguous flag
    itself only at +0.59 s. The pilot's not-ok states in the first 0.55 s become that."""
    t_in = _decoy_arrival(evs)
    early = [e for e in track_events(evs) if t_in < e["ts"] <= t_in + 0.55 and e["ok"] is not True]
    assert early and early[0]["ts"] - t_in <= ck.DECOY_REACT_S
    for e in early:
        e.update(ambiguous=False, reason="unconfirmed")
    later = [e for e in track_events(evs) if e["ts"] > t_in + 0.55 and e.get("ambiguous")]
    assert later and later[0]["ts"] - t_in > ck.DECOY_REACT_S
    return t_in, early


def test_decoy_beside_reaction_is_the_track_going_not_ok_not_the_sampled_flag():
    evs = events("c_beside")
    _run1_shape(evs)
    passed(ck.decoy_beside_problems(evs, CAR, DECOY))


def test_bad_decoy_beside_refuses_a_track_that_went_not_ok_late():
    evs = events("c_beside")
    t_in, early = _run1_shape(evs)
    for e in early:
        e.update(ok=True, reason=None)
    refused(ck.decoy_beside_problems(evs, CAR, DECOY), "went not ok", "at most 0.5 s")


def test_bad_decoy_beside_refuses_a_not_ok_that_is_not_the_decoy():
    evs = events("c_beside")
    _, early = _run1_shape(evs)
    for e in early:
        e.update(reason="sigma")
    refused(ck.decoy_beside_problems(evs, CAR, DECOY), "'sigma'")


def test_decoy_beside_window_comes_from_the_decoy_truth_not_the_set_pose_return():
    """pilot 12: the set_pose event is stamped 0.19 s after the decoy's truth jumped beside the car"""
    evs = events("c_beside")
    set_ts = [e["ts"] for e in evs if e["src"] == "set_pose"][0]
    assert 0.1 < set_ts - _decoy_arrival(evs) < 0.3
    assert ck.decoy_window(evs, CAR, DECOY)[0] == _decoy_arrival(evs)


def test_bad_decoy_beside_refuses_a_wrong_pose():
    evs = events("c_beside")
    pose = [e for e in evs if e["src"] == "pose"][-1]
    pose["y"] += 0.30  # the decoy's position
    refused(ck.decoy_beside_problems(evs, CAR, DECOY), "from the gripper_01 truth")


def test_bad_decoy_beside_refuses_a_decoy_that_was_not_beside():
    evs = events("c_beside")
    for e in evs:
        if e["src"] == "truth" and e["car"] == DECOY:
            e["x"] += 2.0
    refused(ck.decoy_beside_problems(evs, CAR, DECOY), "beside")


def test_decoy_beside_passes_the_pilot():
    passed(ck.decoy_beside_problems(events("c_beside"), CAR, DECOY))


# ------------------------------------------------------------------------------------------- d. occlusion


def test_bad_occlusion_refuses_an_arrival():
    outcome = dict(doc("d_hide"), status="succeeded", error_code="")
    refused(ck.occlusion_problems(outcome, events("d_hide"), CAR), "LOCALIZATION_INVALID")


def test_bad_occlusion_refuses_a_pose_after_the_loss():
    evs = events("d_hide")
    lost = next(e for e in track_events(evs) if e.get("reason") == "lost")
    evs.append({"src": "pose", "ts": lost["ts"] + 1.0, "stamp": lost["ts"] + 0.9, "x": 2.6, "y": 2.4, "yaw": 0.0})
    refused(ck.occlusion_problems(doc("d_hide"), evs, CAR), "while the track was not ok")


def test_bad_occlusion_refuses_a_car_that_kept_driving():
    evs = events("d_hide")
    lost = next(e for e in track_events(evs) if e.get("reason") == "lost")
    for e in evs:
        if e["src"] == "truth" and lost["ts"] <= e["ts"] <= lost["ts"] + 1.5:
            e["vl"] = e["vr"] = 0.1
    refused(ck.occlusion_problems(doc("d_hide"), evs, CAR), "stopped")


def _updated_by_every_scan(evs):
    """every ok track state matched one cluster on its scan and is fresh: no coast anywhere"""
    oks = [e for e in track_events(evs) if e["ok"]]
    for e in oks:
        e.update(age_s=min(e.get("age_s") or 0.0, 0.1), candidates=1)
    return oks


def test_bad_occlusion_refuses_a_loss_without_a_coast():
    evs = events("d_hide")
    _updated_by_every_scan(evs)
    refused(ck.occlusion_problems(doc("d_hide"), evs, CAR), "coast")


def test_occlusion_coast_is_an_ok_state_without_a_cluster():
    """gated run 1, d: the one ok state of the coast was aged 0.179 s (no cluster on its scan, candidates 0); the
    next 5 Hz state was already not ok (sigma, aged 0.378 s), so no ok state reached COAST_MIN_S"""
    evs = events("d_hide")
    oks = _updated_by_every_scan(evs)
    oks[-1].update(candidates=0, age_s=0.179)
    passed(ck.occlusion_problems(doc("d_hide"), evs, CAR))
    assert any("coast: 1 ok state(s)" in line for line in ck.occlusion_lines(doc("d_hide"), evs, CAR))


def test_bad_occlusion_refuses_a_coast_long_before_the_loss():
    evs = events("d_hide")
    oks = _updated_by_every_scan(evs)
    loss_ts = next(e["ts"] for e in track_events(evs) if e["ts"] > oks[-1]["ts"])
    early = [e for e in oks if e["ts"] < loss_ts - ck.COAST_WINDOW_S]
    early[-1]["candidates"] = 0
    refused(ck.occlusion_problems(doc("d_hide"), evs, CAR), "coast")


def test_bad_occlusion_refuses_a_track_that_was_never_ok():
    evs = events("d_hide")
    for e in track_events(evs):
        e.update(ok=False, reason="unconfirmed")
    evs = [e for e in evs if e["src"] != "pose"]
    refused(ck.occlusion_problems(doc("d_hide"), evs, CAR), "never ok")


def test_occlusion_passes_the_pilot():
    passed(ck.occlusion_problems(doc("d_hide"), events("d_hide"), CAR))


# ------------------------------------------------------------------------------------------- e. lease


def lease(**change):
    files = {"nav": doc("e_nav"), "map": doc("e_map"), "scan": doc("e_scan"), "fleet": doc("e_fleet"),
             "watch": events("e")}
    files.update(change)
    return ck.lease_problems(files["nav"], files["map"], files["scan"], files["fleet"], files["watch"],
                             OBSERVER, CAR, ("dropoff_zone", "pickup_zone"))


def test_bad_lease_refuses_a_rejection_without_the_lease_code():
    refused(lease(nav=doc("e_nav_no_rejection")), "navigate_to", "observer_lease")


def test_bad_lease_refuses_the_fleet_report_without_a_lease():
    refused(lease(fleet=doc("e_fleet_pre")), "lidar_01 navigate_to", "ready")


def test_bad_lease_refuses_an_accepted_motion_skill():
    nav = dict(doc("e_nav"), status="succeeded", rejection=None)
    refused(lease(nav=nav), "navigate_to")


def test_bad_lease_refuses_a_failed_scan_route():
    scan = dict(doc("e_scan"), status="rejected")
    refused(lease(scan=scan), "scan_route")


def test_bad_lease_refuses_an_observer_that_moved():
    evs = events("e")
    for e in evs[len(evs) // 2:]:
        if e["src"] == "truth":
            e["vl"] = e["vr"] = 0.05
    refused(lease(watch=evs), "lidar_01 moved")


def test_bad_lease_refuses_a_missing_place():
    fleet = copy.deepcopy(doc("e_fleet"))
    fleet["robots"][CAR]["capabilities"]["places"] = ["dropoff_zone"]
    refused(lease(fleet=fleet), "pickup_zone")


def test_lease_passes_the_pilot():
    passed(lease())


# ------------------------------------------------------------------------------------------- f. navigate_to


PLACES = {"pickup_zone": {"x": 3.33, "y": 2.14, "yaw": 1.39}, "dropoff_zone": {"x": 0.60, "y": 0.56, "yaw": -0.11}}


def trial_set(tmp_path):
    """Six hand-made trials (not recorded): each with a small watch file of its own."""
    trials = []
    for n, loc in enumerate(["pickup_zone", "dropoff_zone"] * 3, 1):
        other = "dropoff_zone" if loc == "pickup_zone" else "pickup_zone"
        place, start = PLACES[loc], PLACES[other]
        end = {"x": place["x"] + 0.05, "y": place["y"] - 0.04, "yaw": place["yaw"] + 0.6}
        watch = tmp_path / f"f_{n}.jsonl"
        lines = [{"src": "track", "ts": 100.0, "ok": True},
                 {"src": "truth", "car": CAR, "ts": 100.0, "vl": 0.0, "vr": 0.0, **start},
                 {"src": "pose", "ts": 100.1, "stamp": 100.05, **start},
                 {"src": "truth", "car": CAR, "ts": 140.0, "vl": 0.0, "vr": 0.0, **end},
                 {"src": "pose", "ts": 139.9, "stamp": 139.9, **end}]
        watch.write_text("\n".join(json.dumps(x) for x in lines) + "\n", encoding="utf-8")
        trials.append({"location_id": loc, "watch": watch.name,
                       "outcome": {"label": "EMULATED (laptop emulator, not hardware)", "status": "succeeded",
                                   "params": {"location_id": loc, "route_id": "pickup_corridor"},
                                   "result": {"location_id": loc, "carried_object": None, "body_digest": "x"},
                                   "seconds": 30.0},
                       "place": dict(place), "teach_truth": {"x": place["x"] + 0.02, "y": place["y"], "yaw": 0.0},
                       "truth_before": dict(start), "truth": dict(end)})
    return trials


def navigate(trials, tmp_path):
    return ck.navigate_problems(trials, tmp_path, CAR, "pickup_corridor")


def test_bad_navigate_refuses_five_trials(tmp_path):
    refused(navigate(trial_set(tmp_path)[:5], tmp_path), "trials")


def test_bad_navigate_refuses_a_car_stopped_off_the_place(tmp_path):
    trials = trial_set(tmp_path)
    trials[3]["truth"]["x"] += 0.3
    refused(navigate(trials, tmp_path), "trial 4", "from the place")


def test_bad_navigate_refuses_a_failed_trial(tmp_path):
    trials = trial_set(tmp_path)
    trials[0]["outcome"].update(status="failed", error_code="LOCALIZATION_INVALID")
    refused(navigate(trials, tmp_path), "trial 1", "status")


def test_bad_navigate_refuses_a_trial_off_the_route(tmp_path):
    trials = trial_set(tmp_path)
    trials[2]["outcome"]["params"]["route_id"] = None
    refused(navigate(trials, tmp_path), "trial 3", "route")


def test_bad_navigate_refuses_a_pose_while_not_ok(tmp_path):
    trials = trial_set(tmp_path)
    watch = tmp_path / trials[1]["watch"]
    with watch.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"src": "track", "ts": 120.0, "ok": False}) + "\n")
        f.write(json.dumps({"src": "pose", "ts": 121.0, "stamp": 121.0, "x": 1.0, "y": 0.5, "yaw": 0.0}) + "\n")
    refused(navigate(trials, tmp_path), "trial 2", "while the track was not ok")


def test_bad_navigate_refuses_a_car_that_did_not_drive(tmp_path):
    trials = trial_set(tmp_path)
    trials[4]["truth_before"] = dict(trials[4]["place"])
    refused(navigate(trials, tmp_path), "trial 5", "drive")


def test_bad_navigate_refuses_a_hardware_label(tmp_path):
    trials = trial_set(tmp_path)
    trials[5]["outcome"]["label"] = "HARDWARE"
    refused(navigate(trials, tmp_path), "trial 6", "EMULATED")


def test_navigate_passes_hand_made_trials_and_does_not_judge_the_heading(tmp_path):
    # the tracked body arrives without a heading (RPP without rotate-to-heading; arrival_yaw_rad pi): 0.6 rad off
    passed(navigate(trial_set(tmp_path), tmp_path))


def test_bad_cancel_refuses_a_car_still_moving():
    evs = events("f_cancel")
    sent = doc("f_cancel")["cancel"]["sent_ts"]
    for e in evs:
        if e["src"] == "truth" and sent <= e["ts"] <= sent + 2.0:
            e["vl"] = e["vr"] = 0.1
    refused(ck.cancel_problems(doc("f_cancel"), evs, CAR), "stopped")


def test_bad_cancel_refuses_another_car_moving_for_the_tracked_one():
    # another car's truth moving at the cancel must not stand in for the tracked car
    evs = events("f_cancel")
    sent = doc("f_cancel")["cancel"]["sent_ts"]
    for e in list(evs):
        if e["src"] == "truth" and e["ts"] <= sent:
            evs.append(dict(e, car=OBSERVER, vl=0.2, vr=0.2))
            e["vl"] = e["vr"] = 0.0
    refused(ck.cancel_problems(doc("f_cancel"), evs, CAR), "not moving")


def test_bad_cancel_refuses_a_skill_that_completed():
    refused(ck.cancel_problems(dict(doc("f_cancel"), status="succeeded"), events("f_cancel"), CAR), "canceled")


def test_cancel_passes_the_pilot():
    passed(ck.cancel_problems(doc("f_cancel"), events("f_cancel"), CAR))


# ------------------------------------------------------------------------------------------- g. Executive


def test_bad_exec_refuses_the_a9_export():
    refused(ck.exec_problems(doc("g_a9_export"), CAR), "navigate_to", "--agents")


def test_bad_exec_refuses_a_finding_naming_navigate_to():
    text = json.dumps(doc("g"))
    assert text.count("gripper_01: pick_object not in the fleet report") >= 1
    bad = json.loads(text.replace("gripper_01: pick_object not in the fleet report",
                                  "gripper_01: navigate_to not in the fleet report"))
    refused(ck.exec_problems(bad, CAR), "navigate_to")


def test_bad_exec_refuses_no_carrier_finding():
    bad = copy.deepcopy(doc("g"))
    for rev in bad["export"]["mission"]["revisions"]:
        rev["validation"]["preview_findings"] = []
    refused(ck.exec_problems(bad, CAR), "carrier")


def test_bad_exec_refuses_a_run_without_agents():
    bad = copy.deepcopy(doc("g"))
    bad["fleet"] = None
    refused(ck.exec_problems(bad, CAR), "--agents")


def test_bad_exec_refuses_a_non_emulated_label():
    bad = dict(doc("g"), label="HARDWARE")
    refused(ck.exec_problems(bad, CAR), "label")


def test_exec_passes_the_pilot():
    passed(ck.exec_problems(doc("g"), CAR))


# ------------------------------------------------------------------------------------------- CLI


def test_cli_exit_status(tmp_path, capsys):
    args = ["--car", CAR] + [str(FIX / f"{n}.jsonl") for n in DRIVES]
    assert ck.main(["accuracy"] + args) == 0
    assert "ACCURACY: PASS" in capsys.readouterr().out
    assert ck.main(["accuracy", "--car", CAR, str(FIX / "b_east.jsonl")]) == 1
    assert ck.main(["exec", "--robot", CAR, str(FIX / "g_a9_export.json")]) == 1
    assert ck.main(["exec", "--robot", CAR, str(tmp_path / "missing.json")]) == 1
    assert "cannot read" in capsys.readouterr().out
    with pytest.raises(SystemExit) as exc:
        ck.main(["nonsense"])
    assert exc.value.code == 2


def test_cli_passes_each_judge_on_the_pilot_and_prints_its_evidence(tmp_path, capsys):
    (tmp_path / "trials.json").write_text(json.dumps(trial_set(tmp_path)), encoding="utf-8")
    f = lambda name: str(FIX / name)  # noqa: E731
    runs = {
        "DECOY START": ["decoy-start", "--car", CAR, "--decoy", DECOY, f("c_decoy.json"), f("c_decoy.jsonl")],
        "DECOY BESIDE": ["decoy-beside", "--car", CAR, "--decoy", DECOY, f("c_beside.jsonl")],
        "OCCLUSION": ["occlusion", "--car", CAR, f("d_hide.json"), f("d_hide.jsonl")],
        "LEASE": ["lease", "--observer", OBSERVER, "--tracked", CAR, "--place", "dropoff_zone", "--place",
                  "pickup_zone", f("e_nav.json"), f("e_map.json"), f("e_scan.json"), f("e_fleet.json"), f("e.jsonl")],
        "NAVIGATE": ["navigate", "--car", CAR, "--route", "pickup_corridor", str(tmp_path / "trials.json")],
        "CANCEL": ["cancel", "--car", CAR, f("f_cancel.json"), f("f_cancel.jsonl")],
        "EXEC": ["exec", "--robot", CAR, f("g.json")],
    }
    for name, argv in runs.items():
        assert ck.main(argv) == 0, name
        out = capsys.readouterr().out
        assert f"{name}: PASS" in out and out.count("\n") >= 3, out
    assert ck.main(runs["DECOY BESIDE"][:-1] + [f("c_beside_unconfirmed.jsonl")]) == 1
    assert "not ok before" in capsys.readouterr().out
