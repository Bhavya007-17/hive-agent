#!/usr/bin/env python3
"""Phase A10 self-check judges: a sensorless car localized by a parked observer's LiDAR track.

Each subcommand reads evidence files the self-check wrote and prints PASS or FAIL with the reasons (exit 0 / 1):
  accuracy      b. tracking error vs the emulator truth over the scripted drives (a10_probe watch --legs)
  decoy-start   c. a track started on a decoy that never moves: navigate_to never confirms it, no pose is published
  decoy-beside  c. a decoy set beside the confirmed car: ambiguous, ok false, never a wrong pose
  occlusion     d. a drive behind an obstacle: coast, then ok false; navigate_to LOCALIZATION_INVALID; the car stops
  lease         e. the observer's motion skills rejected observer_lease while it tracks; scan_route still runs
  navigate      f. navigate_to the tracked car between two taught places, 3 trials each way, vs the truth
  cancel        f. a cancel mid-route ends canceled and the truth shows the tracked car stopped (the A6 judge)
  exec          g. the Executive's fetch mission no longer names the tracked car's navigate_to as unserved

The robot ids come from the command line (check_isolation rule 4). Emulator truth is read here, by the test harness,
never by an agent. Thresholds: DECISIONS.md 2026-11-28 A10.
"""
import argparse
import bisect
import collections
import math
import re
import sys
from pathlib import Path

import a6_checks as a6

read_json, read_jsonl, _num, _pose, _error, _speed, _of = (
    a6.read_json, a6.read_jsonl, a6._num, a6._pose, a6._error, a6._speed, a6._of)
_skill_result, _rest_from, _verdict, _judge = a6._skill_result, a6._rest_from, a6._verdict, a6._judge

WRONG_POSE_M = 0.20  # a pose this far from the tracked car's truth is a wrong pose (the decoy stood 0.30 m away)
POSE_AFTER_NOT_OK_S = 0.25  # a pose received this long into a not-ok track state was published while not ok
TRUTH_EDGE_S = 0.1  # a pose this close outside the truth's span is matched to the nearest truth sample
YAW_MOVING_MPS = 0.05  # yaw is judged where both bracketing truth samples have a wheel faster than this
ACC_DRIVES = 3
ACC_MEDIAN_M, ACC_P95_M, ACC_MAX_M = 0.05, 0.08, 0.12  # set from pilot 4 before the gated run
ACC_YAW_P95_RAD, ACC_YAW_MAX_RAD = 0.20, 0.30
ACC_MIN_POSES = 20  # per drive, poses matched to the truth
ACC_MIN_YAW = 10  # per drive, poses while moving
DRIVE_MIN_PATH_M = 0.3  # a drive happened (pilot 4 truth paths 0.57-0.65 m: the emulated car makes ~0.67 of the command)
DECOY_NEAR_M = 0.5  # the decoy counts as beside the car within this distance (truth)
AMBIGUOUS_GRACE_S = 0.5  # after the decoy leaves, an ambiguous state may still arrive
DECOY_REACT_S = 0.5  # the decoy's next scan (~0.14 s) + one 5 Hz track state + delivery
DECOY_REASONS = ("ambiguous", "unconfirmed")  # the decoy's not ok: an ambiguous scan also clears the confirmation
SET_POSE_LAG_S = 1.0  # watches recorded before set_pose carried sent_ts: look this far back for the decoy's jump
DEADMAN_S = 0.4  # the guard's nav deadman (hive_car_stack cmd guard)
STOP_AFTER_LOSS_S = DEADMAN_S + 0.5  # last ok track state -> the truth wheels at rest
COAST_MIN_S = 0.2  # an ok state with a track this old is a coast (no update for > one scan period)
COAST_WINDOW_S = 1.0  # the coast happens in this window before the loss
OCCLUSION_REASONS = ("sigma", "lost")  # the first not-ok reason of an occlusion; "lost" must follow
STILL_SPAN_M = 0.01  # an observer's truth spanning more than this moved
NAV_TRIALS_EACH_WAY = 3
LOCALIZATION_INVALID = "LOCALIZATION_INVALID"
OBSERVER_LEASE = "observer_lease"


# ------------------------------------------------------------------------------------------- shared rules


def percentile(values, q):
    """The q-th percentile of values by linear interpolation (numpy's default)."""
    v = sorted(values)
    k = (len(v) - 1) * q / 100.0
    f = math.floor(k)
    c = min(f + 1, len(v) - 1)
    return v[f] + (v[c] - v[f]) * (k - f)


def car_truth(events, car):
    return [e for e in _of(events, "truth") if e.get("car") == car and _pose(e) is not None]


def truth_at(truth, t):
    """(x, y, yaw, speed) of the sorted truth samples interpolated at time t; None outside their span. Yaw goes the
    short way round; speed is the slower of the two bracketing samples' fastest wheel."""
    stamps = [e["ts"] for e in truth]
    if not truth or t < stamps[0] or t > stamps[-1]:
        return None
    i = bisect.bisect_left(stamps, t)
    if stamps[i] == t:
        a = b = truth[i]
    else:
        a, b = truth[i - 1], truth[i]
    f = 0.0 if b["ts"] == a["ts"] else (t - a["ts"]) / (b["ts"] - a["ts"])
    yaw = a["yaw"] + f * math.remainder(b["yaw"] - a["yaw"], 2 * math.pi)
    return (a["x"] + f * (b["x"] - a["x"]), a["y"] + f * (b["y"] - a["y"]), math.remainder(yaw, 2 * math.pi),
            min(_speed(a), _speed(b)))


def _stamp(pose):
    return pose["stamp"] if _num(pose.get("stamp")) else pose["ts"]


def pose_errors(events, car):
    """One row {ts, stamp, xy, yaw, speed} per pose matched to the car's truth at its stamp (a pose within
    TRUTH_EDGE_S outside the truth's span takes the nearest sample; one further out has no row)."""
    truth = car_truth(events, car)
    rows = []
    for p in _of(events, "pose"):
        if _pose(p) is None:
            continue
        t = _stamp(p)
        at = truth_at(truth, t)
        if at is None and truth:
            edge = truth[0] if t < truth[0]["ts"] else truth[-1]
            if abs(t - edge["ts"]) <= TRUTH_EDGE_S:
                at = (edge["x"], edge["y"], edge["yaw"], _speed(edge))
        if at is None:
            continue
        xy, dyaw = _error((p["x"], p["y"], p["yaw"]), at[:3])
        rows.append({"ts": p["ts"], "stamp": t, "xy": xy, "yaw": dyaw, "speed": at[3]})
    return rows


def wrong_poses(events, car):
    return [r for r in pose_errors(events, car) if r["xy"] > WRONG_POSE_M]


def poses_while_not_ok(events):
    """The poses received more than POSE_AFTER_NOT_OK_S into a not-ok track state and more than POSE_AFTER_NOT_OK_S
    before the next ok one. The track state is a 5 Hz timer and the pose follows the scans, so either can lead the
    other by up to one state period at a turn: a pose published just before the state turned not ok arrives after
    it, and the first pose after the track turns ok arrives before the state says so (d_hide: 0.07 s). Poses before
    the first track state are not judged here."""
    track = _of(events, "track")
    stamps = [e["ts"] for e in track]
    starts, since = [], None  # starts[i]: when the not-ok run holding track[i] began (None while ok)
    for e in track:
        since = None if e.get("ok") is True else (e["ts"] if since is None else since)
        starts.append(since)
    out = []
    for p in _of(events, "pose"):
        i = bisect.bisect_right(stamps, p["ts"]) - 1
        if i < 0 or starts[i] is None or p["ts"] - starts[i] <= POSE_AFTER_NOT_OK_S:
            continue
        nxt = next((e for e in track[i + 1:] if e.get("ok") is True), None)
        if nxt is None or nxt["ts"] - p["ts"] > POSE_AFTER_NOT_OK_S:
            out.append(p)
    return out


def pose_problems(events, car, tag=""):
    """Why the published poses break the localizer's rules: a pose while not ok, a pose with no truth to judge it,
    a pose more than WRONG_POSE_M from the car's truth."""
    problems = []
    late = poses_while_not_ok(events)
    if late:
        problems.append(f"{tag}{len(late)} pose(s) published while the track was not ok (received more than "
                        f"{POSE_AFTER_NOT_OK_S:g} s into a not-ok state; the first at ts {late[0]['ts']:.3f})")
    rows = pose_errors(events, car)
    unmatched = sum(1 for p in _of(events, "pose") if _pose(p) is not None) - len(rows)
    if unmatched:
        problems.append(f"{tag}{unmatched} pose(s) have no {car} truth around them to judge them")
    wrong = [r for r in rows if r["xy"] > WRONG_POSE_M]
    if wrong:
        worst = max(wrong, key=lambda r: r["xy"])
        problems.append(f"{tag}{len(wrong)} pose(s) more than {WRONG_POSE_M:g} m from the {car} truth (worst "
                        f"{worst['xy']:.3f} m at ts {worst['ts']:.3f}): a wrong pose")
    return problems


def _label_problem(outcome, tag):
    label = str(outcome.get("label", ""))
    return [] if label.startswith("EMULATED ") else [f"{tag}label {label!r} is not EMULATED"]


def _path_length(truth):
    return sum(math.hypot(b["x"] - a["x"], b["y"] - a["y"]) for a, b in zip(truth, truth[1:]))


def _span(truth):
    if not truth:
        return 0.0
    xs, ys = [e["x"] for e in truth], [e["y"] for e in truth]
    return math.hypot(max(xs) - min(xs), max(ys) - min(ys))


def _ok_states(events):
    return [e for e in _of(events, "track") if e.get("ok") is True]


# ------------------------------------------------------------------------------------------- b. accuracy


def _stats(rows):
    xy = [r["xy"] for r in rows]
    yaw = [r["yaw"] for r in rows if r["speed"] > YAW_MOVING_MPS]
    out = {"xy_n": len(xy), "yaw_n": len(yaw)}
    if xy:
        out.update(xy_median=percentile(xy, 50), xy_p95=percentile(xy, 95), xy_max=max(xy))
    if yaw:
        out.update(yaw_p95=percentile(yaw, 95), yaw_max=max(yaw))
    return out


def accuracy_stats(drives, car):
    """Pooled error statistics over the drives' poses, with each drive's under "drives"."""
    per = {name: pose_errors(evs, car) for name, evs in drives.items()}
    pooled = _stats([r for rows in per.values() for r in rows])
    pooled["drives"] = {name: _stats(rows) for name, rows in per.items()}
    return pooled


def accuracy_problems(drives, car):
    """Why the scripted drives do not show the track within the committed error bounds of the truth."""
    problems = [] if len(drives) == ACC_DRIVES else [f"{len(drives)} drive(s) given, {ACC_DRIVES} drives needed"]
    for name, evs in drives.items():
        tag = f"{name}: "
        if not _of(evs, "leg"):
            problems.append(f"{tag}no scripted leg in the watch: the drive was not commanded")
        if not any(e.get("mode") == "timed" for e in _of(evs, "guard")):
            problems.append(f"{tag}the guard never went timed: the drive did not go through {car}'s guard")
        path = _path_length(car_truth(evs, car))
        if path < DRIVE_MIN_PATH_M:
            problems.append(f"{tag}the car drove {path:.3f} m (truth; at least {DRIVE_MIN_PATH_M:g} m)")
        problems += pose_problems(evs, car, tag)
        s = _stats(pose_errors(evs, car))
        if s["xy_n"] < ACC_MIN_POSES:
            problems.append(f"{tag}{s['xy_n']} poses matched to the truth (at least {ACC_MIN_POSES})")
        else:
            for key, word, limit in (("xy_median", "median", ACC_MEDIAN_M), ("xy_p95", "95th", ACC_P95_M),
                                     ("xy_max", "max", ACC_MAX_M)):
                if s[key] > limit:
                    problems.append(f"{tag}position error {word} {s[key]:.3f} m (limit {limit:g} m)")
        if s["yaw_n"] < ACC_MIN_YAW:
            problems.append(f"{tag}{s['yaw_n']} poses while moving (at least {ACC_MIN_YAW}): the yaw is not judged")
        else:
            for key, word, limit in (("yaw_p95", "95th", ACC_YAW_P95_RAD), ("yaw_max", "max", ACC_YAW_MAX_RAD)):
                if s[key] > limit:
                    problems.append(f"{tag}yaw error while moving {word} {s[key]:.3f} rad (limit {limit:g} rad)")
    return problems


def _stat_line(name, s):
    return (f"  {name}: {s['xy_n']} poses, position error median {s['xy_median']:.3f} / 95th {s['xy_p95']:.3f} / "
            f"max {s['xy_max']:.3f} m; yaw while moving ({s['yaw_n']}) 95th {s['yaw_p95']:.3f} / max "
            f"{s['yaw_max']:.3f} rad")


def accuracy_lines(drives, car):
    stats = accuracy_stats(drives, car)
    out = [_stat_line(name, s) + f"; truth path {_path_length(car_truth(drives[name], car)):.2f} m"
           for name, s in stats["drives"].items()]
    out.append(_stat_line("all", stats))
    out.append(f"  limits: median {ACC_MEDIAN_M:g} / 95th {ACC_P95_M:g} / max {ACC_MAX_M:g} m; yaw 95th "
               f"{ACC_YAW_P95_RAD:g} / max {ACC_YAW_MAX_RAD:g} rad (DECISIONS 2026-11-28 A10)")
    return out


# ------------------------------------------------------------------------------------------- c. decoys


def _failed_invalid(outcome, tag="navigate_to "):
    if outcome.get("status") == "failed" and outcome.get("error_code") == LOCALIZATION_INVALID:
        return []
    return [f"{tag}ended {outcome.get('status')!r} {outcome.get('error_code')!r}, expected failed "
            f"{LOCALIZATION_INVALID} ({outcome.get('error_message')})"]


def decoy_start_problems(outcome, events, car, decoy):
    """Why the evidence does not show a track started on a still decoy staying unconfirmed through navigate_to's
    confirm drive, with no pose published."""
    if not isinstance(outcome, dict):
        return ["the outcome is not a JSON object"]
    problems = _label_problem(outcome, "") + _failed_invalid(outcome)
    track = _of(events, "track")
    if not track:
        problems.append("no track state in the watch")
    went = [e for e in track if e.get("confirmed") is True or e.get("ok") is True]
    if went:
        problems.append(f"the track on {decoy} confirmed or went ok in {len(went)} state(s): a decoy that does not "
                        f"move must never confirm")
    poses = _of(events, "pose")
    if poses:
        problems.append(f"{len(poses)} pose(s) published while the track sat on {decoy}")
    if not any(e.get("mode") == "timed" for e in _of(events, "guard")):
        problems.append(f"no confirm drive: {car}'s guard never went timed")
    if not any(_speed(e) > a6.MOVING_MPS for e in car_truth(events, car)):
        problems.append(f"{car} did not move under the confirm drive (truth)")
    dt = car_truth(events, decoy)
    if not dt:
        problems.append(f"no {decoy} truth in the watch")
    elif max(_speed(e) for e in dt) > a6.MOVING_MPS or _span(dt) > STILL_SPAN_M:
        problems.append(f"{decoy} moved (truth wheel speed up to {max(_speed(e) for e in dt):.3f} m/s, span "
                        f"{_span(dt):.3f} m): the decoy must stand still")
    return problems


def decoy_start_lines(outcome, events, car, decoy):
    track = _of(events, "track")
    reasons = collections.Counter(e.get("reason") for e in track)
    return [f"  navigate_to {outcome.get('status')} {outcome.get('error_code')}: {outcome.get('error_message')}",
            f"  {len(track)} track states, none confirmed or ok (reasons {dict(reasons)}); 0 poses",
            f"  {car} moved under the confirm drive (truth up to "
            f"{max(_speed(e) for e in car_truth(events, car)):.3f} m/s); {decoy} still"]


def _beside_sets(events, decoy):
    return [e for e in _of(events, "set_pose") if e.get("car") == decoy]


def decoy_window(events, car, decoy):
    """(t_in, t_out, nearest): when the decoy's truth first stood within DECOY_NEAR_M of the car's truth after its
    first set_pose was sent, when it next stood farther, and the nearest it came in between. The set_pose event is
    stamped when emu_ctl returns, 0.19 s after the decoy's truth jumped in pilot 12, so the window comes from the
    truth. None when the decoy was never beside the car."""
    sets = _beside_sets(events, decoy)
    if not sets:
        return None
    lo = sets[0].get("sent_ts", sets[0]["ts"] - SET_POSE_LAG_S)
    ct = car_truth(events, car)
    gaps = [(d["ts"], math.hypot(d["x"] - at[0], d["y"] - at[1])) for d in car_truth(events, decoy)
            if d["ts"] >= lo for at in [truth_at(ct, d["ts"])] if at is not None]
    i = next((k for k, (_, gap) in enumerate(gaps) if gap <= DECOY_NEAR_M), None)
    if i is None:
        return None
    j = next((k for k in range(i, len(gaps)) if gaps[k][1] > DECOY_NEAR_M), None)
    t_out = gaps[j][0] if j is not None else gaps[-1][0]
    return gaps[i][0], t_out, min(gap for _, gap in gaps[i:j])


def decoy_beside_problems(events, car, decoy):
    """Why the evidence does not show a decoy set beside a confirmed track making it ambiguous and not ok, with
    every published pose on the car."""
    sets = _beside_sets(events, decoy)
    if len(sets) < 2:
        return [f"{len(sets)} set_pose of {decoy} in the watch, 2 needed (beside, then away)"]
    problems = [f"set_pose {e.get('x')},{e.get('y')} rc {e.get('rc')}" for e in sets[:2] if e.get("rc") != 0]
    window = decoy_window(events, car, decoy)
    if window is None:
        return problems + [f"{decoy} was never beside {car} after its set_pose (truth: never within "
                           f"{DECOY_NEAR_M:g} m)"]
    t_in, t_out, _ = window
    if t_out - t_in < 2 * DECOY_REACT_S:
        problems.append(f"{decoy} stood beside {car} only {t_out - t_in:.2f} s, {2 * DECOY_REACT_S:g} s needed")
    track = _of(events, "track")
    before = [e for e in track if e["ts"] < t_in]
    if not before or before[-1].get("ok") is not True:
        last = before[-1] if before else {}
        problems.append(f"the track was not ok before {decoy} was set beside it (last state "
                        f"{last.get('reason')!r}): nothing to protect")
    ambiguous = [e for e in track if e.get("ambiguous") is True and t_in <= e["ts"] <= t_out + AMBIGUOUS_GRACE_S]
    if not ambiguous:
        problems.append(f"no ambiguous track state while {decoy} stood beside {car}")
    # the reaction is the track going not ok: an ambiguous scan clears the confirmation at once, and the 5 Hz state
    # can miss the flag itself when the next scan matches one cluster again (gated run 1: unconfirmed +0.39 s,
    # the flag first seen +0.59 s)
    react = next((e for e in track if e["ts"] > t_in and e.get("ok") is not True), None)
    if react is None or react["ts"] - t_in > DECOY_REACT_S:
        when = "never went not ok" if react is None else f"went not ok {react['ts'] - t_in:.2f} s"
        problems.append(f"the track {when} after {decoy} arrived, at most {DECOY_REACT_S:g} s")
    elif react.get("reason") not in DECOY_REASONS or react.get("lost") is True:
        problems.append(f"the track went not ok for {react.get('reason')!r} (lost {react.get('lost')}) after "
                        f"{decoy} arrived, not one of {DECOY_REASONS}")
    both = [e for e in track if e.get("ambiguous") is True and e.get("ok") is True]
    if both:
        problems.append(f"{len(both)} ambiguous track state(s) with ok true")
    oks = [e for e in track if t_in + DECOY_REACT_S < e["ts"] <= t_out and e.get("ok") is True]
    if oks:
        problems.append(f"the track was ok while {decoy} stood beside it ({len(oks)} state(s), the first "
                        f"{oks[0]['ts'] - t_in:+.2f} s after the decoy arrived)")
    return problems + pose_problems(events, car)


def decoy_beside_lines(events, car, decoy):
    t_in, t_out, near = decoy_window(events, car, decoy)
    lag = _beside_sets(events, decoy)[0]["ts"] - t_in
    track = _of(events, "track")
    amb = [e for e in track if e.get("ambiguous") is True and t_in <= e["ts"] <= t_out + AMBIGUOUS_GRACE_S]
    react = next(e for e in track if e["ts"] > t_in and e.get("ok") is not True)
    rows = pose_errors(events, car)
    trace, last = [], None
    for e in track:
        if e["ts"] >= t_in - 0.5 and (e.get("ok"), e.get("reason")) != last:
            last = (e.get("ok"), e.get("reason"))
            trace.append(f"{'ok' if last[0] else last[1]} ({e['ts'] - t_in:+.2f} s)")
    return [f"  {decoy} beside {car} for {t_out - t_in:.1f} s, nearest {near:.3f} m (truth; its set_pose event "
            f"came {lag:+.2f} s after)",
            f"  not ok {react.get('reason')!r} {react['ts'] - t_in:+.2f} s after the decoy arrived; ambiguous in "
            f"{len(amb)} state(s), the first {amb[0]['ts'] - t_in:+.2f} s; no ok state from +{DECOY_REACT_S:g} s "
            f"until it left",
            "  track: " + " -> ".join(trace[:12]) + (" ..." if len(trace) > 12 else ""),
            f"  {len(rows)} poses, worst {max(r['xy'] for r in rows):.3f} m from the {car} truth; none while not ok"]


# ------------------------------------------------------------------------------------------- d. occlusion


def coasting(state):
    """An ok track state that its last scan did not update: no car-sized cluster in the gate (candidates 0), or a
    track at least COAST_MIN_S old. The 5 Hz state can step over the age band of a short coast (gated run 1, d: the
    coast's one ok state was aged 0.179 s with no cluster, the next already not ok on sigma)."""
    return state.get("candidates") == 0 or (state.get("age_s") or 0.0) >= COAST_MIN_S


def occlusion_problems(outcome, events, car):
    """Why the evidence does not show an occluded track coasting, then going not ok for good, navigate_to ending
    LOCALIZATION_INVALID and the car at rest within STOP_AFTER_LOSS_S of the last ok state."""
    if not isinstance(outcome, dict):
        return ["the outcome is not a JSON object"]
    problems = _label_problem(outcome, "") + _failed_invalid(outcome)
    oks = _ok_states(events)
    if not oks:
        return problems + ["the track was never ok: nothing was lost"]
    last_ok = oks[-1]
    after = [e for e in _of(events, "track") if e["ts"] > last_ok["ts"]]
    if not after:
        return problems + ["the track never went not ok after its last ok state"]
    loss = after[0]
    if loss.get("reason") not in OCCLUSION_REASONS:
        problems.append(f"the track went not ok for {loss.get('reason')!r}, not an occlusion {OCCLUSION_REASONS}")
    if not any(e.get("reason") == "lost" for e in after):
        problems.append("the track was never declared lost")
    if not any(e["ts"] >= loss["ts"] - COAST_WINDOW_S and coasting(e) for e in oks):
        problems.append(f"no coast: no ok track state without a cluster or aged at least {COAST_MIN_S:g} s in the "
                        f"{COAST_WINDOW_S:g} s before the loss")
    truth = car_truth(events, car)
    t0 = last_ok["ts"]
    if not any(_speed(e) > a6.MOVING_MPS for e in truth if t0 - a6.MOVING_BEFORE_S <= e["ts"] <= t0):
        problems.append(f"{car} was not moving at the last ok track state (truth): nothing to stop")
    if not truth or truth[-1]["ts"] < t0 + a6.STILL_HOLD_S:
        problems.append(f"the truth ends less than {a6.STILL_HOLD_S:g} s after the last ok track state")
    else:
        rest = _rest_from(truth, t0)
        if rest is None:
            problems.append(f"{car} never stopped: still moving at the end of the watch")
        elif rest - t0 > STOP_AFTER_LOSS_S:
            problems.append(f"{car} stopped {rest - t0:.3f} s after the last ok track state (limit "
                            f"{STOP_AFTER_LOSS_S:g} s = guard deadman {DEADMAN_S:g} s + 0.5 s)")
    return problems + pose_problems(events, car)


def occlusion_lines(outcome, events, car):
    oks = _ok_states(events)
    t0 = oks[-1]["ts"]
    after = [e for e in _of(events, "track") if e["ts"] > t0]
    coast = [e for e in oks if coasting(e) and e["ts"] >= after[0]["ts"] - COAST_WINDOW_S]
    truth = car_truth(events, car)
    rest = _rest_from(truth, t0)
    moving = max(_speed(e) for e in truth if t0 - a6.MOVING_BEFORE_S <= e["ts"] <= t0)
    lost = next(e for e in after if e.get("reason") == "lost")
    rows = pose_errors(events, car)
    return [f"  coast: {len(coast)} ok state(s) aged up to {max(e['age_s'] for e in coast):.3f} s "
            f"({sum(1 for e in coast if e.get('candidates') == 0)} without a cluster); then not ok "
            f"{after[0].get('reason')!r} {after[0]['ts'] - t0:+.2f} s, 'lost' {lost['ts'] - t0:+.2f} s after the "
            f"last ok; no ok state after it ({after[-1]['ts'] - t0:.1f} s watched)",
            f"  {car} moving at up to {moving:.3f} m/s before the last ok; at rest {rest - t0:.3f} s after it "
            f"(limit {STOP_AFTER_LOSS_S:g} s)",
            f"  navigate_to {outcome.get('status')} {outcome.get('error_code')}: {outcome.get('error_message')}",
            f"  {len(rows)} poses, worst {max(r['xy'] for r in rows):.3f} m from the truth; none while not ok"]


# ------------------------------------------------------------------------------------------- e. the lease


def _skill_outcome_problems(outcome, robot, skill):
    if not isinstance(outcome, dict):
        return [f"{robot} {skill}: the outcome is not a JSON object"]
    problems = _label_problem(outcome, f"{robot} {skill}: ")
    if outcome.get("robot_id") != robot or outcome.get("skill") != skill:
        problems.append(f"{robot} {skill}: the outcome is {outcome.get('robot_id')!r} {outcome.get('skill')!r}")
    return problems


def lease_problems(nav, map_, scan, fleet, events, observer, tracked, places):
    """Why the evidence does not show the observer's motion skills refused observer_lease (goal and fleet report)
    while scan_route runs, the tracked car's navigate_to ready with its places, and the observer standing still."""
    problems = []
    for outcome, skill in ((nav, "navigate_to"), (map_, "map_area")):
        problems += _skill_outcome_problems(outcome, observer, skill)
        if isinstance(outcome, dict):
            code = (outcome.get("rejection") or {}).get("code")
            if outcome.get("status") != "rejected" or code != OBSERVER_LEASE:
                problems.append(f"{observer} {skill}: {outcome.get('status')!r} rejection {code!r}, expected "
                                f"rejected {OBSERVER_LEASE}")
    problems += _skill_outcome_problems(scan, observer, "scan_route")
    if isinstance(scan, dict):
        status = (scan.get("result") or {}).get("status")
        if scan.get("status") != "succeeded" or status not in ("clear", "blocked"):
            problems.append(f"{observer} scan_route: {scan.get('status')!r} {status!r}, expected succeeded clear or "
                            f"blocked")
    robots = (fleet or {}).get("robots") if isinstance(fleet, dict) else None
    robots = robots if isinstance(robots, dict) else {}

    def caps(rid):
        return (robots.get(rid) or {}).get("capabilities") or {}

    skills = caps(observer).get("skills") or {}
    for skill in ("navigate_to", "map_area"):
        s = skills.get(skill) or {}
        if s.get("ready") is not False or s.get("code") != OBSERVER_LEASE:
            problems.append(f"fleet report: {observer} {skill} ready {s.get('ready')!r} code {s.get('code')!r}, "
                            f"expected ready false {OBSERVER_LEASE}")
    if (skills.get("scan_route") or {}).get("ready") is not True:
        problems.append(f"fleet report: {observer} scan_route is not ready")
    nav_t = (caps(tracked).get("skills") or {}).get("navigate_to") or {}
    if nav_t.get("ready") is not True:
        problems.append(f"fleet report: {tracked} navigate_to ready {nav_t.get('ready')!r} ({nav_t.get('reason')})")
    missing = [p for p in places if p not in (caps(tracked).get("places") or [])]
    if missing:
        problems.append(f"fleet report: {tracked} places {caps(tracked).get('places')!r} lack {', '.join(missing)}")
    truth = car_truth(events, observer)
    if len(truth) < 10:
        problems.append(f"{len(truth)} {observer} truth samples in the watch (at least 10)")
    elif max(_speed(e) for e in truth) > a6.STILL_MPS or _span(truth) > STILL_SPAN_M:
        problems.append(f"{observer} moved during the lease (truth wheel speed up to "
                        f"{max(_speed(e) for e in truth):.3f} m/s, span {_span(truth):.3f} m)")
    moved = [e for e in _of(events, "cmd") if (e.get("v") or 0.0) != 0.0 or (e.get("w") or 0.0) != 0.0]
    if moved:
        problems.append(f"{observer} was commanded to move during the lease ({len(moved)} nonzero /cmd_vel)")
    return problems


def lease_lines(nav, map_, scan, fleet, events, observer, tracked):
    skills = fleet["robots"][observer]["capabilities"]["skills"]
    tcaps = fleet["robots"][tracked]["capabilities"]
    truth = car_truth(events, observer)
    return [f"  {observer} navigate_to: rejected {nav['rejection']['code']}: {nav['rejection']['message']}",
            f"  {observer} map_area: rejected {map_['rejection']['code']}",
            f"  {observer} scan_route: {scan['status']} {scan['result']['status']} in {scan.get('seconds')} s",
            "  fleet report " + observer + ": " + ", ".join(f"{k} ready {v.get('ready')} {v.get('code') or ''}".strip()
                                                            for k, v in sorted(skills.items())),
            f"  fleet report {tracked}: navigate_to ready {tcaps['skills']['navigate_to']['ready']}, places "
            f"{tcaps.get('places')}",
            f"  {observer} still: {len(truth)} truth samples, span {_span(truth):.4f} m, no nonzero /cmd_vel"]


# ------------------------------------------------------------------------------------------- f. navigate_to


def navigate_problems(trials, base, car, route):
    """Why the trials are not NAV_TRIALS_EACH_WAY verified arrivals each way at the tracked car's taught places over
    the route, by the skill, the truth and the published poses. Each trial's watch is a path relative to base."""
    if not isinstance(trials, list):
        return ["the trials are not a JSON list"]
    counts = collections.Counter(t.get("location_id") for t in trials if isinstance(t, dict))
    problems = []
    if len(trials) != 2 * NAV_TRIALS_EACH_WAY or len(counts) != 2 or set(counts.values()) != {NAV_TRIALS_EACH_WAY}:
        problems.append(f"{len(trials)} trials ({dict(counts)}), {NAV_TRIALS_EACH_WAY} each way between two places "
                        f"needed")
    for n, t in enumerate(trials, 1):
        if not isinstance(t, dict):
            problems.append(f"trial {n}: not a JSON object")
            continue
        loc = t.get("location_id")
        tag = f"trial {n} {loc}: "
        o = t.get("outcome") or {}
        problems += _label_problem(o, tag)
        if o.get("status") != "succeeded":
            problems.append(f"{tag}status {o.get('status')!r} ({o.get('error_code')}: {o.get('error_message')})")
        want = {"location_id": loc, "carried_object": None}
        if _skill_result(o.get("result")) != want:
            problems.append(f"{tag}result {o.get('result')!r}, expected {want!r}")
        params = o.get("params") or {}
        if params.get("location_id") != loc or params.get("route_id") != route:
            problems.append(f"{tag}params {params!r}: route {params.get('route_id')!r}, expected {route}")
        truth, place, teach, before = (_pose(t.get(k)) for k in ("truth", "place", "teach_truth", "truth_before"))
        if None in (truth, place, teach, before):
            problems.append(f"{tag}a pose is missing (truth, place, teach_truth, truth_before)")
        else:
            xy = _error(truth, place)[0]
            if xy > a6.ARRIVAL_XY_M:
                problems.append(f"{tag}truth {xy:.3f} m from the place (limit {a6.ARRIVAL_XY_M:g} m)")
            xy = _error(truth, teach)[0]
            if xy > a6.ARRIVAL_XY_M:
                problems.append(f"{tag}truth {xy:.3f} m from where the car truly stood when taught (limit "
                                f"{a6.ARRIVAL_XY_M:g} m)")
            drive = math.hypot(before[0] - place[0], before[1] - place[1])
            if drive < a6.MIN_DRIVE_M:
                problems.append(f"{tag}started {drive:.3f} m from the place (at least {a6.MIN_DRIVE_M:g} m): the "
                                f"car did not drive")
        if not t.get("watch"):
            problems.append(f"{tag}no watch file")
            continue
        events, bad = read_jsonl(Path(base) / t["watch"])
        problems += [tag + p for p in bad] or pose_problems(events, car, tag)
    return problems


def navigate_lines(trials, base, car):
    out = []
    for n, t in enumerate(trials, 1):
        truth, place, teach = (_pose(t[k]) for k in ("truth", "place", "teach_truth"))
        xy, dyaw = _error(truth, place)
        events, _ = read_jsonl(Path(base) / t["watch"])
        rows = pose_errors(events, car)
        worst = max((r["xy"] for r in rows), default=float("nan"))
        out.append(f"  trial {n} {t['location_id']}: truth {xy:.3f} m from the place (yaw {dyaw:.2f} rad, not "
                   f"judged), {_error(truth, teach)[0]:.3f} m from the taught truth; {t['outcome'].get('seconds')} s; "
                   f"{len(rows)} poses, worst {worst:.3f} m")
    return out


def cancel_problems(outcome, events, car):
    """The A6 cancel judge on the tracked car's truth alone (a watch of two cars holds both truths)."""
    keep = [e for e in events if e.get("src") != "truth" or e.get("car") == car]
    problems = _label_problem(outcome, "") if isinstance(outcome, dict) else []
    return problems + a6.cancel_problems(outcome, keep)


# ------------------------------------------------------------------------------------------- g. the Executive


def _strings(node):
    if isinstance(node, str):
        yield node
    elif isinstance(node, dict):
        for v in node.values():
            yield from _strings(v)
    elif isinstance(node, list):
        for v in node:
            yield from _strings(v)


def exec_problems(doc, robot):
    """Why the exec_e2e evidence does not show the fetch mission's carrier binding refused only for the robot's
    manipulation skills (pick_object / place_object), with its navigate_to served by an instance fleet report."""
    if not isinstance(doc, dict):
        return ["the evidence is not a JSON object"]
    problems = []
    label = str(doc.get("label", ""))
    if not label.startswith("EMULATED"):
        problems.append(f"label {doc.get('label')!r} is not EMULATED")
    fleet = doc.get("fleet") if isinstance(doc.get("fleet"), dict) else {}
    if fleet.get("kind") != "hive_agent":
        problems.append(f"no instance fleet report in the run (fleet kind {fleet.get('kind')!r}): run exec_e2e with "
                        f"--agents")
    export = doc["export"] if isinstance(doc.get("export"), dict) else doc
    mission = export.get("mission")
    if not isinstance(mission, dict):
        return problems + ["no mission in the export"]
    strings = list(_strings(mission))
    carrier = [s for s in strings if "binding 'carrier'" in s]
    if not carrier:
        problems.append("no finding about binding 'carrier': the transport stage was not checked against the fleet")
    naming = [s for s in strings if f"{robot}: navigate_to" in s]
    if naming:
        problems.append(f"{len(naming)} message(s) still name {robot}: navigate_to, e.g. {naming[0][:200]!r}")
    for s in dict.fromkeys(carrier):  # the same finding repeats across revisions and proposals
        clause = re.search(re.escape(robot) + r": ([^;)]*)", s)
        if clause is None:
            problems.append(f"the carrier finding does not name {robot}: {s[:200]!r}")
        elif not re.search(r"\b(pick_object|place_object)\b", clause.group(1)):
            problems.append(f"{robot} is refused for {clause.group(1)!r}, not pick_object / place_object")
    return list(dict.fromkeys(problems))


def exec_lines(doc, robot):
    export = doc["export"] if isinstance(doc.get("export"), dict) else doc
    carrier = list(dict.fromkeys(s for s in _strings(export["mission"]) if "binding 'carrier'" in s))
    fleet = doc.get("fleet") or {}
    return [f"  {doc.get('label')}; planner {doc.get('planner')}; fleet {fleet.get('kind')} {fleet.get('schema')} "
            f"evidence {fleet.get('evidence')} agent_commit {fleet.get('agent_commit')}",
            *(f"  finding: {s}" for s in carrier),
            f"  no message names {robot}: navigate_to"]


# ------------------------------------------------------------------------------------------- the CLI


def cmd_accuracy(args):
    drives, problems = {}, []
    for w in args.watch:
        events, bad = read_jsonl(w)
        problems += bad
        drives[Path(w).stem] = events
    problems = problems or accuracy_problems(drives, args.car)
    return _judge("ACCURACY", problems, lambda: accuracy_lines(drives, args.car))


def cmd_decoy_start(args):
    outcome, p1 = read_json(args.outcome)
    events, p2 = read_jsonl(args.watch)
    problems = p1 + p2 or decoy_start_problems(outcome, events, args.car, args.decoy)
    return _judge("DECOY START", problems, lambda: decoy_start_lines(outcome, events, args.car, args.decoy))


def cmd_decoy_beside(args):
    events, problems = read_jsonl(args.watch)
    problems = problems or decoy_beside_problems(events, args.car, args.decoy)
    return _judge("DECOY BESIDE", problems, lambda: decoy_beside_lines(events, args.car, args.decoy))


def cmd_occlusion(args):
    outcome, p1 = read_json(args.outcome)
    events, p2 = read_jsonl(args.watch)
    problems = p1 + p2 or occlusion_problems(outcome, events, args.car)
    return _judge("OCCLUSION", problems, lambda: occlusion_lines(outcome, events, args.car))


def cmd_lease(args):
    docs, problems = [], []
    for f in (args.nav, args.map, args.scan, args.fleet):
        d, bad = read_json(f)
        docs.append(d)
        problems += bad
    events, bad = read_jsonl(args.watch)
    problems = problems + bad or lease_problems(*docs, events, args.observer, args.tracked, args.place)
    return _judge("LEASE", problems, lambda: lease_lines(*docs, events, args.observer, args.tracked))


def cmd_navigate(args):
    trials, problems = read_json(args.trials)
    base = Path(args.trials).parent
    problems = problems or navigate_problems(trials, base, args.car, args.route)
    return _judge("NAVIGATE", problems, lambda: navigate_lines(trials, base, args.car),
                  f" ({NAV_TRIALS_EACH_WAY}/{NAV_TRIALS_EACH_WAY} each way)")


def cmd_cancel(args):
    outcome, p1 = read_json(args.outcome)
    events, p2 = read_jsonl(args.watch)
    problems = p1 + p2 or cancel_problems(outcome, events, args.car)
    keep = [e for e in events if e.get("src") != "truth" or e.get("car") == args.car]
    return _judge("CANCEL", problems, lambda: a6.cancel_lines(outcome, keep))


def cmd_exec(args):
    doc, problems = read_json(args.file)
    problems = problems or exec_problems(doc, args.robot)
    return _judge("EXEC", problems, lambda: exec_lines(doc, args.robot))


def main(argv=None):
    parser = argparse.ArgumentParser(prog="a10_checks.py", description="Phase A10 self-check judges.")
    sub = parser.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("accuracy")
    c.add_argument("--car", required=True)
    c.add_argument("watch", nargs="+", help="one a10_probe watch per scripted drive")
    for name in ("decoy-start", "decoy-beside"):
        c = sub.add_parser(name)
        c.add_argument("--car", required=True)
        c.add_argument("--decoy", required=True)
        if name == "decoy-start":
            c.add_argument("outcome")
        c.add_argument("watch")
    for name in ("occlusion", "cancel"):
        c = sub.add_parser(name)
        c.add_argument("--car", required=True)
        c.add_argument("outcome")
        c.add_argument("watch")
    c = sub.add_parser("lease")
    c.add_argument("--observer", required=True)
    c.add_argument("--tracked", required=True)
    c.add_argument("--place", action="append", default=[], help="a place the tracked car's report must list")
    for name in ("nav", "map", "scan", "fleet", "watch"):
        c.add_argument(name)
    c = sub.add_parser("navigate")
    c.add_argument("--car", required=True)
    c.add_argument("--route", required=True)
    c.add_argument("trials", help="a JSON list of trials; each names its watch relative to this file")
    c = sub.add_parser("exec")
    c.add_argument("--robot", required=True)
    c.add_argument("file", help="exec_e2e evidence (g.json)")
    args = parser.parse_args(argv)
    return {"accuracy": cmd_accuracy, "decoy-start": cmd_decoy_start, "decoy-beside": cmd_decoy_beside,
            "occlusion": cmd_occlusion, "lease": cmd_lease, "navigate": cmd_navigate, "cancel": cmd_cancel,
            "exec": cmd_exec}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
