#!/usr/bin/env python3
"""The judges of the Phase A6 laptop self-check (scripts/a6_selfcheck.sh). Each reads evidence files and prints
PASS or FAIL with the reasons; the self-check shows every judge refusing a deliberately bad case before a real one.

    a6_checks.py cancel-probe DIR     a scripts/a6_cancel_probe.sh output: the positive control canceled its goal;
                                      mission_cancel found the running mission; run_mission ended cancelled; the
                                      action server saw the cancel within CANCEL_REACH_S of mission_cancel and the
                                      probe's goal ended CANCELED (not SUCCEEDED)
    a6_checks.py tf FILE              a6_probe.py tf: map -> odom and odom -> base_footprint live (>= TF_MIN_HZ),
                                      the mount links static, one parent per frame, /odom >= ODOM_MIN_HZ, /map
                                      republished, the whole chain resolves
    a6_checks.py loop FILE            a6_probe.py loop: every leg's map pose within LOOP_POSE_M / LOOP_YAW_RAD of
                                      truth, also at the loop's end (loop closure); the car drove and came back; the
                                      map PNG exists at 0.05 m with walls in it
    a6_checks.py cmd-vel FILE         scripts/graph_probe.py of the car's domain: /cmd_vel has the guard as its only
                                      publisher and a reader; Nav2 publishes /hive/cmd_vel_nav, which the guard reads
    a6_checks.py navigate FILE        the navigate_to trials: 3/3 succeeded {location_id, carried_object null}, the
                                      truth after each within ARRIVAL_XY_M / ARRIVAL_YAW_RAD of the place and of
                                      where the car truly stood when the place was taught; the car drove each time
    a6_checks.py cancel OUTCOME WATCH skill_goal.py --cancel-after and a6_probe.py watch: canceled
                                      {effect_committed: false}; the car moved at the cancel and the truth wheel
                                      speeds are at rest within STOP_WITHIN_S; the guard left nav; Nav2's goal ended
                                      CANCELED
    a6_checks.py fence FENCE WATCH    a6_probe.py fence and watch: the control goal inside the limits reached Nav2;
                                      the goal outside was refused naming workspaceLimits and Nav2 never saw it
Every pose here is in the map frame = the arena frame (SLAM starts on the start mark); truth is emulator truth that
the test scripts read (never an agent input).
Exit status: 0 PASS, 1 FAIL, 2 usage.
"""
import argparse
import json
import math
import re
import sys
from pathlib import Path

CANCEL_REACH_S = 1.0  # mission_cancel -> the action server's cancel callback
TF_MIN_HZ = 5.0  # a live estimate (slam_toolbox publishes map -> odom at 50 Hz, icp_odometry at the scan rate)
TF_DYNAMIC = (("map", "odom"), ("odom", "base_footprint"))
TF_STATIC = (("base_footprint", "base_link"), ("base_link", "laser"))
ODOM_MIN_HZ = 5.0
MAP_MIN_MESSAGES = 2  # a latched /map alone is not a live SLAM
LOOP_LEGS = ("start", "fwd", "spin", "back", "spin2")
LOOP_POSE_M, LOOP_YAW_RAD = 0.10, 0.10  # SLAM vs truth at each stop of the loop
LOOP_MIN_REACH_M = 1.5  # the loop goes at least this far from its start
LOOP_RETURN_M = 0.5  # and ends at most this far from it
MAP_RESOLUTION_M = 0.05
MAP_MIN_OCCUPIED = 50
GUARD_NODE = "/hive_cmd_guard"
NAV_VELOCITY_TOPIC = "/hive/cmd_vel_nav"
ARRIVAL_XY_M, ARRIVAL_YAW_RAD = 0.20, 0.30  # the A6 arrival bound (= perception.navigate_to of the arena)
NAV_TRIALS = 3
MIN_DRIVE_M = 0.5  # each trial starts at least this far from its place
STOP_WITHIN_S = 1.0  # cancel sent -> the truth wheels at rest
MOVING_MPS = 0.02  # a truth wheel speed above this is motion
STILL_MPS = 0.005  # at or below this is rest
MOVING_BEFORE_S = 0.5  # the car must move within this long before the cancel
STILL_HOLD_S = 2.0  # the truth must go on at least this long after the cancel
NAV2_EXECUTING, NAV2_CANCELED = 2, 5  # action_msgs/GoalStatus
# keys the instance adds to a skill's result: every result names the body (core/outcome.py result_fields), and a
# cancel or an exception reports its estop + zero (with_safety_stop); the judges compare the rest, the skill's own
RESULT_ENVELOPE = ("body_digest", "safety_stop")
NAV2_SEEN_GRACE_S = 1.0  # a goal Nav2 accepts shows in its status within this long


def read_jsonl(path):
    """The JSON objects of a JSON-lines file; a missing file or a bad line is a problem, not an exception."""
    out, problems = [], []
    try:
        lines = Path(path).read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        return [], [f"{Path(path).name}: cannot read ({exc.strerror})"]
    for n, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            doc = json.loads(line)
        except ValueError:
            problems.append(f"{Path(path).name}:{n}: not JSON")
            continue
        if isinstance(doc, dict):
            out.append(doc)
    return out, problems


def _first(events, name):
    return next((e for e in events if e.get("event") == name), None)


def cancel_probe_problems(control, probe, stub):
    """Why the probe does not show mission_cancel aborting the in-flight goal (empty: it does)."""
    problems = []
    ctl = _first(control, "control")
    if not (ctl and ctl.get("ok") is True):
        problems.append(f"positive control: a plain client's cancel did not cancel the stub goal ({ctl!r})")
    ends = [e for e in stub if e.get("event") == "goal_end"]
    executing = [e for e in stub if e.get("event") == "goal_executing"]
    if len(executing) < 2:
        return problems + [f"the stub saw {len(executing)} goal(s), the control's and the probe's (2) are needed"]
    probe_goal = executing[1]["goal_id"]
    if not ends or ends[0].get("goal_id") != executing[0]["goal_id"] or ends[0].get("state") != "CANCELED":
        problems.append("positive control: the stub's first goal did not end CANCELED")
    answer = (_first(probe, "mission_cancel_answer") or {}).get("answer") or {}
    if answer.get("found") is not True:
        problems.append(f"mission_cancel did not find the running mission (found {answer.get('found')!r}): the server "
                        "ignored the caller's mission_id")
    result = _first(probe, "run_mission_result")
    if result is None:
        problems.append("no run_mission result")
    else:
        if result.get("status") != "cancelled":
            problems.append(f"run_mission ended {result.get('status')!r}, not cancelled")
        steps = {s.get("id"): s.get("status") for s in result.get("steps") or []}
        if steps.get("nav") != "cancelled":
            problems.append(f"the nav step ended {steps.get('nav')!r}, not cancelled")
    sent = _first(probe, "mission_cancel_sent")
    asked = [e for e in stub if e.get("event") == "cancel_requested" and e.get("goal_id") == probe_goal]
    if sent is None:
        problems.append("the probe never sent mission_cancel")
    elif not asked:
        problems.append("the action server never saw a cancel of the probe's goal: the Nav2 goal would run on")
    else:
        lag = asked[0]["ts"] - sent["ts"]
        if not 0 <= lag <= CANCEL_REACH_S:
            problems.append(f"the cancel reached the action server {lag:.3f} s after mission_cancel "
                            f"(limit {CANCEL_REACH_S} s)")
    end = next((e for e in ends if e.get("goal_id") == probe_goal), None)
    if end is None:
        problems.append("the probe's goal never ended")
    elif end.get("state") != "CANCELED":
        problems.append(f"the probe's goal ended {end.get('state')} after {end.get('after_s')} s, not CANCELED")
    return problems


def read_json(path):
    """(the JSON document, problems) of a file; a missing file or bad JSON is a problem, not an exception."""
    try:
        text = Path(path).read_text(encoding="utf-8")
    except OSError as exc:
        return None, [f"{Path(path).name}: cannot read ({exc.strerror})"]
    try:
        return json.loads(text), []
    except ValueError:
        return None, [f"{Path(path).name}: not JSON"]


def _num(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _skill_result(result):
    """A skill's own result: the result without the instance's RESULT_ENVELOPE keys (a non-mapping as it is)."""
    if not isinstance(result, dict):
        return result
    return {k: v for k, v in result.items() if k not in RESULT_ENVELOPE}


def _pose(doc):
    """(x, y, yaw) of a {x, y, yaw} mapping with finite numbers, else None."""
    if not isinstance(doc, dict):
        return None
    values = tuple(doc.get(k) for k in ("x", "y", "yaw"))
    return values if all(_num(v) for v in values) else None


def _error(a, b):
    """(xy distance, |yaw difference| wrapped to [0, pi]) of two (x, y, yaw)."""
    return math.hypot(a[0] - b[0], a[1] - b[1]), abs(math.remainder(a[2] - b[2], 2 * math.pi))


# ------------------------------------------------------------------------------------------- a. TF and rates


def tf_problems(doc):
    """Why the TF tree and the rates do not show a live map -> odom -> base_footprint -> base_link -> laser."""
    if not isinstance(doc, dict):
        return ["the TF evidence is not a JSON object"]
    problems = []
    links = {(k.get("parent"), k.get("child")): k for k in doc.get("links") or [] if isinstance(k, dict)}
    for parent, child in TF_DYNAMIC:
        link = links.get((parent, child))
        if link is None:
            problems.append(f"{parent} -> {child}: not seen")
        elif link.get("static"):
            problems.append(f"{parent} -> {child} is static: a live estimate is needed")
        elif (link.get("hz") or 0.0) < TF_MIN_HZ:
            problems.append(f"{parent} -> {child} at {link.get('hz') or 0.0:.1f} Hz (at least {TF_MIN_HZ:g} Hz)")
    for parent, child in TF_STATIC:
        link = links.get((parent, child))
        if link is None:
            problems.append(f"{parent} -> {child}: not seen")
        elif not link.get("static"):
            problems.append(f"{parent} -> {child} is dynamic: the mount is a static transform")
    parents = {}
    for parent, child in links:
        parents.setdefault(child, set()).add(parent)
    for child, names in sorted(parents.items()):
        if len(names) > 1:
            problems.append(f"{child} has {len(names)} parents ({', '.join(sorted(names))}): two TF publishers")
    topics = doc.get("topics") or {}
    odom_hz = (topics.get("/odom") or {}).get("hz") or 0.0
    if odom_hz < ODOM_MIN_HZ:
        problems.append(f"/odom at {odom_hz:.1f} Hz (at least {ODOM_MIN_HZ:g} Hz)")
    maps = (topics.get("/map") or {}).get("count") or 0
    if maps < MAP_MIN_MESSAGES:
        problems.append(f"/map: {maps} message{'' if maps == 1 else 's'} in {doc.get('seconds')} s (at least "
                        f"{MAP_MIN_MESSAGES}: a latched map alone is not a live SLAM)")
    chain = doc.get("chain") or {}
    if chain.get("ok") is not True:
        problems.append(f"{chain.get('from', 'map')} -> {chain.get('to', 'laser')} does not resolve: "
                        f"{chain.get('error') or 'no lookup'}")
    return problems


def tf_lines(doc):
    out = []
    for link in doc["links"]:
        rate = "static" if link.get("static") else f"{link.get('hz') or 0.0:.1f} Hz"
        out.append(f"  {link['parent']} -> {link['child']} {rate} ({link.get('count')} in {doc.get('seconds')} s)")
    for topic, rate in sorted((doc.get("topics") or {}).items()):
        out.append(f"  {topic} {rate.get('hz') or 0.0:.1f} Hz ({rate.get('count')} messages)")
    chain = doc["chain"]
    out.append(f"  {chain.get('from')} -> {chain.get('to')} resolves")
    return out


# ------------------------------------------------------------------------------------------- b. loop and map


def _png_problem(path):
    try:
        head = Path(str(path)).read_bytes()[:8]
    except OSError as exc:
        return f"map PNG {path}: cannot read ({exc.strerror})"
    return None if head == b"\x89PNG\r\n\x1a\n" else f"map PNG {path}: not a PNG"


def loop_problems(doc):
    """Why the loop does not show SLAM holding the truth pose through a drive and back, with a map of walls."""
    if not isinstance(doc, dict):
        return ["the loop evidence is not a JSON object"]
    problems = []
    samples = [s for s in doc.get("samples") or [] if isinstance(s, dict)]
    labels = tuple(str(s.get("label")) for s in samples)
    if labels != LOOP_LEGS:
        problems.append(f"legs {', '.join(labels) or 'none'}, expected {', '.join(LOOP_LEGS)}")
    pairs = []
    for s in samples:
        label, m, t = s.get("label"), _pose(s.get("map")), _pose(s.get("truth"))
        if m is None:
            problems.append(f"{label}: no map pose ({(s.get('map') or {}).get('error', 'missing')})")
        if t is None:
            problems.append(f"{label}: no truth")
        if m is None or t is None:
            continue
        pairs.append((m, t))
        xy, dyaw = _error(m, t)
        if xy > LOOP_POSE_M:
            problems.append(f"{label}: map pose {xy:.3f} m from truth (limit {LOOP_POSE_M:g} m)")
        if dyaw > LOOP_YAW_RAD:
            problems.append(f"{label}: map yaw {dyaw:.3f} rad from truth (limit {LOOP_YAW_RAD:g} rad)")
    if samples and len(pairs) == len(samples):
        xy, dyaw = _error(*pairs[-1])
        if xy > LOOP_POSE_M or dyaw > LOOP_YAW_RAD:
            problems.append(f"loop closure: map pose {xy:.3f} m / {dyaw:.3f} rad from truth at the loop's end "
                            f"(limit {LOOP_POSE_M:g} m / {LOOP_YAW_RAD:g} rad)")
        start = pairs[0][1]
        reach = max(math.hypot(t[0] - start[0], t[1] - start[1]) for _, t in pairs)
        if reach < LOOP_MIN_REACH_M:
            problems.append(f"the car did not drive: truth stayed within {reach:.3f} m of the start (at least "
                            f"{LOOP_MIN_REACH_M:g} m)")
        back = math.hypot(pairs[-1][1][0] - start[0], pairs[-1][1][1] - start[1])
        if back > LOOP_RETURN_M:
            problems.append(f"the loop ends {back:.3f} m from its start (at most {LOOP_RETURN_M:g} m): not a loop")
    grid = doc.get("map") or {}
    if grid.get("resolution") != MAP_RESOLUTION_M:
        problems.append(f"map resolution {grid.get('resolution')} m (expected {MAP_RESOLUTION_M:g})")
    if (grid.get("occupied") or 0) < MAP_MIN_OCCUPIED:
        problems.append(f"the map has {grid.get('occupied') or 0} occupied cells (at least {MAP_MIN_OCCUPIED}): no "
                        f"walls seen")
    png = _png_problem(grid.get("png"))
    if png:
        problems.append(png)
    return problems


def loop_lines(doc):
    out = []
    for s in doc["samples"]:
        m, t = _pose(s["map"]), _pose(s["truth"])
        xy, dyaw = _error(m, t)
        out.append(f"  {s['label']}: map ({m[0]:.3f}, {m[1]:.3f}, {m[2]:+.3f}) truth ({t[0]:.3f}, {t[1]:.3f}, "
                   f"{t[2]:+.3f}): {xy:.3f} m / {dyaw:.3f} rad")
    xy, dyaw = _error(_pose(doc["samples"][-1]["map"]), _pose(doc["samples"][-1]["truth"]))
    grid = doc["map"]
    out.append(f"  loop closure error {xy:.3f} m / {dyaw:.3f} rad (SLAM vs truth at the loop's end)")
    out.append(f"  map {grid['png']}: {grid.get('width')}x{grid.get('height')} at {grid['resolution']:g} m, "
               f"{grid['occupied']} occupied / {grid.get('free')} free / {grid.get('unknown')} unknown cells")
    return out


# ------------------------------------------------------------------------------------------- c. /cmd_vel

_ROW = re.compile(r"^(\S+) \[([^\]]*)\] pubs=(\d+) subs=(\d+) pub_nodes=(\S+) sub_nodes=(\S+)$")


def parse_graph(lines):
    """{topic: {"pubs": [nodes], "subs": [nodes]}} of scripts/graph_probe.py lines ('#' lines are skipped)."""
    out = {}
    for line in lines:
        m = _ROW.match(line.strip())
        if m:
            out[m.group(1)] = {"pubs": [] if m.group(5) == "-" else m.group(5).split(","),
                               "subs": [] if m.group(6) == "-" else m.group(6).split(",")}
    return out


def cmd_vel_problems(graph, guard=GUARD_NODE):
    """Why the graph does not show the guard as the one /cmd_vel writer, with Nav2 feeding it."""
    problems = []
    cmd = graph.get("/cmd_vel")
    if cmd is None:
        problems.append("/cmd_vel is not in the graph (is the car stack up?)")
    else:
        others = [p for p in cmd["pubs"] if p != guard]
        if others:
            problems.append(f"/cmd_vel is written by {', '.join(others)}, not the guard {guard} alone")
        if guard not in cmd["pubs"]:
            problems.append(f"the guard {guard} does not publish /cmd_vel")
        if not cmd["subs"]:
            problems.append("nothing reads /cmd_vel: no car on the other end")
    nav = graph.get(NAV_VELOCITY_TOPIC) or {"pubs": [], "subs": []}
    if not nav["pubs"]:
        problems.append(f"nobody publishes {NAV_VELOCITY_TOPIC}: Nav2's velocity does not reach the guard")
    if guard not in nav["subs"]:
        problems.append(f"the guard does not read {NAV_VELOCITY_TOPIC}")
    return problems


# ------------------------------------------------------------------------------------------- d. navigate_to


def navigate_problems(trials, count=NAV_TRIALS):
    """Why the trials are not count verified arrivals at taught places, by the skill and by the truth."""
    if not isinstance(trials, list):
        return ["the trials are not a JSON list"]
    problems = [] if len(trials) == count else [f"{len(trials)} trials, {count} needed"]
    for n, t in enumerate(trials, 1):
        loc = t.get("location_id")
        tag = f"trial {n} {loc}"
        o = t.get("outcome") or {}
        if not str(o.get("label", "")).startswith("EMULATED "):
            problems.append(f"{tag}: label {o.get('label')!r} is not EMULATED")
        if o.get("status") != "succeeded":
            problems.append(f"{tag}: status {o.get('status')!r} ({o.get('error_code')}: {o.get('error_message')})")
        want = {"location_id": loc, "carried_object": None}
        if _skill_result(o.get("result")) != want:
            problems.append(f"{tag}: result {o.get('result')!r}, expected {want!r}")
        truth, place, teach, before = (_pose(t.get(k)) for k in ("truth", "place", "teach_truth", "truth_before"))
        if None in (truth, place, teach, before):
            problems.append(f"{tag}: a pose is missing (truth, place, teach_truth, truth_before)")
            continue
        xy, dyaw = _error(truth, place)
        if xy > ARRIVAL_XY_M:
            problems.append(f"{tag}: truth {xy:.3f} m from the place (limit {ARRIVAL_XY_M:g} m)")
        if dyaw > ARRIVAL_YAW_RAD:
            problems.append(f"{tag}: truth yaw {dyaw:.3f} rad from the place's (limit {ARRIVAL_YAW_RAD:g} rad)")
        xy, dyaw = _error(truth, teach)
        if xy > ARRIVAL_XY_M or dyaw > ARRIVAL_YAW_RAD:
            problems.append(f"{tag}: truth {xy:.3f} m / {dyaw:.3f} rad from where it truly stood when taught "
                            f"(limit {ARRIVAL_XY_M:g} m / {ARRIVAL_YAW_RAD:g} rad)")
        drive = math.hypot(before[0] - place[0], before[1] - place[1])
        if drive < MIN_DRIVE_M:
            problems.append(f"{tag}: started {drive:.3f} m from the place (at least {MIN_DRIVE_M:g} m): the car "
                            f"did not drive")
    return problems


def navigate_lines(trials):
    out = []
    for n, t in enumerate(trials, 1):
        truth, place, teach = (_pose(t[k]) for k in ("truth", "place", "teach_truth"))
        xy, dyaw = _error(truth, place)
        xy2, dyaw2 = _error(truth, teach)
        out.append(f"  trial {n} {t['location_id']}: truth {xy:.3f} m / {dyaw:.3f} rad from the place, {xy2:.3f} m "
                   f"/ {dyaw2:.3f} rad from the taught truth; {t['outcome'].get('seconds')} s")
    return out


# ------------------------------------------------------------------------------------------- e. cancel


def _speed(event):
    return max(abs(event.get("vl") or 0.0), abs(event.get("vr") or 0.0))


def _of(events, src):
    return sorted((e for e in events if e.get("src") == src and _num(e.get("ts"))), key=lambda e: e["ts"])


def _rest_from(truth, sent):
    """The time of the first truth sample after `sent` from which every sample is at rest; None if the last moves."""
    rest = None
    for e in reversed([e for e in truth if e["ts"] >= sent]):
        if _speed(e) > STILL_MPS:
            break
        rest = e["ts"]
    return rest


def cancel_problems(outcome, events):
    """Why the evidence does not show a cancel mid-route stopping the car within STOP_WITHIN_S, cleanly."""
    if not isinstance(outcome, dict):
        return ["the outcome is not a JSON object"]
    problems = []
    if outcome.get("status") != "canceled":
        problems.append(f"the skill ended with status {outcome.get('status')!r}, not canceled")
    if _skill_result(outcome.get("result")) != {"effect_committed": False}:
        problems.append(f"result {outcome.get('result')!r}, expected {{'effect_committed': False}}")
    cancel = outcome.get("cancel")
    sent = cancel.get("sent_ts") if isinstance(cancel, dict) else None
    if not _num(sent):
        return problems + ["no cancel was sent (outcome.cancel.sent_ts)"]
    if cancel.get("accepted") is not True:
        problems.append(f"the action server did not accept the cancel ({cancel!r})")
    truth = _of(events, "truth")
    if not any(_speed(e) > MOVING_MPS for e in truth if sent - MOVING_BEFORE_S <= e["ts"] <= sent):
        problems.append(f"the car was not moving when the cancel was sent (truth wheel speeds at most "
                        f"{MOVING_MPS:g} m/s in the {MOVING_BEFORE_S:g} s before): nothing to stop")
    last = truth[-1]["ts"] if truth else None
    if last is None or last < sent + STILL_HOLD_S:
        problems.append(f"the truth ends {'never' if last is None else f'{last - sent:.2f} s'} after the cancel "
                        f"(at least {STILL_HOLD_S:g} s needed)")
    else:
        rest = _rest_from(truth, sent)
        if rest is None:
            problems.append("the car is still moving at the end of the watch")
        elif rest - sent > STOP_WITHIN_S:
            problems.append(f"the car stopped {rest - sent:.3f} s after the cancel (limit {STOP_WITHIN_S:g} s)")
    guard = _of(events, "guard")
    before = [e for e in guard if e["ts"] <= sent]
    if not before or before[-1].get("mode") != "nav":
        problems.append(f"the guard was not in nav mode at the cancel (last state before it: "
                        f"{before[-1].get('mode') if before else None!r}): Nav2 was not driving")
    after = [e for e in guard if e["ts"] > sent]
    if not any(e.get("mode") in ("estop", "idle") for e in after):
        problems.append("the guard never went to estop or idle after the cancel")
    again = [e for e in after if e.get("mode") == "nav" and e["ts"] > sent + STOP_WITHIN_S]
    if again:
        problems.append(f"the guard is back in nav {again[0]['ts'] - sent:.2f} s after the cancel: a nav goal "
                        f"still drives")
    nav2 = _of(events, "nav2")
    prior = [e for e in nav2 if e["ts"] <= sent]
    running = [g.get("id") for g in (prior[-1].get("goals") or []) if g.get("status") == NAV2_EXECUTING] \
        if prior else []
    if not running:
        problems.append("no Nav2 goal was executing at the cancel")
    for goal in running:
        ends = [g.get("status") for e in nav2 if e["ts"] > sent for g in e.get("goals") or [] if g.get("id") == goal]
        if not ends:
            problems.append(f"Nav2 goal {goal} has no status after the cancel")
        elif ends[-1] != NAV2_CANCELED:
            problems.append(f"Nav2 goal {goal} ended {ends[-1]}, not {NAV2_CANCELED} (CANCELED)")
    return problems


def cancel_lines(outcome, events):
    sent = outcome["cancel"]["sent_ts"]
    truth = _of(events, "truth")
    rest = _rest_from(truth, sent)
    moving = max(_speed(e) for e in truth if sent - MOVING_BEFORE_S <= e["ts"] <= sent)
    out = [f"  cancel sent; truth wheel speed up to {moving:.3f} m/s in the {MOVING_BEFORE_S:g} s before",
           f"  the car stopped {rest - sent:.3f} s after the cancel (wheels at most {STILL_MPS:g} m/s from then to "
           f"the end of the watch, {truth[-1]['ts'] - rest:.1f} s)"]
    modes, trace = None, []
    for e in _of(events, "guard"):
        if e["ts"] >= sent - 1.0 and e.get("mode") != modes:
            modes = e.get("mode")
            trace.append(f"{modes} ({e['ts'] - sent:+.3f} s)")
    out.append("  guard_state: " + " -> ".join(trace))
    for e in _of(events, "nav2"):
        if e["ts"] > sent:
            out.append(f"  Nav2 status {e['ts'] - sent:+.3f} s: " +
                       ", ".join(f"{g.get('id')}={g.get('status')}" for g in e.get("goals") or []))
    return out


# ------------------------------------------------------------------------------------------- f. the fence


def _first_seen(events):
    seen = {}
    for e in _of(events, "nav2"):
        for g in e.get("goals") or []:
            seen.setdefault(g.get("id"), e["ts"])
    return seen


def _inside(goal, limits):
    p = _pose(goal)
    return p is not None and limits["xMin"] <= p[0] <= limits["xMax"] and limits["yMin"] <= p[1] <= limits["yMax"]


def fence_problems(doc, events):
    """Why the evidence does not show AgenticROS refusing a goal outside workspaceLimits before Nav2 saw it."""
    if not isinstance(doc, dict):
        return ["the fence evidence is not a JSON object"]
    limits = doc.get("limits") or {}
    if not all(_num(limits.get(k)) for k in ("xMin", "xMax", "yMin", "yMax")):
        return ["no workspaceLimits in the evidence"]
    problems = []
    seen = _first_seen(events)
    stamps = [e["ts"] for e in events if _num(e.get("ts"))]
    ctl, out = doc.get("control") or {}, doc.get("outside") or {}
    if not all(_num(part.get(k)) for part in (ctl, out) for k in ("t0", "t1")):
        return ["the missions have no t0 / t1 times"]
    if not _inside(ctl.get("goal"), limits):
        problems.append(f"control: goal {ctl.get('goal')} is not inside the limits")
    if ctl.get("status") != "ok":
        problems.append(f"control: mission {ctl.get('status')!r} ({ctl.get('error')}), not ok: the positive control "
                        f"failed")
    if not [g for g, ts in seen.items() if ctl["t0"] <= ts <= ctl["t1"] + NAV2_SEEN_GRACE_S]:
        problems.append("control: Nav2 saw no new goal during the control mission: the watch cannot see goals")
    goal = out.get("goal") or {}
    if _inside(goal, limits):
        problems.append(f"outside: goal ({goal.get('x')}, {goal.get('y')}) is inside the limits: not a fence test")
    if out.get("status") == "ok":
        problems.append("outside: mission 'ok': the goal outside the limits was run")
    if "workspaceLimits" not in str(out.get("error") or ""):
        problems.append(f"outside: the error does not name workspaceLimits ({out.get('error')!r})")
    for g, ts in sorted(seen.items(), key=lambda item: item[1]):
        if out["t0"] <= ts <= out["t1"] + NAV2_SEEN_GRACE_S:
            problems.append(f"Nav2 saw goal {g} {ts - out['t0']:.2f} s after the outside mission started: the fence "
                            f"did not stop it")
    if not stamps or max(stamps) < out["t1"] + NAV2_SEEN_GRACE_S:
        problems.append("the watch ended before the outside mission's window closed")
    return problems


def fence_lines(doc, events):
    seen = _first_seen(events)
    ctl, out = doc["control"], doc["outside"]
    new = [g for g, ts in seen.items() if ctl["t0"] <= ts <= ctl["t1"] + NAV2_SEEN_GRACE_S]
    return [f"  limits {doc['limits']}",
            f"  control goal {ctl['goal']}: mission ok, Nav2 goal {', '.join(new)} seen",
            f"  outside goal {out['goal']}: mission {out['status']}: {out['error']}",
            f"  no new Nav2 goal from {out['t0']:.3f} to {out['t1'] + NAV2_SEEN_GRACE_S:.3f} (watch to "
            f"{max(e['ts'] for e in events if _num(e.get('ts'))):.3f})"]


# ------------------------------------------------------------------------------------------- the CLI


def _verdict(name, problems, detail=""):
    if problems:
        for p in problems:
            print(f"  FAIL  {p}")
        print(f"{name}: FAIL ({len(problems)} problems)")
        return 1
    print(f"{name}: PASS{detail}")
    return 0


def _judge(name, problems, lines, detail=""):
    """The verdict; on a pass the evidence lines (a callable) come first."""
    if not problems:
        for line in lines():
            print(line)
    return _verdict(name, problems, detail)


def cmd_tf(args):
    doc, problems = read_json(args.file)
    problems = problems or tf_problems(doc)
    return _judge("TF", problems, lambda: tf_lines(doc))


def cmd_loop(args):
    doc, problems = read_json(args.file)
    problems = problems or loop_problems(doc)
    return _judge("LOOP", problems, lambda: loop_lines(doc))


def cmd_cmd_vel(args):
    try:
        lines = Path(args.file).read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        return _verdict("CMD_VEL", [f"{Path(args.file).name}: cannot read ({exc.strerror})"])
    graph = parse_graph(lines)
    problems = cmd_vel_problems(graph, args.guard)
    nav = ", ".join((graph.get(NAV_VELOCITY_TOPIC) or {}).get("pubs") or [])
    return _verdict("CMD_VEL", problems, f" (/cmd_vel publisher {args.guard} only; {NAV_VELOCITY_TOPIC} from {nav} "
                                         f"into the guard)")


def cmd_navigate(args):
    trials, problems = read_json(args.file)
    problems = problems or navigate_problems(trials)
    return _judge("NAVIGATE", problems, lambda: navigate_lines(trials), f" ({NAV_TRIALS}/{NAV_TRIALS})")


def cmd_cancel(args):
    outcome, p1 = read_json(args.outcome)
    events, p2 = read_jsonl(args.watch)
    problems = p1 + p2 or cancel_problems(outcome, events)
    return _judge("CANCEL", problems, lambda: cancel_lines(outcome, events))


def cmd_fence(args):
    doc, p1 = read_json(args.fence)
    events, p2 = read_jsonl(args.watch)
    problems = p1 + p2 or fence_problems(doc, events)
    return _judge("FENCE", problems, lambda: fence_lines(doc, events))


def cmd_cancel_probe(args):
    folder = Path(args.dir)
    control, p1 = read_jsonl(folder / "control.jsonl")
    probe, p2 = read_jsonl(folder / "probe.jsonl")
    stub, p3 = read_jsonl(folder / "stub.jsonl")
    problems = p1 + p2 + p3 + cancel_probe_problems(control, probe, stub)
    detail = ""
    if not problems:
        sent = _first(probe, "mission_cancel_sent")["ts"]
        goal = [e for e in stub if e.get("event") == "goal_executing"][1]["goal_id"]
        asked = next(e for e in stub if e.get("event") == "cancel_requested" and e.get("goal_id") == goal)
        end = next(e for e in stub if e.get("event") == "goal_end" and e.get("goal_id") == goal)
        detail = (f" (cancel reached the action server {asked['ts'] - sent:.3f} s after mission_cancel; goal "
                  f"CANCELED after {end['after_s']} s)")
    return _verdict("CANCEL PROBE", problems, detail)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="a6_checks.py", description="Phase A6 self-check judges.")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("cancel-probe").add_argument("dir")
    for name in ("tf", "loop", "navigate"):
        sub.add_parser(name).add_argument("file")
    c = sub.add_parser("cmd-vel")
    c.add_argument("file", help="scripts/graph_probe.py output of the car's domain")
    c.add_argument("--guard", default=GUARD_NODE, help=f"the guard's node (default {GUARD_NODE})")
    c = sub.add_parser("cancel")
    c.add_argument("outcome")
    c.add_argument("watch")
    c = sub.add_parser("fence")
    c.add_argument("fence")
    c.add_argument("watch")
    args = parser.parse_args(argv)
    return {"cancel-probe": cmd_cancel_probe, "tf": cmd_tf, "loop": cmd_loop, "cmd-vel": cmd_cmd_vel,
            "navigate": cmd_navigate, "cancel": cmd_cancel, "fence": cmd_fence}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
