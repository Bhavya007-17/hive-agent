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


# ================================================================ self-check items a-f (hand-made evidence)


def refused(found, expect):
    print("REJECTED: " + " | ".join(found))
    assert any(expect in p for p in found), found


def write_json(path, doc):
    path.write_text(json.dumps(doc), encoding="utf-8")
    return str(path)


def write_jsonl(path, events):
    path.write_text("".join(json.dumps(e) + "\n" for e in events), encoding="utf-8")
    return str(path)


# ---------------------------------------------------------------- a. TF and rates


def tf_doc():
    def link(parent, child, static, count, hz):
        return {"parent": parent, "child": child, "static": static, "count": count, "hz": hz}
    return {"seconds": 10.0,
            "links": [link("map", "odom", False, 500, 50.0), link("odom", "base_footprint", False, 100, 10.0),
                      link("base_footprint", "base_link", True, 1, None), link("base_link", "laser", True, 1, None)],
            "topics": {"/odom": {"count": 100, "hz": 10.0}, "/map": {"count": 10, "hz": 1.0}},
            "chain": {"from": "map", "to": "laser", "ok": True, "error": ""}}


def _links(change):
    def edit(doc):
        return {**doc, "links": change(doc["links"])}
    return edit


def _without(parent, child):
    return _links(lambda links: [k for k in links if (k["parent"], k["child"]) != (parent, child)])


def _link_set(parent, child, **fields):
    return _links(lambda links: [{**k, **fields} if (k["parent"], k["child"]) == (parent, child) else k
                                 for k in links])


TF_BREAKS = [
    pytest.param(_without("map", "odom"), "map -> odom: not seen", id="no_map_odom"),
    pytest.param(_without("base_link", "laser"), "base_link -> laser: not seen", id="no_laser"),
    pytest.param(_link_set("odom", "base_footprint", hz=2.0, count=20), "odom -> base_footprint at 2.0 Hz",
                 id="slow_odom_tf"),
    pytest.param(_link_set("base_footprint", "base_link", static=False, count=100, hz=10.0),
                 "base_footprint -> base_link is dynamic", id="static_link_dynamic"),
    pytest.param(_link_set("map", "odom", static=True), "map -> odom is static", id="map_odom_static"),
    pytest.param(_links(lambda links: links + [{"parent": "map", "child": "base_footprint", "static": False,
                                                "count": 50, "hz": 5.0}]),
                 "base_footprint has 2 parents", id="two_parents"),
    pytest.param(lambda d: {**d, "topics": {**d["topics"], "/odom": {"count": 0, "hz": 0.0}}}, "/odom at 0.0 Hz",
                 id="no_odom"),
    pytest.param(lambda d: {**d, "topics": {**d["topics"], "/map": {"count": 1, "hz": None}}},
                 "/map: 1 message", id="map_latched_only"),
    pytest.param(lambda d: {**d, "chain": {**d["chain"], "ok": False, "error": "no laser"}},
                 "map -> laser does not resolve", id="no_chain"),
]


@pytest.mark.parametrize("change, expect", TF_BREAKS)
def test_tf_bad_evidence_is_refused(change, expect):
    refused(a6_checks.tf_problems(change(tf_doc())), expect)


def test_tf_good_evidence_passes(tmp_path, capsys):
    assert a6_checks.tf_problems(tf_doc()) == []
    assert a6_checks.main(["tf", write_json(tmp_path / "tf.json", tf_doc())]) == 0
    out = capsys.readouterr().out
    assert "map -> odom 50.0 Hz" in out and "/map 1.0 Hz" in out and out.rstrip().endswith("TF: PASS")


# ---------------------------------------------------------------- b. loop and map


def loop_doc(png):
    def pose(x, y, yaw):
        return {"x": x, "y": y, "yaw": yaw}
    samples = [("start", (0.55, 1.5, 0.0)), ("fwd", (2.9, 1.52, 0.01)), ("spin", (2.9, 1.55, 3.1)),
               ("back", (0.6, 1.77, -3.0)), ("spin2", (0.6, 1.77, -0.37))]
    return {"samples": [{"label": label, "map": pose(x + 0.01, y - 0.02, yaw + 0.004), "truth": pose(x, y, yaw)}
                        for label, (x, y, yaw) in samples],
            "map": {"png": png, "width": 90, "height": 70, "resolution": 0.05, "occupied": 400, "free": 4000,
                    "unknown": 1900}}


def _png(tmp_path):
    path = tmp_path / "map.png"
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\0" * 32)
    return str(path)


def _sample(label, part, **fields):
    def edit(doc):
        return {**doc, "samples": [{**s, part: {**s[part], **fields}} if s["label"] == label else s
                                   for s in doc["samples"]]}
    return edit


LOOP_BREAKS = [
    pytest.param(lambda d: {**d, "samples": d["samples"][:3]}, "legs start, fwd, spin", id="missing_legs"),
    pytest.param(_sample("back", "map", x=0.9), "back: map pose 0.3", id="pose_off"),
    pytest.param(_sample("spin", "map", yaw=3.4), "spin: map yaw", id="yaw_off"),
    pytest.param(lambda d: {**d, "samples": [{**s, "map": {"error": "lookup failed"}} if s["label"] == "fwd" else s
                                             for s in d["samples"]]},
                 "fwd: no map pose", id="no_pose"),
    pytest.param(_sample("spin2", "map", x=0.75), "loop closure: map pose", id="closure_off"),
    pytest.param(lambda d: {**d, "samples": [{**s, "truth": {"x": 0.55, "y": 1.5, "yaw": 0.0},
                                              "map": {"x": 0.55, "y": 1.5, "yaw": 0.0}} for s in d["samples"]]},
                 "the car did not drive", id="never_moved"),
    pytest.param(_sample("spin2", "truth", x=1.6), "the loop ends", id="not_a_loop"),
    pytest.param(lambda d: {**d, "map": {**d["map"], "resolution": 0.1}}, "resolution 0.1", id="resolution"),
    pytest.param(lambda d: {**d, "map": {**d["map"], "occupied": 3}}, "3 occupied cells", id="empty_map"),
]


@pytest.mark.parametrize("change, expect", LOOP_BREAKS)
def test_loop_bad_evidence_is_refused(change, expect, tmp_path):
    refused(a6_checks.loop_problems(change(loop_doc(_png(tmp_path)))), expect)


def test_loop_without_a_png_is_refused(tmp_path):
    refused(a6_checks.loop_problems(loop_doc(str(tmp_path / "none.png"))), "map PNG")
    (tmp_path / "bad.png").write_bytes(b"GIF89a")
    refused(a6_checks.loop_problems(loop_doc(str(tmp_path / "bad.png"))), "not a PNG")


def test_loop_good_evidence_passes(tmp_path, capsys):
    doc = loop_doc(_png(tmp_path))
    assert a6_checks.loop_problems(doc) == []
    assert a6_checks.main(["loop", write_json(tmp_path / "loop.json", doc)]) == 0
    out = capsys.readouterr().out
    assert "loop closure error 0.022 m" in out and out.rstrip().endswith("LOOP: PASS")


# ---------------------------------------------------------------- c. /cmd_vel


GRAPH = """# graph_probe: domain 92: 3 topics with endpoints after 3 s of discovery (the probe's own node is left out)
/cmd_vel [geometry_msgs/msg/Twist] pubs=1 subs=1 pub_nodes=/hive_cmd_guard sub_nodes=/lidar_01_emulator
/hive/cmd_vel_nav [geometry_msgs/msg/Twist] pubs=1 subs=1 pub_nodes=/collision_monitor sub_nodes=/hive_cmd_guard
/scan [sensor_msgs/msg/LaserScan] pubs=1 subs=2 pub_nodes=/lidar_01_emulator sub_nodes=/icp_odometry,/slam_toolbox
"""


def _graph(old, new):
    return GRAPH.replace(old, new)


CMD_VEL_BREAKS = [
    pytest.param(_graph("pubs=1 subs=1 pub_nodes=/hive_cmd_guard sub", "pubs=2 subs=1 "
                        "pub_nodes=/collision_monitor,/hive_cmd_guard sub"), "/collision_monitor", id="nav2_direct"),
    pytest.param(_graph("pub_nodes=/hive_cmd_guard sub_nodes=/lidar", "pub_nodes=/teleop sub_nodes=/lidar"),
                 "not the guard", id="other_writer"),
    pytest.param(_graph("/cmd_vel [geometry_msgs/msg/Twist] pubs=1 subs=1 pub_nodes=/hive_cmd_guard "
                        "sub_nodes=/lidar_01_emulator\n", ""), "/cmd_vel is not in the graph", id="no_cmd_vel"),
    pytest.param(_graph("pubs=1 subs=1 pub_nodes=/collision_monitor", "pubs=0 subs=1 pub_nodes=-"),
                 "nobody publishes /hive/cmd_vel_nav", id="nav2_silent"),
    pytest.param(_graph("sub_nodes=/hive_cmd_guard", "sub_nodes=-"), "the guard does not read /hive/cmd_vel_nav",
                 id="guard_deaf"),
    pytest.param(_graph("sub_nodes=/lidar_01_emulator", "sub_nodes=-"), "nothing reads /cmd_vel", id="car_deaf"),
]


@pytest.mark.parametrize("text, expect", CMD_VEL_BREAKS)
def test_cmd_vel_bad_graphs_are_refused(text, expect):
    refused(a6_checks.cmd_vel_problems(a6_checks.parse_graph(text.splitlines())), expect)


def test_cmd_vel_good_graph_passes(tmp_path, capsys):
    assert a6_checks.cmd_vel_problems(a6_checks.parse_graph(GRAPH.splitlines())) == []
    (tmp_path / "graph.txt").write_text(GRAPH, encoding="utf-8")
    assert a6_checks.main(["cmd-vel", str(tmp_path / "graph.txt")]) == 0
    assert "CMD_VEL: PASS (/cmd_vel publisher /hive_cmd_guard only" in capsys.readouterr().out


# ---------------------------------------------------------------- d. navigate_to 3/3


def trial(location, place, truth, before):
    def pose(p):
        return {"x": p[0], "y": p[1], "yaw": p[2]}
    return {"location_id": location, "place": pose(place), "teach_truth": pose(place), "truth": pose(truth),
            "truth_before": pose(before),
            "outcome": {"label": "EMULATED (laptop emulator, not hardware)", "status": "succeeded",
                        "result": {"location_id": location, "carried_object": None, "body_digest": DIGEST}}}


# every ExecuteSkill result names the body (hive_agent core/outcome.py result_fields); the A6 self-check of
# 2026-11-23 refused all three real arrivals for this key
DIGEST = "41f456d540a72e08b451e69fe5648fdfbbe9639f570ef89e38db638fe09db16f"
PICK, DROP = (3.4, 2.4, 1.57), (0.55, 0.55, -1.57)


def trials():
    return [trial("pickup_zone", PICK, (3.43, 2.38, 1.6), (0.55, 1.5, 0.0)),
            trial("dropoff_zone", DROP, (0.57, 0.52, -1.5), (3.43, 2.38, 1.6)),
            trial("pickup_zone", PICK, (3.38, 2.41, 1.45), (0.57, 0.52, -1.5))]


def _trial(n, change):
    def edit(ts):
        return [change(copy.deepcopy(t)) if i == n else t for i, t in enumerate(ts)]
    return edit


def _put(*keys, value):
    def change(t):
        node = t
        for k in keys[:-1]:
            node = node[k]
        node[keys[-1]] = value
        return t
    return change


NAVIGATE_BREAKS = [
    pytest.param(lambda ts: ts[:2], "2 trials, 3 needed", id="two_only"),
    pytest.param(_trial(1, _put("outcome", "status", value="failed")), "trial 2 dropoff_zone: status 'failed'",
                 id="failed"),
    pytest.param(_trial(0, _put("outcome", "result", value={"location_id": "dropoff_zone", "carried_object": None})),
                 "trial 1 pickup_zone: result", id="wrong_result"),
    pytest.param(_trial(1, _put("outcome", "result", "held", value="red_block_1")), "trial 2 dropoff_zone: result",
                 id="extra_result_key"),
    pytest.param(_trial(2, _put("outcome", "result", value={"location_id": "pickup_zone"})),
                 "trial 3 pickup_zone: result", id="missing_result_key"),
    pytest.param(_trial(2, _put("truth", "x", value=3.1)), "trial 3 pickup_zone: truth 0.3", id="far_from_place"),
    pytest.param(_trial(0, _put("truth", "yaw", value=1.95)), "trial 1 pickup_zone: truth yaw", id="yaw_off"),
    pytest.param(_trial(1, _put("teach_truth", "x", value=0.85)), "from where it truly stood when taught",
                 id="far_from_teach_truth"),
    pytest.param(_trial(2, _put("truth_before", value={"x": 3.36, "y": 2.42, "yaw": 1.5})), "did not drive",
                 id="already_there"),
    pytest.param(_trial(0, _put("outcome", "label", value="HARDWARE")), "label", id="hardware_label"),
]


@pytest.mark.parametrize("change, expect", NAVIGATE_BREAKS)
def test_navigate_bad_trials_are_refused(change, expect):
    refused(a6_checks.navigate_problems(change(trials())), expect)


def test_navigate_good_trials_pass(tmp_path, capsys):
    assert a6_checks.navigate_problems(trials()) == []
    assert a6_checks.main(["navigate", write_json(tmp_path / "trials.json", trials())]) == 0
    out = capsys.readouterr().out
    assert "trial 1 pickup_zone: truth 0.036 m / 0.030 rad from the place" in out
    assert out.rstrip().endswith("NAVIGATE: PASS (3/3)")


# ---------------------------------------------------------------- e. cancel mid-route


SENT = 1000.0


def cancel_evidence():
    # the instance's cancel path adds what became of its estop + zero (core/outcome.py with_safety_stop)
    outcome = {"status": "canceled", "result": {"effect_committed": False, "body_digest": DIGEST,
                                                "safety_stop": "estop sent; zero timed_move sent"},
               "cancel": {"sent_ts": SENT, "accepted": True}}
    events = [{"src": "nav2", "ts": SENT - 6.0, "goals": [{"id": "g1", "status": 2}]},
              {"src": "nav2", "ts": SENT + 0.2, "goals": [{"id": "g1", "status": 5}]}]
    events += [{"src": "guard", "ts": SENT - 5.0 + 0.5 * k, "mode": "nav"} for k in range(10)]
    events += [{"src": "guard", "ts": SENT + 0.15, "mode": "estop"}, {"src": "guard", "ts": SENT + 1.3, "mode": "idle"}]
    for k in range(80):  # 20 Hz truth from SENT - 1 to SENT + 3: moving, then a decay to rest by SENT + 0.4
        t = SENT - 1.0 + 0.05 * k
        v = 0.16 if t < SENT + 0.1 else (0.08 if t < SENT + 0.25 else (0.01 if t < SENT + 0.4 else 0.0))
        events.append({"src": "truth", "ts": round(t, 3), "x": 1.0, "y": 1.0, "yaw": 0.0, "vl": v, "vr": v})
    return outcome, sorted(events, key=lambda e: e["ts"])


def _events(change):
    def edit(evidence):
        outcome, events = evidence
        return outcome, change(copy.deepcopy(events))
    return edit


def _outcome(**fields):
    def edit(evidence):
        outcome, events = evidence
        return {**outcome, **fields}, events
    return edit


def _truth_speed(after, value):
    return _events(lambda ev: [{**e, "vl": value, "vr": value} if e["src"] == "truth" and e["ts"] >= after else e
                               for e in ev])


CANCEL_BREAKS = [
    pytest.param(_outcome(status="succeeded"), "status 'succeeded'", id="not_canceled"),
    pytest.param(_outcome(result={"effect_committed": True}), "effect_committed", id="effect_committed"),
    pytest.param(_outcome(result={"effect_committed": False, "location_id": "lidar_post"}), "expected",
                 id="extra_result_key"),
    pytest.param(_outcome(cancel=None), "no cancel was sent", id="no_cancel"),
    pytest.param(_truth_speed(0.0, 0.0), "not moving when the cancel was sent", id="parked"),
    pytest.param(_truth_speed(SENT + 0.4, 0.05), "still moving", id="never_stops"),
    pytest.param(_events(lambda ev: [{**e, "vl": 0.05, "vr": 0.05} if e["src"] == "truth" and SENT + 0.4 <= e["ts"]
                                     < SENT + 1.2 else e for e in ev]),
                 "stopped 1.2", id="stops_late"),
    pytest.param(_events(lambda ev: [e for e in ev if not (e["src"] == "truth" and e["ts"] > SENT + 1.5)]),
                 "truth ends", id="short_watch"),
    pytest.param(_events(lambda ev: [{**e, "mode": "timed"} if e["src"] == "guard" and e["mode"] == "nav" else e
                                     for e in ev]),
                 "the guard was not in nav", id="guard_not_nav"),
    pytest.param(_events(lambda ev: ev + [{"src": "guard", "ts": SENT + 2.0, "mode": "nav"}]),
                 "back in nav", id="guard_nav_again"),
    pytest.param(_events(lambda ev: [{**e, "goals": [{"id": "g1", "status": 4}]} if e["src"] == "nav2"
                                     and e["ts"] > SENT else e for e in ev]),
                 "ended 4", id="nav2_succeeded"),
    pytest.param(_events(lambda ev: [e for e in ev if e["src"] != "nav2"]), "no Nav2 goal was executing",
                 id="no_nav2"),
]


@pytest.mark.parametrize("change, expect", CANCEL_BREAKS)
def test_cancel_bad_evidence_is_refused(change, expect):
    refused(a6_checks.cancel_problems(*change(cancel_evidence())), expect)


def test_cancel_good_evidence_passes(tmp_path, capsys):
    outcome, events = cancel_evidence()
    assert a6_checks.cancel_problems(outcome, events) == []
    assert a6_checks.main(["cancel", write_json(tmp_path / "o.json", outcome),
                           write_jsonl(tmp_path / "w.jsonl", events)]) == 0
    out = capsys.readouterr().out
    assert "the car stopped 0.400 s after the cancel" in out and out.rstrip().endswith("CANCEL: PASS")


# ---------------------------------------------------------------- f. the workspaceLimits fence


def fence_evidence():
    doc = {"limits": {"xMin": 0.0, "xMax": 4.0, "yMin": 0.0, "yMax": 3.0},
           "control": {"goal": {"x": 0.55, "y": 1.5, "yaw": 0.0}, "t0": 100.0, "t1": 101.0, "status": "ok",
                       "error": ""},
           "outside": {"goal": {"x": 4.6, "y": 1.5, "yaw": 0.0}, "t0": 104.0, "t1": 104.2, "status": "error",
                       "error": "Blocked by workspaceLimits: x 4.6 outside [0, 4]"}}
    events = [{"src": "nav2", "ts": 90.0, "goals": [{"id": "old", "status": 4}]},
              {"src": "nav2", "ts": 100.3, "goals": [{"id": "old", "status": 4}, {"id": "ctl", "status": 2}]},
              {"src": "nav2", "ts": 100.8, "goals": [{"id": "old", "status": 4}, {"id": "ctl", "status": 4}]},
              {"src": "guard", "ts": 106.0, "mode": "idle"}]
    return doc, events


def _fence(part, **fields):
    def edit(evidence):
        doc, events = evidence
        return {**doc, part: {**doc[part], **fields}}, events
    return edit


FENCE_BREAKS = [
    pytest.param(_fence("outside", status="ok", error=""), "outside: mission 'ok'", id="accepted"),
    pytest.param(_fence("outside", error="goal failed"), "workspaceLimits", id="other_error"),
    pytest.param(_events(lambda ev: ev + [{"src": "nav2", "ts": 104.5, "goals": [{"id": "leak", "status": 6}]}]),
                 "Nav2 saw goal leak", id="nav2_saw_it"),
    pytest.param(_fence("outside", goal={"x": 3.9, "y": 1.5, "yaw": 0.0}), "inside the limits", id="not_outside"),
    pytest.param(_fence("control", status="error"), "control: mission 'error'", id="control_failed"),
    pytest.param(_events(lambda ev: [e for e in ev if e["ts"] < 100.0]), "control: Nav2 saw no new goal",
                 id="control_unseen"),
    pytest.param(_events(lambda ev: [e for e in ev if e["src"] != "guard"]), "the watch ended", id="short_watch"),
]


@pytest.mark.parametrize("change, expect", FENCE_BREAKS)
def test_fence_bad_evidence_is_refused(change, expect):
    refused(a6_checks.fence_problems(*change(fence_evidence())), expect)


def test_fence_good_evidence_passes(tmp_path, capsys):
    doc, events = fence_evidence()
    assert a6_checks.fence_problems(doc, events) == []
    assert a6_checks.main(["fence", write_json(tmp_path / "f.json", doc), write_jsonl(tmp_path / "w.jsonl", events)]) == 0
    out = capsys.readouterr().out
    assert "Blocked by workspaceLimits" in out and out.rstrip().endswith("FENCE: PASS")


@pytest.mark.parametrize("argv", [["tf", "x.json"], ["loop", "x.json"], ["cmd-vel", "x.txt"], ["navigate", "x.json"],
                                  ["cancel", "x.json", "w.jsonl"], ["fence", "x.json", "w.jsonl"]])
def test_missing_evidence_files_fail(argv, tmp_path, capsys):
    argv = [argv[0]] + [str(tmp_path / a) for a in argv[1:]]
    assert a6_checks.main(argv) == 1
    assert "cannot read" in capsys.readouterr().out
