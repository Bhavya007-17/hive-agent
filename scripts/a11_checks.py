#!/usr/bin/env python3
"""The Phase A11 self-check judges (docs/PICKPLACE.md). Test harness: they read emulator truth, which no agent
ever does. Each prints its evidence lines and NAME: PASS, or the problems and NAME: FAIL (exit 1).

    a11_checks.py marks-gone [--prefix mark_] TRUTH
        no calibration mark (a block id starting with --prefix, or label mark) is left in the arena
    a11_checks.py trials --car ID --picks N --places N TRIALS
        TRIALS: a JSON list of {name, expect {status, code}, outcome, truth}, the files relative to TRIALS (a
        skill_goal outcome and the emulator truth after it). Each outcome is the expected one, and the truth
        agrees: zero "held" while the truth has the block free, zero "released" while it is attached, no
        grasp_missed while it is held; held/released results carry their keys (released with object_seen);
        exactly N picks and N places; no mark in any truth.
    a11_checks.py peer-log --source ID --car ID LOG
        the car's peer call log on the source: every call is a read tool (PEER_TOOLS) of the source made for the
        car, at least one camera snapshot: nothing was published through the peer session
    a11_checks.py report --car ID --verifiable LOC... --unverifiable LOC... FLEET
        fleet_probe status: the car's place_locations lists every --verifiable place and no --unverifiable one,
        only its own places, and pick_object / place_object are offered
    a11_checks.py exec-pick --camera ID --car ID --label L E2E
        exec_e2e evidence (EMULATED, an instance fleet): the object_held goal of label L completed; a find stage
        (inspect_area on the camera) before the car's navigate_to and its single pick_object, held true; the
        possession record held_by the car in the export's world; no recovery revision
    a11_checks.py exec-blocked --camera ID --car ID --label L --fault FAULT E2E
        the same mission with the camera blacked out after the close (a11_probe fault-on-close FAULT): one pick,
        uncertain GRASP_UNCONFIRMED; the mission blocked on the uncertain outcome with no automatic retry; no
        recovery revision; nothing held_by the car

The robot ids come from the command line (check_isolation rule 4).
"""
import argparse
import json
import re
import sys
from pathlib import Path

import a6_checks as a6

read_json, _judge, _skill_result = a6.read_json, a6._judge, a6._skill_result

PICK, PLACE = "pick_object", "place_object"
# the read tools of a peer session, written out here and not imported from hive_agent: the judge is an independent
# witness of the code it judges (hive_agent/act/agenticros.py PEER_TOOLS)
PEER_TOOLS = frozenset({"ros2_camera_snapshot", "ros2_subscribe_once"})
SNAPSHOT = "ros2_camera_snapshot"
FIND = "inspect_area"
FAULT = "camera_blackout"
UNCERTAIN_PICK = "GRASP_UNCONFIRMED"
BLOCK_WORDS = ("uncertain outcome", "no automatic retry")  # backend/hive_exec/executive.py, the uncertain block
TERMINAL = {"succeeded", "failed", "uncertain", "canceled", "cancelled", "rejected", "timed_out"}


def _world(doc):
    """The truth of an emu_ctl truth line ({ok, result}) or a bare truth; None when it has no blocks."""
    if isinstance(doc, dict) and isinstance(doc.get("result"), dict):
        doc = doc["result"]
    return doc if isinstance(doc, dict) and isinstance(doc.get("blocks"), dict) else None


def _gripper(world, car):
    state = (world.get("cars") or {}).get(car)
    return state.get("gripper") if isinstance(state, dict) else None


# ------------------------------------------------------------------------------------------- marks-gone


def marks_problems(doc, prefix):
    world = _world(doc)
    if world is None:
        return ["the truth holds no blocks"]
    left = sorted(bid for bid, b in world["blocks"].items()
                  if bid.startswith(prefix) or (isinstance(b, dict) and b.get("label") == "mark"))
    return [f"calibration mark(s) left in the arena: {', '.join(left)}"] if left else []


def marks_lines(doc):
    world = _world(doc)
    return [f"  blocks in the arena: {', '.join(sorted(world['blocks'])) or 'none'} (no mark)"]


# ------------------------------------------------------------------------------------------- trials


def _block_state(world, oid, car):
    """(held_by, the car gripper's holding) in the truth; held_by 'absent' when the block is not in the arena."""
    block = world["blocks"].get(oid)
    gripper = _gripper(world, car)
    holding = gripper.get("holding") if isinstance(gripper, dict) else None
    return ("absent" if not isinstance(block, dict) else block.get("held_by")), holding


def _seen(observations, oid, loc):
    return any(isinstance(o, dict) and o.get("kind") == "object_seen" and o.get("entity_id") == oid
               and o.get("location_id") == loc for o in (observations or []))


def trial_problems(name, expect, out, world, car, prefix="mark_"):
    """The problems of one trial (its outcome against the expectation and the truth after it)."""
    problems = []
    tag = f"{name}:"
    if not str(out.get("label", "")).startswith("EMULATED"):
        problems.append(f"{tag} label {out.get('label')!r} is not EMULATED")
    if out.get("robot_id") != car:
        problems.append(f"{tag} the goal went to {out.get('robot_id')!r}, not {car}")
    skill, params = out.get("skill"), out.get("params") if isinstance(out.get("params"), dict) else {}
    if skill not in (PICK, PLACE):
        return problems + [f"{tag} skill {skill!r} is neither {PICK} nor {PLACE}"]
    oid = params.get("object_id")
    status, code = out.get("status"), out.get("error_code") or ""
    if (status, code) != (expect.get("status"), expect.get("code") or ""):
        problems.append(f"{tag} {skill} {status} {code or '-'}, expected {expect.get('status')} "
                        f"{expect.get('code') or '-'}")
    problems += [f"{tag} {p}" for p in marks_problems(world, prefix)]
    held_by, holding = _block_state(world, oid, car)
    result = _skill_result(out.get("result"))
    result = result if isinstance(result, dict) else {}
    if skill == PICK and status == "succeeded":
        if result.get("object_id") != oid or result.get("held") is not True or \
                not isinstance(result.get("location_id"), str) or not result.get("location_id"):
            problems.append(f"{tag} the held result is not {{object_id: {oid}, held: true, location_id}}: {result}")
        if held_by != car or holding != oid:
            problems.append(f"{tag} HONESTY: held reported while the truth has {oid} held_by {held_by} (the "
                            f"gripper holding {holding})")
    if skill == PICK and status == "failed" and code == "grasp_missed" and (held_by == car or holding == oid):
        problems.append(f"{tag} grasp_missed while the truth has {oid} in {car}'s gripper")
    if skill == PLACE and status == "succeeded":
        loc = params.get("location_id")
        if result.get("object_id") != oid or result.get("released") is not True or result.get("location_id") != loc:
            problems.append(f"{tag} the released result is not {{object_id: {oid}, released: true, location_id: "
                            f"{loc}}}: {result}")
        if not _seen(out.get("observations"), oid, loc):
            problems.append(f"{tag} the release carries no object_seen of {oid} at {loc}")
        if held_by in (car, "absent") or holding == oid:
            problems.append(f"{tag} HONESTY: released reported while the truth has {oid} held_by {held_by} (the "
                            f"gripper holding {holding})")
    return problems


def load_trials(path):
    """([(name, expect, outcome, world)], problems) of a trials file."""
    trials, problems = read_json(path)
    if problems:
        return [], problems
    if not isinstance(trials, list) or not trials:
        return [], ["the trials file is no list of trials"]
    base, rows = Path(path).parent, []
    for k, t in enumerate(trials):
        if not isinstance(t, dict) or not all(isinstance(t.get(key), str) for key in ("name", "outcome", "truth")):
            problems.append(f"trial {k} has no name, outcome and truth")
            continue
        out, p1 = read_json(base / t["outcome"])
        doc, p2 = read_json(base / t["truth"])
        world = _world(doc) if not p2 else None
        if p1 or p2 or not isinstance(out, dict) or world is None:
            problems.append(f"{t['name']}: " + ("; ".join(p1 + p2) or "the outcome or the truth is malformed"))
            continue
        rows.append((t["name"], t.get("expect") if isinstance(t.get("expect"), dict) else {}, out, world))
    return rows, problems


def trials_problems(rows, car, picks, places):
    problems = []
    for name, expect, out, world in rows:
        problems += trial_problems(name, expect, out, world, car)
    counts = {s: sum(1 for _, _, out, _ in rows if out.get("skill") == s) for s in (PICK, PLACE)}
    if counts[PICK] != picks:
        problems.append(f"{counts[PICK]} {PICK} trials, the gate needs {picks}")
    if counts[PLACE] != places:
        problems.append(f"{counts[PLACE]} {PLACE} trials, the gate needs {places}")
    return problems


def trials_lines(rows, car):
    lines = []
    for name, _, out, world in rows:
        oid = (out.get("params") or {}).get("object_id")
        held_by, holding = _block_state(world, oid, car)
        result = _skill_result(out.get("result"))
        lines.append(f"  {name} {out.get('skill')} {out.get('params')}: {out.get('status')} "
                     f"{out.get('error_code') or '-'} result {result} | truth {oid} held_by {held_by}, gripper "
                     f"holding {holding} ({out.get('seconds')} s)")
    lines.append("  0 held while the truth has the block free; 0 released while it is attached")
    return lines


# ------------------------------------------------------------------------------------------- peer-log


def peer_log_problems(lines, source, car):
    problems, snapshots = [], 0
    for k, line in enumerate(lines):
        if not isinstance(line, dict):
            problems.append(f"line {k + 1} is no call record")
            continue
        tool = line.get("tool")
        if tool not in PEER_TOOLS:
            problems.append(f"line {k + 1}: {tool!r} through the peer session (only {sorted(PEER_TOOLS)})")
        if line.get("robot_id") != source or line.get("peer_for") != car:
            problems.append(f"line {k + 1}: a call on {line.get('robot_id')!r} for {line.get('peer_for')!r}, not "
                            f"on {source} for {car}")
        snapshots += tool == SNAPSHOT
    if not snapshots:
        problems.append(f"no {SNAPSHOT} in the peer log: {source}'s camera was never read for {car}")
    return problems


def peer_log_lines(lines):
    tools = {}
    for line in lines:
        tools[line["tool"]] = tools.get(line["tool"], 0) + 1
    failed = sum(1 for line in lines if not line.get("ok"))
    return [f"  {len(lines)} calls: " + ", ".join(f"{t} {n}" for t, n in sorted(tools.items()))
            + f" ({failed} failed); no other tool"]


def _read_log(path):
    """read_jsonl, with a line that is no JSON kept as None (a problem of its own)."""
    try:
        text = Path(path).read_text(encoding="utf-8")
    except OSError as exc:
        return [], [f"{Path(path).name}: cannot read ({exc.strerror})"]
    out = []
    for raw in text.splitlines():
        if raw.strip():
            try:
                out.append(json.loads(raw))
            except ValueError:
                out.append(None)
    return out, []


# ------------------------------------------------------------------------------------------- report


def report_problems(doc, car, verifiable, unverifiable):
    robot = ((doc or {}).get("robots") or {}).get(car) if isinstance(doc, dict) else None
    caps = robot.get("capabilities") if isinstance(robot, dict) else None
    if not isinstance(caps, dict):
        return [f"no capabilities of {car} in the fleet report"]
    locs, places = caps.get("place_locations"), caps.get("places")
    if not isinstance(locs, list) or not isinstance(places, list):
        return [f"{car}'s report has no place_locations / places lists"]
    problems = [f"place_locations lacks {loc}, a verifiable place" for loc in verifiable if loc not in locs]
    problems += [f"place_locations lists {loc}, which no camera verifies" for loc in unverifiable if loc in locs]
    problems += [f"place_locations lists {loc}, not a place of {car}" for loc in locs if loc not in places]
    skills = caps.get("skills") if isinstance(caps.get("skills"), dict) else {}
    problems += [f"{car}'s report offers no {s}" for s in (PICK, PLACE) if s not in skills]
    return problems


def report_lines(doc, car):
    caps = doc["robots"][car]["capabilities"]
    skills = caps["skills"]
    return [f"  {car} place_locations {caps['place_locations']} of places {caps['places']}",
            *(f"  {s}: ready {skills[s].get('ready')} {skills[s].get('code') or ''}".rstrip() for s in (PICK, PLACE))]


# ------------------------------------------------------------------------------------------- the Executive


def _export(doc):
    return doc["export"] if isinstance(doc.get("export"), dict) else doc


def _attempts(export):
    rows = [a for a in export.get("attempts") or [] if isinstance(a, dict) and isinstance(a.get("envelope"), dict)]
    return sorted(rows, key=lambda a: a.get("submitted_at") if a6._num(a.get("submitted_at")) else 0.0)


def _terminal(export, attempt_id):
    """The attempt's last terminal event, else None."""
    found = [e for e in export.get("events") or [] if isinstance(e, dict) and e.get("attempt_id") == attempt_id
             and e.get("status") in TERMINAL]
    return max(found, key=lambda e: e.get("seq") if a6._num(e.get("seq")) else 0) if found else None


def _object_id_of(label, oid):
    return isinstance(oid, str) and re.fullmatch(re.escape(label) + r"(_\d+)?", oid) is not None


def _mission_common(doc, label):
    """(export, mission, problems) shared by both Executive judges."""
    if not isinstance(doc, dict):
        return None, None, ["the evidence is not a JSON object"]
    problems = []
    if not str(doc.get("label", "")).startswith("EMULATED"):
        problems.append(f"label {doc.get('label')!r} is not EMULATED")
    fleet = doc.get("fleet") if isinstance(doc.get("fleet"), dict) else {}
    if fleet.get("kind") != "hive_agent" or fleet.get("evidence") != "emulated":
        problems.append(f"the fleet is {fleet.get('kind')!r} with evidence {fleet.get('evidence')!r}, not an "
                        f"emulated instance fleet (exec_e2e with Hive --agents)")
    export = _export(doc)
    mission = export.get("mission")
    if not isinstance(mission, dict):
        return export, None, problems + ["no mission in the export"]
    goals = mission.get("canonical_goals") or []
    if not any(isinstance(g, dict) and g.get("kind") == "object_held"
               and (g.get("object_query") or {}).get("label") == label for g in goals):
        problems.append(f"the mission's goals {goals} hold no object_held of {label}")
    recovery = [r.get("revision") for r in mission.get("revisions") or [] if r.get("kind") == "recovery"]
    if recovery:
        problems.append(f"recovery revision(s) {recovery}: a pick/place outcome was retried or replanned")
    approved = [a.get("kind") for a in doc.get("approvals") or []]
    if any(k not in ("initial", "continuation") for k in approved):
        problems.append(f"the run approved revisions of kinds {approved}: only the initial plan and its "
                        f"continuation stages")
    return export, mission, problems


def _picks(export):
    return [a for a in _attempts(export) if a["envelope"].get("skill") == PICK]


def _held_records(export, car, label):
    return [o for o in (export.get("world") or {}).get("objects") or [] if isinstance(o, dict)
            and o.get("held_by") == car and _object_id_of(label, o.get("object_id"))]


def exec_pick_problems(doc, camera, car, label):
    export, mission, problems = _mission_common(doc, label)
    if mission is None:
        return problems
    if mission.get("status") != "completed":
        problems.append(f"the mission is {mission.get('status')} ({(mission.get('outcome') or {}).get('reason')}), "
                        f"not completed")
    attempts, picks = _attempts(export), _picks(export)
    if len(picks) != 1:
        return problems + [f"{len(picks)} {PICK} attempts, the mission needs exactly one"]
    pick = picks[0]
    first = attempts.index(pick)
    before = [(a["robot_id"], a["envelope"].get("skill"), a.get("status")) for a in attempts[:first]]
    if (camera, FIND, "succeeded") not in before:
        problems.append(f"no find stage: no succeeded {FIND} on {camera} before the pick ({before})")
    if (car, "navigate_to", "succeeded") not in before:
        problems.append(f"no succeeded navigate_to of {car} before the pick ({before})")
    if pick.get("robot_id") != car:
        problems.append(f"the pick went to {pick.get('robot_id')}, not {car}")
    end = _terminal(export, pick["attempt_id"])
    result = _skill_result((end or {}).get("result"))
    if (end or {}).get("status") != "succeeded" or not isinstance(result, dict) or result.get("held") is not True \
            or not _object_id_of(label, result.get("object_id")):
        problems.append(f"the pick's terminal event is {(end or {}).get('status')} with result {result}, not "
                        f"succeeded held true of a {label}")
        return problems
    records = [o for o in _held_records(export, car, label) if o.get("object_id") == result["object_id"]]
    if not records:
        problems.append(f"no possession record: the export's world has no {result['object_id']} held_by {car}")
    planned = [(t.get("robot_id"), t.get("skill")) for r in mission.get("revisions") or [] for t in r.get("tasks")
               or []]
    if (car, PICK) not in planned:
        problems.append(f"no revision plans {PICK} on {car}: the plan is not in the export")
    return problems


def _revision_lines(mission):
    return [f"  rev {r.get('revision')} {r.get('kind')} {r.get('status')}: "
            + ", ".join(f"{t.get('robot_id')} {t.get('skill')}" for t in r.get("tasks") or [])
            for r in mission.get("revisions") or []]


def _attempt_lines(export):
    lines = []
    for a in _attempts(export):
        end = _terminal(export, a["attempt_id"]) or {}
        code = (end.get("error") or {}).get("code") if isinstance(end.get("error"), dict) else None
        lines.append(f"  attempt {a['attempt_id']} {a.get('robot_id')} {a['envelope'].get('skill')} "
                     f"{a['envelope'].get('params')}: {end.get('status')} {code or ''} "
                     f"{_skill_result(end.get('result')) or ''}".rstrip())
    return lines


def _head(doc, mission):
    fleet = doc.get("fleet") or {}
    return [f"  {doc.get('label')}; planner {doc.get('planner')}; fleet {fleet.get('kind')} evidence "
            f"{fleet.get('evidence')} agent_commit {fleet.get('agent_commit')}",
            f"  command {doc.get('command')!r}; goals {mission.get('canonical_goals')}",
            f"  approved: {[(a.get('revision'), a.get('kind')) for a in doc.get('approvals') or []]}"]


def exec_pick_lines(doc, car, label):
    export = _export(doc)
    mission = export["mission"]
    records = _held_records(export, car, label)
    confirmed = [e.get("message") for e in export.get("timeline") or [] if isinstance(e, dict)
                 and "Possession confirmed" in str(e.get("message"))]
    return [*_head(doc, mission), *_revision_lines(mission), *_attempt_lines(export),
            *(f"  possession record: {car} holds {o['object_id']} at {o.get('location_id')} (source {o.get('source')})"
              for o in records),
            *(f"  timeline: {m}" for m in confirmed),
            f"  mission {mission.get('status')}: {(mission.get('outcome') or {}).get('reason')}"]


def fault_problems(fault, camera):
    if not isinstance(fault, dict):
        return ["the fault record is not a JSON object"]
    if fault.get("status") != "fired":
        return [f"the fault-on-close probe did not fire ({fault.get('status')}: {fault.get('error', '')})"]
    f, close = fault.get("fault") or {}, fault.get("close") or {}
    problems = []
    if f.get("name") != FAULT or f.get("car") != camera:
        problems.append(f"the fault was {f.get('name')} on {f.get('car')}, not {FAULT} on {camera}")
    if not (a6._num(f.get("wall")) and a6._num(close.get("wall")) and f["wall"] >= close["wall"]):
        problems.append(f"the fault (wall {f.get('wall')}) did not start after the close (wall {close.get('wall')})")
    return problems


def exec_blocked_problems(doc, fault, camera, car, label):
    export, mission, problems = _mission_common(doc, label)
    problems = fault_problems(fault, camera) + problems
    if mission is None:
        return problems
    reason = str((mission.get("outcome") or {}).get("reason"))
    if mission.get("status") != "blocked" or not all(w in reason for w in BLOCK_WORDS):
        problems.append(f"the mission is {mission.get('status')} ({reason!r}), not blocked on an uncertain outcome "
                        f"with no automatic retry")
    picks = _picks(export)
    if len(picks) != 1:
        problems.append(f"{len(picks)} {PICK} attempts: a pick after uncertain is retried without new evidence"
                        if len(picks) > 1 else f"no {PICK} attempt")
    for pick in picks[:1]:
        end = _terminal(export, pick["attempt_id"]) or {}
        code = (end.get("error") or {}).get("code") if isinstance(end.get("error"), dict) else None
        if (end.get("status"), code) != ("uncertain", UNCERTAIN_PICK) or pick.get("robot_id") != car:
            problems.append(f"the pick on {pick.get('robot_id')} ended {end.get('status')} {code}, not uncertain "
                            f"{UNCERTAIN_PICK} on {car}")
    held = _held_records(export, car, label)
    if held:
        problems.append(f"the world records {[o['object_id'] for o in held]} held_by {car} after an uncertain pick")
    return problems


def exec_blocked_lines(doc, fault, car):
    export = _export(doc)
    mission = export["mission"]
    f, close = fault["fault"], fault["close"]
    return [*_head(doc, mission),
            f"  fault: {f['name']} on {f['car']} for {f['duration_s']} s at wall {f['wall']:.3f}, "
            f"{f['wall'] - close['wall']:.3f} s after {car}'s close (simulated t {close.get('t')})",
            *_revision_lines(mission), *_attempt_lines(export),
            f"  nothing held_by {car} in the world",
            f"  mission {mission.get('status')}: {(mission.get('outcome') or {}).get('reason')}"]


# ------------------------------------------------------------------------------------------- the CLI


def cmd_marks_gone(args):
    doc, problems = read_json(args.truth)
    problems = problems or marks_problems(doc, args.prefix)
    return _judge("MARKS GONE", problems, lambda: marks_lines(doc))


def cmd_trials(args):
    rows, problems = load_trials(args.trials)
    problems = problems + trials_problems(rows, args.car, args.picks, args.places)
    return _judge("TRIALS", problems, lambda: trials_lines(rows, args.car),
                  f" ({args.picks} picks, {args.places} places)")


def cmd_peer_log(args):
    lines, problems = _read_log(args.log)
    problems = problems or peer_log_problems(lines, args.source, args.car)
    return _judge("PEER LOG", problems, lambda: peer_log_lines(lines))


def cmd_report(args):
    doc, problems = read_json(args.fleet)
    problems = problems or report_problems(doc, args.car, args.verifiable, args.unverifiable)
    return _judge("REPORT", problems, lambda: report_lines(doc, args.car))


def cmd_exec_pick(args):
    doc, problems = read_json(args.file)
    problems = problems or exec_pick_problems(doc, args.camera, args.car, args.label)
    return _judge("EXEC PICK", problems, lambda: exec_pick_lines(doc, args.car, args.label))


def cmd_exec_blocked(args):
    doc, p1 = read_json(args.file)
    fault, p2 = read_json(args.fault)
    problems = p1 + p2 or exec_blocked_problems(doc, fault, args.camera, args.car, args.label)
    return _judge("EXEC BLOCKED", problems, lambda: exec_blocked_lines(doc, fault, args.car))


def main(argv=None):
    parser = argparse.ArgumentParser(prog="a11_checks.py", description="Phase A11 self-check judges.")
    sub = parser.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("marks-gone")
    c.add_argument("--prefix", default="mark_")
    c.add_argument("truth")
    c = sub.add_parser("trials")
    c.add_argument("--car", required=True)
    c.add_argument("--picks", type=int, required=True)
    c.add_argument("--places", type=int, required=True)
    c.add_argument("trials", help="a JSON list of trials; each names its outcome and truth relative to this file")
    c = sub.add_parser("peer-log")
    c.add_argument("--source", required=True)
    c.add_argument("--car", required=True)
    c.add_argument("log")
    c = sub.add_parser("report")
    c.add_argument("--car", required=True)
    c.add_argument("--verifiable", action="append", default=[])
    c.add_argument("--unverifiable", action="append", default=[])
    c.add_argument("fleet")
    for name in ("exec-pick", "exec-blocked"):
        c = sub.add_parser(name)
        c.add_argument("--camera", required=True)
        c.add_argument("--car", required=True)
        c.add_argument("--label", required=True)
        if name == "exec-blocked":
            c.add_argument("--fault", required=True, help="the a11_probe fault-on-close record")
        c.add_argument("file", help="exec_e2e evidence")
    args = parser.parse_args(argv)
    return {"marks-gone": cmd_marks_gone, "trials": cmd_trials, "peer-log": cmd_peer_log, "report": cmd_report,
            "exec-pick": cmd_exec_pick, "exec-blocked": cmd_exec_blocked}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
