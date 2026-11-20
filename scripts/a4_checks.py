#!/usr/bin/env python3
"""Phase A4 judges and probes (the laptop self-check, scripts/a4_selfcheck.sh). Each judge prints its evidence and
ends with `<NAME>: PASS` or `<NAME>: FAIL - why`; exit 0 / 1. Robot ids come from the exports and the fleet file.

    a4_checks.py judge-route <export.json> --expect clear|blocked
    a4_checks.py judge-image <export.json>
    a4_checks.py judge-inspect <export.json> --expect seen|absent [--id ID --location LOC]
    a4_checks.py judge-stale <export.json> --source llm|fallback
    a4_checks.py plans [--seconds S] [--out FILE]       the step plans on /<id>/agent/plan (Hive domain, rclpy)
    a4_checks.py record-scans <robot_id> <route_id> --name clear|blocked --out FILE [--n 5]
"""
import argparse
import json
import os
import sys
from pathlib import Path

import fleet

ROOT = fleet.DEFAULT_ROOT
_AGENT = str(ROOT / "hive_agent")
if _AGENT not in sys.path:
    sys.path.insert(0, _AGENT)


def _load(path):
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    return doc, doc.get("export", doc)


def _events(export, skill):
    attempts = {a["attempt_id"]: a for a in export.get("attempts", [])}
    out = []
    for ev in export.get("events", []):
        att = attempts.get(ev["attempt_id"])
        if att and att["envelope"]["skill"] == skill and ev["status"] in ("succeeded", "failed", "uncertain",
                                                                            "rejected", "canceled"):
            out.append((att, ev))
    return out


def _verdict(name, problems, evidence):
    for line in evidence:
        print(line)
    if problems:
        print(f"{name}: FAIL - " + "; ".join(problems))
        return 1
    print(f"{name}: PASS")
    return 0


def _label(doc):
    return [f"run label: {doc.get('label')} (profile {doc.get('profile')}, command {doc.get('command')!r})"]


def judge_route(path, expect):
    doc, export = _load(path)
    ev = _events(export, "scan_route")
    problems, evidence = [], _label(doc)
    if len(ev) != 1:
        return _verdict("ROUTE", [f"{len(ev)} terminal scan_route events, 1 expected"], evidence)
    att, e = ev[0]
    route = att["envelope"]["params"]["route_id"]
    evidence += [f"scan_route {att['attempt_id']} on {att['robot_id']}: {e['status']} result {json.dumps(e['result'])}",
                 f"observations {json.dumps(e['observations'])}"]
    world = export.get("world", {}).get("routes", [])
    evidence.append(f"observed world routes: {json.dumps(world)}")
    if e["status"] != "succeeded":
        problems.append(f"status {e['status']}")
    if (e.get("result") or {}).get("status") != expect:
        problems.append(f"result status {(e.get('result') or {}).get('status')} != {expect}")
    if [o["kind"] for o in e["observations"]] != [f"route_{expect}"]:
        problems.append(f"observation kinds {[o['kind'] for o in e['observations']]} != route_{expect}")
    beliefs = [b for b in world if isinstance(b, dict) and b.get("route_id") == route and b.get("fresh")]
    status = beliefs[-1].get("status") if beliefs else None
    if status != expect:
        problems.append(f"observed world {route} {status} != {expect}")
    return _verdict("ROUTE", problems, evidence)


def judge_image(path):
    doc, export = _load(path)
    ev = _events(export, "capture_image")
    evidence = _label(doc)
    if len(ev) != 1:
        return _verdict("IMAGE", [f"{len(ev)} terminal capture_image events, 1 expected"], evidence)
    att, e = ev[0]
    problems = []
    evidence += [f"capture_image {att['attempt_id']}: {e['status']} result {json.dumps(e['result'])}",
                 f"observations {json.dumps(e['observations'])}"]
    ref = (e.get("result") or {}).get("image_ref", "")
    file = Path(ref[len("file://"):]) if ref.startswith("file://") else None
    evidence.append(f"image file {file}: {'exists, ' + str(file.stat().st_size) + ' bytes' if file and file.is_file() else 'MISSING'}")
    images = export.get("world", {}).get("images", [])
    evidence.append(f"observed world images: {json.dumps(images)}")
    if e["status"] != "succeeded":
        problems.append(f"status {e['status']}")
    if not (file and file.is_file() and file.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"):
        problems.append("no PNG at image_ref")
    if not images:
        problems.append("the Executive accepted no image observation")
    return _verdict("IMAGE", problems, evidence)


def judge_inspect(path, expect, oid=None, location=None):
    doc, export = _load(path)
    ev = _events(export, "inspect_area")
    evidence = _label(doc)
    if len(ev) != 1:
        return _verdict("INSPECT", [f"{len(ev)} terminal inspect_area events, 1 expected"], evidence)
    att, e = ev[0]
    problems = []
    evidence += [f"inspect_area {att['attempt_id']} {json.dumps(att['envelope']['params'])}: {e['status']} result "
                 f"{json.dumps(e['result'])}", f"observations {json.dumps(e['observations'])}"]
    world = export.get("world", {})
    evidence.append(f"observed world objects: {json.dumps(world.get('objects'))} absences: "
                    f"{json.dumps(world.get('absences'))}")
    kinds = [o["kind"] for o in e["observations"]]
    if e["status"] != "succeeded":
        problems.append(f"status {e['status']}")
    if expect == "seen":
        seen = [o for o in e["observations"] if o["kind"] == "object_seen" and o["entity_id"] == oid]
        if not seen:
            problems.append(f"no object_seen {oid}")
        elif seen[0].get("location_id") != location:
            problems.append(f"{oid} at {seen[0].get('location_id')}, expected {location}")
    elif kinds != ["object_absent"]:
        problems.append(f"observation kinds {kinds} != ['object_absent']")
    return _verdict("INSPECT", problems, evidence)


def judge_stale(path, source):
    doc, export = _load(path)
    ev = _events(export, "scan_route")
    evidence = _label(doc)
    if len(ev) != 1:
        return _verdict("STALE", [f"{len(ev)} terminal scan_route events, 1 expected"], evidence)
    att, e = ev[0]
    problems = []
    evidence += [f"scan_route {att['attempt_id']}: {e['status']} error {json.dumps(e.get('error'))}",
                 f"result {json.dumps(e.get('result'))}", f"observations {json.dumps(e['observations'])}"]
    log_path = ROOT / "runs" / export["run_id"] / f"{att['attempt_id']}.jsonl"
    lines = [json.loads(x) for x in log_path.read_text(encoding="utf-8").splitlines()] if log_path.is_file() else []
    evidence.append(f"attempt log {log_path} ({len(lines)} lines)")
    for line in lines:
        if line["kind"] in ("plan", "step_failed", "options", "llm_call", "choice", "outcome"):
            shown = {k: v for k, v in line.items() if k not in ("ts",)}
            if line["kind"] == "plan":
                shown = {"planner": line["plan"]["planner"], "rationale": line["plan"]["rationale"],
                         "steps": [s["primitive"] for s in line["plan"]["steps"]], "problems": line["problems"]}
            evidence.append(f"  {line['kind']}: {json.dumps(shown, default=str)[:600]}")
    if e["status"] != "failed" or (e.get("error") or {}).get("code") != "SENSOR_STALE":
        problems.append(f"result {e['status']} {(e.get('error') or {}).get('code')}, expected failed SENSOR_STALE")
    if e["observations"]:
        problems.append("a stale scan reported observations")
    if not any(x["kind"] == "options" and [o["option_id"] for o in x["options"]] == ["reread_after_1s", "report_failed"]
               for x in lines):
        problems.append("no options [reread_after_1s, report_failed] logged")
    choices = [x for x in lines if x["kind"] == "choice"]
    if len(choices) != 1 or choices[0]["source"] != source:
        problems.append(f"choice source {[c['source'] for c in choices]}, expected [{source}]")
    if source == "llm" and not any(x["kind"] == "llm_call" and x.get("model") for x in lines):
        problems.append("no llm_call with a model id logged")
    if (e.get("result") or {}).get("recovery", {}).get("source") != source:
        problems.append("result.recovery.source does not match")
    return _verdict("STALE", problems, evidence)


def capture_plans(seconds, out):
    """Every step plan the instances published (transient local: the last 10 per robot reach a late subscriber)."""
    import rclpy
    from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
    from std_msgs.msg import String
    from hive_agent.body import load_body
    from hive_agent.skills import step_plan as sp

    profile = fleet.resolve_profile(os.environ, ROOT / ".env")
    robots = [r["id"] for r in fleet.load_fleet(ROOT / f"fleet.{profile}.yaml")["robots"]]
    rclpy.init()
    node = rclpy.create_node("a4_plan_probe")
    got = []
    qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)
    for rid in robots:
        node.create_subscription(String, f"/{rid}/agent/plan", lambda m, rid=rid: got.append((rid, m.data)), qos)
    import time
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        rclpy.spin_once(node, timeout_sec=0.1)
    node.destroy_node()
    rclpy.shutdown()
    problems, by_skill, evidence = [], {}, [f"{len(got)} plans received on /<id>/agent/plan ({', '.join(robots)})"]
    for rid, text in got:
        plan = sp.StepPlan.model_validate_json(text)
        body = load_body(ROOT / "robots", rid, profile)
        bad = sp.plan_problems(plan, body)
        if bad:
            problems.append(f"{rid} {plan.attempt_id}: {bad}")
        by_skill.setdefault(plan.skill, (rid, plan))
    for skill, (rid, plan) in sorted(by_skill.items()):
        evidence.append(f"/{rid}/agent/plan {skill}: {json.dumps(plan.as_json(), sort_keys=True)}")
    for skill in ("scan_route", "capture_image", "inspect_area"):
        if skill not in by_skill:
            problems.append(f"no {skill} plan")
    if out:
        Path(out).write_text(json.dumps([{"robot_id": r, "plan": json.loads(t)} for r, t in got], indent=1),
                             encoding="utf-8")
    return _verdict("PLANS", problems, evidence)


def record_scans(robot_id, route_id, name, out, n):
    """n scans of the robot's lidar (AgenticROS) into the fixture FILE, next to the route's taught entry."""
    import asyncio
    from hive_agent.body import load_body
    from hive_agent.core.instance import default_car_factory
    from hive_agent.teach import store

    profile = fleet.resolve_profile(os.environ, ROOT / ".env")
    body = load_body(ROOT / "robots", robot_id, profile)
    entry = store.load_view(ROOT, profile).teach.route(route_id, robot_id)
    if entry is None:
        print(f"RECORD: FAIL - {route_id} is not taught for {robot_id}")
        return 1
    log_dir = ROOT / "runs" / "scratch" / "a4"
    log_dir.mkdir(parents=True, exist_ok=True)

    from hive_agent.skills import reading

    async def grab():  # n NEW messages: AgenticROS returns the latest one
        async with default_car_factory(ROOT, robot_id, profile, body, log_dir, os.environ)() as client:
            got = []
            for _ in range(n):
                after = reading.stamp_of(got[-1]) if got else None
                got.append((await reading.read_newer(client, entry.topic, "sensor_msgs/msg/LaserScan", 2000,
                                                     after=after)).message)
            return got
    scans = asyncio.run(grab())
    path = Path(out)
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    doc.update({"note": f"EMULATED scans recorded from the {profile} emulator by scripts/a4_checks.py record-scans; "
                        f"not hardware", "profile": profile,
                "route": entry.model_dump(mode="json"), name: scans})
    path.write_text(json.dumps(doc), encoding="utf-8")
    print(f"RECORD: {n} {name} scans of {robot_id} {route_id} -> {path}")
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(prog="a4_checks.py")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("judge-route")
    r.add_argument("export")
    r.add_argument("--expect", required=True, choices=("clear", "blocked"))
    i = sub.add_parser("judge-image")
    i.add_argument("export")
    s = sub.add_parser("judge-inspect")
    s.add_argument("export")
    s.add_argument("--expect", required=True, choices=("seen", "absent"))
    s.add_argument("--id")
    s.add_argument("--location")
    t = sub.add_parser("judge-stale")
    t.add_argument("export")
    t.add_argument("--source", required=True, choices=("llm", "fallback"))
    pl = sub.add_parser("plans")
    pl.add_argument("--seconds", type=float, default=3.0)
    pl.add_argument("--out")
    rec = sub.add_parser("record-scans")
    rec.add_argument("robot_id")
    rec.add_argument("route_id")
    rec.add_argument("--name", required=True, choices=("clear", "blocked"))
    rec.add_argument("--out", required=True)
    rec.add_argument("--n", type=int, default=5)
    a = p.parse_args(argv)
    if a.cmd == "judge-route":
        return judge_route(a.export, a.expect)
    if a.cmd == "judge-image":
        return judge_image(a.export)
    if a.cmd == "judge-inspect":
        return judge_inspect(a.export, a.expect, a.id, a.location)
    if a.cmd == "judge-stale":
        return judge_stale(a.export, a.source)
    if a.cmd == "plans":
        return capture_plans(a.seconds, a.out)
    return record_scans(a.robot_id, a.route_id, a.name, a.out, a.n)


if __name__ == "__main__":
    sys.exit(main())
