#!/usr/bin/env python3
"""exec_e2e: one mission end to end through the Executive's HTTP API (BASELINE planner, never an LLM planner).

    exec_e2e.py --command "check the corridor" [--planner baseline] [--exec URL] [--out FILE]
                [scene, laptop only: --emu-reset --add-obstacle JSON --remove-obstacle ID --place-block JSON
                 --remove-block ID] [--fault NAME --fault-car ID --fault-duration S] [--clear-faults-after]
                [--timeout S] [--approve-stages]

Steps: the mission's terminal statuses from the pinned Hive commit (backend/hive_exec/executive.py TERMINAL_MISSION,
read with git show: answered included); GET /api/exec/health; POST /api/exec/reset {world: "fixed"} (one mission per
run; the agents adopt the new run id; never a random world or a seed); GET /api/exec/state until gateway.fleet
carries the fleet report, whose evidence must be the profile's (laptop emulated, desktop real) or the run is refused
before any mission; the scene through the emulator control channel (laptop only: emulator truth is set up here,
never shown to an agent); POST /api/exec/missions {command, planner}; wait for revision 1 awaiting approval; --fault
(laptop) is started right before the approval, so the agent accepts with a fresh cached health and meets the fault
in its own steps; POST /api/exec/revisions/1/approve {proposal_hash}; poll GET /api/exec/state until the mission is
terminal or a later revision waits for approval; with --approve-stages a later revision of kind continuation (the
mission's next stage, awaiting_approval) is approved the same way and the wait goes on, while any other kind (a
recovery, an edit, ...) or an invalid revision is never approved here and ends the run; GET /api/exec/export -> --out
(with the approved revisions).

Every run is labelled with the profile (EMULATED on the laptop, REAL on the desktop) and BASELINE, in the first
printed line and in the saved file, which also records the export's gateway.fleet and its evidence (as the
Executive tags maps: simulated unless a hive_agent report says emulated or real). Exit status: 0 the mission
ended (whatever its outcome), 1 a step failed, 2 usage."""
import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import contract_diff as cd
import fleet

DEFAULT_EXEC = "http://127.0.0.1:8788"
HTTP_TIMEOUT_S = 20.0
POLL_S = 0.25
FLEET_WAIT_S = 15.0  # the gateway's fleet report after a reset (it comes with a status reply)
PROFILE_EVIDENCE = {"laptop": "emulated", "desktop": "real"}
AGENT_KIND = "hive_agent"  # backend/hive_exec/fleet_report.py AGENT_KIND


class E2EError(Exception):
    pass


def http(method, url, payload=None, timeout=HTTP_TIMEOUT_S):
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, method=method,
                                 headers={"Content-Type": "application/json", "Accept": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")[:400]
        raise E2EError(f"{method} {url}: HTTP {exc.code}: {body}") from None
    except (urllib.error.URLError, OSError, ValueError) as exc:
        raise E2EError(f"{method} {url}: {type(exc).__name__}: {getattr(exc, 'reason', exc)}") from None


def terminal_statuses(source=None):
    """The mission statuses that end a mission, from the pinned Hive commit's executive.py TERMINAL_MISSION."""
    try:
        src = source or cd.pinned_source()
    except cd.SourceError as exc:
        raise E2EError(f"the pinned Hive commit: {exc}") from None
    values = cd.set_values(src.read(cd.EXECUTIVE), "TERMINAL_MISSION")
    if not values:
        raise E2EError(f"no TERMINAL_MISSION in {cd.EXECUTIVE} of {src.label}")
    return frozenset(values)


def evidence_of(fleet_block):
    """The evidence the Executive gives this fleet's results (shared_map.map_evidence): fail safe simulated."""
    if fleet_block and fleet_block.get("kind") == AGENT_KIND and fleet_block.get("evidence") in ("emulated", "real"):
        return fleet_block["evidence"]
    return "simulated"


def label_of(profile, planner):
    return f"{'EMULATED' if profile == 'laptop' else 'REAL'} {planner.upper()}"


def scene_ops(args):
    """emu_ctl argv lists for the scene options, in order."""
    ops = [["reset"]] if args.emu_reset else []
    ops += [["remove-obstacle", i] for i in args.remove_obstacle]
    ops += [["add-obstacle", j] for j in args.add_obstacle]
    ops += [["remove-block", i] for i in args.remove_block]
    ops += [["place-block", j] for j in args.place_block]
    return ops


def emu(argv, root):
    import emu_ctl
    code = emu_ctl.main(["--root", str(root)] + argv)
    if code != 0:
        raise E2EError(f"emu_ctl {' '.join(argv)}: exit {code}")


def mission_of(state):
    m = state.get("mission")
    if m is None:
        raise E2EError("the Executive has no mission")
    return m


def wait_for(get_state, pred, timeout, what):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        state = get_state()
        if pred(state):
            return state
        time.sleep(POLL_S)
    raise E2EError(f"timed out after {timeout:g} s waiting for {what}")


def excerpt(export):
    """The lines worth pasting: mission, each task, every observation the Executive accepted, the observed world."""
    m = export.get("mission") or {}
    lines = [f"mission {m.get('mission_id')} {m.get('status')}: {json.dumps(m.get('outcome'))}"]
    for rev in m.get("revisions", []):
        lines.append(f"revision {rev['revision']} ({rev['kind']}, {rev['status']}) planner {rev['planner']['label']}")
        for task in rev["tasks"]:
            rt = rev.get("runtime", {}).get(task["task_id"], {})
            lines.append(f"  {task['task_id']} {task['robot_id']} {task['skill']} {json.dumps(task['action'])} -> "
                         f"{rt.get('state')} result={json.dumps(rt.get('result'))} error={json.dumps(rt.get('error'))}")
    for ev in export.get("events", []):
        if ev.get("status") in ("succeeded", "failed", "uncertain", "rejected", "canceled"):
            lines.append(f"event {ev['attempt_id']} {ev['robot_id']} {ev['status']} error={json.dumps(ev.get('error'))}")
            for obs in ev.get("observations", []):
                lines.append(f"  observation {json.dumps(obs, sort_keys=True)}")
    world = export.get("world", {})
    for key in ("routes", "objects", "absences", "images"):
        if key in world:
            lines.append(f"world.{key}: {json.dumps(world[key], sort_keys=True)}")
    return lines


def run(args, root, out):
    profile = fleet.resolve_profile(os.environ, root / ".env")
    label = label_of(profile, args.planner)
    say = lambda text: print(text, file=out, flush=True)  # noqa: E731
    say(f"{label} | command {args.command!r} | profile {profile} | Executive {args.exec}")
    ops = scene_ops(args)
    if (ops or args.fault) and profile != "laptop":
        raise E2EError("scene and fault options need the emulator (laptop); on the desktop set the scene by hand")
    terminal = terminal_statuses()
    say(f"terminal mission statuses (pinned executive): {sorted(terminal)}")
    base = args.exec.rstrip("/") + "/api/exec"
    get_state = lambda: http("GET", base + "/state")  # noqa: E731
    health = http("GET", base + "/health")
    say(f"executive: {json.dumps(health)}")
    for op in ops:
        emu(op, root)
        say(f"scene: emu_ctl {' '.join(op)}")
    state = http("POST", base + "/reset", {"world": "fixed"})
    say(f"reset: run {state['run_id']}, gateway {json.dumps(state['gateway'], sort_keys=True)}")
    try:
        state = wait_for(get_state, lambda s: (s.get("gateway") or {}).get("fleet"), FLEET_WAIT_S, "gateway.fleet")
    except E2EError:
        raise E2EError(f"no gateway.fleet after {FLEET_WAIT_S:g} s: no agent fleet report, refusing to label the "
                       f"run {label}") from None
    evidence = evidence_of(state["gateway"]["fleet"])
    say(f"fleet: {json.dumps(state['gateway']['fleet'], sort_keys=True)} -> evidence {evidence}")
    if evidence != PROFILE_EVIDENCE[profile]:
        raise E2EError(f"gateway.fleet evidence {evidence}, but profile {profile} runs are "
                       f"{PROFILE_EVIDENCE[profile]}: refusing to label the run {label}")
    http("POST", base + "/missions", {"command": args.command, "planner": args.planner})
    state = wait_for(get_state, lambda s: mission_of(s)["status"] in terminal | {"awaiting_approval"},
                     args.timeout, "the proposal")
    m = mission_of(state)
    say(f"mission {m['mission_id']}: {m['status']}")
    timing, approvals = {}, []
    if m["status"] == "awaiting_approval":
        rev = m["revisions"][-1]
        say(f"proposal rev {rev['revision']} {rev['proposal_hash']}: {rev['proposal']['summary']} "
            f"tasks {[(t['task_id'], t['robot_id'], t['skill']) for t in rev['tasks']]}")
        if args.fault:
            emu(["fault", args.fault] + (["--car", args.fault_car] if args.fault_car else [])
                + ["--duration", f"{args.fault_duration:g}"], root)
            timing["fault_active"] = time.time()
            say(f"fault: {args.fault} on {args.fault_car or 'every car'} (emulator control channel)")
        http("POST", f"{base}/revisions/{rev['revision']}/approve", {"proposal_hash": rev["proposal_hash"]})
        timing["approved"] = time.time()
        approvals.append({"revision": rev["revision"], "kind": rev["kind"], "proposal_hash": rev["proposal_hash"]})
        say(f"approved rev {rev['revision']}" + (f" {timing['approved'] - timing['fault_active']:.3f} s after the "
                                                 f"fault" if "fault_active" in timing else ""))
        while True:
            last = approvals[-1]["revision"]

            def settled(s):
                mm = mission_of(s)
                later_wait = mm["status"] == "awaiting_approval" and mm["revisions"][-1]["revision"] > last
                return mm["status"] in terminal or later_wait
            state = wait_for(get_state, settled, args.timeout, "the mission to end")
            m = mission_of(state)
            if m["status"] != "awaiting_approval":
                say(f"mission {m['mission_id']}: {m['status']}")
                break
            nxt = m["revisions"][-1]
            if not (args.approve_stages and nxt["kind"] == "continuation" and nxt["status"] == "awaiting_approval"):
                say(f"mission {m['mission_id']}: {m['status']} (a {nxt['kind']} revision waits; not approved here: "
                    f"status {nxt['status']}" + ("" if args.approve_stages else ", no --approve-stages") + ")")
                break
            tasks = [(t["task_id"], t["robot_id"], t["skill"]) for t in nxt["tasks"]]
            say(f"proposal rev {nxt['revision']} {nxt['proposal_hash']} ({nxt['kind']}): "
                f"{nxt['proposal']['summary']} tasks {tasks}")
            http("POST", f"{base}/revisions/{nxt['revision']}/approve", {"proposal_hash": nxt["proposal_hash"]})
            approvals.append({"revision": nxt["revision"], "kind": nxt["kind"], "proposal_hash": nxt["proposal_hash"]})
            say(f"approved rev {nxt['revision']} ({nxt['kind']})")
    if args.fault and args.clear_faults_after:
        emu(["clear-faults"], root)
        say("faults cleared")
    export = http("GET", base + "/export")
    fleet_block = (export.get("gateway") or {}).get("fleet")
    doc = {"label": label, "profile": profile, "planner": args.planner, "command": args.command,
           "fleet": fleet_block, "evidence": evidence_of(fleet_block),
           "scene": [" ".join(op) for op in ops], "fault": args.fault, "timing": timing,
           "approve_stages": args.approve_stages, "approvals": approvals, "export": export}
    path = Path(args.out) if args.out else root / "runs" / "e2e" / f"{time.strftime('%Y%m%dT%H%M%S')}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=1, sort_keys=True), encoding="utf-8")
    say(f"--- export excerpt ({label}) ---")
    for line in excerpt(export):
        say(line)
    say(f"export: {path} (gateway.fleet evidence {doc['evidence']})")
    if doc["evidence"] != PROFILE_EVIDENCE[profile]:
        raise E2EError(f"the export's gateway.fleet evidence is {doc['evidence']}, not {PROFILE_EVIDENCE[profile]}")
    return 0


def _parser():
    p = argparse.ArgumentParser(prog="exec_e2e.py", description="One Executive mission end to end (BASELINE).")
    p.add_argument("--command", required=True)
    p.add_argument("--planner", default="baseline", choices=("baseline",),
                   help="baseline only: these runs never use an LLM planner")
    p.add_argument("--exec", default=DEFAULT_EXEC)
    p.add_argument("--out")
    p.add_argument("--root", default=str(fleet.DEFAULT_ROOT))
    p.add_argument("--timeout", type=float, default=120.0)
    p.add_argument("--emu-reset", action="store_true", help="laptop: the emulator back to the arena file first")
    p.add_argument("--add-obstacle", action="append", default=[], metavar="JSON")
    p.add_argument("--remove-obstacle", action="append", default=[], metavar="ID")
    p.add_argument("--place-block", action="append", default=[], metavar="JSON")
    p.add_argument("--remove-block", action="append", default=[], metavar="ID")
    p.add_argument("--fault", help="laptop: an emulator fault started right before the approval")
    p.add_argument("--fault-car", help="the car the fault covers")
    p.add_argument("--fault-duration", type=float, default=60.0, metavar="S",
                   help="simulated seconds the fault lasts (the emulator needs one; --clear-faults-after ends it)")
    p.add_argument("--clear-faults-after", action="store_true")
    p.add_argument("--approve-stages", action="store_true",
                   help="also approve each later revision of kind continuation (the next stage), never a recovery")
    return p


def main(argv=None, out=None):
    args = _parser().parse_args(argv)
    try:
        return run(args, Path(args.root), out or sys.stdout)
    except (E2EError, fleet.FleetError) as exc:
        print(f"exec_e2e: FAIL: {exc}", file=out or sys.stdout)
        return 1


if __name__ == "__main__":
    sys.exit(main())
