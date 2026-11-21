#!/usr/bin/env python3
"""The judges of the Phase A6 laptop self-check (scripts/a6_selfcheck.sh). Each reads evidence files and prints
PASS or FAIL with the reasons; the self-check shows every judge refusing a deliberately bad case before a real one.

    a6_checks.py cancel-probe DIR     a scripts/a6_cancel_probe.sh output: the positive control canceled its goal;
                                      mission_cancel found the running mission; run_mission ended cancelled; the
                                      action server saw the cancel within CANCEL_REACH_S of mission_cancel and the
                                      probe's goal ended CANCELED (not SUCCEEDED)
Exit status: 0 PASS, 1 FAIL, 2 usage.
"""
import argparse
import json
import sys
from pathlib import Path

CANCEL_REACH_S = 1.0  # mission_cancel -> the action server's cancel callback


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


def _verdict(name, problems, detail=""):
    if problems:
        for p in problems:
            print(f"  FAIL  {p}")
        print(f"{name}: FAIL ({len(problems)} problems)")
        return 1
    print(f"{name}: PASS{detail}")
    return 0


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
    c = sub.add_parser("cancel-probe")
    c.add_argument("dir")
    args = parser.parse_args(argv)
    return {"cancel-probe": cmd_cancel_probe}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
