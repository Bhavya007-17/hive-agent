#!/usr/bin/env python3
"""Judges of the A2 laptop self-check (stdlib only). Each reads saved raw output and says PASS or FAIL.

    python3 scripts/a2_checks.py action-info <robot>=<file>...      each `ros2 action info` shows exactly 1 server
    python3 scripts/a2_checks.py exec-state --state S --fleet F --log L --robots a,b,c [--health ROBOT=PREFIX]...
        the Executive's GET /api/exec/state (S) holds exactly these robots, gateway synapse and connected, the run
        of /hive/fleet_control status (F), each robot's health and available as the agents report them, never a
        battery value from the agents; its log (L) has no TypeError. --health also requires a robot's health to
        start with PREFIX (an agent-only string, so a stand-in gateway cannot pass).
    python3 scripts/a2_checks.py grep-empty <file>                  the rule-7 grep printed nothing

Exit status: 0 PASS, 1 FAIL, 2 usage.
"""
import argparse
import json
import re
import sys

_SERVERS = re.compile(r"^Action servers:\s*(\d+)\s*$", re.MULTILINE)


def action_info_problems(robot, text):
    """Problems of one `ros2 action info /<robot>/execute_skill` output; empty when exactly 1 server."""
    if f"Action: /{robot}/execute_skill" not in text:
        return [f"{robot}: the output is not `ros2 action info /{robot}/execute_skill`"]
    counts = _SERVERS.findall(text)
    if len(counts) != 1:
        return [f"{robot}: no single 'Action servers: N' line"]
    if int(counts[0]) != 1:
        return [f"{robot}: {counts[0]} action servers, want exactly 1"]
    return []


def exec_state_problems(state, fleet_status, log_text, robots, health_prefix=None):
    """Problems of the Executive's state against the agents' fleet_control status; empty when it agrees."""
    problems = []
    gateway = state.get("gateway") or {}
    if gateway.get("kind") != "synapse":
        problems.append(f"gateway kind is {gateway.get('kind')!r}, want 'synapse'")
    if gateway.get("connected") is not True:
        problems.append("gateway is not connected")
    if state.get("run_id") != fleet_status.get("run_id") or not state.get("run_id"):
        problems.append(f"Executive run {state.get('run_id')!r} != fleet_control run {fleet_status.get('run_id')!r}")
    seen = {r.get("state", {}).get("robot_id"): r.get("state", {}) for r in state.get("robots") or []}
    if sorted(seen) != sorted(robots):
        problems.append(f"Executive robots {sorted(seen)} != {sorted(robots)}")
    agents = fleet_status.get("robots") or {}
    for rid in robots:
        mine, theirs = seen.get(rid), agents.get(rid)
        if mine is None or theirs is None:
            problems.append(f"{rid}: missing in the Executive state or in fleet_control status")
            continue
        if "battery_pct" in theirs:
            problems.append(f"{rid}: the agent status carries battery_pct ({theirs['battery_pct']!r}); it is unmeasured")
        for key in ("health", "available"):
            if mine.get(key) != theirs.get(key):
                problems.append(f"{rid}: Executive {key} {mine.get(key)!r} != agent {key} {theirs.get(key)!r}")
    for rid, prefix in (health_prefix or {}).items():
        if not str(seen.get(rid, {}).get("health", "")).startswith(prefix):
            problems.append(f"{rid}: Executive health {seen.get(rid, {}).get('health')!r} does not start with {prefix!r}")
    bad = [line for line in log_text.splitlines() if "TypeError" in line]
    if bad:
        problems.append(f"the Executive log has {len(bad)} TypeError line(s): {bad[0][:200]}")
    return problems


def _verdict(name, problems):
    for p in problems:
        print(f"FAIL  {p}")
    print(f"{name}: {'PASS' if not problems else f'FAIL ({len(problems)} problems)'}")
    return 0 if not problems else 1


def _pair(text):
    key, sep, value = text.partition("=")
    if not (sep and key and value):
        raise argparse.ArgumentTypeError(f"expected KEY=VALUE, got {text!r}")
    return key, value


def main(argv=None):
    parser = argparse.ArgumentParser(prog="a2_checks.py")
    sub = parser.add_subparsers(dest="command", required=True)
    info = sub.add_parser("action-info")
    info.add_argument("pairs", nargs="+", type=_pair, metavar="ROBOT=FILE")
    ex = sub.add_parser("exec-state")
    ex.add_argument("--state", required=True)
    ex.add_argument("--fleet", required=True)
    ex.add_argument("--log", required=True)
    ex.add_argument("--robots", required=True)
    ex.add_argument("--health", action="append", type=_pair, default=[], metavar="ROBOT=PREFIX")
    grep = sub.add_parser("grep-empty")
    grep.add_argument("file")
    args = parser.parse_args(argv)
    try:
        if args.command == "action-info":
            problems = []
            for robot, path in args.pairs:
                text = open(path, encoding="utf-8").read()
                found = action_info_problems(robot, text)
                print(f"{'ok  ' if not found else 'FAIL'}  /{robot}/execute_skill: "
                      f"{_SERVERS.findall(text) or ['?']} server(s)")
                problems += found
            return _verdict("ACTION SERVERS", problems)
        if args.command == "exec-state":
            with open(args.state, encoding="utf-8") as f:
                state = json.load(f)
            with open(args.fleet, encoding="utf-8") as f:
                fleet_status = json.load(f)
            log_text = open(args.log, encoding="utf-8", errors="replace").read()
            robots = [r for r in args.robots.split(",") if r]
            return _verdict("EXECUTIVE STATE", exec_state_problems(state, fleet_status, log_text, robots,
                                                                   dict(args.health)))
        text = open(args.file, encoding="utf-8").read()
        return _verdict("RULE-7 GREP", [f"car id in the core: {line}" for line in text.splitlines() if line.strip()])
    except (OSError, ValueError) as exc:
        print(f"a2_checks.py: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
