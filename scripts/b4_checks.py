#!/usr/bin/env python3
"""Phase B4 laptop gate judges (scripts/b4_selfcheck.sh). Test harness only: they read emulator truth (the control
channel) and the console transcript; no agent code ever does.

    b4_checks.py hidden <car> <block>                  exit 0 when the divider wall hides the block from the car's
                                                       camera (the segment camera -> block crosses the wall) and the
                                                       block is outside the first view (|bearing| > hfov / 2)
    b4_checks.py geo <car> <block>                     the block seen from the car (truth): bearing, front gap
    b4_checks.py judge --geo FILE --console FILE --source model|fallback [--stop-m M]
                                                       the run found the block and stopped facing it (truth), and the
                                                       console says FOUND with that source

Each judge prints PASS/FAIL lines and exits 0 / 1; --bad first shows it refusing a hand-made bad case (rule 2).
Judge slack (harness only, not agent values): TRUTH_BEARING_SLACK_DEG over approach.bearing_tol_deg (the detector's
box centre vs the block's true centre), TRUTH_RANGE_SLACK_M over stop_m + approach.range_tol_m (depth median of
the near face vs the true near face).
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(HERE), str(ROOT / "hive_agent")]

import a13_checks  # noqa: E402

TRUTH_BEARING_SLACK_DEG = 3.0
TRUTH_RANGE_SLACK_M = 0.05
TOUCH_GAP_M = 0.02      # the car's front this close to the block's near face counts as touching
# a console step line: "  3 [fallback] ..." or (B4.1) "  3 [model arc: gpt-oss-120b] ..." (the endpoint that answered)
STEP = re.compile(r"^\s+\d+ \[(model|fallback)(?: [^\]]*)?\] ")


def say(ok, item, text):
    print(f"{'PASS' if ok else 'FAIL'}  {item}: {text}", flush=True)
    return ok


def _policy():
    from hive_agent.policy import load_policy, policy_path
    return load_policy(policy_path(ROOT))


def _segments_cross(p, q, a, b):
    def orient(u, v, w):
        return (v[0] - u[0]) * (w[1] - u[1]) - (v[1] - u[1]) * (w[0] - u[0])
    return orient(p, q, a) * orient(p, q, b) < 0 and orient(a, b, p) * orient(a, b, q) < 0


def cmd_hidden(args):
    arena = a13_checks._arena()
    wall = next(w for w in arena.get("walls") or [] if w.get("id") == "divider")
    car = a13_checks._car(args.car)
    facts = a13_checks._facts(car, args.block)
    with a13_checks._control() as control:
        truth = control.truth()
    c, b = truth["cars"][args.car], truth["blocks"][args.block]
    cam = (c["x"] + facts["mount_x_m"] * math.cos(c["yaw"]), c["y"] + facts["mount_x_m"] * math.sin(c["yaw"]))
    behind = _segments_cross(cam, (b["x"], b["y"]), tuple(wall["from"]), tuple(wall["to"]))
    bearing = math.degrees(math.atan2(b["y"] - cam[1], b["x"] - cam[0]) - c["yaw"])
    bearing = (bearing + 180) % 360 - 180
    out_of_view = abs(bearing) > float(car.facts["camera.hfov_deg"]) / 2
    print(json.dumps({"camera": [round(v, 3) for v in cam], "block": [b["x"], b["y"]],
                      "wall": [wall["from"], wall["to"]], "behind_divider": behind,
                      "bearing_deg": round(bearing, 1), "out_of_first_view": out_of_view}))
    return 0 if behind and out_of_view else 1


def _console(path):
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    found = [ln for ln in text.splitlines() if ln.startswith("FOUND ")]
    ended = [ln for ln in text.splitlines() if ln.startswith(("NOT FOUND", "ENDED"))]
    agent = [ln for ln in text.splitlines() if ln.strip().startswith("agent: ")]
    steps = [ln for ln in text.splitlines() if STEP.match(ln)]
    return text, found, ended, agent, steps


def judge(geo, console_path, source, stop_m):
    pol = _policy()
    tol_b = pol.value("approach.bearing_tol_deg") + TRUTH_BEARING_SLACK_DEG
    _, found, _, agent, steps = _console(console_path)
    ok = True
    ok &= say(len(found) == 1, "console", found[0] if found else "no FOUND line")
    if found:
        ok &= say(f", {source}; image " in found[0], "source", f"the FOUND line names {source}")
    want = "no model configured" if source == "fallback" else "endpoints "   # B4.1: the chain, in the order tried
    ok &= say(bool(agent) and want in agent[0], "agent", agent[0].strip() if agent else "no agent line")
    labels = {STEP.match(s).group(1) for s in steps}
    ok &= say(labels == {source}, "steps", f"{len(steps)} steps labelled {sorted(labels)}")
    near_face = geo["front_gap_m"] + geo["half_length_m"] - geo["mount_x_m"] if geo.get("front_gap_m") is not None \
        else None
    ok &= say(geo.get("bearing_deg") is not None and abs(geo["bearing_deg"]) <= tol_b, "truth bearing",
              f"{geo.get('bearing_deg')} deg, tolerance {tol_b:g} (approach.bearing_tol_deg + "
              f"{TRUTH_BEARING_SLACK_DEG:g} judge slack)")
    lim = stop_m + pol.value("approach.range_tol_m") + TRUTH_RANGE_SLACK_M
    ok &= say(near_face is not None and near_face <= lim, "truth range",
              f"camera to the block's near face {near_face if near_face is None else round(near_face, 3)} m <= {lim:g}")
    ok &= say(geo.get("front_gap_m") is not None and geo["front_gap_m"] > TOUCH_GAP_M, "no contact",
              f"front gap {geo.get('front_gap_m')} m > {TOUCH_GAP_M:g}")
    return ok


def cmd_judge(args):
    geo = json.loads(Path(args.geo).read_text())
    if args.bad:
        geo = {**geo, "bearing_deg": 25.0}
        print("(bad case: the truth bearing set to 25 deg)")
    ok = judge(geo, args.console, args.source, args.stop_m)
    print("JUDGE: " + ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


def cmd_geo(args):
    car = a13_checks._car(args.car)
    facts = a13_checks._facts(car, args.block)
    with a13_checks._control() as control:
        geo = a13_checks.geometry(control.truth(), args.car, args.block, **facts)
    print(json.dumps({**geo, "mount_x_m": facts["mount_x_m"], "half_length_m": facts["half_length_m"]}))
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(prog="b4_checks.py")
    sub = parser.add_subparsers(dest="cmd", required=True)
    h = sub.add_parser("hidden")
    h.add_argument("car")
    h.add_argument("block")
    g = sub.add_parser("geo")
    g.add_argument("car")
    g.add_argument("block")
    j = sub.add_parser("judge")
    j.add_argument("--geo", required=True)
    j.add_argument("--console", required=True)
    j.add_argument("--source", required=True, choices=("model", "fallback"))
    j.add_argument("--stop-m", type=float, default=None)
    j.add_argument("--bad", action="store_true")
    args = parser.parse_args(argv)
    if args.cmd == "judge" and args.stop_m is None:
        args.stop_m = _policy().value("approach.stop_distance_m")
    return {"hidden": cmd_hidden, "geo": cmd_geo, "judge": cmd_judge}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
