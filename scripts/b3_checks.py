#!/usr/bin/env python3
"""Phase B3 laptop gate helpers and judges (scripts/b3_selfcheck.sh). Test harness only: they read emulator truth
and place the emulated car (the control channel, domain 99); no agent code ever does.

    b3_checks.py pose <x> <y> <yaw>                     place the camera robot (emulator set-pose)
    b3_checks.py truth --out FILE                       one truth snapshot of the camera robot
    b3_checks.py kill-vo --after S [--after-start]      stop the visual odometry's process group after S seconds
                                                        (--after-start: S seconds after the behaviour node logs its
                                                        next start, so the kill lands mid-move)
    b3_checks.py call <turn|drive> <value> [--expect CODE]   one behaviour through the robot's AgenticROS server
                                                        (the instance's client and port); --expect: a refusal code
    b3_checks.py judge-calib --self FILE                the self overlay against the emulator's own values
    b3_checks.py judge-turn --before F --after F --mission F --step N --tol DEG
    b3_checks.py judge-wall --after F --mission F --step N
    b3_checks.py judge-vo-lost --mission F --step N --after F --after2 F
    b3_checks.py judge-open-loop --before F --after F --mission F --step N

Each judge prints PASS/FAIL lines and exits 0 / 1. Run with --bad to see a judge refuse a hand-made bad case first
(rule 2).
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import signal
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(HERE), str(ROOT / "hive_agent"), str(ROOT / "hive_car_emulator")]

import fleet  # noqa: E402

CAR = "camera_01"  # isolation-ok: the B3 laptop gate's camera robot
TURN_TRUTH_TOL_DEG = 5.0          # the phase's gate: turn(90) ends within 5 deg of truth
WALL_UNDER_M, WALL_OVER_M = 0.03, 0.10   # the bumper's stop: no closer than margin - 3 cm, no farther than + 10 cm
CALIB_TAU_TOL_S = 0.05            # the motor lag recovered within 50 ms of the emulator's
CAMERA_TOL = {"camera.mount_z_m": 0.01, "camera.pitch_down_deg": 1.0, "camera.roll_deg": 1.0, "camera.mount_x_m": 0.02}
STOPPED_SPEED = 0.005             # wheels slower than this (m/s) stand (truth)


def control():
    from hive_car_emulator.control_client import EmulatorControl
    from emu_ctl import control_domain_id
    return EmulatorControl(control_domain_id(ROOT))


def car_truth(ctl):
    t = ctl.truth()
    return (t.get("cars") or t)[CAR] | {"t": t.get("t")}


def emu_values():
    import body
    facts = body.resolve(ROOT / "robots", CAR, "laptop", for_emulator=True)
    return {k: v["value"] for k, v in facts.items()}


def say(ok, item, text):
    print(f"{'PASS' if ok else 'FAIL'}  {item}: {text}", flush=True)
    return ok


def load(path):
    return json.loads(Path(path).read_text())


def dyaw_deg(a, b):
    return math.degrees(math.atan2(math.sin(b["yaw"] - a["yaw"]), math.cos(b["yaw"] - a["yaw"])))


# --------------------------------------------------------------------------------------------- judges


def judge_calib(self_doc, emu):
    """The overlay against the emulator's own values: floors to one ramp step, lag, camera pose, signs."""
    import yaml
    from hive_agent.policy import load_policy, policy_path
    pol = load_policy(policy_path(ROOT))
    facts = {k: v["value"] for k, v in (self_doc.get("facts") or {}).items()}
    fs, pmax, pstart = emu["drive.pwm_full_scale_mps"], emu["drive.pwm_max"], emu["drive.pwm_start"]
    base = emu["drive.wheel_base_m"]
    wheel_floor = pstart * fs / pmax                       # the lowest wheel speed whose PWM reaches pwm_start
    # B3: a w step is a pivot on one wheel (that wheel at w x b), so the turn floor is the wheel floor / b
    truth = {"deadband.v_start_mps": wheel_floor, "deadband.w_start_radps": wheel_floor / base}
    steps = {"deadband.v_start_mps": pol.value("calibration.ramp_v_step_mps"),
             "deadband.w_start_radps": pol.value("calibration.ramp_w_step_radps")}
    ok = True
    for key, true in truth.items():
        got = facts.get(key)
        ok &= say(got is not None and true <= got <= true + steps[key] + 1e-9, "c floor",
                  f"{key} {got} vs the emulator's {true:.4f} (one ramp step {steps[key]:g} above at most)")
    tau, true_tau = facts.get("drive.motor_time_constant_s"), emu["drive.motor_time_constant_s"]
    ok &= say(tau is not None and abs(tau - true_tau) <= CALIB_TAU_TOL_S, "c lag",
              f"drive.motor_time_constant_s {tau} vs the emulator's {true_tau} (within {CALIB_TAU_TOL_S} s)")
    for key, tol in CAMERA_TOL.items():
        got, true = facts.get(key), emu[key]
        ok &= say(got is not None and abs(got - true) <= tol, "c camera", f"{key} {got} vs {true} (within {tol})")
    ok &= say(facts.get("response.v_sign") == 1 and facts.get("response.w_sign") == 1, "c signs",
              f"v_sign {facts.get('response.v_sign')} w_sign {facts.get('response.w_sign')} (the emulator: +1, +1)")
    classes = {v["evidence"]["class"] for v in self_doc["facts"].values()}
    ok &= say(classes == {"self_measured"} and self_doc.get("profile") == "laptop", "c evidence",
              f"classes {sorted(classes)}, profile {self_doc.get('profile')}, body_digest "
              f"{str(self_doc.get('body_digest'))[:12]}")
    missing = [v["evidence"]["data"] for v in self_doc["facts"].values() if not (ROOT / v["evidence"]["data"]).exists()]
    ok &= say(not missing, "c raw data", f"every fact's raw data exists ({len(self_doc['facts'])} facts)"
              if not missing else f"missing {missing[:3]}")
    return ok


def step_of(mission, n):
    return mission["steps"][n]


def judge_turn(before, after, mission, n, tol):
    s = step_of(mission, n)
    true = dyaw_deg(before, after)
    ok = say(s["status"] == "succeeded" and s["mode"] == "closed_loop", "d status",
             f"{s['step']}: {s['status']} {s['mode']} (VO achieved {s['achieved']})")
    ok &= say(abs(true - s["target"]) <= tol, "d truth", f"{s['step']}: truth turned {true:+.2f} deg, target "
              f"{s['target']:+g} (within {tol} deg)")
    ok &= say(s["achieved"] is not None and abs(true - s["achieved"]) <= tol, "d VO",
              f"{s['step']}: VO {s['achieved']} vs truth {true:+.2f}")
    if s.get("camera") is not None:
        say(True, "d camera", f"{s['step']}: camera cross-check {s['camera']} deg (VO - camera {s.get('difference')})")
    return ok


def judge_wall(after, mission, n, margin, front_x):
    s = step_of(mission, n)
    gap = front_x - (after["x"] + emu_values()["body.length_m"] / 2)
    ok = say(s["status"] == "stopped" and s["reason"] == "bumper", "e status", f"{s['step']}: {s['status']} "
             f"({s['reason']}), VO {s['achieved']} m, bumper {json.dumps(s.get('bumper'))}")
    ok &= say(margin - WALL_UNDER_M <= gap <= margin + WALL_OVER_M, "e truth gap",
              f"the body's front stopped {gap:.3f} m from the wall (truth); margin {margin} m (policy) "
              f"-{WALL_UNDER_M} / +{WALL_OVER_M}")
    return ok


def judge_vo_lost(mission, n, after, after2):
    s = step_of(mission, n)
    ok = say(s["status"] == "failed" and s["reason"] == "vo_lost", "f status", f"{s['step']}: {s['status']} "
             f"({s['reason']}), VO had {s['achieved']}")
    still = max(abs(after["v_left"]), abs(after["v_right"])) < STOPPED_SPEED and \
        abs(after2["yaw"] - after["yaw"]) < math.radians(0.5)
    ok &= say(still, "f stopped", f"wheels {after['v_left']:+.4f}/{after['v_right']:+.4f} m/s, then "
              f"{math.degrees(after2['yaw'] - after['yaw']):+.2f} deg more (truth)")
    return ok


def judge_open_loop(before, after, mission, n):
    s = step_of(mission, n)
    true = dyaw_deg(before, after)
    ok = say(s["mode"] == "open_loop" and s["status"] == "unverified" and s["achieved"] is None, "g label",
             f"{s['step']}: mode {s['mode']}, status {s['status']}, achieved {s['achieved']} (nothing measured it)")
    say(True, "g truth", f"{s['step']}: the open-loop turn turned {true:+.2f} deg (truth; reported, not judged)")
    return ok


# --------------------------------------------------------------------------------------------- helpers


def newest_behavior_log(root=ROOT):
    """The behaviour node's log of the newest perception run (perception_up.sh starts the node with it)."""
    logs = sorted((root / "runs" / "perception").glob(f"*/{CAR}/behavior.log"), key=lambda p: p.stat().st_mtime)
    return logs[-1] if logs else None


def wait_for_start(log, skip, timeout_s, poll_s=0.05):
    """True once a line after the first `skip` lines of log is a behaviour start ("]: start "), False at timeout."""
    end = time.monotonic() + timeout_s
    while time.monotonic() < end:
        lines = log.read_text(encoding="utf-8", errors="replace").splitlines()[skip:]
        if any("]: start " in line for line in lines):
            return True
        time.sleep(poll_s)
    return False


def kill_vo(after_s, after_start=False, timeout_s=60.0):
    # B3: a fixed delay from the mission's launch raced its start-up (body, recorder discovery, the AgenticROS
    # client): twice the visual odometry died before the turn began, which then ran open loop (gate f on 973e60f)
    if after_start:
        log = newest_behavior_log()
        if log is None:
            print("no behaviour node log")
            return 1
        skip = len(log.read_text(encoding="utf-8", errors="replace").splitlines())
        if not wait_for_start(log, skip, timeout_s):
            print(f"no behaviour started within {timeout_s:g} s ({log})")
            return 1
    time.sleep(after_s)
    env = ROOT / "runs" / "perception" / f"{CAR}.env"
    pgid = None
    for line in env.read_text().splitlines():
        if line.startswith("VO_PGID="):
            pgid = int(line.split("=", 1)[1])
    if pgid is None:
        print("no VO_PGID")
        return 1
    os.killpg(pgid, signal.SIGKILL)
    print(f"killed the visual odometry (pgid {pgid}) {after_s:g} s after {'the behaviour started' if after_start else 'the call'}")
    return 0


async def call(kind, value, expect):
    from hive_agent.act import behavior as port
    from hive_agent.body import loader
    from hive_agent.core.instance import default_car_factory
    body = loader.load_body(ROOT / "robots", CAR, "laptop")
    log = ROOT / "runs" / "b3" / "agenticros"
    log.mkdir(parents=True, exist_ok=True)
    async with default_car_factory(ROOT, CAR, "laptop", body, log, os.environ)() as car:
        try:
            final = await port.run(car, kind, value, timeout_s=120)
        except port.BehaviorRefused as exc:
            print(json.dumps({"refused": exc.code, "error": str(exc)}))
            return 0 if expect == exc.code else 1
    print(json.dumps(final))
    return 0 if expect is None else 1


def main(argv=None):
    p = argparse.ArgumentParser(prog="b3_checks.py")
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("pose"); a.add_argument("x", type=float); a.add_argument("y", type=float); a.add_argument("yaw", type=float)
    a = sub.add_parser("truth"); a.add_argument("--out", required=True)
    a = sub.add_parser("kill-vo"); a.add_argument("--after", type=float, required=True)
    a.add_argument("--after-start", action="store_true")
    a = sub.add_parser("call"); a.add_argument("kind"); a.add_argument("value", type=float); a.add_argument("--expect")
    a = sub.add_parser("judge-calib"); a.add_argument("--self", dest="self_file", required=True); a.add_argument("--bad", action="store_true")
    for name in ("judge-turn", "judge-wall", "judge-vo-lost", "judge-open-loop"):
        a = sub.add_parser(name)
        a.add_argument("--before"); a.add_argument("--after"); a.add_argument("--after2"); a.add_argument("--mission")
        a.add_argument("--step", type=int, default=0); a.add_argument("--tol", type=float, default=TURN_TRUTH_TOL_DEG)
        a.add_argument("--margin", type=float); a.add_argument("--front-x", type=float); a.add_argument("--bad", action="store_true")
    args = p.parse_args(argv)
    if args.cmd == "pose":
        with control() as ctl:
            print(json.dumps(ctl.call("set_pose", car=CAR, x=args.x, y=args.y, yaw=args.yaw)))
        return 0
    if args.cmd == "truth":
        with control() as ctl:
            Path(args.out).write_text(json.dumps(car_truth(ctl)) + "\n")
        return 0
    if args.cmd == "kill-vo":
        return kill_vo(args.after, args.after_start)
    if args.cmd == "call":
        return asyncio.run(call(args.kind, args.value, args.expect))
    if args.cmd == "judge-calib":
        doc = __import__("yaml").safe_load(Path(args.self_file).read_text())
        if args.bad:   # rule 2: a commanded value written as if measured is refused
            doc["facts"]["deadband.v_start_mps"]["value"] = 0.05
            doc["facts"]["drive.motor_time_constant_s"]["value"] = 0.5
        return 0 if judge_calib(doc, emu_values()) else 1
    mission = load(args.mission)
    if args.bad:
        step = mission["steps"][args.step]
        step["status"], step["achieved"] = "succeeded", (step.get("target") or 0) + 30
    before = load(args.before) if args.before else None
    after = load(args.after) if args.after else None
    if args.cmd == "judge-turn":
        return 0 if judge_turn(before, after, mission, args.step, args.tol) else 1
    if args.cmd == "judge-wall":
        return 0 if judge_wall(after, mission, args.step, args.margin, args.front_x) else 1
    if args.cmd == "judge-vo-lost":
        return 0 if judge_vo_lost(mission, args.step, after, load(args.after2)) else 1
    if args.cmd == "judge-open-loop":
        return 0 if judge_open_loop(before, after, mission, args.step) else 1
    return 2


if __name__ == "__main__":
    sys.exit(main())
