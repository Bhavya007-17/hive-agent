#!/usr/bin/env python3
"""Phase A13 self-check drivers and judges (scripts/a13_selfcheck.sh): the camera-relative skills search_object and
approach_object, the camera epoch and the agent console, judged against emulator truth.

Emulator truth is a test-harness read (hive_car_emulator/world.py): the agent never sees it. The drivers record, the
judges are pure functions of the record (scripts/tests/test_a13_checks.py refuses hand-made bad evidence first). The
robot and block ids come from the command line (scripts/check_isolation.sh rule 4).

    a13_checks.py pose CAR X Y YAW_DEG          set the car's pose, exit 1 unless the truth shows it there
    a13_checks.py geo CAR BLOCK                 the truth geometry of one block from the car (JSON)
    a13_checks.py zone LABEL ZONE_ID            true / false: a free LABEL block inside the arena zone's rect
    a13_checks.py run --out EVID --car C --block B [--move-when-moved M --move-to X,Y | --cancel-file F
                      --cancel-when-moved M] -- <scripts/skill_goal.py arguments>
        runs the goal, samples the car's truth (TRUTH_PERIOD_S) and the guard's /cmd_vel in the car's domain, and
        at the trigger (the car M m from its start, wheels turning) moves the block out of view or touches the cancel
        file; keeps TAIL_S of truth after the goal ends.
    a13_checks.py judge KIND ...                search | absent | approach | lost | still | canceled | inspect |
                                                thresholds | console | report (exit 0 PASS, 1 FAIL)
"""
import argparse
import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = Path(__file__).resolve().parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

# b. The pilot thresholds (DECISIONS.md "A13: pilot thresholds", committed before the gated runs).
SEARCH_TOL_DEG = 4.0  # |truth bearing of the block from the camera| after a found search
STOP_ERR_M = 0.04  # |truth gap car front -> block near face - the taught standoff| after a reached approach

POSE_TOL_M = 0.005  # a set_pose that took: the truth within this of the asked pose ...
POSE_TOL_RAD = 0.01  # ... and this of the asked yaw
SEARCH_DRIFT_M = 0.02  # a search turns in place: the axle midpoint moves at most this (pilot: 1-3 mm)
STILL_SPAN_M = 0.01  # "no motion": the axle midpoint stays within this of where it began
LINEAR_EPS = 1e-6  # a /cmd_vel linear.x above this is a forward (or reverse) command
LOST_MARGIN_S = 0.5  # phase A13 d: the car stops within the guard's deadman + this after the block left
# a6_checks.py, the cancel precedent: a wheel above MOVING_MPS is motion, at or below STILL_MPS is rest, rest must
# hold STILL_HOLD_S, the car must move within MOVING_BEFORE_S before the trigger, a cancel stops within STOP_WITHIN_S.
MOVING_MPS, STILL_MPS, STILL_HOLD_S, MOVING_BEFORE_S, STOP_WITHIN_S = 0.02, 0.005, 2.0, 0.5, 1.0
TRUTH_PERIOD_S = 0.02  # the run driver's truth poll (the emulator steps at 50 Hz)
TAIL_S = 3.0  # truth kept after the goal ends: more than STILL_HOLD_S
NEW_SKILLS = ("search_object", "approach_object")
KEPT_SKILLS = ("inspect_area", "capture_image")
MOVED = "camera_moved"
THRESHOLDS_RE = re.compile(r"^- \d{4}-\d{2}-\d{2} A13: pilot thresholds\b.*?search centring tolerance "
                           r"([0-9.]+) deg\b.*?approach stop error ([0-9.]+) m\b", re.M)
DEADMAN_RE = re.compile(r"\bdeadman ([0-9]+(?:\.[0-9]+)?) s\b")


# ------------------------------------------------------------------------------------------------ geometry


def geometry(truth, car, block, mount_x_m, half_length_m, half_block_m):
    """The block seen from the car: bearing from the camera (degrees, + to the left), the gap from the car's front
    to the block's near face along the heading, the lateral offset. The block entries are None without the block."""
    c = truth["cars"][car]
    b = truth["blocks"].get(block)
    doc = {"car": [round(c["x"], 4), round(c["y"], 4), round(math.degrees(c["yaw"]), 2)],
           "blocked": bool(c.get("blocked")), "t": truth.get("t"), "block": None, "bearing_deg": None,
           "front_gap_m": None, "lateral_m": None}
    if b is None:
        return doc
    hx, hy = math.cos(c["yaw"]), math.sin(c["yaw"])
    cx, cy = c["x"] + mount_x_m * hx, c["y"] + mount_x_m * hy
    bearing = math.degrees(math.atan2(b["y"] - cy, b["x"] - cx) - c["yaw"])
    dx, dy = b["x"] - c["x"], b["y"] - c["y"]
    along, lateral = dx * hx + dy * hy, -dx * hy + dy * hx
    return {**doc, "block": [round(b["x"], 4), round(b["y"], 4)], "bearing_deg": round((bearing + 180) % 360 - 180, 2),
            "front_gap_m": round(along - half_length_m - half_block_m, 4), "lateral_m": round(lateral, 4)}


def _wrap(angle):
    return (angle + math.pi) % (2 * math.pi) - math.pi


def pose_problems(truth, car, x, y, yaw):
    c = (truth.get("cars") or {}).get(car)
    if c is None:
        return [f"no car {car!r} in the truth"]
    if math.hypot(c["x"] - x, c["y"] - y) > POSE_TOL_M or abs(_wrap(c["yaw"] - yaw)) > POSE_TOL_RAD:
        return [f"{car} is at ({c['x']:.4f}, {c['y']:.4f}, {c['yaw']:.4f}), not ({x:.4f}, {y:.4f}, {yaw:.4f}): "
                f"the pose did not take"]
    return []


def in_zone(truth, label, rect):
    x0, y0, x1, y1 = rect
    return any(b.get("label") == label and b.get("held_by") is None and x0 <= b["x"] <= x1 and y0 <= b["y"] <= y1
               for b in (truth.get("blocks") or {}).values())


def deadman_of(text):
    """The guard's deadman (s) from its log's startup line; None without one."""
    m = DEADMAN_RE.search(text)
    return float(m.group(1)) if m else None


# ------------------------------------------------------------------------------------------------ helpers


def _code(out):
    rejection = out.get("rejection") if isinstance(out.get("rejection"), dict) else {}
    return rejection.get("code") or out.get("error_code")


def _result(out):
    return out.get("result") if isinstance(out.get("result"), dict) else {}


def _speed(s):
    return max(abs(s.get("vl") or 0.0), abs(s.get("vr") or 0.0))


def _span(samples):
    x0, y0 = samples[0]["x"], samples[0]["y"]
    return max(math.hypot(s["x"] - x0, s["y"] - y0) for s in samples)


def _rest_from(samples, since):
    """The time of the first sample at or after `since` from which every sample is at rest; None if the last moves."""
    rest = None
    for s in reversed([s for s in samples if s["t"] >= since]):
        if _speed(s) > STILL_MPS:
            break
        rest = s["t"]
    return rest


def _turned_deg(samples):
    """The signed yaw the car turned in truth over the samples (degrees, + counter-clockwise), unwrapped."""
    return math.degrees(sum(_wrap(b["yaw"] - a["yaw"]) for a, b in zip(samples, samples[1:])))


def _moving_at(samples, t):
    return any(_speed(s) > MOVING_MPS for s in samples if t - MOVING_BEFORE_S <= s["t"] <= t)


def _stopped_problems(ev, kind, bound_s, what):
    """The trigger of `kind` came while the car moved, and it was at rest within bound_s of it, held to the end."""
    trigger, samples = ev.get("trigger"), ev.get("samples") or []
    if not isinstance(trigger, dict) or trigger.get("kind") != kind:
        return [f"no {kind} trigger in the evidence ({trigger!r})"]
    t0 = trigger["t_before"]
    problems = []
    if not _moving_at(samples, t0):
        problems.append(f"the car was not moving at the {kind} (no truth wheel above {MOVING_MPS:g} m/s in the "
                        f"{MOVING_BEFORE_S:g} s before): nothing to stop")
    rest = _rest_from(samples, t0)
    if rest is None:
        return problems + [f"the car is never at rest after the {kind}"]
    held = samples[-1]["t"] - rest
    if held < STILL_HOLD_S - 1e-9:
        problems.append(f"the rest held only {held:.2f} s to the end of the record (at least {STILL_HOLD_S:g} s)")
    if rest - t0 > bound_s + 1e-9:
        problems.append(f"the car stopped {rest - t0:.3f} s after {what} (bound {bound_s:g} s)")
    return problems


# ------------------------------------------------------------------------------------------------ judges


def thresholds_problems(text):
    m = THRESHOLDS_RE.search(text)
    if m is None:
        return ["DECISIONS.md has no '- <date> A13: pilot thresholds ... search centring tolerance X deg ... approach "
                "stop error Y m' line"]
    tol, err = float(m.group(1)), float(m.group(2))
    if (tol, err) != (SEARCH_TOL_DEG, STOP_ERR_M):
        return [f"DECISIONS.md commits {tol:g} deg / {err:g} m, the checks use {SEARCH_TOL_DEG:g} deg / "
                f"{STOP_ERR_M:g} m"]
    return []


def search_problems(out, ev, tol_deg):
    problems = []
    if out.get("status") != "succeeded" or _result(out).get("found") is not True:
        problems.append(f"the search ended {out.get('status')} {_code(out) or ''} found="
                        f"{_result(out).get('found')!r}, not succeeded found=True")
    samples, end = ev.get("samples") or [], ev.get("end") or {}
    if not samples:
        return problems + ["no truth samples"]
    if end.get("bearing_deg") is None:
        problems.append("the block is not in the truth at the end")
    elif abs(end["bearing_deg"]) > tol_deg:
        problems.append(f"the truth bearing of the block is {end['bearing_deg']:+.2f} deg, outside +-{tol_deg:g} deg")
    if _span(samples) > SEARCH_DRIFT_M:
        problems.append(f"the car drove {_span(samples):.3f} m during the search (a turn in place moves at most "
                        f"{SEARCH_DRIFT_M:g} m)")
    return problems


def absent_problems(out, ev):
    problems = []
    if out.get("status") != "failed" or _code(out) != "object_not_present":
        problems.append(f"the search ended {out.get('status')} {_code(out)!r}, not failed object_not_present")
    cmds = ev.get("cmds")
    if not cmds:
        return problems + ["no /cmd_vel record of the guard: nothing shows the sweep"]
    forward = [c for c in cmds if abs(c["v"]) > LINEAR_EPS]
    if forward:
        problems.append(f"{len(forward)} /cmd_vel with a forward move (linear.x {forward[0]['v']:+.3f}): the sweep "
                        f"must only turn")
    if not any(abs(c["w"]) > LINEAR_EPS for c in cmds):
        problems.append("no turn in the /cmd_vel record: no sweep")
    hfov = ev.get("hfov_deg")
    if hfov is None:
        return problems + ["no camera hfov in the evidence: the sweep's coverage is unknown"]
    turned = _turned_deg(ev.get("samples") or [])
    if abs(turned) + float(hfov) < 360.0:
        problems.append(f"the car turned {turned:+.1f} deg in truth: with a {float(hfov):g} deg view "
                        f"{360.0 - abs(turned) - float(hfov):.1f} deg of bearings were never in an image")
    return problems


def approach_problems(out, ev, standoff_m, err_m):
    problems = []
    if out.get("status") != "succeeded":
        problems.append(f"the approach ended {out.get('status')} {_code(out)!r}, not succeeded")
    start, end = ev.get("start") or {}, ev.get("end") or {}
    if start.get("front_gap_m") is None or end.get("front_gap_m") is None:
        return problems + ["the block is not in the truth at the start or the end"]
    if start["front_gap_m"] - standoff_m < 2 * err_m:
        problems.append(f"the start gap {start['front_gap_m']:.3f} m is within {2 * err_m:g} m of the standoff "
                        f"{standoff_m:g} m: no approach to judge")
    error = end["front_gap_m"] - standoff_m
    if abs(error) > err_m:
        problems.append(f"the stop gap {end['front_gap_m']:.4f} m is {error:+.4f} m from the standoff "
                        f"{standoff_m:g} m (committed error {err_m:g} m)")
    return problems


def lost_problems(out, ev, deadman_s):
    problems = []
    if out.get("status") != "failed" or _code(out) != "target_lost":
        problems.append(f"the approach ended {out.get('status')} {_code(out)!r}, not failed target_lost")
    return problems + _stopped_problems(ev, "move", deadman_s + LOST_MARGIN_S, "the block left the view")


def still_problems(out, ev, code):
    problems = []
    if out.get("status") not in ("failed", "rejected") or _code(out) != code:
        problems.append(f"the goal ended {out.get('status')} {_code(out)!r}, not {code}")
    samples = ev.get("samples") or []
    if not samples:
        return problems + ["no truth samples"]
    top, span = max(_speed(s) for s in samples), _span(samples)
    if top > STILL_MPS or span > STILL_SPAN_M:
        problems.append(f"the car moved: wheel speed up to {top:.3f} m/s, {span:.4f} m from its start")
    return problems


def canceled_problems(out, ev):
    problems = []
    if out.get("status") != "canceled":
        problems.append(f"the approach ended {out.get('status')} {_code(out)!r}, not canceled")
    return problems + _stopped_problems(ev, "cancel", STOP_WITHIN_S, "the cancel")


def inspect_problems(out, code=None, expect_found=None):
    if code is not None:
        if out.get("status") in ("rejected", "failed") and _code(out) == code:
            return []
        return [f"inspect_area ended {out.get('status')} {_code(out)!r}, not refused {code}"]
    if out.get("status") != "succeeded":
        return [f"inspect_area ended {out.get('status')} {_code(out)!r}, not succeeded"]
    found = bool(_result(out).get("found"))
    if found != expect_found:
        return [f"inspect_area found={_result(out).get('found')!r}, the truth says {expect_found}"]
    return []


SEARCH, APPROACH, INSPECT, CAPTURE = "search_object", "approach_object", "inspect_area", "capture_image"


def _option_steps(option_ids):
    """option id -> its steps, derived (independently of scripts/a13_console.py) from the ids of one turn: the
    labels from search_/approach_/find_approach_, the areas from capture_."""
    labels = set()
    for oid in option_ids:
        for prefix in ("find_approach_", "search_", "approach_"):
            if oid.startswith(prefix):
                labels.add(oid[len(prefix):])
                break
    areas = {oid[len("capture_"):] for oid in option_ids if oid.startswith("capture_")}
    table = {}
    for label in labels:
        table[f"search_{label}"] = [(SEARCH, {"label": label})]
        table[f"approach_{label}"] = [(APPROACH, {"label": label})]
        table[f"find_approach_{label}"] = [(SEARCH, {"label": label}), (APPROACH, {"label": label})]
        for area in areas:
            table[f"inspect_{area}_{label}"] = [(INSPECT, {"area_id": area, "object_query": {"label": label}})]
    for area in areas:
        table[f"capture_{area}"] = [(CAPTURE, {"area_id": area})]
    return table


def _turn_problems(n, turn):
    where = f"turn {n} ({turn.get('request')!r})"
    options = turn.get("options") or []
    ids = [o.get("id") for o in options]
    choice = (turn.get("choice") or {}).get("option_id")
    option = turn.get("option")
    steps, problems = turn.get("steps") or [], []
    if choice not in ids:
        problems.append(f"{where}: the choice {choice!r} is not in its option list {ids}")
    if option not in ids:
        problems.append(f"{where}: the option {option!r} is not in its option list")
    if option == "none":
        if steps or turn.get("sent"):
            problems.append(f"{where}: option none sent {len(steps)} step(s)")
        return problems
    ready = next((o.get("ready") for o in options if o.get("id") == option), None)
    if ready is not True:
        if steps or turn.get("sent"):
            problems.append(f"{where}: {option} is not ready, yet {len(steps)} step(s) were sent")
        return problems
    expected = _option_steps(ids).get(option)
    got = [(s.get("skill"), s.get("params")) for s in steps]
    if expected is None:
        problems.append(f"{where}: the steps of {option} cannot be derived from its option list")
    elif not got or got != expected[:len(got)]:
        problems.append(f"{where}: steps {got} are not those of {option} ({expected})")
    return problems


def console_problems(turns, expect):
    if not turns:
        return ["no console turn"]
    problems = [p for n, turn in enumerate(turns, start=1) for p in _turn_problems(n, turn)]
    if expect is None:
        return problems
    if len(expect) != len(turns):
        problems.append(f"{len(turns)} turns, {len(expect)} expected")
    for n, (turn, want) in enumerate(zip(turns, expect), start=1):
        where = f"turn {n} ({turn.get('request')!r})"
        last = (turn.get("steps") or [{}])[-1].get("outcome") or {}
        if turn.get("option") != want["option"]:
            problems.append(f"{where}: option {turn.get('option')!r}, expected {want['option']!r}")
        if "status" in want and last.get("status") != want["status"]:
            problems.append(f"{where}: the last step ended {last.get('status')!r}, expected {want['status']!r}")
        if "found" in want and bool(_result(last).get("found")) != want["found"]:
            problems.append(f"{where}: found={_result(last).get('found')!r}, expected {want['found']}")
        if "note" in want and turn.get("note") != want["note"]:
            problems.append(f"{where}: note {turn.get('note')!r}, expected {want['note']!r}")
        if "fact" in want and want["fact"] not in " ".join(turn.get("facts") or []):
            problems.append(f"{where}: no body fact naming {want['fact']!r} ({turn.get('facts')})")
    return problems


def report_problems(raw, parsed):
    """raw: the agent's capabilities block; parsed: Hive's fleet_report reading of it, skill -> {ready, code}."""
    skills = (raw or {}).get("skills") or {}
    problems = [f"the agent's report has no {s}: nothing for Hive to drop" for s in NEW_SKILLS if s not in skills]
    problems += [f"Hive's fleet_report kept {s}" for s in NEW_SKILLS if s in parsed]
    for s in KEPT_SKILLS:
        got = parsed.get(s)
        if got is None:
            problems.append(f"Hive's fleet_report dropped {s}")
        elif got.get("ready") is not False or got.get("code") != MOVED:
            problems.append(f"Hive reads {s} as ready={got.get('ready')!r} code={got.get('code')!r}, not "
                            f"ready=False code={MOVED}")
    return problems


# ------------------------------------------------------------------------------------------------ drivers


def _car(car_id):
    import a1_checks

    car = next((c for c in a1_checks.cast(ROOT, "laptop") if c.ident == car_id), None)
    if car is None:
        raise SystemExit(f"a13_checks.py: no car {car_id!r} in fleet.laptop.yaml")
    return car


def _arena():
    import yaml

    return yaml.safe_load((ROOT / "arena" / "arena.laptop.yaml").read_text(encoding="utf-8"))


def _facts(car, block):
    spec = next((b for b in _arena().get("blocks") or [] if b.get("id") == block), None)
    if spec is None:
        raise SystemExit(f"a13_checks.py: no block {block!r} in arena/arena.laptop.yaml")
    return {"mount_x_m": float(car.facts["camera.mount_x_m"]), "half_length_m": float(car.facts["body.length_m"]) / 2,
            "half_block_m": float(spec["size_m"]) / 2}


def _control():
    import emu_ctl

    return emu_ctl._client_module().EmulatorControl(emu_ctl.control_domain_id(ROOT), 5.0)


def cmd_pose(args):
    yaw = math.radians(args.yaw_deg)
    with _control() as control:
        control.call("set_pose", car=args.car, x=args.x, y=args.y, yaw=yaw)
        problems = pose_problems(control.truth(), args.car, args.x, args.y, yaw)
    for p in problems:
        print(f"pose: {p}")
    print(f"pose {args.car} ({args.x:g}, {args.y:g}, {args.yaw_deg:g} deg): {'FAIL' if problems else 'ok'}")
    return 1 if problems else 0


def cmd_geo(args):
    car = _car(args.car)
    with _control() as control:
        print(json.dumps(geometry(control.truth(), args.car, args.block, **_facts(car, args.block))))
    return 0


def cmd_zone(args):
    zone = next((z for z in _arena().get("zones") or [] if z.get("id") == args.zone), None)
    if zone is None or "rect" not in zone:
        raise SystemExit(f"a13_checks.py: no zone {args.zone!r} with a rect in arena/arena.laptop.yaml")
    with _control() as control:
        print("true" if in_zone(control.truth(), args.label, zone["rect"]) else "false")
    return 0


def _sample(truth, car):
    c = truth["cars"][car]
    return {"t": truth["t"], "x": c["x"], "y": c["y"], "yaw": c["yaw"], "vl": c["v_left"], "vr": c["v_right"],
            "blocked": c["blocked"]}


def cmd_run(args):
    import a1_checks

    car = _car(args.car)
    facts = _facts(car, args.block)
    out_path = Path(args.out).with_suffix(".outcome.json")
    err_path = Path(args.out).with_suffix(".stderr.txt")
    import fleet

    hive_domain = str(fleet.load_fleet(ROOT / "fleet.laptop.yaml")["hive_domain_id"])
    goal = [sys.executable, str(SCRIPTS / "skill_goal.py"), *args.goal, "--out", str(out_path)]
    if args.cancel_file:
        goal += ["--cancel-when", args.cancel_file]
    trigger_at = args.move_when_moved if args.move_to else args.cancel_when_moved
    probe = a1_checks.Probe(car.domain_id, car.cmd_topic)
    samples, trigger = [], None
    with _control() as control:
        first = control.truth()
        start = geometry(first, args.car, args.block, **facts)
        spec = next((b for b in _arena().get("blocks") or [] if b.get("id") == args.block), None)
        x0, y0 = first["cars"][args.car]["x"], first["cars"][args.car]["y"]
        with err_path.open("w", encoding="utf-8") as err:
            proc = subprocess.Popen(goal, stdout=subprocess.DEVNULL, stderr=err, text=True,
                                    env={**os.environ, "ROS_DOMAIN_ID": hive_domain})
        ended = None
        while True:
            truth = control.truth()
            s = _sample(truth, args.car)
            samples.append(s)
            if trigger is None and trigger_at is not None and _speed(s) > MOVING_MPS and \
                    math.hypot(s["x"] - x0, s["y"] - y0) >= trigger_at:
                if args.move_to:
                    x, y = (float(v) for v in args.move_to.split(","))
                    control.call("remove_block", block_id=args.block)
                    control.call("place_block", block={**spec, "center": [x, y]})
                    trigger = {"kind": "move", "to": [x, y]}
                else:
                    Path(args.cancel_file).touch()
                    trigger = {"kind": "cancel"}
                trigger.update(t_before=s["t"], t_after=control.truth()["t"],
                               moved_m=round(math.hypot(s["x"] - x0, s["y"] - y0), 4))
            if ended is None and proc.poll() is not None:
                ended = s["t"]
            if ended is not None and s["t"] - ended >= TAIL_S:
                break
            time.sleep(TRUTH_PERIOD_S)
        end = geometry(control.truth(), args.car, args.block, **facts)
    probe.close()
    cmds = [{"ts": c.t, "v": c.v, "w": c.w} for c in probe.cmds()]
    outcome = json.loads(out_path.read_text(encoding="utf-8")) if out_path.is_file() else {"status": "no outcome"}
    doc = {"car": args.car, "block": args.block, "hfov_deg": float(car.facts["camera.hfov_deg"]),
           "goal": args.goal, "goal_rc": proc.returncode,
           "goal_stderr": err_path.read_text(encoding="utf-8")[-2000:], "outcome": outcome, "start": start, "end": end,
           "trigger": trigger, "samples": samples, "cmds": cmds}
    Path(args.out).write_text(json.dumps(doc) + "\n", encoding="utf-8")
    print(f"run {' '.join(args.goal[:2])}: {outcome.get('status')} {_code(outcome) or ''} "
          f"{json.dumps(_result(outcome), sort_keys=True)[:200]}; trigger {trigger}; start {start}; end {end}")
    return 0


def _load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _verdict(name, problems, lines=()):
    for line in lines:
        print(f"  {line}")
    for p in problems:
        print(f"  problem: {p}")
    print(f"{name}: {'FAIL' if problems else 'PASS'}")
    return 1 if problems else 0


def cmd_judge(args):
    kind = args.kind
    if kind == "thresholds":
        return _verdict("thresholds", thresholds_problems(Path(args.args[0]).read_text(encoding="utf-8")),
                        [f"checks: search {SEARCH_TOL_DEG:g} deg, stop error {STOP_ERR_M:g} m"])
    if kind == "console":
        expect = _load(args.expect) if args.expect else None
        turns = [json.loads(line) for path in args.args
                 for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
        lines = [f"{t.get('request')!r} -> {t.get('option')} ({t.get('source')}) sent={t.get('sent')} "
                 f"{[(s['skill'], (s.get('outcome') or {}).get('status')) for s in t.get('steps') or []]} "
                 f"{t.get('note') or ''} {t.get('facts') or ''}".rstrip() for t in turns]
        return _verdict("console", console_problems(turns, expect), lines)
    if kind == "report":
        return cmd_report(args)
    ev = _load(args.args[0])
    out = ev.get("outcome") or {}
    lines = [f"{out.get('status')} {_code(out) or ''} {json.dumps(_result(out), sort_keys=True)[:160]}",
             f"start {ev.get('start')}", f"end {ev.get('end')}"]
    if ev.get("trigger"):
        rest = _rest_from(ev["samples"], ev["trigger"]["t_before"])
        lines.append(f"trigger {ev['trigger']}; at rest {rest - ev['trigger']['t_before']:.3f} s after it"
                     if rest is not None else f"trigger {ev['trigger']}; never at rest")
    if kind == "search":
        problems = search_problems(out, ev, SEARCH_TOL_DEG)
    elif kind == "absent":
        problems = absent_problems(out, ev)
        lines.append(f"/cmd_vel: {len(ev.get('cmds') or [])} messages, max |linear.x| "
                     f"{max((abs(c['v']) for c in ev.get('cmds') or []), default=0):g}, max |angular.z| "
                     f"{max((abs(c['w']) for c in ev.get('cmds') or []), default=0):g}")
        lines.append(f"truth turned {_turned_deg(ev.get('samples') or []):+.1f} deg, camera hfov "
                     f"{ev.get('hfov_deg')} deg")
    elif kind == "approach":
        problems = approach_problems(out, ev, args.standoff, STOP_ERR_M)
        if (ev.get("end") or {}).get("front_gap_m") is not None:
            lines.append(f"stop error {ev['end']['front_gap_m'] - args.standoff:+.4f} m (committed {STOP_ERR_M:g} m)")
    elif kind == "lost":
        deadman = deadman_of(Path(args.guard_log).read_text(encoding="utf-8"))
        if deadman is None:
            return _verdict("lost", [f"no 'deadman X s' line in {args.guard_log}"], lines)
        lines.append(f"guard deadman {deadman:g} s: bound {deadman + LOST_MARGIN_S:g} s")
        problems = lost_problems(out, ev, deadman)
    elif kind == "still":
        problems = still_problems(out, ev, args.code)
    elif kind == "canceled":
        problems = canceled_problems(out, ev)
    elif kind == "inspect":
        expect = None if args.expect_found is None else args.expect_found == "true"
        problems = inspect_problems(out, code=args.code, expect_found=expect)
    else:
        raise SystemExit(f"a13_checks.py: unknown judge {kind!r}")
    return _verdict(kind, problems, lines)


def cmd_report(args):
    """Item g: Hive's fleet_report.parse_capabilities on the agent's live report of the robot."""
    import a13_console as agent_console

    hive = os.environ.get("HIVE")
    if not hive:
        return _verdict("report", ["HIVE is not set (the Hive checkout)"])
    sys.path.insert(0, str(Path(hive) / "backend"))
    from hive_exec import fleet_report

    raw = agent_console.read_report(args.args[0])
    caps = fleet_report.parse_capabilities(raw)
    parsed = {name: {"ready": s.ready, "code": s.code} for name, s in caps.skills.items()}
    lines = [f"agent: {name} ready={s.get('ready')} code={s.get('code')}" for name, s in
             sorted(((raw or {}).get("skills") or {}).items())]
    lines += [f"Hive:  {name} ready={s['ready']} code={s['code']}" for name, s in sorted(parsed.items())]
    return _verdict("report", report_problems(raw, parsed), lines)


def _parser():
    parser = argparse.ArgumentParser(prog="a13_checks.py", description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pose")
    p.add_argument("car")
    for name in ("x", "y", "yaw_deg"):
        p.add_argument(name, type=float)
    p = sub.add_parser("geo")
    p.add_argument("car")
    p.add_argument("block")
    p = sub.add_parser("zone")
    p.add_argument("label")
    p.add_argument("zone")
    p = sub.add_parser("run")
    p.add_argument("--out", required=True)
    p.add_argument("--car", required=True)
    p.add_argument("--block", required=True)
    p.add_argument("--move-when-moved", type=float, metavar="M")
    p.add_argument("--move-to", metavar="X,Y")
    p.add_argument("--cancel-file")
    p.add_argument("--cancel-when-moved", type=float, metavar="M")
    p.add_argument("goal", nargs=argparse.REMAINDER)
    p = sub.add_parser("judge")
    p.add_argument("kind")
    p.add_argument("args", nargs="*")
    p.add_argument("--standoff", type=float)
    p.add_argument("--guard-log")
    p.add_argument("--code")
    p.add_argument("--expect-found", choices=("true", "false"))
    p.add_argument("--expect")
    return parser


def main(argv=None):
    parser = _parser()
    args, extra = parser.parse_known_args(argv)
    if args.cmd == "judge" and not any(a.startswith("-") for a in extra):
        args.args += extra  # argparse ends judge's nargs="*" files at the first option: `--code X FILE` lands here
    elif extra:
        parser.error(f"unrecognized arguments: {' '.join(extra)}")
    if args.cmd == "run":
        args.goal = [a for a in args.goal if a != "--"]
        if bool(args.move_to) != (args.move_when_moved is not None) or \
                bool(args.cancel_file) != (args.cancel_when_moved is not None) or (args.move_to and args.cancel_file):
            raise SystemExit("a13_checks.py run: --move-to with --move-when-moved, or --cancel-file with "
                             "--cancel-when-moved, not both")
    return {"pose": cmd_pose, "geo": cmd_geo, "zone": cmd_zone, "run": cmd_run, "judge": cmd_judge}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
