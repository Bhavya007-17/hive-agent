#!/usr/bin/env python3
"""The judges of the Phase A7 laptop self-check (scripts/a7_selfcheck.sh). Each reads evidence files and prints
PASS or FAIL with the reasons; the self-check shows every judge refusing a deliberately bad case before a real one.

    a7_checks.py candidates MAP --robot R [--area A] [--planted X Y]... [--inject X Y]...
        the skill's candidates of a saved map (skills/mapping/candidates.py propose), each re-checked here on our
        own read of the map: inside the area minus margin_m, on a free cell, no occupied cell within the
        footprint's half diagonal + clearance_m, a gain, standoff_m from its frontier anchor and facing it. Every
        --planted pose (outside the area minus the margin) is rejected outside_boundary; --inject adds a made-up
        candidate past the skill's filter, which the re-check must refuse
    a7_checks.py mapped OUTCOME LOG --truth TRUTH
        skill_goal.py's map_area outcome, the attempt log and emulator truth after the run: succeeded with exactly
        the result keys; the saved map file is the one named (sha256) and its own coverage (recomputed here) is
        the reported one and at least the arena's coverage_target; the area_mapped observation is the one entry of
        its kind in observations_json and absent from result_json (A9: where the A8 Executive reads it); every
        goal is a drive plan whose nav_goal comes right after a path_check of the same pose and whose choose step
        names a recorded choice among the offered, path-checked candidates with a rationale (or a recorded back_off
        choice); every failed goal got a recovery choice; at least one choice by the LLM; the
        map's free and occupied cells agree with the true arena (walls, obstacles, blocks; other cars kept out)
    a7_checks.py fallback OUTCOME LOG --truth TRUTH
        as mapped, for a run with the LLM key removed: no LLM answer, every choice by the fallback (the best
        est_gain / (1 + path_len_m), the offered fallback for a recovery), every drive plan's planner template
    a7_checks.py cancel OUTCOME WATCH LOG
        skill_goal.py --cancel-when, a6_probe.py watch and the attempt log: canceled {effect_committed: false,
        map_ref, coverage} with the partial map saved (sha256, coverage recomputed, a partial_map event); the car
        moved at the cancel and the truth wheel speeds are at rest within STOP_WITHIN_S; the guard left nav or
        timed; a Nav2 goal executing at the cancel ended CANCELED
Options: --arena FILE (default arena/arena.laptop.yaml), --root DIR (what map_ref paths are relative to; default the
repo). Every pose is in the map frame = the arena frame; truth is emulator truth that the test scripts read (never an
agent input). Exit status: 0 PASS, 1 FAIL, 2 usage.
"""
import argparse
import hashlib
import math
import sys
from pathlib import Path

import numpy as np
import yaml

from a6_checks import (MOVING_BEFORE_S, MOVING_MPS, NAV2_CANCELED, NAV2_EXECUTING, STILL_HOLD_S, STILL_MPS,
                       STOP_WITHIN_S, _judge, _num, _of, _rest_from, _skill_result, _speed, read_json, read_jsonl)

ROOT = Path(__file__).resolve().parent.parent
_AGENT_PACKAGE = str(ROOT / "hive_agent")
if _AGENT_PACKAGE not in sys.path:  # the agent package is used from the checkout, not installed
    sys.path.insert(0, _AGENT_PACKAGE)
from hive_agent.body import loader  # noqa: E402
from hive_agent.skills.mapping import candidates as cd  # noqa: E402
from hive_agent.skills.mapping import grid as gd  # noqa: E402

ARENA = ROOT / "arena" / "arena.laptop.yaml"
UNKNOWN, FREE, OCCUPIED = -1, 0, 100
RESULT_KEYS = {"area_id", "coverage", "map_ref", "unknown_regions", "goals_sent", "failed_candidates"}
CANCEL_KEYS = {"effect_committed", "map_ref", "coverage"}
FINAL_MAP, PARTIAL_MAP = "map_final", "map_partial"
COVERAGE_ABS = 1e-3  # the result rounds coverage to 4 places
POSE_ABS = 1e-3  # a nav_goal and its path_check / candidate pose (both rounded to 3 places)
TRUTH_TOL_M = 0.10  # a free cell this deep in a true solid, or an occupied one this far from every solid, is wrong
CAR_KEEP_OUT_M = 0.35  # cells this close to another car are not judged (cars are lidar-visible, not in the arena)
MIN_AGREEMENT = 0.99  # of the judged known cells (1% of the arena = a 0.1 m strip 2.3 m long)
MIN_SEEN_CELLS = 2  # occupied cells within TRUTH_TOL_M of each of SEEN_SOLIDS
LOCAL_M = 0.30  # the occupied cells this close to a seen solid ...
MIN_FIT = 0.90  # ... lie within TRUTH_TOL_M of a true solid at least this often (a shifted solid shows here)
SEEN_SOLIDS = ("divider", "crate_1", "post_1")
FALLBACK_REL = 1e-3  # a fallback choice scores within this of the best
BACK_OFF = "back_off_0_3m_then_retry_once"
GUARD_DRIVING = ("nav", "timed")  # the guard's modes while the skill drives (a nav goal, the back-off)
_EPS = 1e-9


# ------------------------------------------------------------------------------------- the map file, read here


class Map:
    """A trinary map read here (not with the skill's grid module): data[my, mx], row 0 = the lowest y."""

    def __init__(self, data, res, ox, oy):
        self.data, self.res, self.ox, self.oy = data, res, ox, oy
        self.height, self.width = data.shape

    def centres(self):
        """(X, Y): the world coordinates of every cell centre, each [height, width]."""
        xs = self.ox + (np.arange(self.width) + 0.5) * self.res
        ys = self.oy + (np.arange(self.height) + 0.5) * self.res
        return np.meshgrid(xs, ys)


def _pgm_pixels(data):
    """(pixels[rows, cols] top row first, maxval) of a binary PGM; ValueError when it is not one."""
    if not data.startswith(b"P5"):
        raise ValueError("not a binary PGM (P5)")
    fields, pos = [], 2
    while len(fields) < 3:
        while pos < len(data) and data[pos:pos + 1].isspace():
            pos += 1
        if data[pos:pos + 1] == b"#":
            while pos < len(data) and data[pos:pos + 1] not in (b"\n", b"\r"):
                pos += 1
            continue
        start = pos
        while pos < len(data) and data[pos:pos + 1].isdigit():
            pos += 1
        if start == pos:
            raise ValueError("a malformed PGM header")
        fields.append(int(data[start:pos]))
    width, height, maxval = fields
    pos += 1  # the one whitespace byte after maxval
    if not (0 < maxval < 256 and width > 0 and height > 0):
        raise ValueError(f"PGM {width} x {height} maxval {maxval}: not an 8-bit image")
    if len(data) - pos < width * height:
        raise ValueError(f"PGM data {len(data) - pos} bytes, {width * height} expected")
    return np.frombuffer(data, np.uint8, count=width * height, offset=pos).reshape(height, width), maxval


def read_map(pgm):
    """(Map, problems) of a saved map's .pgm and the .yaml beside it; a problem, never an exception."""
    pgm = Path(pgm)
    meta_path = pgm.with_suffix(".yaml")
    try:
        raw, meta = pgm.read_bytes(), yaml.safe_load(meta_path.read_text(encoding="utf-8"))
    except OSError as exc:
        return None, [f"{Path(exc.filename or pgm).name}: cannot read ({exc.strerror})"]
    except yaml.YAMLError:
        return None, [f"{meta_path.name}: not YAML"]
    if not isinstance(meta, dict):
        return None, [f"{meta_path.name} is not a mapping"]
    problems = []
    if meta.get("mode") != "trinary":
        problems.append(f"{meta_path.name}: mode {meta.get('mode')!r}; this judge reads trinary maps only")
    if meta.get("image") != pgm.name:
        problems.append(f"{meta_path.name}: image {meta.get('image')!r} is not {pgm.name}")
    origin, res = meta.get("origin"), meta.get("resolution")
    if not (isinstance(origin, list) and len(origin) == 3 and all(_num(v) for v in origin) and origin[2] == 0):
        problems.append(f"{meta_path.name}: origin {origin!r} is not [x, y, 0]")
    if not (_num(res) and res > 0):
        problems.append(f"{meta_path.name}: resolution {res!r} is not a positive number")
    thresholds = [meta.get(k) for k in ("occupied_thresh", "free_thresh")]
    if not all(_num(v) for v in thresholds) or meta.get("negate") not in (0, 1):
        problems.append(f"{meta_path.name}: thresholds {thresholds} / negate {meta.get('negate')!r} malformed")
    try:
        pixels, maxval = _pgm_pixels(raw)
    except ValueError as exc:
        problems.append(f"{pgm.name}: {exc}")
    if problems:
        return None, problems
    occ = pixels / maxval if meta["negate"] else (maxval - pixels.astype(np.float64)) / maxval
    values = np.full(pixels.shape, UNKNOWN, dtype=np.int16)
    values[occ > thresholds[0]] = OCCUPIED
    values[occ < thresholds[1]] = FREE
    return Map(np.flipud(values), float(res), float(origin[0]), float(origin[1])), []


def coverage_of(m, area):
    """Known cells / cells whose centres lie in the area (inclusive); a cell off the map is unknown."""
    def axis(lo, hi, o):
        return np.arange(math.ceil((lo - o) / m.res - 0.5 - _EPS), math.floor((hi - o) / m.res - 0.5 + _EPS) + 1)
    mx, my = axis(area["x_min"], area["x_max"], m.ox), axis(area["y_min"], area["y_max"], m.oy)
    if mx.size == 0 or my.size == 0:
        raise ValueError(f"area {area} has no cells at {m.res} m")
    mx_in, my_in = mx[(mx >= 0) & (mx < m.width)], my[(my >= 0) & (my < m.height)]
    known = np.count_nonzero(m.data[np.ix_(my_in, mx_in)] != UNKNOWN) if mx_in.size and my_in.size else 0
    return float(known) / (mx.size * my.size)


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _map_of(ref, root, expected_id):
    """(Map, problems) of a map_ref {id, path, sha256}: the file it names, unchanged."""
    if not (isinstance(ref, dict) and set(ref) == {"id", "path", "sha256"}):
        return None, [f"map_ref {ref!r} is not {{id, path, sha256}}"]
    problems = [] if ref["id"] == expected_id else [f"map_ref id {ref['id']!r}, expected {expected_id}"]
    pgm = Path(root) / str(ref["path"])
    try:
        digest = _sha256(pgm)
    except OSError as exc:
        return None, problems + [f"{pgm.name}: cannot read ({exc.strerror}): no map file at {ref['path']}"]
    if digest != ref["sha256"]:
        problems.append(f"sha256 of {ref['path']} is {digest[:16]}..., the result names {str(ref['sha256'])[:16]}...: "
                        f"not the map that was reported")
    m, found = read_map(pgm)
    return m, problems + found


def _area(arena, area_id):
    """(the area box {x_min..}, the map_area policy) of the arena, or (None, policy-or-None)."""
    policy = ((arena or {}).get("perception") or {}).get("map_area")
    if not isinstance(policy, dict):
        return None, None
    box = (policy.get("areas") or {}).get(area_id)
    if not (isinstance(box, dict) and all(_num(box.get(k)) for k in ("x_min", "y_min", "x_max", "y_max"))):
        return None, policy
    return {k: float(box[k]) for k in ("x_min", "y_min", "x_max", "y_max")}, policy


# ------------------------------------------------------------------------------------- the true arena


def _sd_box(X, Y, cx, cy, sx, sy, yaw):
    """Signed distance to a box (negative inside)."""
    c, s = math.cos(yaw), math.sin(yaw)
    u, v = c * (X - cx) + s * (Y - cy), -s * (X - cx) + c * (Y - cy)
    qx, qy = np.abs(u) - sx / 2, np.abs(v) - sy / 2
    return np.hypot(np.maximum(qx, 0), np.maximum(qy, 0)) + np.minimum(np.maximum(qx, qy), 0)


def _solids(arena, truth, X, Y):
    """({solid id: signed distance array}, problems): the walls, the obstacles truth lists, the blocks at their
    truth poses, and the outside of the boundary (the emulator walls it in)."""
    out, problems = {}, []
    b = arena["boundary"]
    w, h = b["x_max"] - b["x_min"], b["y_max"] - b["y_min"]
    out["boundary"] = -_sd_box(X, Y, b["x_min"] + w / 2, b["y_min"] + h / 2, w, h, 0.0)
    for wall in arena.get("walls") or []:
        (x0, y0), (x1, y1) = wall["from"], wall["to"]
        out[wall["id"]] = _sd_box(X, Y, (x0 + x1) / 2, (y0 + y1) / 2, math.hypot(x1 - x0, y1 - y0),
                                  wall["thickness_m"], math.atan2(y1 - y0, x1 - x0))
    shapes = {o["id"]: o for o in arena.get("obstacles") or []}
    for name in truth.get("obstacles") or []:
        o = shapes.get(name)
        if o is None:
            problems.append(f"truth lists obstacle {name!r}, which has no geometry in the arena")
        elif o.get("shape") == "box":
            out[name] = _sd_box(X, Y, *o["center"], *o["size"], o.get("yaw", 0.0))
        elif o.get("shape") == "cylinder":
            out[name] = np.hypot(X - o["center"][0], Y - o["center"][1]) - o["radius_m"]
        else:
            problems.append(f"obstacle {name}: shape {o.get('shape')!r} is not box or cylinder")
    sizes = {k["id"]: k["size_m"] for k in arena.get("blocks") or []}
    for name, block in (truth.get("blocks") or {}).items():
        if block.get("held_by") is None and name in sizes and _num(block.get("x")) and _num(block.get("y")):
            out[name] = _sd_box(X, Y, block["x"], block["y"], sizes[name], sizes[name], block.get("yaw") or 0.0)
    return out, problems


def agreement(m, arena, truth, robot_id):
    """(stats, problems): the map's known cells against the true arena. Cells within CAR_KEEP_OUT_M of another car
    are not judged; a free cell deeper than TRUTH_TOL_M in a solid or an occupied cell farther than TRUTH_TOL_M from
    every solid disagrees."""
    X, Y = m.centres()
    solids, problems = _solids(arena, truth, X, Y)
    sd = np.minimum.reduce(list(solids.values()))
    kept = np.zeros(X.shape, dtype=bool)
    others = sorted(c for c in (truth.get("cars") or {}) if c != robot_id)
    for car in others:
        pose = truth["cars"][car]
        kept |= np.hypot(X - pose["x"], Y - pose["y"]) <= CAR_KEEP_OUT_M
    free, occ = (m.data == FREE) & ~kept, (m.data == OCCUPIED) & ~kept
    false_free, false_occ = free & (sd < -TRUTH_TOL_M), occ & (sd > TRUTH_TOL_M)
    judged = int(np.count_nonzero(free | occ))
    bad = int(np.count_nonzero(false_free) + np.count_nonzero(false_occ))
    stats = {"judged": judged, "false_free": int(np.count_nonzero(false_free)),
             "false_occupied": int(np.count_nonzero(false_occ)), "kept_out": int(np.count_nonzero(kept & (m.data != UNKNOWN))),
             "cars": others, "agreement": 1.0 - bad / judged if judged else 0.0,
             "seen": {s: int(np.count_nonzero((m.data == OCCUPIED) & (solids[s] <= TRUTH_TOL_M)))
                      for s in SEEN_SOLIDS if s in solids},
             "fit": {s: (int(np.count_nonzero(occ & (solids[s] <= LOCAL_M) & (sd <= TRUTH_TOL_M))),
                         int(np.count_nonzero(occ & (solids[s] <= LOCAL_M)))) for s in SEEN_SOLIDS if s in solids},
             "worst": [(round(float(X[i]), 2), round(float(Y[i]), 2)) for i in zip(*np.nonzero(false_free | false_occ))][:5]}
    if not judged:
        problems.append("the map has no known cell to judge")
    elif stats["agreement"] < MIN_AGREEMENT:
        problems.append(f"the map agrees with the true arena on {stats['agreement']:.4f} of {judged} known cells "
                        f"(at least {MIN_AGREEMENT:g}): {stats['false_free']} free cells inside solids, "
                        f"{stats['false_occupied']} occupied cells away from every solid (e.g. {stats['worst']})")
    for s in SEEN_SOLIDS:
        if s not in solids:
            problems.append(f"{s} is not in the true arena: the agreement cannot show it mapped")
        elif stats["seen"][s] < MIN_SEEN_CELLS:
            problems.append(f"{s}: {stats['seen'][s]} occupied map cells within {TRUTH_TOL_M:g} m of it (at least "
                            f"{MIN_SEEN_CELLS}): the map does not show it where it truly is")
        else:
            fit, near = stats["fit"][s]
            if fit < MIN_FIT * near:
                problems.append(f"{s}: {fit} of the {near} occupied map cells within {LOCAL_M:g} m of it lie within "
                                f"{TRUTH_TOL_M:g} m of a true solid (at least {MIN_FIT:g}): the map shows it elsewhere")
    return stats, problems


# ------------------------------------------------------------------------------------- the attempt log


def _steps(plan):
    return plan.get("steps") or []


def _is_drive(e):
    return e.get("kind") == "plan" and any(s.get("primitive") == "nav_goal" for s in _steps(e.get("plan") or {}))


def _pose_of(args):
    values = tuple((args or {}).get(k) for k in ("x", "y", "yaw"))
    return values if all(_num(v) for v in values) else None


def _same_pose(a, b):
    return a is not None and b is not None and all(abs(p - q) <= POSE_ABS for p, q in zip(a, b))


def _score(c):
    return c["est_gain"] / (1.0 + c["path_len_m"])


def _explore_choice_problems(e, offered, chooser):
    k, cid = e.get("round"), e.get("option_id")
    if offered is None:
        return [f"round {k}: choice {cid!r} without an explore_options event of its round"]
    ids = [o.get("option_id") for o in offered.get("options") or []]
    candidates = offered.get("candidates") or []
    problems = []
    if cid not in ids:
        problems.append(f"round {k}: choice {cid!r} is not one of the offered options {ids}")
    if not str(e.get("rationale") or "").strip():
        problems.append(f"round {k}: choice {cid!r} has no rationale")
    if sorted(ids) != sorted(c.get("id") for c in candidates):
        problems.append(f"round {k}: the options {ids} are not the candidates offered")
    for c in candidates:
        if not (_num(c.get("path_len_m")) and c["path_len_m"] >= 0 and _num(c.get("est_gain"))):
            problems.append(f"round {k}: candidate {c.get('id')} offered without a path_len_m "
                            f"({c.get('path_len_m')!r}): every offered pose has a path_check")
    if e.get("source") not in ("llm", "fallback"):
        problems.append(f"round {k}: choice source {e.get('source')!r} is not llm or fallback")
    if chooser == "fallback":
        if e.get("source") != "fallback":
            problems.append(f"round {k}: choice {cid} has source {e.get('source')} in a fallback run (the LLM key "
                            f"was removed)")
        scored = [c for c in candidates if _num(c.get("path_len_m")) and _num(c.get("est_gain"))]
        chosen = next((c for c in scored if c.get("id") == cid), None)
        best = max(scored, key=_score, default=None)
        if chosen is None or best is None or _score(chosen) < _score(best) * (1.0 - FALLBACK_REL):
            problems.append(f"round {k}: fallback choice {cid} is not the best est_gain / (1 + path_len_m) "
                            f"({best and best.get('id')}: {best and round(_score(best), 1)})")
        if cid != offered.get("fallback"):
            problems.append(f"round {k}: fallback choice {cid} is not the offered fallback {offered.get('fallback')}")
    return problems


def _recovery_problems(e, offered, chooser):
    cid = e.get("option_id")
    if offered is None:
        return [f"recovery choice {cid!r} without an options event before it"]
    ids = [o.get("option_id") for o in offered.get("options") or []]
    problems = []
    if cid not in ids:
        problems.append(f"recovery choice {cid!r} after {offered.get('failure')} is not one of the offered "
                        f"options {ids}")
    if not str(e.get("rationale") or "").strip():
        problems.append(f"recovery choice {cid!r} has no rationale")
    if chooser == "fallback":
        if e.get("source") != "fallback":
            problems.append(f"recovery choice {cid} has source {e.get('source')} in a fallback run")
        if cid != offered.get("fallback"):
            problems.append(f"recovery choice {cid} is not the offered fallback {offered.get('fallback')}")
    return problems


def _drive_problems(n, plan, pending, offered_by_round, last_goal, chooser):
    """Why drive plan n (a plan with a nav_goal) is not a path-checked goal from a recorded choice."""
    steps, problems = _steps(plan), []
    goals = [i for i, s in enumerate(steps) if s.get("primitive") == "nav_goal"]
    if len(goals) != 1:
        problems.append(f"drive plan {n}: {len(goals)} nav_goal steps, one expected")
    gi = goals[0]
    goal = _pose_of(steps[gi].get("args"))
    before = steps[gi - 1] if gi > 0 else {}
    if before.get("primitive") != "path_check" or not _same_pose(_pose_of(before.get("args")), goal):
        problems.append(f"drive plan {n}: nav_goal {goal} does not come right after a path_check of the same pose "
                        f"(step before it: {before.get('primitive')} {_pose_of(before.get('args'))})")
    kind, choice = pending or (None, None)
    source = (choice or {}).get("source")
    if kind == "explore":
        first = steps[0] if steps else {}
        args = first.get("args") or {}
        if first.get("primitive") != "choose":
            problems.append(f"drive plan {n}: its first step is {first.get('primitive')}, not the choose step of "
                            f"choice {choice.get('option_id')}")
        elif (args.get("candidate"), args.get("source")) != (choice.get("option_id"), source) or \
                args.get("rationale") != str(choice.get("rationale"))[:300] or not str(args.get("rationale")).strip():
            problems.append(f"drive plan {n}: the choose step ({args.get('candidate')}, {args.get('source')}) is not "
                            f"the recorded choice ({choice.get('option_id')}, {source}) with its rationale")
        offered = offered_by_round.get(choice.get("round")) or {}
        c = next((c for c in offered.get("candidates") or [] if c.get("id") == choice.get("option_id")), None)
        if c is None or not _same_pose(goal, _pose_of(c)):
            problems.append(f"drive plan {n}: nav_goal {goal} is not the pose of candidate {choice.get('option_id')}")
    elif kind == "recovery" and choice.get("option_id") == BACK_OFF:
        if not steps or steps[0].get("primitive") != "timed_move" or not (steps[0].get("args") or {}).get("v", 0) < 0:
            problems.append(f"drive plan {n}: after the {BACK_OFF} choice it does not start with a reverse timed_move")
        if not _same_pose(goal, last_goal):
            problems.append(f"drive plan {n}: the back-off retry goes to {goal}, not the failed goal {last_goal}")
    else:
        problems.append(f"drive plan {n}: no choose step of a recorded choice and no {BACK_OFF} choice before it: "
                        f"every goal comes from a recorded choice")
    expected = "llm" if source == "llm" else "template"
    if plan.get("planner") != expected:
        problems.append(f"drive plan {n}: planner {plan.get('planner')}, expected {expected} (choice source {source})")
    if chooser == "fallback" and plan.get("planner") != "template":
        problems.append(f"drive plan {n}: planner {plan.get('planner')} in a fallback run, expected template")
    return problems


def log_problems(events, chooser):
    """(problems, facts): the choices and drive plans of the attempt log, in order; facts {drives, path_failed,
    goal_failed, llm_choices}."""
    problems, offered_by_round = [], {}
    pending = last_options = open_failure = last_goal = None
    drives = path_failed = llm_choices = 0
    failed = []
    for e in events:
        kind = e.get("kind")
        if kind == "explore_options":
            offered_by_round[e.get("round")] = e
        elif kind == "explore_choice":
            problems += _explore_choice_problems(e, offered_by_round.get(e.get("round")), chooser)
            llm_choices += e.get("source") == "llm"
            pending = ("explore", e)
        elif kind == "options":
            last_options = e
        elif kind == "choice":
            problems += _recovery_problems(e, last_options, chooser)
            llm_choices += e.get("source") == "llm"
            pending, last_options, open_failure = ("recovery", e), None, None
        elif kind == "goal_failed":
            if open_failure is not None:
                problems.append(f"goal_failed {open_failure.get('candidate')} has no recovery choice before the "
                                f"next failure")
            open_failure = e
            failed.append(e)
            path_failed += e.get("step") == "path"
        elif kind == "llm_call" and chooser == "fallback" and e.get("error") is None and e.get("option_id"):
            problems.append(f"an LLM answered ({e.get('model')}: option {e.get('option_id')}) in a fallback run: the "
                            f"key was not removed")
        elif _is_drive(e):
            drives += 1
            if open_failure is not None:
                problems.append(f"goal_failed {open_failure.get('candidate')} ({open_failure.get('code')}) has no "
                                f"recorded recovery choice before drive plan {drives}")
                open_failure = None
            problems += _drive_problems(drives, e["plan"], pending, offered_by_round, last_goal, chooser)
            last_goal = next(_pose_of(s.get("args")) for s in _steps(e["plan"]) if s.get("primitive") == "nav_goal")
            pending = None
    if open_failure is not None:
        problems.append(f"goal_failed {open_failure.get('candidate')} ({open_failure.get('code')}) has no recorded "
                        f"recovery choice")
    if chooser == "llm" and not llm_choices:
        problems.append("no choice by the LLM in the log: this is not the run where the LLM picks the candidates")
    if not drives:
        problems.append("no drive plan in the log: map_area sent no goal")
    return problems, {"drives": drives, "path_failed": path_failed, "failed": failed}


def _regions_problems(regions, area):
    if not isinstance(regions, list):
        return [f"unknown_regions {regions!r} is not a list"]
    problems = []
    for r in regions:
        box = [r.get(k) if isinstance(r, dict) else None for k in ("x_min", "y_min", "x_max", "y_max")]
        if not (all(_num(v) for v in box) and isinstance(r.get("cells"), int) and r["cells"] > 0
                and box[0] <= box[2] and box[1] <= box[3]):
            problems.append(f"unknown region {r!r} is not {{x_min, y_min, x_max, y_max, cells}}")
        elif area and not (area["x_min"] - _EPS <= box[0] and box[2] <= area["x_max"] + _EPS and
                           area["y_min"] - _EPS <= box[1] and box[3] <= area["y_max"] + _EPS):
            problems.append(f"unknown region {box} is not inside the area {area}")
    return problems


def mapped_problems(outcome, events, arena, truth, root=ROOT, chooser="llm"):
    """Why the evidence does not show map_area succeeding, verified from the saved map, with every goal from a
    recorded, path-checked choice (by the LLM, or chooser='fallback': by the fallback only)."""
    if not isinstance(outcome, dict):
        return ["the outcome is not a JSON object"]
    problems = []
    if not str(outcome.get("label", "")).startswith("EMULATED"):
        problems.append(f"label {outcome.get('label')!r}: the laptop run is EMULATED, never hardware")
    if outcome.get("profile") != "laptop":
        problems.append(f"profile {outcome.get('profile')!r}, expected laptop")
    if outcome.get("status") != "succeeded":
        problems.append(f"the skill ended with status {outcome.get('status')!r} ({outcome.get('error_code')}), not "
                        f"succeeded")
    result = _skill_result(outcome.get("result"))
    if not isinstance(result, dict):
        return problems + [f"result {result!r} is not a mapping"]
    if set(result) != RESULT_KEYS:
        problems.append(f"result keys {sorted(result)}, expected {sorted(RESULT_KEYS)}")
    area_id = (outcome.get("params") or {}).get("area_id")
    if result.get("area_id") != area_id:
        problems.append(f"result area_id {result.get('area_id')!r} is not the goal's {area_id!r}")
    area, policy = _area(arena, area_id)
    if area is None:
        return problems + [f"area {area_id!r} is not in the arena's perception.map_area"]
    target = policy.get("coverage_target")
    m, found = _map_of(result.get("map_ref"), root, FINAL_MAP)
    problems += found
    if m is not None:
        own = coverage_of(m, area)
        claimed = result.get("coverage")
        if not (_num(claimed) and abs(claimed - own) <= COVERAGE_ABS):
            problems.append(f"result coverage {claimed!r} is not the saved map's own {own:.4f}")
        if not (_num(target) and own >= target):
            problems.append(f"the saved map's coverage {own:.4f} is below the target {target:g}: partial coverage "
                            f"is never success")
        stats, found = agreement(m, arena, truth, outcome.get("robot_id"))
        problems += found
    verify = [e for e in events if e.get("kind") == "verify"]
    if not verify or verify[-1].get("map") != result.get("map_ref") or verify[-1].get("coverage") != \
            result.get("coverage") or verify[-1].get("failure") is not None:
        problems.append(f"the log's verify event {verify[-1] if verify else None} is not the result's map and "
                        f"coverage")
    expected = {"kind": "area_mapped", "entity_id": f"map:{area_id}", "area_id": area_id,
                "attrs": {"coverage": result.get("coverage"), "map_ref": result.get("map_ref")}}
    if "observation" in result:
        problems.append("area_mapped is in result_json: A9 reports it in observations_json, which the Executive reads "
                        "first, and never in result_json")
    sent = [o for o in outcome.get("observations") or [] if isinstance(o, dict) and o.get("kind") == "area_mapped"]
    if sent != [expected]:
        problems.append(f"observations_json has {sent!r} of kind area_mapped, expected exactly [{expected!r}]")
    problems += _regions_problems(result.get("unknown_regions"), area)
    found, facts = log_problems(events, chooser)
    problems += found
    if result.get("goals_sent") != facts["drives"] - facts["path_failed"]:
        problems.append(f"goals_sent {result.get('goals_sent')!r}, the log has {facts['drives']} drive plans of "
                        f"which {facts['path_failed']} stopped at their path_check")
    logged = [{"id": e.get("candidate"), "code": e.get("code")} for e in facts["failed"]]
    reported = [{"id": f.get("id"), "code": f.get("code")} for f in result.get("failed_candidates") or []
                if isinstance(f, dict)]
    if reported != logged or not isinstance(result.get("failed_candidates"), list):
        problems.append(f"failed_candidates {result.get('failed_candidates')!r} are not the log's failed goals "
                        f"{logged}")
    return problems


def mapped_lines(outcome, events, arena, truth, root=ROOT):
    result = _skill_result(outcome["result"])
    area, policy = _area(arena, result["area_id"])
    m, _ = _map_of(result["map_ref"], root, FINAL_MAP)
    stats, _ = agreement(m, arena, truth, outcome.get("robot_id"))
    out = [f"  {outcome['label']}: {outcome['robot_id']} map_area {result['area_id']} {outcome['status']} in "
           f"{outcome.get('seconds')} s: coverage {result['coverage']:g} (recomputed here from "
           f"{result['map_ref']['path']}: {coverage_of(m, area):.4f}; target {policy['coverage_target']:g})",
           "  coverage over time: " + ", ".join(f"+{e.get('elapsed_s')} s {e.get('coverage')}"
                                                 for e in events if e.get("kind") == "coverage"),
           f"  goals_sent {result['goals_sent']}, failed_candidates {result['failed_candidates']}",
           f"  unknown_regions {result['unknown_regions']}"]
    offered = {e.get("round"): e for e in events if e.get("kind") == "explore_options"}
    n = 0
    for e in events:
        if e.get("kind") == "explore_choice":
            cands = offered[e["round"]]["candidates"]
            best = max(cands, key=_score)
            model = f" ({e.get('model')})" if e.get("model") else ""
            out.append(f"  round {e['round']}: {e['option_id']} chosen by {e['source']}{model} of {len(cands)} "
                       f"path-checked candidates (best ratio {best['id']} {_score(best):.1f}): {e['rationale']}")
            if e.get("errors"):
                out.append(f"    errors: {e['errors']}")
        elif e.get("kind") == "goal_failed":
            out.append(f"  goal_failed {e['candidate']} at its {e['step']} step: {e['code']} ({e.get('message')})")
        elif e.get("kind") == "choice":
            model = f" ({e.get('model')})" if e.get("model") else ""
            out.append(f"  recovery: {e['option_id']} chosen by {e['source']}{model}: {e['rationale']}")
        elif _is_drive(e):
            n += 1
            plan = e["plan"]
            out.append(f"  drive plan {n} [planner {plan['planner']}, commit {plan['commit_point']}]: " +
                       " -> ".join(f"{s['id']}:{s['primitive']}" for s in plan["steps"]))
    out.append(f"  free-space agreement with the emulator's true arena: {stats['agreement']:.4f} over "
               f"{stats['judged']} known cells (free cells deeper than {TRUTH_TOL_M:g} m in a solid "
               f"{stats['false_free']}, occupied cells over {TRUTH_TOL_M:g} m from every solid "
               f"{stats['false_occupied']}; {stats['kept_out']} cells within {CAR_KEEP_OUT_M:g} m of "
               f"{', '.join(stats['cars'])} not judged)")
    out.append(f"  occupied cells within {TRUTH_TOL_M:g} m of each solid: " +
               ", ".join(f"{k} {v}" for k, v in stats["seen"].items()) +
               f"; of the occupied cells within {LOCAL_M:g} m of it, on a true solid: " +
               ", ".join(f"{k} {f}/{n}" for k, (f, n) in stats["fit"].items()))
    return out


# ------------------------------------------------------------------------------------- the cancel


def _motion_problems(sent, watch):
    truth, problems = _of(watch, "truth"), []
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
    guard = _of(watch, "guard")
    before = [e for e in guard if e["ts"] <= sent]
    mode = before[-1].get("mode") if before else None
    if mode not in GUARD_DRIVING:
        problems.append(f"the guard was in {mode!r} at the cancel, not {' or '.join(GUARD_DRIVING)}: the skill was "
                        f"not driving")
    after = [e for e in guard if e["ts"] > sent]
    if not any(e.get("mode") in ("estop", "idle") for e in after):
        problems.append("the guard never went to estop or idle after the cancel")
    again = [e for e in after if e.get("mode") in GUARD_DRIVING and e["ts"] > sent + STOP_WITHIN_S]
    if again:
        problems.append(f"the guard is back in {again[0]['mode']} {again[0]['ts'] - sent:.2f} s after the cancel: "
                        f"something still drives")
    if mode == "nav":
        nav2 = _of(watch, "nav2")
        prior = [e for e in nav2 if e["ts"] <= sent]
        running = [g.get("id") for g in (prior[-1].get("goals") or []) if g.get("status") == NAV2_EXECUTING] \
            if prior else []
        if not running:
            problems.append("the guard was in nav but no Nav2 goal was executing at the cancel")
        for goal in running:
            ends = [g.get("status") for e in nav2 if e["ts"] > sent for g in e.get("goals") or []
                    if g.get("id") == goal]
            if not ends:
                problems.append(f"Nav2 goal {goal} has no status after the cancel")
            elif ends[-1] != NAV2_CANCELED:
                problems.append(f"Nav2 goal {goal} ended {ends[-1]}, not {NAV2_CANCELED} (CANCELED)")
    return problems


def cancel_problems(outcome, events, watch, arena, root=ROOT):
    """Why the evidence does not show a cancel mid-drive stopping the car and saving the partial map."""
    if not isinstance(outcome, dict):
        return ["the outcome is not a JSON object"]
    problems = []
    if not str(outcome.get("label", "")).startswith("EMULATED"):
        problems.append(f"label {outcome.get('label')!r}: the laptop run is EMULATED, never hardware")
    if outcome.get("status") != "canceled":
        problems.append(f"the skill ended with status {outcome.get('status')!r}, not canceled")
    result = _skill_result(outcome.get("result"))
    if not isinstance(result, dict):
        return problems + [f"result {result!r} is not a mapping"]
    if set(result) != CANCEL_KEYS:
        problems.append(f"result keys {sorted(result)}, expected {sorted(CANCEL_KEYS)}")
    if result.get("effect_committed") is not False:
        problems.append(f"effect_committed {result.get('effect_committed')!r}: a canceled map_area commits nothing")
    area, _ = _area(arena, (outcome.get("params") or {}).get("area_id"))
    if area is None:
        problems.append(f"area {(outcome.get('params') or {}).get('area_id')!r} is not in the arena's map_area")
    if "map_ref" in result:
        m, found = _map_of(result["map_ref"], root, PARTIAL_MAP)
        problems += found
        if m is not None and area is not None:
            own = coverage_of(m, area)
            if not (_num(result.get("coverage")) and abs(result["coverage"] - own) <= COVERAGE_ABS):
                problems.append(f"result coverage {result.get('coverage')!r} is not the partial map's own {own:.4f}")
    saved = [e for e in events if e.get("kind") == "partial_map"]
    if not saved or saved[-1].get("map_ref") != result.get("map_ref"):
        problems.append(f"no partial_map event in the attempt log names the result's map_ref ({len(saved)} "
                        f"partial_map events)")
    cancel = outcome.get("cancel")
    sent = cancel.get("sent_ts") if isinstance(cancel, dict) else None
    if not _num(sent):
        return problems + ["no cancel was sent (outcome.cancel.sent_ts)"]
    if cancel.get("accepted") is not True:
        problems.append(f"the action server did not accept the cancel ({cancel!r})")
    return problems + _motion_problems(sent, watch)


def cancel_lines(outcome, events, watch, arena, root=ROOT):
    result = _skill_result(outcome["result"])
    area, _ = _area(arena, outcome["params"]["area_id"])
    m, _ = _map_of(result["map_ref"], root, PARTIAL_MAP)
    sent = outcome["cancel"]["sent_ts"]
    truth = _of(watch, "truth")
    rest = _rest_from(truth, sent)
    moving = max(_speed(e) for e in truth if sent - MOVING_BEFORE_S <= e["ts"] <= sent)
    out = [f"  {outcome['label']}: {outcome['robot_id']} map_area {outcome['status']} after {outcome.get('seconds')} s "
           f"{{effect_committed: {result['effect_committed']}}}; partial map {result['map_ref']['id']} "
           f"{result['map_ref']['path']} (sha256 {result['map_ref']['sha256'][:16]}... matches), coverage "
           f"{result['coverage']:g} (recomputed here {coverage_of(m, area):.4f})",
           f"  cancel sent; truth wheel speed up to {moving:.3f} m/s in the {MOVING_BEFORE_S:g} s before",
           f"  the car stopped {rest - sent:.3f} s after the cancel (wheels at most {STILL_MPS:g} m/s from then to "
           f"the end of the watch, {truth[-1]['ts'] - rest:.1f} s)"]
    mode, trace = None, []
    for e in _of(watch, "guard"):
        if e["ts"] >= sent - 1.0 and e.get("mode") != mode:
            mode = e.get("mode")
            trace.append(f"{mode} ({e['ts'] - sent:+.3f} s)")
    out.append("  guard_state: " + " -> ".join(trace))
    for e in _of(watch, "nav2"):
        if e["ts"] > sent:
            out.append(f"  Nav2 status {e['ts'] - sent:+.3f} s: " +
                       ", ".join(f"{g.get('id')}={g.get('status')}" for g in e.get("goals") or []))
    return out


# ------------------------------------------------------------------------------------- the candidates of a map


def _params(arena, robot_id):
    """(cd.Params of the arena's policy and the robot's laptop body, problems)."""
    policy = ((arena or {}).get("perception") or {}).get("map_area") or {}
    body = loader.load_body(ROOT / "robots", robot_id, "laptop")
    facts = body.facts
    lidar = next((s["id"] for s in body.summary()["sensors"] if s["kind"] == "lidar"), None)
    keys = ("body.length_m", "body.width_m", f"{lidar}.range_max_m")
    values = [facts[k].value if k in facts and facts[k].known else None for k in keys]
    if lidar is None or not all(_num(v) for v in values):
        return None, [f"{robot_id}: {dict(zip(keys, values))} unknown: no candidates without the footprint and range"]
    length, width, range_max = values
    return cd.Params(min_frontier_m=policy["min_frontier_m"], segment_m=policy["segment_m"],
                     standoff_m=policy["standoff_m"], margin_m=policy["margin_m"],
                     robot_radius_m=0.5 * math.hypot(length, width) + policy["clearance_m"],
                     failed_radius_m=policy["failed_radius_m"], new_evidence_cells=policy["new_evidence_cells"],
                     range_m=min(range_max, policy["sensing_range_m"])), []


def _proposed(map_pgm, arena, area_id, robot_id, injected):
    """(grid, area, params, candidates incl. the injected ones, rejected, problems)."""
    box, _ = _area(arena, area_id)
    if box is None:
        return None, None, None, [], [], [f"area {area_id!r} is not in the arena's perception.map_area"]
    params, problems = _params(arena, robot_id)
    if params is None:
        return None, None, None, [], [], problems
    grid = gd.load_map(Path(map_pgm).with_suffix(""))
    area = gd.Area(**box)
    found, rejected = cd.propose(grid, area, params, (), 0)
    made_up = [cd.Candidate(f"inj_{i}", float(x), float(y), 0.0, 1, (float(x), float(y)))
               for i, (x, y) in enumerate(injected)]
    return grid, area, params, list(found) + made_up, rejected, []


def candidate_problems(map_pgm, arena, area_id, robot_id, planted, injected=()):
    """Why the skill's candidates of a saved map are not valid observation poses, or a planted pose outside the
    area minus the margin was not rejected outside_boundary."""
    grid, area, params, found, _, problems = _proposed(map_pgm, arena, area_id, robot_id, injected)
    if problems:
        return problems
    m, problems = read_map(map_pgm)
    if m is None:
        return problems
    X, Y = m.centres()
    inner = area.shrunk(params.margin_m)
    if not found:
        problems.append("no candidate on the map: nothing for the choice")
    for c in found:
        where = f"candidate {c.id} at ({c.x:g}, {c.y:g})"
        if not inner.contains(c.x, c.y):
            problems.append(f"{where} is outside the area minus the margin {params.margin_m:g} m")
        mx, my = math.floor((c.x - m.ox) / m.res), math.floor((c.y - m.oy) / m.res)
        if not (0 <= mx < m.width and 0 <= my < m.height and m.data[my, mx] == FREE):
            problems.append(f"{where} is not on a free cell")
        near = np.hypot(X - c.x, Y - c.y) <= params.robot_radius_m + _EPS
        if np.any(near & (m.data == OCCUPIED)):
            problems.append(f"{where} has an occupied cell within {params.robot_radius_m:.3f} m (inflated obstacle)")
        if not (isinstance(c.est_gain, int) and c.est_gain > 0):
            problems.append(f"{where} has est_gain {c.est_gain!r}")
        ax, ay = c.anchor
        if not c.id.startswith("inj_"):
            if abs(math.hypot(ax - c.x, ay - c.y) - params.standoff_m) > m.res:
                problems.append(f"{where} is {math.hypot(ax - c.x, ay - c.y):.3f} m from its frontier anchor, not "
                                f"the stand-off {params.standoff_m:g} m")
            if abs(math.remainder(math.atan2(ay - c.y, ax - c.x) - c.yaw, 2 * math.pi)) > 1e-3:
                problems.append(f"{where} faces {c.yaw:.4f} rad, not its frontier anchor")
    if not planted:
        problems.append("no planted pose: the judge must see a pose outside the boundary minus the margin rejected")
    for x, y in planted:
        if inner.contains(x, y):
            problems.append(f"planted pose ({x:g}, {y:g}) is inside the area minus the margin {params.margin_m:g} m: "
                            f"plant it outside")
            continue
        reason = cd.rejection(grid, area, params, x, y, ())
        if reason != "outside_boundary":
            problems.append(f"planted pose ({x:g}, {y:g}) was not rejected outside_boundary (got {reason!r})")
    return problems


def candidate_lines(map_pgm, arena, area_id, robot_id, planted):
    grid, area, params, found, rejected, _ = _proposed(map_pgm, arena, area_id, robot_id, ())
    out = [f"  {Path(map_pgm).name}: area {area_id} {area.as_dict()}, margin {params.margin_m:g} m, robot radius "
           f"{params.robot_radius_m:.4f} m, range {params.range_m:g} m"]
    out += [f"  candidate {c.id}: ({c.x:g}, {c.y:g}) yaw {c.yaw:.3f} est_gain {c.est_gain} anchor "
            f"({c.anchor[0]:.3f}, {c.anchor[1]:.3f})" for c in sorted(found, key=lambda c: -c.est_gain)]
    reasons = {}
    for r in rejected:
        reasons[r.reason] = reasons.get(r.reason, 0) + 1
    out.append(f"  rejected by the skill: {reasons or 'none'}")
    for x, y in planted:
        out.append(f"  planted ({x:g}, {y:g}): rejected {cd.rejection(grid, area, params, x, y, ())}")
    return out


# ------------------------------------------------------------------------------------- the command line


def _arena(path):
    try:
        return yaml.safe_load(Path(path).read_text(encoding="utf-8")), []
    except (OSError, yaml.YAMLError) as exc:
        return None, [f"{Path(path).name}: cannot read the arena ({exc})"]


def cmd_candidates(args):
    arena, problems = _arena(args.arena)
    planted, injected = [tuple(p) for p in args.planted or []], [tuple(p) for p in args.inject or []]
    problems = problems or candidate_problems(args.map, arena, args.area, args.robot, planted, injected)
    return _judge("CANDIDATES", problems, lambda: candidate_lines(args.map, arena, args.area, args.robot, planted))


def _cmd_mapped(args, name, chooser):
    outcome, p1 = read_json(args.outcome)
    events, p2 = read_jsonl(args.log)
    truth, p3 = read_json(args.truth)
    arena, p4 = _arena(args.arena)
    problems = p1 + p2 + p3 + p4 or mapped_problems(outcome, events, arena, truth, Path(args.root), chooser)
    return _judge(name, problems, lambda: mapped_lines(outcome, events, arena, truth, Path(args.root)))


def cmd_cancel(args):
    outcome, p1 = read_json(args.outcome)
    watch, p2 = read_jsonl(args.watch)
    events, p3 = read_jsonl(args.log)
    arena, p4 = _arena(args.arena)
    problems = p1 + p2 + p3 + p4 or cancel_problems(outcome, events, watch, arena, Path(args.root))
    return _judge("CANCEL", problems, lambda: cancel_lines(outcome, events, watch, arena, Path(args.root)))


def main(argv=None):
    parser = argparse.ArgumentParser(prog="a7_checks.py", description="Phase A7 self-check judges.")
    sub = parser.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("candidates")
    c.add_argument("map", help="a saved map's .pgm (its .yaml beside it)")
    c.add_argument("--robot", required=True, help="the robot whose laptop body sizes the footprint and range")
    c.add_argument("--area", default="arena")
    c.add_argument("--planted", nargs=2, type=float, action="append", metavar=("X", "Y"))
    c.add_argument("--inject", nargs=2, type=float, action="append", metavar=("X", "Y"))
    for name in ("mapped", "fallback"):
        c = sub.add_parser(name)
        c.add_argument("outcome")
        c.add_argument("log", help="the attempt log runs/<run>/<attempt>.jsonl")
        c.add_argument("--truth", required=True, help="emu_ctl.py truth after the run")
    c = sub.add_parser("cancel")
    c.add_argument("outcome")
    c.add_argument("watch", help="a6_probe.py watch around the cancel")
    c.add_argument("log", help="the attempt log runs/<run>/<attempt>.jsonl")
    for c in sub.choices.values():
        c.add_argument("--arena", default=str(ARENA))
        c.add_argument("--root", default=str(ROOT), help="what map_ref paths are relative to")
    args = parser.parse_args(argv)
    if args.cmd == "candidates":
        return cmd_candidates(args)
    if args.cmd == "cancel":
        return cmd_cancel(args)
    return _cmd_mapped(args, args.cmd.upper(), "llm" if args.cmd == "mapped" else "fallback")


if __name__ == "__main__":
    sys.exit(main())
