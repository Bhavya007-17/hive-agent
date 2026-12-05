"""Every tool call is checked here before it runs (B4), whoever made it (the model or the fallback):

    check(name, args, tools, snap, world, limits, elapsed_s, query, goal_words) -> Refusal | None

in this order: a tool of the list (else unknown_tool); its arguments against the tool's schema (bad_args); the time
budget (budget_time); for a move (scan, turn, drive, explore, approach): no behaviour already running (busy), a fresh
perception state (perception_stale: published within behavior.bumper_stale_periods state periods, no error), the
odometry ok (vo_not_ok: every move is closed loop on it, except a reverse away from a wall that fills the view,
below); the caps (one turn at most MAX_TURN_DEG, not under the turn
tolerance; drive / explore at least the drive tolerance); a clear corridor for a forward move (blocked: drive m and
explore inside the view must fit the depth's clearance less the body's front offset, the bumper margin and the
self-measured coast; a reverse only along the leg just driven forward and while the robot still faces its heading,
out of a corner, or away from a wall that fills the view, blind_reverse); room to turn (a turn, a scan or an explore that turns, with less than agent.turn_room_m ahead of the
body's front, while a reverse can retrace the leg just driven: no_turn_room, saying how far to back up; B3's turn
pivots on one wheel and swings the front forward); the end of the move within
mission.radius_m of the start (radius) and the path within mission.path_budget_m (path_budget); approach / finish
only on a detection the robot saw (unknown_detection), approach only on one of the latest look with nothing moved
since (stale_detection); a goal query of the goal's own words (query_not_in_goal).

Facing a wall (the user at the real camera car, B4 desktop gate 2026-12-05): placed against the white foam wall the
camera "sees all white": no floor fit, so nothing ahead is measured (front_blind), and a featureless view loses the
odometry. Then a reverse of up to agent.escape_back_m (policy) since the last forward leg may run, with or without a
leg to retrace and open loop when the odometry is lost (the behaviour times it at the self-measured rate, unverified);
a turn is sent back first (front_blind), every other move stays refused.

The user's two ways out, 2026-12-05 (turn_back_deg, seen_back_m): turned into a wall, the robot turns back the way it
came: the turn that undoes its last turn needs neither the floor nor the odometry (the behaviour runs it blind_ok,
timed when the odometry is lost), and a turn back is never undone in its turn. And it backs up into ground it
remembers free: with the odometry's pose its rear (body.length_m behind the camera, declared) may move back over
cells a look saw, keeping half the body's width plus depth_bumper.margin_m from every obstacle return any look found.

Limits gathers the numbers, each labelled by where it comes from (policy, self_measured, declared / observed)."""
from __future__ import annotations

import math
import re
from dataclasses import dataclass

from hive_agent.llm.client import tool_schema_problem

from .world import Pose

from .tools import MAX_TURN_DEG
from .world import wrap_deg

MOVES = ("scan", "turn", "drive", "explore", "approach")
_WORD = re.compile(r"[a-z]+(?:-[a-z]+)*")
STOP_WORDS = frozenset({"a", "an", "the"})


@dataclass(frozen=True)
class Refusal:
    code: str
    message: str

    def as_dict(self):
        return {"refused": self.code, "message": self.message}


@dataclass(frozen=True)
class Limits:
    """The numbers of one goal (`sources` says where each comes from)."""

    radius_m: float            # policy mission.radius_m
    path_budget_m: float       # policy mission.path_budget_m
    time_budget_s: float       # policy agent.time_budget_s (as long as one goal envelope allows)
    max_steps: int             # policy agent.max_steps
    explore_max_m: float       # policy agent.explore_max_m
    turn_room_m: float         # policy agent.turn_room_m: clearance ahead of the front a turn needs
    min_drive_m: float         # policy behavior.drive_tol_m: a shorter drive cannot be judged
    turn_tol_deg: float        # policy behavior.turn_tol_deg
    scan_step_deg: float       # policy scan.step_deg (the fallback's step)
    scan_step_min_deg: float   # 2 x behavior.turn_tol_deg (policy)
    scan_step_max_deg: float   # camera.hfov_deg (declared / observed), so consecutive looks overlap
    stop_m_default: float      # policy approach.stop_distance_m
    stop_m_min: float          # policy max(depth_bumper.margin_m, behavior.margin_m) + the self-measured coast
                               # at cruise: the behaviour node's bumper stop
    stop_m_max: float          # policy vantage.max_m
    range_tol_m: float         # policy approach.range_tol_m
    bearing_tol_deg: float     # policy approach.bearing_tol_deg
    margin_m: float            # policy depth_bumper.margin_m
    front_offset_m: float      # body.length_m / 2 - camera.mount_x_m (declared), 0 when unknown (from the camera)
    coast_m: float             # self_measured: cruise rate x v_coast_s
    perception_stale_s: float  # policy behavior.bumper_stale_periods / perception.state_hz
    basis: str                 # the depth bumper's basis: corridor (body.width_m known) | view
    hfov_deg: float            # camera.hfov_deg
    cell_m: float              # policy agent.visited_cell_m
    history_steps: int         # policy agent.history_steps
    invalid_replies: int       # policy agent.invalid_replies
    llm_timeout_s: float = 30.0  # policy agent.llm_timeout_s: the most one model decision may take
    escape_back_m: float = 0.0   # policy agent.escape_back_m: blind back-up out of a corner per forward leg
    body_length_m: float = 0.0   # body.length_m (declared), 0 when unknown: the rear sits that far behind the camera
    body_width_m: float = 0.0    # body.width_m (declared), 0 when unknown
    seen_m: float = 2.0          # policy agent.seen_m: how far a look counts the ground as looked at
    detour_deg: float = 45.0     # policy agent.detour_deg: the fallback's detour off a blocked line to an object
    detour_m: float = 0.5        # policy agent.detour_m: that detour's leg
    sources: tuple = ()

    def forward_room(self, clear_m):
        """How far a forward move may go given a clearance ahead from the camera (None: not measured -> 0)."""
        if clear_m is None:
            return 0.0
        return max(0.0, clear_m - self.front_offset_m - self.margin_m - self.coast_m)

    def explore_room(self, clear_m):
        """How far an explore drives given a clearance ahead: it stops agent.turn_room_m short (not the bumper's
        margin), so the robot can turn where it ends."""
        if clear_m is None:
            return 0.0
        return max(0.0, clear_m - self.front_offset_m - self.coast_m - max(self.turn_room_m, self.margin_m))

    def as_dict(self):
        return {k: getattr(self, k) for k in self.__dataclass_fields__ if k != "sources"}


def limits_of(cfg: dict, policy, hfov_deg) -> Limits:
    """Limits from a calibrated behaviour configuration (hive_agent.calib.behavior.behavior_config), the policy and
    the camera's field of view. ValueError when the calibration is due (no self-measured coast or cruise)."""
    if not cfg.get("calibrated") or cfg.get("self") is None:
        raise ValueError(f"calibration_due: {cfg.get('due') or 'no calibration'}")
    slf, bumper = cfg["self"], cfg["bumper"]
    coast = slf["cruise"]["v_achieved_mps"] * slf["response"]["v_coast_s"]
    p = policy.value
    # the skills' margin plans every forward move; the behaviour node keeps its own (behavior.margin_m) and refuses an
    # approach whose stop_m is inside it, so stop_m starts above the larger of the two
    margin = p("depth_bumper.margin_m")
    turn_tol = p("behavior.turn_tol_deg")
    scan_max = float(hfov_deg) if hfov_deg else p("scan.step_deg")
    return Limits(
        radius_m=p("mission.radius_m"), path_budget_m=p("mission.path_budget_m"),
        time_budget_s=p("agent.time_budget_s"), max_steps=int(p("agent.max_steps")),
        explore_max_m=p("agent.explore_max_m"), turn_room_m=p("agent.turn_room_m"),
        min_drive_m=p("behavior.drive_tol_m"), turn_tol_deg=turn_tol,
        scan_step_deg=min(p("scan.step_deg"), scan_max), scan_step_min_deg=2 * turn_tol, scan_step_max_deg=scan_max,
        stop_m_default=p("approach.stop_distance_m"), stop_m_min=round(max(margin, bumper["margin_m"]) + coast, 3),
        stop_m_max=p("vantage.max_m"), range_tol_m=p("approach.range_tol_m"),
        bearing_tol_deg=p("approach.bearing_tol_deg"), margin_m=margin,
        front_offset_m=bumper["front_offset_m"] or 0.0, coast_m=round(coast, 4),
        body_length_m=bumper.get("length_m") or 0.0, body_width_m=bumper.get("width_m") or 0.0,
        perception_stale_s=p("behavior.bumper_stale_periods") / p("perception.state_hz"), basis=bumper["basis"],
        hfov_deg=scan_max, cell_m=p("agent.visited_cell_m"), history_steps=int(p("agent.history_steps")),
        invalid_replies=int(p("agent.invalid_replies")), llm_timeout_s=p("agent.llm_timeout_s"),
        escape_back_m=p("agent.escape_back_m"), seen_m=p("agent.seen_m"), detour_deg=p("agent.detour_deg"),
        detour_m=p("agent.detour_m"),
        sources=(("policy", "mission.*, agent.*, approach.*, behavior.drive_tol_m / turn_tol_deg, scan.step_deg, "
                            "vantage.max_m, depth_bumper.margin_m (the skills' margin), behavior.margin_m (the "
                            "behaviour node's, in stop_m_min)"),
                 ("self_measured", "coast_m = cruise v_achieved_mps x response.v_coast_s"),
                 ("declared/observed", "camera.hfov_deg, body.length_m / camera.mount_x_m (front offset)")))


def goal_words(goal: str | None) -> frozenset:
    return frozenset(w for w in _WORD.findall((goal or "").lower()) if w not in STOP_WORDS)


def _refuse(code, message):
    return Refusal(code, message)


def check(name, args, tools, snap, world, limits: Limits, elapsed_s, *, query=None, goal=None):
    """None when the call may run now, else the Refusal (module doc)."""
    by_name = {t["name"]: t for t in tools}
    if name not in by_name:
        return _refuse("unknown_tool", f"{name!r} is not one of this robot's tools {sorted(by_name)}")
    problem = tool_schema_problem(by_name[name]["parameters"], args)
    if problem:
        return _refuse("bad_args", f"{name}: {problem}")
    if elapsed_s >= limits.time_budget_s and name not in ("stop", "give_up", "done"):
        return _refuse("budget_time", f"{elapsed_s:.0f} s of the {limits.time_budget_s:g} s budget (policy) used")
    if "query" in args:
        extra = sorted(goal_words(args["query"]) - goal_words(goal))
        if extra:
            return _refuse("query_not_in_goal", f"query {args['query']!r} names {extra}, which the goal does not: a "
                                                f"query is the goal's own words")
    if name in MOVES:
        problem = _move_problem(snap, limits)
        if problem is not None and problem.code == "vo_not_ok":
            back = escape_m(snap, world, limits) if front_blind(snap) else 0.0
            if name == "turn" and is_turn_back(args, world, limits):
                problem = None   # back the way it came (module doc)
            elif name == "drive" and back >= limits.min_drive_m and 0.0 < -args["m"] <= back + 1e-9:
                problem = None   # away from the wall, open loop (module doc); the drive checks follow
            else:
                way = _way_out(snap, world, limits)
                if way:
                    return _refuse("vo_not_ok", f"{problem.message}; {way}")
        if problem:
            return problem
    if name == "turn":
        if abs(args["deg"]) < limits.turn_tol_deg:
            return _refuse("too_small", f"|{args['deg']}| deg is under the turn tolerance {limits.turn_tol_deg:g} deg "
                                        f"(policy): it cannot be judged")
        if is_turn_back(args, world, limits):
            return None
        return _turn_room_problem(snap, world, limits)
    elif name == "scan":
        return _turn_room_problem(snap, world, limits)
    elif name == "drive":
        return _drive_problem(args["m"], snap, world, limits)
    elif name == "explore":
        return _explore_problem(args["heading_deg"], args["max_m"], snap, world, limits)
    elif name in ("approach", "finish"):
        det = world.detections.get(args["detection_id"])
        if det is None:
            return _refuse("unknown_detection", f"{args['detection_id']!r} is not a detection this robot saw "
                                                f"(known: {sorted(world.detections)[-8:]})")
        if name == "approach":
            return _approach_problem(det, args["stop_m"], snap, world, limits)
    return None


def _move_problem(snap, limits):
    if snap.behavior_running:
        return _refuse("busy", "a behaviour is still running: stop it first")
    if snap.perception is None or snap.perception_age_s is None:
        return _refuse("perception_stale", "no perception state read")
    if snap.perception.get("error"):
        return _refuse("perception_stale", f"the perception state has an error: {snap.perception['error']}"[:200])
    if snap.perception_age_s > limits.perception_stale_s:
        return _refuse("perception_stale", f"the perception state is {snap.perception_age_s:.2f} s old (> "
                                           f"{limits.perception_stale_s:g} s, policy)")
    if not snap.vo_ok or snap.pose is None:
        return _refuse("vo_not_ok", "visual odometry is lost or stale: a closed-loop move needs it")
    return None


def _end_problems(world, limits, x, y, path_add):
    far = world.from_start_m(x, y)
    if far > limits.radius_m:
        return _refuse("radius", f"the move ends {far:.2f} m from the start, beyond mission.radius_m "
                                 f"{limits.radius_m:g} m (policy)")
    if world.path_m + path_add > limits.path_budget_m:
        return _refuse("path_budget", f"path {world.path_m:.2f} m + {path_add:.2f} m exceeds mission.path_budget_m "
                                      f"{limits.path_budget_m:g} m (policy)")
    return None


def retrace_m(snap, world, limits) -> float:
    """How far a reverse may go now: what is left of the leg just driven forward while the robot still faces its
    heading (within behavior.turn_tol_deg), else 0 (after a turn the leg is no longer behind the robot)."""
    if world.last_forward_m <= 0.0 or world.leg_yaw_deg is None or snap.pose is None:
        return 0.0
    if abs(wrap_deg(math.degrees(snap.pose.yaw) - world.leg_yaw_deg)) >= limits.turn_tol_deg:
        return 0.0
    return world.last_forward_m


def front_blind(snap) -> bool:
    """True when the newest perception state, without an error, has no floor fit: nothing ahead is measured, as
    when a wall fills the view (module doc)."""
    p = snap.perception
    return p is not None and not p.get("error") and not (p.get("floor") or {}).get("ok")


def _cm_floor(m):
    return math.floor(m * 100) / 100


def turn_back_deg(world, limits):
    """The turn back the way the robot came: minus its last turn (the runtime's, measured, else asked); None when it
    had none, that turn was itself a turn back, or it is under behavior.turn_tol_deg (module doc)."""
    last = getattr(world, "last_turn", None)
    if not last or last.get("back") or not isinstance(last.get("deg"), (int, float)) \
            or abs(last["deg"]) < limits.turn_tol_deg:
        return None
    return round(-last["deg"], 1)


def is_turn_back(args, world, limits) -> bool:
    """The turn args are the turn back (within behavior.turn_tol_deg of turn_back_deg)."""
    back, deg = turn_back_deg(world, limits), args.get("deg")
    return back is not None and isinstance(deg, (int, float)) and abs(deg - back) <= limits.turn_tol_deg


SEEN_STEP_M = 0.02   # a remembered reverse is walked back in 2 cm steps


def seen_back_m(snap, world, limits) -> float:
    """How far a reverse may go into ground earlier looks saw free (module doc): along the heading behind the rear
    (body.length_m behind the camera's pose), every step's point keeps half body.width_m plus depth_bumper.margin_m from
    every obstacle return a look found, and the ground depth_bumper.margin_m past it lies in a cell a look saw; at
    most agent.explore_max_m. 0 without the odometry's pose or the body's size."""
    p = snap.pose
    if p is None or limits.body_length_m <= 0.0 or limits.body_width_m <= 0.0:
        return 0.0
    keep = limits.body_width_m / 2 + limits.margin_m
    dx, dy = -math.cos(p.yaw), -math.sin(p.yaw)
    room = 0.0
    while room + SEEN_STEP_M <= limits.explore_max_m + 1e-9:
        t = limits.body_length_m + room + SEEN_STEP_M
        past = t + limits.margin_m
        if world.cell(Pose(p.x + dx * past, p.y + dy * past, 0.0)) not in world.seen \
                or world.clearance(p.x + dx * t, p.y + dy * t) < keep:
            break
        room += SEEN_STEP_M
    return round(room, 2)


def _way_out(snap, world, limits):
    """What a refusal tells a robot facing a wall or without odometry to do first: the turn back, else a back-up
    (blind away from the wall, or into ground it saw free), else None."""
    back_turn = turn_back_deg(world, limits)
    if back_turn is not None:
        return f"turn back the way it came first: turn deg={back_turn:g} (that turn needs neither the floor nor the odometry)"
    back = max(escape_m(snap, world, limits) if front_blind(snap) else 0.0, seen_back_m(snap, world, limits))
    if back >= limits.min_drive_m and front_blind(snap):
        return (f"the view ahead has no floor (a wall fills it): back up first: drive m={-_cm_floor(back):.2f} at "
                f"most (agent.escape_back_m or ground a look saw free, policy)")
    return None


def escape_m(snap, world, limits) -> float:
    """How far a reverse may back out blind when there is no leg to retrace (the robot turned since it drove, or
    never drove): out of a corner, with less than agent.turn_room_m ahead of the front, what agent.escape_back_m
    (policy) leaves since the last forward leg, never more than that leg (the robot came from behind; 0 before any
    forward leg); away from a wall that fills the view (front_blind), what agent.escape_back_m leaves, with or without
    a leg (module doc); 0 otherwise."""
    if retrace_m(snap, world, limits) >= limits.min_drive_m:
        return 0.0
    left = max(0.0, limits.escape_back_m - world.escape_used_m)
    if front_blind(snap):
        return left
    clear = snap.clear_ahead(limits.basis)
    if clear is None or clear - limits.front_offset_m >= limits.turn_room_m:
        return 0.0
    return min(left, world.last_forward_m)


def turn_room_back_m(snap, world, limits):
    """(gap ahead of the front, how far to back up, how far a reverse may go, how) when a turn has less than
    agent.turn_room_m ahead and a reverse may back up: along the leg just driven, else out of the corner blind
    (escape_m); None when the turn has room, depth measured nothing ahead, or no reverse is allowed (then the
    behaviour's own bumper decides)."""
    clear = snap.clear_ahead(limits.basis)
    if clear is None:
        return None
    gap = clear - limits.front_offset_m
    retrace, seen = retrace_m(snap, world, limits), seen_back_m(snap, world, limits)
    allowed, how = ((retrace, "retraces the leg just driven") if retrace >= limits.min_drive_m else
                    (seen, "backs into ground a look saw free") if seen >= limits.min_drive_m else
                    (escape_m(snap, world, limits), "backs out of the corner blind (agent.escape_back_m)"))
    if gap >= limits.turn_room_m or allowed < limits.min_drive_m:
        return None
    back = min(round(max(limits.min_drive_m, limits.turn_room_m - gap), 2), math.floor(allowed * 100) / 100)
    return gap, back, allowed, how


def _turn_room_problem(snap, world, limits):
    if front_blind(snap):   # the behaviour's bumper refuses a turn it cannot see for: a way out first
        way = _way_out(snap, world, limits)
        if way:
            return _refuse("front_blind", f"the view ahead has no floor (a wall fills it) and a turn needs the "
                                          f"bumper to see: {way}")
        return None
    need = turn_room_back_m(snap, world, limits)
    if need is None:
        return None
    gap, back, allowed, how = need
    return _refuse("no_turn_room", f"a turn pivots on one wheel and swings the front forward: depth leaves {gap:.2f} m "
                                   f"ahead of the front, under agent.turn_room_m {limits.turn_room_m:g} m (policy); "
                                   f"back up first: drive m={-back:.2f} {how} ({allowed:.2f} m allowed)")


def _drive_problem(m, snap, world, limits):
    if abs(m) < limits.min_drive_m:
        return _refuse("too_small", f"|{m}| m is under the drive tolerance {limits.min_drive_m:g} m (policy)")
    retrace = retrace_m(snap, world, limits) if m < 0 else 0.0
    escape = max(escape_m(snap, world, limits), seen_back_m(snap, world, limits)) if m < 0 else 0.0
    if m < 0 and -m > max(retrace, escape) + 1e-9:
        why = ("shorter than asked" if max(retrace, escape) > 0.0 else
               "the robot turned since that leg" if world.last_forward_m > 0.0 else "no leg to retrace")
        return _refuse("blind_reverse", f"no sensor sees behind: a reverse may only retrace the leg just driven "
                                        f"forward, facing its heading, or back out of a corner (under "
                                        f"agent.turn_room_m ahead) or away from a wall that fills the view, up to "
                                        f"agent.escape_back_m since that leg, or into ground a look saw free "
                                        f"({max(retrace, escape):.2f} m now: {why})")
    if m > 0:
        clear = snap.clear_ahead(limits.basis)
        room = limits.forward_room(clear)
        if m > room:
            return _refuse("blocked", f"forward {m:g} m, but depth sees room for {room:.2f} m ahead ({limits.basis} "
                                      f"clear {clear} m less front offset {limits.front_offset_m:g}, margin "
                                      f"{limits.margin_m:g} (policy) and coast {limits.coast_m:g} (self_measured))")
    p = snap.pose or world.pose   # odometry lost: a reverse away from a wall ends near the last pose it gave
    if p is None:
        return None
    return _end_problems(world, limits, p.x + m * math.cos(p.yaw), p.y + m * math.sin(p.yaw), abs(m))


def _explore_problem(heading_deg, max_m, snap, world, limits):
    p = snap.pose
    rel = wrap_deg(heading_deg - math.degrees(p.yaw))
    cell = world.cell()
    if world.heading_bin(heading_deg) in world.blocked.get(cell, set()):
        return _refuse("blocked", f"heading {heading_deg:g} deg was found blocked from this cell")
    if abs(rel) >= limits.turn_tol_deg:   # the explore turns first (runtime.explore)
        problem = _turn_room_problem(snap, world, limits)
        if problem:
            return problem
    if abs(rel) <= limits.hfov_deg / 2:
        near, seen = snap.sector_nearest(rel, 10.0)
        if seen and near is not None and limits.forward_room(near) < limits.min_drive_m:
            return _refuse("blocked", f"heading {heading_deg:g} deg (bearing {rel:+.0f} deg) has an obstacle "
                                      f"{near:.2f} m away: no room for a drive")
    h = math.radians(heading_deg)
    return _end_problems(world, limits, p.x + max_m * math.cos(h), p.y + max_m * math.sin(h), max_m)


def _approach_problem(det, stop_m, snap, world, limits):
    if det["id"] not in world.current:
        return _refuse("stale_detection", f"{det['id']} is from an earlier look (the robot moved since): look again")
    if not det["passes"]:
        return _refuse("unknown_detection", f"{det['id']} does not pass the query's colour check")
    if det.get("range_m") is None or det.get("bearing_deg") is None:
        return _refuse("no_range", f"{det['id']} has no depth range: nothing to stop on")
    gap = det["range_m"] - stop_m
    if gap < limits.min_drive_m:
        return _refuse("already_close", f"{det['id']} is {det['range_m']:.2f} m away, within stop_m {stop_m:g} + "
                                        f"{limits.min_drive_m:g}: turn to face it or finish")
    near, seen = snap.sector_nearest(det["bearing_deg"], 5.0)
    if seen and near is not None and near < stop_m - limits.range_tol_m:
        return _refuse("blocked", f"an obstacle {near:.2f} m away along {det['id']}'s bearing, nearer than the stop")
    xy = det.get("xy")
    if xy is not None:
        h = math.atan2(xy[1] - snap.pose.y, xy[0] - snap.pose.x)
        end = (xy[0] - stop_m * math.cos(h), xy[1] - stop_m * math.sin(h))
        return _end_problems(world, limits, end[0], end[1], max(0.0, gap))
    return None
