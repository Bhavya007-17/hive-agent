"""The deterministic policy (B4): the same tools as the model, without a model. Used when no model is configured or
after two invalid replies, and labelled fallback wherever its steps are reported (rule 6, rule 11).

    next_call(world, snap, limits, mode) -> (tool name, args)

1. A passing detection of the latest look (nothing moved since): finish when it is within stop distance and centred
   (approach.stop_distance_m + range_tol_m, bearing_tol_deg; policy), else approach it at approach.stop_distance_m.
   Before an approach, depth along the line to it: an obstacle nearer than the object less the stop distance
   (line_blocked) would stop the approach short (B4 gate run 15, c: the line clipped the divider's end). Then back up
   first if there is no room to turn (rule 3), else detour: explore agent.detour_m at agent.detour_deg off the
   object's heading, to the side whose depth sees farther (the other side when that heading is blocked here).
   Approaches that were refused do not count toward giving up.
2. After an approach or a failed finish: look (the object is checked on a fresh frame, never an old one). After an
   explore with an object seen before it: turn to face where it was seen, then look.
3. No room to turn (under agent.turn_room_m ahead of the front) while a reverse may back up (along the leg just
   driven, else out of the corner, agent.escape_back_m): back up as far as the turn room needs
   (safety.turn_room_back_m: the check that would refuse the turn).
   A scan cut short by a failed turn (vo_lost, not the bumper) is scanned again, once.
4. No scan started within one cell size (0.25 m) of here (a scan's own pivots move the robot, B3's turn pivots on
   one wheel): scan at scan.step_deg (policy).
5. Otherwise explore along the lead of that scan (leads: its open headings, refused or blocked ones left out) whose
   leg end sees the most ground no look has seen yet (new_cells, within agent.seen_m; a heading already explored
   from here counts none: B4 gate run 12, c, the most open heading is where the scans already looked); ties go to
   the most room (the scan's clearance less front offset, coast and agent.turn_room_m, as the explore drives, up to
   agent.explore_max_m) less one cell per visited cell the leg crosses and one more when already explored from here.
6. No open heading while the leg just driven can be retraced: back along all of it (to where it started, whose leads
   remain). Otherwise give_up.

A free-text goal (mode goal) has no object the policy can look for: it gives up at once, saying so."""
from __future__ import annotations

import math

from .safety import escape_m, front_blind, retrace_m, seen_back_m, turn_back_deg, turn_room_back_m
from .world import wrap_deg

GIVE_UP_APPROACHES = 3   # approaches of the same object without a verified finish before the policy gives up
SHORTEN_STEP_M = 0.05    # a lead's leg is shortened in these steps until its end has room for a scan


def next_call(world, snap, limits, mode="find"):
    if mode != "find":
        return "give_up", {"reason": "no model: the deterministic policy only pursues find goals, not a free-text one"}
    last = world.steps[-1] if world.steps else None
    last_tool = last[2] if last else None
    last_out = last[4] if last else {}
    passing = world.current_passing()
    if passing:
        best = min(passing, key=lambda d: (abs(d["bearing_deg"] or 0.0), d["range_m"] or 99.0))
        close = best["range_m"] is not None and best["range_m"] <= limits.stop_m_default + limits.range_tol_m
        if close and abs(best["bearing_deg"]) <= limits.bearing_tol_deg:
            if not (last_tool == "finish" and not last_out.get("verified") and last_out.get("detection_id") == best["id"]):
                return "finish", {"detection_id": best["id"]}
        approaches = sum(1 for s in world.steps if s[2] == "approach" and not s[4].get("refused"))
        if approaches >= GIVE_UP_APPROACHES and not close:
            return "give_up", {"reason": f"{approaches} approaches did not end within stop distance of the object"}
        if close:   # within stop distance but off centre, or its finish just failed: face it again
            if abs(best["bearing_deg"]) >= limits.turn_tol_deg:
                return "turn", {"deg": round(best["bearing_deg"], 1)}
            return "look", {}
        if line_blocked(best, snap, limits) is not None:
            return _detour(world, snap, limits, best)
        return "approach", {"detection_id": best["id"], "stop_m": limits.stop_m_default}
    if last_tool in ("approach", "finish") or (last_tool == "turn" and world.detections):
        return "look", {}
    if front_blind(snap) or not snap.vo_ok:   # turned into a wall: turn back the way it came (the user, 2026-12-05)
        back_turn = turn_back_deg(world, limits)
        if back_turn is not None:
            return "turn", {"deg": back_turn}
    if front_blind(snap):   # a wall fills the view: back away from it, blind or into ground a look saw free
        back = max(escape_m(snap, world, limits), seen_back_m(snap, world, limits))
        if back >= limits.min_drive_m:
            return "drive", {"m": -math.floor(back * 100) / 100}
    cornered = turn_room_back_m(snap, world, limits)
    if cornered is not None:
        return "drive", {"m": -cornered[1]}
    seen = _last_passing(world)
    if last_tool == "explore" and seen is not None and seen.get("xy") is not None and world.pose is not None:
        rel = wrap_deg(math.degrees(math.atan2(seen["xy"][1] - world.pose.y, seen["xy"][0] - world.pose.x))
                       - math.degrees(world.pose.yaw))
        if abs(rel) >= limits.turn_tol_deg:
            return "turn", {"deg": round(rel, 1)}
        return "look", {}
    if last_tool == "scan" and "ended failed" in (last_out.get("reason") or "") and not (
            len(world.steps) > 1 and world.steps[-2][2] == "scan"):
        return "scan", {"step_deg": limits.scan_step_deg}
    cell = world.cell()
    here = world.scan_near()
    if here is None:
        return "scan", {"step_deg": limits.scan_step_deg}
    tried = {world.heading_bin(s[3]["heading_deg"]) for s in world.steps
             if s[2] == "explore" and world.cell_of_step(s[0]) in (cell, here)}

    def score(lead):
        again = world.heading_bin(lead["heading_deg"]) in tried
        return (0 if again else lead["new_cells"],
                lead["room_m"] - limits.cell_m * lead["visited_cells"] - (limits.cell_m if again else 0.0))

    options = leads(world, limits)
    if not options:
        back = retrace_m(snap, world, limits)
        if back >= limits.min_drive_m:
            return "drive", {"m": -math.floor(back * 100) / 100}
        return "give_up", {"reason": "no heading with room to drive from here (every scanned heading blocked)"}
    best = max(options, key=score)
    return "explore", {"heading_deg": best["heading_deg"], "max_m": best["room_m"]}


def line_blocked(det, snap, limits):
    """The nearest obstacle depth sees on the straight line to det, nearer than det less the stop distance and range
    tolerance (the approach would stop on it short of det), within the approach's corridor around det's bearing (half
    the corridor's width and the bumper margin to each side; a 5 deg band when the width is unknown); None if none."""
    free = snap.free()
    if free is None or det.get("range_m") is None or det.get("bearing_deg") is None:
        return None
    width = (free.get("corridor") or {}).get("width_m")
    half = None if width is None else width / 2 + limits.margin_m
    limit = det["range_m"] - limits.stop_m_default - limits.range_tol_m
    near = []
    for s in free.get("sectors", []):
        n = s.get("nearest_m")
        if n is None or n >= limit:
            continue
        off = abs(wrap_deg(s["bearing_deg"] - det["bearing_deg"]))
        if (off <= 5.0) if half is None else (off < 90.0 and n * math.sin(math.radians(off)) <= half):
            near.append(n)
    return min(near) if near else None


def clearer_side(bearing_deg, snap) -> int:
    """+1 (left) or -1 (right) of bearing_deg: the side whose depth sectors see farther on average (an obstacle's
    range, else the floor seen; a sector with neither counts 0)."""
    sectors = (snap.free() or {}).get("sectors", [])

    def reach(sign):
        vals = [s["nearest_m"] if s.get("nearest_m") is not None else (s.get("floor_seen_m") or 0.0)
                for s in sectors if sign * wrap_deg(s["bearing_deg"] - bearing_deg) > 0]
        return sum(vals) / len(vals) if vals else 0.0
    return 1 if reach(1) >= reach(-1) else -1


def _detour(world, snap, limits, det):
    cornered = turn_room_back_m(snap, world, limits)
    if cornered is not None:
        return "drive", {"m": -cornered[1]}
    toward = det.get("heading_deg")
    if toward is None:
        toward = math.degrees(world.pose.yaw) + det["bearing_deg"]
    side = clearer_side(det["bearing_deg"], snap)
    blocked = world.blocked_here()
    for s in (side, -side):
        heading = wrap_deg(toward + s * limits.detour_deg)
        if world.heading_bin(heading) not in blocked:
            return "explore", {"heading_deg": round(heading, 1), "max_m": limits.detour_m}
    return "give_up", {"reason": f"depth sees an obstacle on the line to {det['id']} and both detours are blocked"}


def _last_passing(world):
    seen = [d for d in world.detections.values() if d["passes"]]
    return max(seen, key=lambda d: d["step"]) if seen else None


def leads(world, limits) -> list:
    """The open headings of the scan in use here (World.scan_near), each with room_m (what an explore drives along it:
    the scan's clearance less front offset, coast and agent.turn_room_m, up to agent.explore_max_m, shortened so the
    leg ends where every obstacle return depth found is agent.turn_room_m plus half a cell away: a scan there has
    room to turn, B4 gate runs 16-18, c; a lead with less room than a cell is left out), new_cells (the
    cells within agent.seen_m of that leg's end no look has seen yet, World.unseen_from, within mission.radius_m of
    the start) and visited_cells (visited cells the leg crosses). Headings refused or found blocked from here, and
    those with less room than a drive, are left out; [] before a scan here."""
    here = world.scan_near()
    if here is None:
        return []
    x0, y0 = (world.pose.x, world.pose.y) if world.pose is not None else world.scan_xy[here]
    blocked = world.blocked_here()
    out = []
    for heading, clear in world.scans[here]:
        if world.heading_bin(heading) in blocked:
            continue
        a = math.radians(heading)
        room = min(limits.explore_room(clear), limits.explore_max_m)
        need = limits.turn_room_m + limits.cell_m / 2
        while room >= limits.cell_m and world.clearance(x0 + room * math.cos(a), y0 + room * math.sin(a)) < need:
            room = round(room - SHORTEN_STEP_M, 3)
        if room < limits.cell_m:
            continue
        out.append({"heading_deg": round(wrap_deg(heading), 1), "room_m": round(room, 2),
                    "new_cells": world.unseen_from(x0 + room * math.cos(a), y0 + room * math.sin(a), limits.seen_m,
                                                   limits.radius_m),
                    "visited_cells": world.visit_count_along(heading, room)})
    return out
