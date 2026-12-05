"""The deterministic policy (B4): the same tools as the model, without a model. Used when no model is configured or
after two invalid replies, and labelled fallback wherever its steps are reported (rule 6, rule 11).

    next_call(world, snap, limits, mode) -> (tool name, args)

1. A passing detection of the latest look (nothing moved since): finish when it is within stop distance and centred
   (approach.stop_distance_m + range_tol_m, bearing_tol_deg; policy), else approach it at approach.stop_distance_m.
2. After an approach or a failed finish: look (the object is checked on a fresh frame, never an old one).
3. No room to turn (under agent.turn_room_m ahead of the front) while a reverse may back up (along the leg just
   driven, else out of the corner, agent.escape_back_m): back up as far as the turn room needs
   (safety.turn_room_back_m: the check that would refuse the turn).
4. No scan started within one cell size (0.25 m) of here (a scan's own pivots move the robot, B3's turn pivots on
   one wheel): scan at scan.step_deg (policy).
5. Otherwise explore toward the most open, least-visited heading of that scan: room (the scan's clearance
   less front offset, coast and agent.turn_room_m, as the explore drives) up to agent.explore_max_m, less one cell
   per visited cell the leg crosses and
   one more when that heading was already explored from here; headings refused or found blocked are skipped.
6. Nothing open: give_up.

A free-text goal (mode goal) has no object the policy can look for: it gives up at once, saying so."""
from __future__ import annotations

from .safety import turn_room_back_m
from .world import wrap_deg

GIVE_UP_APPROACHES = 3   # approaches of the same object without a verified finish before the policy gives up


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
        approaches = sum(1 for s in world.steps if s[2] == "approach")
        if approaches >= GIVE_UP_APPROACHES and not close:
            return "give_up", {"reason": f"{approaches} approaches did not end within stop distance of the object"}
        if close:   # within stop distance but off centre, or its finish just failed: face it again
            if abs(best["bearing_deg"]) >= limits.turn_tol_deg:
                return "turn", {"deg": round(best["bearing_deg"], 1)}
            return "look", {}
        return "approach", {"detection_id": best["id"], "stop_m": limits.stop_m_default}
    if last_tool in ("approach", "finish") or (last_tool == "turn" and world.detections):
        return "look", {}
    cornered = turn_room_back_m(snap, world, limits)
    if cornered is not None:
        return "drive", {"m": -cornered[1]}
    cell = world.cell()
    here = world.scan_near()
    if here is None:
        return "scan", {"step_deg": limits.scan_step_deg}
    best, best_score = None, None
    tried = {world.heading_bin(s[3]["heading_deg"]) for s in world.steps
             if s[2] == "explore" and world.cell_of_step(s[0]) in (cell, here)}
    blocked = world.blocked_here()
    for heading, clear in world.scans[here]:
        if world.heading_bin(heading) in blocked:
            continue
        room = min(limits.explore_room(clear), limits.explore_max_m)
        if room < limits.min_drive_m:
            continue
        score = room - limits.cell_m * world.visit_count_along(heading, room) \
            - (limits.cell_m if world.heading_bin(heading) in tried else 0.0)
        if best_score is None or score > best_score + 1e-9:
            best, best_score = (heading, room), score
    if best is None:
        return "give_up", {"reason": "no heading with room to drive from here (every scanned heading blocked)"}
    return "explore", {"heading_deg": round(wrap_deg(best[0]), 1), "max_m": round(best[1], 2)}
