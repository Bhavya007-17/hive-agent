#!/usr/bin/env python3
"""HIVE Phase A10: where the observer parks to see the tracked car's route (docs/TRACKING.md, observer placement).

The observer (the LiDAR car) must stand still while it tracks the gripper car, so it is parked first at a taught place
of its own. This tool ranks the arena's zones (teach places are zone ids) for that: on the observer's own saved map
it ray-casts samples of the tracked car's route (the route's waypoints, then the approach from its end to the centre
of its `to` zone) from every candidate parking pose and reports the visible fraction of each zone's best one.

    map         the observer's saved map (<stem>.pgm / <stem>.yaml, map_saver's trinary format), with the tracked
                car's own footprint at the operator's start pose cleared as the peer localizer clears it
                (track_params CLEAR_MARGIN_M): it stood there while the observer mapped
    samples     at most SAMPLE_STEP_M apart along the path, every corner one; a sample whose own cell is not free
                (an obstacle on the approach, or unknown) is left out and counted
    candidates  a LATTICE_M lattice of each zone; a candidate needs every cell its disc of the observer's half
                diagonal + FREE_MARGIN_M touches to be free (any yaw fits) and stands at least both half diagonals
                + ROUTE_MARGIN_M off the path (the tracked car passes without touching it)
    sight       a sample is visible when every cell the segment candidate -> sample crosses is free (the exact
                grid walk teach uses, hive_agent skills/mapping/grid.segment_cells): an occupied cell hides it,
                an unknown or off-map cell leaves it unknown, never visible
    rank        the car stands still at both ends of the route (confirm_track at its start, the arrival checks
                at its end), so a candidate that does not see both ranks last; then by the longest gap (the path
                length between the visible samples around a run of unseen ones: the localizer coasts at most
                coast_scans scan periods, coast_m at RPP's cruise speed, before the track is lost); then by the
                visible fraction; then by the farthest sample (the range the lidar must reach)

    python3 scripts/observer_place.py <tracked> --observer <observer> --map <stem> --route <route_id> \\
        --at <location_id> --initial X,Y,YAW [--json FILE]

--at / --initial are the operator's (evidence operator), checked as scripts/track_up.sh checks them. The profile
comes from HIVE_FLEET (or .env). Exit status: 0 a parking pose that sees both ends of the route, 1 refused or
none, 2 usage.
"""
import argparse
import hashlib
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

import arena
import car_params
import fleet
import nav_params
import track_params  # puts the checkout's hive_agent and hive_car_stack on sys.path

from hive_agent.skills.mapping import frontiers as fr  # noqa: E402
from hive_agent.skills.mapping import grid as gd  # noqa: E402
from hive_car_stack import track_core as tc  # noqa: E402

SCHEMA = "hive.observer-place.v1"
SAMPLE_STEP_M = 0.1   # route samples at most this far apart
LATTICE_M = 0.1       # candidate parking poses
FREE_MARGIN_M = 0.05  # free cells this far beyond the observer's half diagonal
ROUTE_MARGIN_M = 0.10  # gap between the two footprints' discs when the tracked car passes the observer


class PlaceError(Exception):
    """Inputs this tool refuses; the message says what to fix."""


def samples(points, step):
    """Points at most step apart along the polyline, every vertex one. Raises ValueError."""
    if not (isinstance(step, (int, float)) and math.isfinite(step) and step > 0):
        raise ValueError(f"sample step must be a number > 0, got {step!r}")
    pts = [tuple(map(float, p)) for p in points]
    if len(pts) < 2:
        raise ValueError("a path needs at least 2 points")
    out = [pts[0]]
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        length = math.hypot(x1 - x0, y1 - y0)
        if length == 0.0:
            continue
        n = max(1, math.ceil(length / step - 1e-9))
        out += [(x0 + (x1 - x0) * i / n, y0 + (y1 - y0) * i / n) for i in range(1, n + 1)]
    return out


def sight(grid, start, end):
    """'visible', 'hidden' (an occupied cell on the segment) or 'unknown' (an unknown or off-map cell, none
    occupied)."""
    meta, unknown = grid.meta, False
    for mx, my in gd.segment_cells(meta, start, end):
        if not fr.in_bounds(mx, my, meta.width, meta.height):
            unknown = True
            continue
        value = grid.data[my, mx]
        if value == gd.OCCUPIED:
            return "hidden"
        if value != gd.FREE:
            unknown = True
    return "unknown" if unknown else "visible"


def fits(grid, x, y, radius):
    """True when every cell the disc (x, y, radius) touches is on the map and free."""
    meta, res = grid.meta, grid.meta.resolution
    mx0, mx1 = math.floor((x - radius - meta.origin_x) / res), math.floor((x + radius - meta.origin_x) / res)
    my0, my1 = math.floor((y - radius - meta.origin_y) / res), math.floor((y + radius - meta.origin_y) / res)
    for my in range(my0, my1 + 1):
        for mx in range(mx0, mx1 + 1):
            cx, cy = meta.origin_x + mx * res, meta.origin_y + my * res
            dx, dy = max(cx - x, 0.0, x - (cx + res)), max(cy - y, 0.0, y - (cy + res))
            if dx * dx + dy * dy > radius * radius:
                continue
            if not fr.in_bounds(mx, my, meta.width, meta.height) or grid.data[my, mx] != gd.FREE:
                return False
    return True


def distance_to_path(points, x, y):
    """The shortest distance from (x, y) to the polyline's segments."""
    best = math.inf
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        dx, dy = x1 - x0, y1 - y0
        span = dx * dx + dy * dy
        t = 0.0 if span == 0 else min(1.0, max(0.0, ((x - x0) * dx + (y - y0) * dy) / span))
        best = min(best, math.hypot(x - (x0 + t * dx), y - (y0 + t * dy)))
    return best


def lattice(rect, step):
    """(x, y) every step across the rect [x_min, y_min, x_max, y_max], its edges included."""
    x0, y0, x1, y1 = rect
    nx, ny = math.floor((x1 - x0) / step + 1e-9), math.floor((y1 - y0) / step + 1e-9)
    return [(round(x0 + i * step, 9), round(y0 + j * step, 9)) for i in range(nx + 1) for j in range(ny + 1)]


def gaps(pts, seen):
    """(both ends visible, the longest path length between the visible samples around a run of unseen ones)."""
    ends = seen[0] == "visible" and seen[-1] == "visible"
    longest, last, along = 0.0, None, 0.0  # last: the path length at the last visible sample
    for i, (p, s) in enumerate(zip(pts, seen)):
        if i:
            along += math.dist(pts[i - 1], p)
        if s == "visible":
            if last is not None and seen[i - 1] != "visible":
                longest = max(longest, along - last)
            last = along
    return ends, longest


def _row(zone, best, count, pts):
    if best is None:
        return {"zone": zone, "pose": None, "candidates": count, "visible": 0, "hidden": 0, "unknown": 0,
                "fraction": 0.0, "ends_visible": False, "longest_gap_m": None, "farthest_m": None,
                "hidden_at": [], "first_sample": None}
    key, x, y, seen, far = best
    return {"zone": zone, "pose": [x, y], "candidates": count, "visible": seen.count("visible"),
            "hidden": seen.count("hidden"), "unknown": seen.count("unknown"),
            "fraction": round(seen.count("visible") / len(pts), 4), "ends_visible": not key[0],
            "longest_gap_m": round(key[1], 3), "farthest_m": round(far, 3),
            "hidden_at": [[round(p[0], 3), round(p[1], 3)] for p, s in zip(pts, seen) if s == "hidden"],
            "first_sample": seen[0]}


def rank_zones(grid, zones, pts, path, free_radius, route_clear):
    """One row per zone, best first (module docstring, rank): its best candidate by the same order and what that
    candidate sees; a zone without a candidate is last, pose None."""
    rows = []
    for zone, rect in zones.items():
        best, count = None, 0
        for x, y in lattice(rect, LATTICE_M):
            if distance_to_path(path, x, y) < route_clear or not fits(grid, x, y, free_radius):
                continue
            count += 1
            seen = [sight(grid, (x, y), p) for p in pts]
            far = max(math.hypot(p[0] - x, p[1] - y) for p in pts)
            ends, gap = gaps(pts, seen)
            key = (not ends, round(gap, 9), -seen.count("visible"), far, x, y)
            if best is None or key < best[0]:
                best = (key, x, y, seen, far)
        rows.append(_row(zone, best, count, pts))
    placed = sorted((r for r in rows if r["pose"] is not None),
                    key=lambda r: (not r["ends_visible"], r["longest_gap_m"], -r["fraction"], r["farthest_m"],
                                   r["zone"]))
    return placed + sorted((r for r in rows if r["pose"] is None), key=lambda r: r["zone"])


def _half_diagonal(box):
    return math.hypot(box["length_m"], box["width_m"]) / 2.0


def _arena(root, profile):
    path = Path(root) / "arena" / f"arena.{profile}.yaml"
    try:
        data = arena.load_arena(path)
        zones = {z["id"]: tuple(float(v) for v in z["rect"]) for z in data.get("zones") or []}
        routes = {r["id"]: r for r in data.get("routes") or []}
    except (arena.ArenaError, AttributeError, KeyError, TypeError, ValueError) as exc:
        raise PlaceError(f"{path.name}: no zones and routes to place the observer on: {exc}") from exc
    return path.name, zones, routes


def route_path(name, zones, routes, route_id):
    """The route's waypoints, then its `to` zone's centre (the approach); and that zone's id."""
    if route_id not in routes:
        raise PlaceError(f"{name} has no route {route_id} (routes: {', '.join(sorted(routes)) or 'none'})")
    route = routes[route_id]
    to = route.get("to")
    if to not in zones:
        raise PlaceError(f"route {route_id} ends at {to!r}, not a zone of {name}")
    try:
        path = [(float(x), float(y)) for x, y in route["waypoints"]]
    except (KeyError, TypeError, ValueError) as exc:
        raise PlaceError(f"route {route_id}: waypoints are not [x, y] pairs: {exc}") from exc
    x0, y0, x1, y1 = zones[to]
    centre = ((x0 + x1) / 2.0, (y0 + y1) / 2.0)
    if not path or math.dist(path[-1], centre) > 1e-9:
        path.append(centre)
    if len(path) < 2:
        raise PlaceError(f"route {route_id} has no length")
    return path, to


def cleared(raw, box, pose, margin_m):
    """The map with the tracked car's footprint at pose cleared, as hive_car_stack.localizer_core.nav_grid does."""
    g = tc.Grid(raw.data.astype(np.int16), raw.meta.resolution, raw.meta.origin_x, raw.meta.origin_y)
    return gd.Grid(tc.clear_box(g, box, tuple(pose), margin_m).data.astype(np.int8), raw.meta)


def plan(root, tracked_id, observer_id, profile, map_stem, route_id, at, initial_text):
    """The hive.observer-place.v1 document as a new dict. Raises PlaceError."""
    root = Path(root)
    try:
        params = track_params.build(root, tracked_id, observer_id, profile)
        start = track_params.start(root, profile, at, initial_text)
    except track_params.TrackParamsError as exc:
        raise PlaceError(str(exc)) from exc
    name, zones, routes = _arena(root, profile)
    path, to = route_path(name, zones, routes, route_id)
    try:
        raw = gd.load_map(map_stem)
    except gd.MapFileError as exc:
        raise PlaceError(f"the observer's map: {exc}") from exc
    tb, ob = params["tracked_box"], params["observer_box"]
    tracking = params["tracking"]
    margin = tracking["clear_margin_m"]
    try:
        cruise = nav_params.CRUISE_FRACTION * car_params.resolve(root, tracked_id, profile)["caps"]["v_max_mps"]
    except car_params.CarParamsError as exc:
        raise PlaceError(str(exc)) from exc
    coast_m = tracking["coast_scans"] / tracking["scan_rate_hz"] * cruise
    grid = cleared(raw, tc.Box(tb["length_m"], tb["width_m"]), start["initial"], margin)
    pts = samples(path, SAMPLE_STEP_M)
    counted = [p for p in pts if grid.value_at(*p) == gd.FREE]
    if not counted:
        raise PlaceError(f"no sample of route {route_id} lies on a free cell of the map: is it the observer's map "
                         "of this arena?")
    free_radius = _half_diagonal(ob) + FREE_MARGIN_M
    route_clear = _half_diagonal(tb) + _half_diagonal(ob) + ROUTE_MARGIN_M
    rows = rank_zones(grid, zones, counted, path, free_radius, route_clear)
    x, y, yaw = start["initial"]
    return {
        "schema": SCHEMA, "profile": profile, "tracked": tracked_id, "observer": observer_id,
        "map": {"stem": str(map_stem), "pgm_sha256": hashlib.sha256(Path(f"{map_stem}.pgm").read_bytes()).hexdigest()},
        "route": {"id": route_id, "to": to, "path": [list(p) for p in path]},
        "initial": {"at": at, "x": x, "y": y, "yaw": yaw, "evidence": start["evidence"], "cleared_margin_m": margin},
        "free_radius_m": free_radius, "route_clearance_m": route_clear, "lattice_m": LATTICE_M,
        "coast_m": coast_m, "coast": {"scans": tracking["coast_scans"], "scan_rate_hz": tracking["scan_rate_hz"],
                                      "cruise_mps": cruise},
        "samples": {"step_m": SAMPLE_STEP_M, "total": len(pts), "counted": len(counted),
                    "off_free": len(pts) - len(counted), "first": list(counted[0]), "last": list(counted[-1])},
        "zones": rows,
        "best": rows[0] if rows and rows[0]["pose"] is not None and rows[0]["ends_visible"] else None,
    }


def report(doc):
    """The ranking as text lines, best first."""
    s, r, i = doc["samples"], doc["route"], doc["initial"]
    lines = [
        f"observer_place.py: {doc['tracked']} observed by {doc['observer']} ({doc['profile']}), map {doc['map']['stem']}",
        f"  route {r['id']} + approach to {r['to']}: {s['total']} samples at most {s['step_m']} m apart, "
        f"{s['counted']} on free cells ({s['off_free']} on an obstacle or unknown, left out)",
        f"  start: {i['at']} {i['x']:g},{i['y']:g},{i['yaw']:g}, evidence {i['evidence']}: the tracked footprint "
        f"there cleared by {i['cleared_margin_m']} m",
        f"  candidates: a {doc['lattice_m']} m lattice of each zone, free within {doc['free_radius_m']:.3f} m, at "
        f"least {doc['route_clearance_m']:.3f} m off the route",
        f"  coast: {doc['coast']['scans']} scans at {doc['coast']['scan_rate_hz']:g} Hz at the cruise "
        f"{doc['coast']['cruise_mps']:.3g} m/s = {doc['coast_m']:.3f} m unseen before the track is lost",
        f"{'rank':<5}{'zone':<15}{'pose':<15}{'ends':<6}{'gap':<8}{'visible':<9}{'hidden':<8}{'unknown':<9}"
        f"{'farthest':<10}candidates",
    ]
    for n, row in enumerate(doc["zones"], 1):
        if row["pose"] is None:
            lines.append(f"{'-':<5}{row['zone']:<15}{'no candidate':<65}{row['candidates']}")
            continue
        pose = f"({row['pose'][0]:.2f}, {row['pose'][1]:.2f})"
        lines.append(f"{n:<5}{row['zone']:<15}{pose:<15}{'seen' if row['ends_visible'] else 'NOT':<6}"
                     f"{row['longest_gap_m']:<4.2f} m  {row['visible']}/{s['counted']:<6}{row['hidden']:<8}"
                     f"{row['unknown']:<9}{row['farthest_m']:<5.2f} m   {row['candidates']}")
    best = doc["best"]
    if best is None:
        lines.append("no zone has a parking pose that sees both ends of the route (where the car stands to confirm "
                     "its track and to arrive): map more of the arena or choose another route")
    else:
        if best["longest_gap_m"] > doc["coast_m"]:
            lines.append(f"warning: the best pose leaves {best['longest_gap_m']:.2f} m of the route unseen, more than "
                         f"the {doc['coast_m']:.3f} m coast: the track may be lost there (navigate_to then ends "
                         "LOCALIZATION_INVALID)")
        lines.append(f"best: {best['zone']} ({best['pose'][0]:.2f}, {best['pose'][1]:.2f}) sees {best['visible']}/"
                     f"{s['counted']} ({best['fraction']:.0%}): park {doc['observer']} there, teach it as its place "
                     f"{best['zone']} (hive-agent teach place {doc['observer']} {best['zone']}), navigate_to it, then "
                     f"scripts/track_up.sh {doc['tracked']} --observer {doc['observer']} --at {i['at']} --initial "
                     f"{i['x']:g},{i['y']:g},{i['yaw']:g}")
    return lines


def _parser():
    parser = argparse.ArgumentParser(prog="observer_place.py", description="HIVE Phase A10 observer placement.")
    parser.add_argument("--root", default=str(fleet.DEFAULT_ROOT))
    parser.add_argument("tracked_id")
    parser.add_argument("--observer", required=True)
    parser.add_argument("--map", required=True, help="the observer's saved map, without .pgm / .yaml")
    parser.add_argument("--route", required=True)
    parser.add_argument("--at", required=True)
    parser.add_argument("--initial", required=True)
    parser.add_argument("--json", help="also write the hive.observer-place.v1 document here")
    return parser


def main(argv=None, environ=None):
    args = _parser().parse_args(argv)
    environ = os.environ if environ is None else environ
    root = Path(args.root)
    try:
        profile = fleet.resolve_profile(environ, root / ".env")
        doc = plan(root, args.tracked_id, args.observer, profile, args.map, args.route, args.at, args.initial)
    except (fleet.FleetError, PlaceError) as exc:
        print(f"observer_place.py: REFUSED: {exc}", file=sys.stderr)
        return 1
    print("\n".join(report(doc)))
    if args.json:
        Path(args.json).write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    return 0 if doc["best"] is not None else 1


if __name__ == "__main__":
    sys.exit(main())
