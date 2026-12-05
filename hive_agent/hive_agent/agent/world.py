"""What the agent loop knows during one goal (B4), all in the visual odometry frame (x forward and y left of the
odometry's first image, on the floor; yaw counter-clockwise): the latest sensor snapshot, the start pose, the path,
the 0.25 m cells visited and the headings looked at from each, the detections seen, and the steps so far.

    Snapshot   one reading of the perception state, the behaviour state and the odometry pose (runtime.refresh)
    World      the goal's memory; update(...) after each step, summary(...) for the model and the fallback
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

HEADING_BIN_DEG = 15.0   # looks are remembered per 15 deg heading bin (a camera's look spans about 69 deg)


@dataclass(frozen=True)
class Pose:
    x: float
    y: float
    yaw: float   # rad

    def as_dict(self, start=None):
        out = {"x_m": round(self.x, 3), "y_m": round(self.y, 3), "yaw_deg": round(math.degrees(self.yaw), 1)}
        if start is not None:
            out["from_start_m"] = round(math.hypot(self.x - start.x, self.y - start.y), 3)
        return out


@dataclass(frozen=True)
class Snapshot:
    """One reading. perception: the hive.perception-state.v1 document (None: none read); perception_age_s: since it
    was published (agent machine clock); behavior: the hive.behavior-state.v1 document; pose: the odometry pose on the
    floor (None when lost or unread); vo_ok: the odometry is tracking and fresh; guard_mode: the cmd guard's mode."""

    t: float
    perception: dict | None
    perception_age_s: float | None
    behavior: dict | None
    pose: Pose | None
    vo_ok: bool
    guard_mode: str | None = None
    problems: tuple = ()

    @property
    def behavior_running(self) -> bool:
        current = (self.behavior or {}).get("behavior")
        return isinstance(current, dict) and current.get("status") == "running"

    @property
    def frame_stamp(self):
        return None if self.perception is None else self.perception.get("frame_stamp")

    def free(self) -> dict | None:
        p = self.perception or {}
        return p.get("free") if not p.get("error") and (p.get("floor") or {}).get("ok") else None

    def clear_ahead(self, basis: str) -> float | None:
        """The clearance ahead from the camera on the bumper's basis (corridor | view), None when not measured."""
        free = self.free()
        part = None if free is None else free.get(basis)
        return None if not part else part.get("clear_m")

    def sector_nearest(self, bearing_deg: float, half_width_deg: float):
        """(nearest obstacle m or None, seen: any sector of the band measured) over the sectors whose centre lies
        within half_width_deg of bearing_deg; None, False when free space is not measured or the band is outside the
        view."""
        free = self.free()
        if free is None:
            return None, False
        band = [s for s in free.get("sectors", []) if abs(s["bearing_deg"] - bearing_deg) <= half_width_deg]
        if not band:
            return None, False
        near = [s["nearest_m"] for s in band if s.get("nearest_m") is not None]
        seen = any(s.get("nearest_m") is not None or s.get("floor_seen_m") is not None for s in band)
        return (min(near) if near else None), seen


def wrap_deg(angle: float) -> float:
    return (angle + 180.0) % 360.0 - 180.0


@dataclass
class World:
    cell_m: float
    start: Pose | None = None
    pose: Pose | None = None
    path_m: float = 0.0
    last_forward_m: float = 0.0                        # what a reverse may retrace of the leg just driven forward
    leg_yaw_deg: float | None = None                   # that leg's heading (the first pose after it)
    leg_pending: bool = False                          # a leg just ended: the next pose gives its heading
    escape_used_m: float = 0.0                         # blind back-up out of a corner since the last forward leg
    last_turn: dict | None = None                      # the runtime's last turn {deg, back} (safety.turn_back_deg)
    approach_from: tuple | None = None                 # (path_m, yaw_deg, tol_deg) when an approach just ended
    cells: dict = field(default_factory=dict)          # (i, j) -> first step it was visited
    looks: dict = field(default_factory=dict)          # (i, j) -> set of heading bins (deg) looked at
    scans: dict = field(default_factory=dict)          # (i, j) -> [(heading_deg, clear_m or None), ...]
    scan_xy: dict = field(default_factory=dict)        # (i, j) -> (x, y) where that cell's scan started
    scan_end: dict = field(default_factory=dict)       # (i, j) -> (x, y) where that cell's scan ended
    blocked: dict = field(default_factory=dict)        # (i, j) -> set of heading bins refused / found blocked
    seen: set = field(default_factory=set)             # cells a look saw (within agent.seen_m)
    hits: set = field(default_factory=set)             # cells where a look's depth found an obstacle
    hit_points: list = field(default_factory=list)     # (x, y) of each obstacle return a look's depth found
    detections: dict = field(default_factory=dict)     # id -> record (every detection seen this goal)
    current: tuple = ()                                # ids of the latest look, if nothing moved since
    steps: list = field(default_factory=list)          # (k, source, tool, args, outcome) of every step
    step_cells: dict = field(default_factory=dict)     # k -> the cell the robot was in when step k was decided
    step_s: dict = field(default_factory=dict)         # k -> seconds step k took, its decision included
    stop_m: float | None = None                        # the stop distance of the last approach
    scene: dict | None = None                          # the latest look's or scan's scene: {step, views, moved_since}

    def described(self, views: list, step: int) -> None:
        """The scene of the latest look (one view) or scan (one per heading): each view a vision model's words
        {heading_deg, model, frame_stamp, text} or {absent: why}. A hint for the model's prompt only: nothing that
        decides (safety, the verifier, the fallback) reads it."""
        self.scene = {"step": step, "views": list(views), "moved_since": False}

    def cell_of_step(self, k: int):
        return self.step_cells.get(k)

    # --------------------------------------------------------------------------------------------------- poses
    def cell(self, pose: Pose | None = None) -> tuple | None:
        pose = pose or self.pose
        if pose is None:
            return None
        return (math.floor(pose.x / self.cell_m), math.floor(pose.y / self.cell_m))

    def at(self, pose: Pose | None, step: int) -> None:
        """A new pose reading: the start (first), the path and the cells along the way."""
        if pose is None:
            return
        if self.leg_pending:
            self.leg_yaw_deg, self.leg_pending = math.degrees(pose.yaw), False
        if self.start is None:
            self.start = pose
        if self.pose is not None:
            d = math.hypot(pose.x - self.pose.x, pose.y - self.pose.y)
            self.path_m += d
            n = max(1, int(math.ceil(d / (self.cell_m / 2))))
            for k in range(1, n + 1):
                a = k / n
                c = self.cell(Pose(self.pose.x + a * (pose.x - self.pose.x), self.pose.y + a * (pose.y - self.pose.y),
                                   pose.yaw))
                self.cells.setdefault(c, step)
        self.pose = pose
        self.cells.setdefault(self.cell(pose), step)
        if self.approach_from is not None:
            path0, yaw0, tol = self.approach_from
            self.approach_from = None
            yaw = math.degrees(pose.yaw)
            if abs(wrap_deg(yaw - yaw0)) <= tol and self.path_m > path0:
                self.last_forward_m, self.leg_yaw_deg, self.escape_used_m = self.path_m - path0, yaw, 0.0

    def from_start_m(self, x: float, y: float) -> float:
        return 0.0 if self.start is None else math.hypot(x - self.start.x, y - self.start.y)

    def heading_deg(self) -> float | None:
        return None if self.pose is None else math.degrees(self.pose.yaw)

    @staticmethod
    def heading_bin(deg: float) -> float:
        return wrap_deg(round(deg / HEADING_BIN_DEG) * HEADING_BIN_DEG)

    # ------------------------------------------------------------------------------------------ observations
    def looked(self, heading_deg: float) -> None:
        self.looks.setdefault(self.cell(), set()).add(self.heading_bin(heading_deg))

    def drove(self, forward_m) -> None:
        """A forward leg of forward_m just ended (0: none): a reverse may retrace it while the robot faces its heading,
        which the next pose gives."""
        self.last_forward_m = max(0.0, forward_m) if isinstance(forward_m, (int, float)) else 0.0
        self.leg_yaw_deg, self.leg_pending = None, self.last_forward_m > 0.0
        if self.last_forward_m > 0.0:
            self.escape_used_m = 0.0

    def reversed(self, achieved_m, retrace_m=None, asked_m=None) -> None:
        """A reverse of |achieved_m| (none measured, open loop: |asked_m|, else the whole leg): what retrace_m
        allowed (None: all of it) retraced the leg, the rest was a blind back-up (escape_used_m); either way that much
        of the leg is behind the robot no more."""
        back = (abs(achieved_m) if isinstance(achieved_m, (int, float)) else
                abs(asked_m) if isinstance(asked_m, (int, float)) else self.last_forward_m)
        along = back if retrace_m is None else min(back, retrace_m)
        self.escape_used_m += back - along
        self.last_forward_m = max(0.0, self.last_forward_m - back)

    def approached(self, tol_deg: float) -> None:
        """An approach just ended (the pose is still the one before it): the next pose says how far it drove. When it
        kept its heading within tol_deg, that straight stretch is a forward leg a reverse may retrace, like a drive's
        (B4 gate run 15, c: an approach the bumper stopped short left the robot unable to back up or turn); else
        none."""
        self.last_forward_m, self.leg_pending = 0.0, False
        self.approach_from = None if self.pose is None else (self.path_m, math.degrees(self.pose.yaw), tol_deg)

    def moved(self) -> None:
        """Any motion: detections of earlier looks are no longer current (bearings and ranges changed), nor is the
        latest scene (it says so)."""
        self.current = ()
        if self.scene is not None:
            self.scene = {**self.scene, "moved_since": True}

    def saw(self, dets: list, step: int) -> tuple:
        """Record the detections of one look at the current pose (ids from the perception node); they become the
        current ones. Each gets its heading and position estimate in the odometry frame."""
        ids = []
        for d in dets:
            rec = {"id": d["id"], "label": d.get("label"), "bearing_deg": d.get("bearing_deg"),
                   "range_m": d.get("range_m"), "colour": (d.get("colour") or {}).get("name"),
                   "passes": bool(d.get("passes", True)), "step": step, "frame_stamp": d.get("frame_stamp")}
            if self.pose is not None and d.get("bearing_deg") is not None:
                heading = math.degrees(self.pose.yaw) + d["bearing_deg"]
                rec["heading_deg"] = round(wrap_deg(heading), 1)
                if d.get("range_m") is not None:
                    rec["xy"] = [round(self.pose.x + d["range_m"] * math.cos(math.radians(heading)), 3),
                                 round(self.pose.y + d["range_m"] * math.sin(math.radians(heading)), 3)]
            self.detections[d["id"]] = rec
            ids.append(d["id"])
        self.current = tuple(ids)
        return self.current

    def current_passing(self) -> list:
        return [self.detections[i] for i in self.current if self.detections[i]["passes"]]

    def visit_count_along(self, heading_deg: float, length_m: float) -> int:
        """How many visited cells a straight leg of length_m at heading_deg from here crosses."""
        if self.pose is None or length_m <= 0:
            return 0
        n = max(1, int(math.ceil(length_m / (self.cell_m / 2))))
        here, hit = self.cell(), set()
        for k in range(1, n + 1):
            d = length_m * k / n
            c = self.cell(Pose(self.pose.x + d * math.cos(math.radians(heading_deg)),
                               self.pose.y + d * math.sin(math.radians(heading_deg)), self.pose.yaw))
            if c != here and c in self.cells:
                hit.add(c)
        return len(hit)

    # -------------------------------------------------------------------------------------------------- scans
    def scan_from(self, xy, headings, end_xy=None) -> None:
        """A scan that started at xy (odometry frame), and ended at end_xy (None: there), measured headings
        [(heading_deg, clear_m), ...]."""
        cell = self.cell(Pose(xy[0], xy[1], 0.0))
        self.scans[cell], self.scan_xy[cell] = headings, (xy[0], xy[1])
        self.scan_end[cell] = (xy[0], xy[1]) if end_xy is None else (end_xy[0], end_xy[1])

    def scan_near(self, max_m: float | None = None):
        """The cell key of the scan that started or ended nearest here, within max_m (default one cell size): a
        scan's own pivots move the robot (B3's turn pivots on one wheel), so its cell alone would ask for another
        scan. None when no scan started or ended that close."""
        if self.pose is None:
            return None
        limit = self.cell_m if max_m is None else max_m
        near = [(min(math.hypot(self.pose.x - x, self.pose.y - y) for x, y in (xy, self.scan_end.get(c, xy))), c)
                for c, xy in self.scan_xy.items()]
        near = [n for n in near if n[0] <= limit + 1e-9]
        return min(near)[1] if near else None

    def mark_blocked(self, cell, heading_deg: float) -> None:
        """A heading refused or found blocked when decided in cell: blocked there and for the scan in use here."""
        for key in {cell, self.scan_near()} - {None}:
            self.blocked.setdefault(key, set()).add(self.heading_bin(heading_deg))

    def blocked_here(self) -> set:
        """Heading bins blocked for this cell or for the scan in use here."""
        return set().union(*(self.blocked.get(key, set()) for key in {self.cell(), self.scan_near()} - {None}))

    # -------------------------------------------------------------------------------------------------- views
    def _ray_cells(self, x: float, y: float, angle_rad: float, length_m: float) -> list:
        """The cells a straight ray from (x, y) crosses out to length_m, in order (sampled every half cell)."""
        n = max(1, int(math.ceil(length_m / (self.cell_m / 2))))
        out = []
        for k in range(n + 1):
            d = length_m * k / n
            c = self.cell(Pose(x + d * math.cos(angle_rad), y + d * math.sin(angle_rad), 0.0))
            if not out or out[-1] != c:
                out.append(c)
        return out

    def viewed(self, pose: Pose | None, sectors, reach_m: float) -> None:
        """One look from pose: each free-space sector (its bearing from the camera's axis, along the robot's heading)
        saw the ground out to its nearest obstacle, else as far as it saw the floor; up to reach_m (agent.seen_m)
        counts as looked at. An obstacle's cell is remembered at any range: a scan's view ends there."""
        if pose is None:
            return
        for s in sectors or ():
            near, floor = s.get("nearest_m"), s.get("floor_seen_m")
            reach = near if near is not None else floor
            if reach is None or s.get("bearing_deg") is None:
                continue
            a = pose.yaw + math.radians(s["bearing_deg"])
            self.seen.update(self._ray_cells(pose.x, pose.y, a, min(reach, reach_m)))
            if near is not None:
                hx, hy = pose.x + near * math.cos(a), pose.y + near * math.sin(a)
                self.hits.add(self.cell(Pose(hx, hy, 0.0)))
                self.hit_points.append((round(hx, 3), round(hy, 3)))

    def clearance(self, x: float, y: float) -> float:
        """Metres from (x, y) to the nearest obstacle return any look's depth found (inf before any)."""
        return min((math.hypot(x - hx, y - hy) for hx, hy in self.hit_points), default=math.inf)

    def unseen_from(self, x: float, y: float, reach_m: float, radius_m: float | None = None,
                    step_deg: float = 5.0) -> int:
        """How many cells a full scan from (x, y) could newly see: rays every step_deg out to reach_m, each ending at a
        cell where depth found an obstacle (past the first cell), counting cells no look has seen yet and, with
        radius_m, whose centre lies within radius_m of the start."""
        origin = self.cell(Pose(x, y, 0.0))
        new = set()
        for i in range(int(round(360.0 / step_deg))):
            for c in self._ray_cells(x, y, math.radians(i * step_deg), reach_m):
                if c in self.hits and c != origin:
                    break
                if c in self.seen or c in new:
                    continue
                if radius_m is not None and self.start is not None and                         math.hypot((c[0] + 0.5) * self.cell_m - self.start.x,
                                   (c[1] + 0.5) * self.cell_m - self.start.y) > radius_m:
                    continue
                new.add(c)
        return len(new)

    # ----------------------------------------------------------------------------------------------- summary
    def visited_summary(self, max_cells: int = 60) -> dict:
        cells = sorted(self.cells, key=lambda c: self.cells[c])[-max_cells:]
        return {"cell_m": self.cell_m, "cells": [list(c) for c in cells],
                "looks": [{"cell": list(c), "headings_deg": sorted(h)} for c, h in self.looks.items()],
                "blocked": [{"cell": list(c), "headings_deg": sorted(h)} for c, h in self.blocked.items() if h]}
