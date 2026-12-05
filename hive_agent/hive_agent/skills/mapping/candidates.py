"""map_area's candidate observation poses, made and validated by our code (pure: no ROS, no MCP, no LLM).

Frontier cells (free cells with an unknown 4-neighbour) are clustered with the vendored synapse helpers' rule
(8-connected, at least min_frontier_m / resolution cells), each cluster is cut into segment_m tiles, and each tile
becomes one observation pose: standoff_m from the tile's anchor cell toward free space, facing the anchor. A pose is
rejected when it is outside the area minus margin_m, within robot_radius_m of an occupied cell, on a cell that is
not known free, near a failed (or visited) pose with no new map evidence there, or sees no unknown area cell. What
survives carries est_gain: the unknown area cells a lidar ray fan from the pose reaches within range_m (occupied
cells stop a ray, unknown ones do not). path_check (the skill's, not ours) adds path_len_m; rank orders by
est_gain / (1 + path_len_m), which is also the fallback choice when the LLM gives none. backoff_clear judges the
strip a reversing footprint sweeps: every cell of it must be known free.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np

from hive_agent.skills.mapping import frontiers as fr
from hive_agent.skills.mapping import grid as gd

WINDOW = 3  # cells around the anchor whose free / unknown offsets give the direction to free space
_EPS = 1e-9


@dataclass(frozen=True)
class Params:
    min_frontier_m: float
    segment_m: float
    standoff_m: float
    margin_m: float
    robot_radius_m: float  # the footprint's half diagonal plus a clearance
    failed_radius_m: float
    new_evidence_cells: int
    range_m: float
    rays: int = 720


@dataclass(frozen=True)
class Tried:
    """A pose a goal was sent to: failed (code set) or visited; known_near counted on the map it was chosen from."""
    id: str
    x: float
    y: float
    kind: str  # "failed" | "visited"
    code: Optional[str]
    known_near: int


@dataclass(frozen=True)
class Candidate:
    id: str
    x: float
    y: float
    yaw: float
    est_gain: int
    anchor: tuple
    path_len_m: Optional[float] = None

    def score(self):
        if self.path_len_m is None:
            raise ValueError(f"candidate {self.id} has no path_len_m (path_check first)")
        return self.est_gain / (1.0 + self.path_len_m)

    def as_dict(self):
        return {"id": self.id, "x": self.x, "y": self.y, "yaw": self.yaw, "est_gain": self.est_gain,
                "path_len_m": None if self.path_len_m is None else round(self.path_len_m, 3)}


@dataclass(frozen=True)
class Rejected:
    id: str
    x: float
    y: float
    reason: str

    def as_dict(self):
        return {"id": self.id, "x": self.x, "y": self.y, "reason": self.reason}


def frontier_clusters(grid, min_size_m):
    """The cells of each frontier cluster, the vendored find_frontiers' clusters (it returns only centroids)."""
    data, meta = grid.flat(), grid.meta
    width, height = meta.width, meta.height
    min_cells = max(1, int(min_size_m / max(meta.resolution, 1e-6)))
    visited = [False] * (width * height)

    def is_frontier_cell(mx, my):
        if not fr.is_free(data[fr.cell_index(mx, my, width)]):
            return False
        return any(fr.in_bounds(nx, ny, width, height) and fr.is_unknown(data[fr.cell_index(nx, ny, width)])
                   for nx, ny in fr._neighbors4(mx, my))

    clusters = []
    for my in range(height):
        for mx in range(width):
            idx = fr.cell_index(mx, my, width)
            if visited[idx] or not is_frontier_cell(mx, my):
                continue
            cluster, stack = [], [(mx, my)]
            visited[idx] = True
            while stack:
                cx, cy = stack.pop()
                cluster.append((cx, cy))
                for nx, ny in fr._neighbors8(cx, cy):
                    if not fr.in_bounds(nx, ny, width, height):
                        continue
                    nidx = fr.cell_index(nx, ny, width)
                    if visited[nidx] or not is_frontier_cell(nx, ny):
                        continue
                    visited[nidx] = True
                    stack.append((nx, ny))
            if len(cluster) >= min_cells:
                clusters.append(cluster)
    return clusters


def segments(cluster, grid, segment_m):
    """The cluster's cells grouped by segment_m map-frame tiles, in tile order."""
    tiles = {}
    for cell in cluster:
        x, y = fr.cell_to_world(cell[0], cell[1], grid.meta)
        tiles.setdefault((math.floor(x / segment_m), math.floor(y / segment_m)), []).append(cell)
    return [tiles[key] for key in sorted(tiles)]


def observation_pose(segment, grid, standoff_m):
    """((anchor x, y), (x, y, yaw)): standoff_m from the anchor toward free space, facing it; None without a
    direction (free and unknown cells balance out around the anchor)."""
    cx = sum(c[0] for c in segment) / len(segment)
    cy = sum(c[1] for c in segment) / len(segment)
    amx, amy = min(segment, key=lambda c: ((c[0] - cx) ** 2 + (c[1] - cy) ** 2, c[1], c[0]))
    meta, dx_sum, dy_sum = grid.meta, 0.0, 0.0
    for dy in range(-WINDOW, WINDOW + 1):
        for dx in range(-WINDOW, WINDOW + 1):
            mx, my = amx + dx, amy + dy
            if (dx, dy) == (0, 0) or not fr.in_bounds(mx, my, meta.width, meta.height):
                continue
            value = int(grid.data[my, mx])
            sign = 1.0 if value == gd.FREE else -1.0 if value == gd.UNKNOWN else 0.0
            dx_sum, dy_sum = dx_sum + sign * dx, dy_sum + sign * dy
    norm = math.hypot(dx_sum, dy_sum)
    ax, ay = fr.cell_to_world(amx, amy, meta)
    if norm < _EPS:
        return None
    x, y = ax + standoff_m * dx_sum / norm, ay + standoff_m * dy_sum / norm
    return (ax, ay), (x, y, math.atan2(ay - y, ax - x))


def _occupied_within(grid, x, y, radius):
    view, mx0, my0 = gd.area_view(grid, gd.Area(x - radius, y - radius, x + radius, y + radius))
    if view.size == 0:
        return False
    m = grid.meta
    xs = m.origin_x + (np.arange(view.shape[1]) + mx0 + 0.5) * m.resolution
    ys = m.origin_y + (np.arange(view.shape[0]) + my0 + 0.5) * m.resolution
    near = (xs[None, :] - x) ** 2 + (ys[:, None] - y) ** 2 <= radius ** 2 + _EPS
    return bool(np.any(near & (view == gd.OCCUPIED)))


def rejection(grid, area, params, x, y, tried, mask=None):
    """Why the pose (x, y) is not a candidate, or None. tried: Tried poses of this attempt; mask: the area's
    reachable cells (grid.reachable), None for a box area."""
    if not area.shrunk(params.margin_m).contains(x, y):
        return "outside_boundary"
    if mask is not None and not gd.in_mask(grid, area, mask, x, y):
        return "outside_reachable"
    if _occupied_within(grid, x, y, params.robot_radius_m):
        return "in_inflated_obstacle"
    if grid.value_at(x, y) != gd.FREE:
        return "pose_unknown"
    for t in tried:
        if math.hypot(x - t.x, y - t.y) <= params.failed_radius_m:
            evidence = gd.known_near(grid, t.x, t.y, params.failed_radius_m) - t.known_near
            if evidence < params.new_evidence_cells:
                return f"near_{t.kind}"
    return None


def est_gain(grid, area, x, y, range_m, rays, mask=None):
    """Unknown area cells a fan of rays from (x, y) reaches within range_m; occupied cells and the area's edge stop a
    ray (the area is convex: a ray that leaves it never comes back)."""
    view, mx0, my0 = gd.area_view(grid, area)
    if view.size == 0:
        return 0
    ny, nx = view.shape
    m, res = grid.meta, grid.meta.resolution
    reach = min(range_m, math.hypot(area.x_max - area.x_min, area.y_max - area.y_min))
    steps = np.arange(res / 2, reach + _EPS, res / 2)
    angles = np.linspace(-math.pi, math.pi, rays, endpoint=False)
    px = x + np.cos(angles)[:, None] * steps[None, :]
    py = y + np.sin(angles)[:, None] * steps[None, :]
    cx = np.floor((px - m.origin_x) / res).astype(np.int64) - mx0
    cy = np.floor((py - m.origin_y) / res).astype(np.int64) - my0
    inside = (cx >= 0) & (cx < nx) & (cy >= 0) & (cy < ny)
    values = np.where(inside, view[np.clip(cy, 0, ny - 1), np.clip(cx, 0, nx - 1)], gd.OCCUPIED)
    alive = np.cumsum(values == gd.OCCUPIED, axis=1) == 0
    seen = alive & (values == gd.UNKNOWN)
    if mask is not None:
        seen &= inside & mask[np.clip(cy, 0, ny - 1), np.clip(cx, 0, nx - 1)]
    return int(np.unique(cy[seen] * nx + cx[seen]).size)


def propose(grid, area, params, tried, round_k, mask=None):
    """(candidates, rejected) of this map: ids c<round_k>_<i>, rejected ones with their reason. mask: the area's
    reachable cells (a pose off them is rejected, only unknown cells in them are gain), None for a box area."""
    found, rejected, i = [], [], 0
    for cluster in frontier_clusters(grid, params.min_frontier_m):
        for seg in segments(cluster, grid, params.segment_m):
            cid, i = f"c{round_k}_{i}", i + 1
            pose = observation_pose(seg, grid, params.standoff_m)
            if pose is None:
                ax, ay = fr.cell_to_world(seg[0][0], seg[0][1], grid.meta)
                rejected.append(Rejected(cid, round(ax, 3), round(ay, 3), "no_direction"))
                continue
            (ax, ay), (x, y, yaw) = pose
            x, y = round(x, 3), round(y, 3)
            yaw = max(-math.pi, min(math.pi, round(yaw, 4)))
            reason = rejection(grid, area, params, x, y, tried, mask)
            gain = 0 if reason else est_gain(grid, area, x, y, params.range_m, params.rays, mask)
            if reason is None and gain <= 0:
                reason = "no_gain"
            if reason:
                rejected.append(Rejected(cid, x, y, reason))
                continue
            found.append(Candidate(cid, x, y, yaw, gain, (round(ax, 3), round(ay, 3))))
    return found, rejected


def prefilter(found, x0, y0, n):
    """The n best by est_gain / (1 + straight-line distance from (x0, y0)): the ones worth a path_check."""
    return sorted(found, key=lambda c: (-c.est_gain / (1.0 + math.hypot(c.x - x0, c.y - y0)), c.id))[:n]


def rank(found):
    """Candidates with a path_len_m, best first by est_gain / (1 + path_len_m); ties by id."""
    return sorted(found, key=lambda c: (-c.score(), c.id))


def fallback_id(found):
    if not found:
        raise ValueError("no candidates to fall back on")
    return rank(found)[0].id


def backoff_clear(grid, x, y, yaw, length_m, width_m, clearance_m, distance_m):
    """None when the strip a footprint (length_m x width_m, centred on (x, y), heading yaw) sweeps reversing
    distance_m, widened by clearance_m on every side, is known free on the grid; else why not. Unknown (also off the
    map) is never free: only cells the map shows free let the car back off."""
    step = grid.meta.resolution / 2
    us = np.arange(-(length_m / 2 + distance_m + clearance_m), -length_m / 2 + _EPS, step)
    half = width_m / 2 + clearance_m
    vs = np.arange(-half, half + _EPS, step)
    u, v = np.meshgrid(us, vs)
    c, s = math.cos(yaw), math.sin(yaw)
    px, py = x + c * u - s * v, y + s * u + c * v
    m = grid.meta
    mx = np.floor((px - m.origin_x) / m.resolution).astype(np.int64)
    my = np.floor((py - m.origin_y) / m.resolution).astype(np.int64)
    inside = (mx >= 0) & (mx < m.width) & (my >= 0) & (my < m.height)
    values = np.where(inside, grid.data[np.clip(my, 0, m.height - 1), np.clip(mx, 0, m.width - 1)], gd.UNKNOWN)
    for value, word in ((gd.OCCUPIED, "occupied"), (gd.UNKNOWN, "unknown")):
        hit = np.argwhere(values == value)
        if hit.size:
            i, j = hit[0]
            return (f"an {word} cell at ({px[i, j]:.2f}, {py[i, j]:.2f}) lies in the {distance_m:g} m strip behind "
                    f"({x:.2f}, {y:.2f}, {yaw:.2f})")
    return None
