"""Track core (phase A10, docs/TRACKING.md): one car tracked in another car's 2D scans. Pure numpy, no ROS.

The observer stands still on its own map; its scans go into the map frame with its map -> laser transform. Then

    StaticMap.build(grid, ...)              the observer's map with the tracked car's footprint at its initial pose
                                            cleared, occupied cells grown by clearance_m, the arena boundary
    scan_points(scan arrays, laser_pose)    the scan's returns in the map frame (point, beam origin)
    StaticMap.dynamic(points)               the points that are neither near an occupied cell nor outside the arena
    clusters(...)                           Euclidean single-linkage clusters, a range-adaptive link distance
    size_class(points, box, params)         "car" | "small" | "oversize" against the tracked footprint
    initial_state(pose, t)                  a new, unconfirmed track at the operator's pose
    predict(state, t, cmd, params)          the EKF (x, y, yaw, v, w, gv, gw) predicted with the commanded twist
    observe(state, scan, static_map, ...)   subtract, cluster, size-gate (an oversize cluster split from a small
                                            rest that is no body), associate (Mahalanobis gate, one track only; of
                                            unmergeable candidates the one body, whose own box fit holds its
                                            returns), update with fit_centre's box centre and a box-fit yaw
    coast(state, t, params)                 no scan: lost once the last update is older than the coast limit
    ConfirmMonitor                          command episodes vs the measured displacement (a decoy never confirms)
    ok_rule(...)                            the localization-ok rule and its reason
    strip_free(...)                         the footprint swept ahead is free on the static map and in the arena

Every function returns new values; no input is changed. Frames: map (x east, y north, yaw counter-clockwise).
A box is centred on the tracked car's base_footprint (the body's length and width are centred on the axle midpoint).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Optional

import numpy as np

OCCUPIED_AT = 65  # OccupancyGrid: -1 unknown, >= 65 occupied (map_saver's occupied_thresh), else free
CHI2_2DOF_997 = 11.62  # the 99.7 % point of chi-square with 2 degrees of freedom
TWO_PI = 2.0 * math.pi

# ok reasons, in the order the rule checks them (docs/TRACKING.md)
REASONS = ("observer_lost", "observer_epoch", "observer_moving", "ambiguous", "lost", "sigma", "unconfirmed")


def wrap(angle):
    """The angle in [-pi, pi)."""
    return (angle + math.pi) % TWO_PI - math.pi


@dataclass(frozen=True)
class Box:
    """A footprint: length along the car's x, width along its y, centred on base_footprint."""
    length_m: float
    width_m: float

    def __post_init__(self):
        for name in ("length_m", "width_m"):
            value = getattr(self, name)
            if not (isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
                    and value > 0):
                raise ValueError(f"Box.{name} must be a finite number > 0, got {value!r}")

    @property
    def diagonal(self):
        return math.hypot(self.length_m, self.width_m)

    def corners(self, x, y, yaw):
        """The 4 corners (counter-clockwise) at pose (x, y, yaw), shape (4, 2)."""
        hl, hw = self.length_m / 2.0, self.width_m / 2.0
        local = np.array([[hl, hw], [-hl, hw], [-hl, -hw], [hl, -hw]])
        c, s = math.cos(yaw), math.sin(yaw)
        rot = np.array([[c, -s], [s, c]])
        return local @ rot.T + np.array([x, y])

    def contains(self, points, x, y, yaw, margin=0.0):
        """Mask of the points (n, 2) inside the box at the pose, grown by margin on every side."""
        pts = np.asarray(points, dtype=float).reshape(-1, 2) - np.array([x, y])
        c, s = math.cos(yaw), math.sin(yaw)
        lx, ly = pts[:, 0] * c + pts[:, 1] * s, -pts[:, 0] * s + pts[:, 1] * c
        return (np.abs(lx) <= self.length_m / 2.0 + margin) & (np.abs(ly) <= self.width_m / 2.0 + margin)


@dataclass(frozen=True)
class Grid:
    """An occupancy grid (nav_msgs/OccupancyGrid values): data[row, col], row 0 at origin_y, yaw 0 only."""
    data: np.ndarray
    resolution: float
    origin_x: float
    origin_y: float

    @property
    def shape(self):
        return self.data.shape

    def cells(self, points):
        """(row, col, inside) of the points (n, 2)."""
        pts = np.asarray(points, dtype=float).reshape(-1, 2)
        col = np.floor((pts[:, 0] - self.origin_x) / self.resolution).astype(int)
        row = np.floor((pts[:, 1] - self.origin_y) / self.resolution).astype(int)
        inside = (row >= 0) & (row < self.data.shape[0]) & (col >= 0) & (col < self.data.shape[1])
        return row, col, inside

    def centres(self):
        """(xs, ys) of every cell centre, each of the grid's shape."""
        rows, cols = np.indices(self.data.shape)
        return (self.origin_x + (cols + 0.5) * self.resolution, self.origin_y + (rows + 0.5) * self.resolution)


def _dilate(mask, radius_cells):
    """The mask grown by a disc of radius_cells (numpy only)."""
    out = mask.copy()
    r = int(math.ceil(radius_cells))
    h, w = mask.shape
    for dr in range(-r, r + 1):
        for dc in range(-r, r + 1):
            if dr * dr + dc * dc > radius_cells * radius_cells or (dr == 0 and dc == 0):
                continue
            shifted = np.zeros_like(mask)
            src = mask[max(0, -dr):h - max(0, dr), max(0, -dc):w - max(0, dc)]
            shifted[max(0, dr):max(0, dr) + src.shape[0], max(0, dc):max(0, dc) + src.shape[1]] = src
            out |= shifted
    return out


def clear_box(grid, box, pose, margin_m):
    """A new grid with every cell whose centre lies in the box at pose (grown by margin_m) set free (0)."""
    xs, ys = grid.centres()
    inside = box.contains(np.stack([xs.ravel(), ys.ravel()], axis=1), *pose, margin=margin_m).reshape(grid.shape)
    data = grid.data.copy()
    data[inside] = 0
    return replace(grid, data=data)


def stamp_box(grid, box, pose, margin_m=0.0):
    """A new grid with every cell whose centre lies in the box at pose (grown by margin_m) set occupied (100)."""
    xs, ys = grid.centres()
    inside = box.contains(np.stack([xs.ravel(), ys.ravel()], axis=1), *pose, margin=margin_m).reshape(grid.shape)
    data = grid.data.copy()
    data[inside] = 100
    return replace(grid, data=data)


@dataclass(frozen=True)
class StaticMap:
    """What the observer's map says is static: occupied cells grown by clearance_m, and outside the arena."""
    grid: Grid  # the cleared map (the tracked car's own footprint at its initial pose removed)
    keep_out: np.ndarray  # bool, grown occupied cells
    boundary: tuple  # x_min, y_min, x_max, y_max, already shrunk by clearance_m
    clearance_m: float

    @classmethod
    def build(cls, grid, boundary, clearance_m, box, initial_pose, clear_margin_m):
        """The static map of a tracking run: `grid` with `box` at `initial_pose` cleared (grown by
        clear_margin_m: the tracked car stood there while the observer mapped), then grown by clearance_m."""
        if not clearance_m > 0:
            raise ValueError(f"clearance_m must be > 0, got {clearance_m!r}")
        x0, y0, x1, y1 = boundary
        cleared = clear_box(grid, box, initial_pose, clear_margin_m)
        occupied = cleared.data >= OCCUPIED_AT
        keep_out = _dilate(occupied, clearance_m / grid.resolution + 0.5)
        shrunk = (x0 + clearance_m, y0 + clearance_m, x1 - clearance_m, y1 - clearance_m)
        return cls(cleared, keep_out, shrunk, float(clearance_m))

    def static(self, points):
        """Mask of the points (n, 2) that are static: near an occupied cell, off the grid or outside the arena.
        A point on an unknown cell is not static (the map says nothing there)."""
        pts = np.asarray(points, dtype=float).reshape(-1, 2)
        x0, y0, x1, y1 = self.boundary
        outside = (pts[:, 0] < x0) | (pts[:, 0] > x1) | (pts[:, 1] < y0) | (pts[:, 1] > y1)
        row, col, inside = self.grid.cells(pts)
        near = np.ones(len(pts), dtype=bool)
        near[inside] = self.keep_out[row[inside], col[inside]]
        return outside | near

    def dynamic(self, points):
        return ~self.static(points)

    def free_box(self, box, pose, margin_m):
        """True when the box at pose (grown by margin_m) holds no occupied cell of the cleared map and stays inside
        the arena boundary (unshrunk)."""
        x0, y0, x1, y1 = (self.boundary[0] - self.clearance_m, self.boundary[1] - self.clearance_m,
                          self.boundary[2] + self.clearance_m, self.boundary[3] + self.clearance_m)
        grown = Box(box.length_m + 2 * margin_m, box.width_m + 2 * margin_m).corners(*pose)
        if (grown[:, 0].min() < x0 or grown[:, 0].max() > x1 or grown[:, 1].min() < y0 or grown[:, 1].max() > y1):
            return False
        xs, ys = self.grid.centres()
        inside = box.contains(np.stack([xs.ravel(), ys.ravel()], axis=1), *pose, margin=margin_m)
        return not bool(np.any(self.grid.data.ravel()[inside] >= OCCUPIED_AT))


# ------------------------------------------------------------------------------------------------ scan to points


@dataclass(frozen=True)
class ScanPoints:
    xy: np.ndarray  # (n, 2) map frame, the valid returns
    ranges: np.ndarray  # (n,)
    beam: np.ndarray  # (n,) the beam index of each return
    origin: tuple  # the laser origin (x, y) in the map frame
    angle_increment: float
    beam_theta: np.ndarray  # (beams,) every beam's direction in the map frame
    beam_range: np.ndarray  # (beams,) every beam's range, inf without a valid return

    def subset(self, mask):
        """The same scan with only the returns in mask."""
        return replace(self, xy=self.xy[mask], ranges=self.ranges[mask], beam=self.beam[mask])


def scan_points(ranges, angle_min, angle_increment, range_min, range_max, laser_pose):
    """The returns of one LaserScan (ranges in frame laser) in the map frame; laser_pose = (x, y, yaw) of frame
    laser in map. A beam without a valid return (not finite, outside [range_min, range_max]) has no point."""
    r = np.asarray(ranges, dtype=float)
    valid = np.isfinite(r) & (r >= range_min) & (r <= range_max)
    theta_all = laser_pose[2] + angle_min + np.arange(len(r)) * angle_increment
    idx = np.nonzero(valid)[0]
    theta = theta_all[idx]
    rr = r[valid]
    xy = np.stack([laser_pose[0] + rr * np.cos(theta), laser_pose[1] + rr * np.sin(theta)], axis=1)
    return ScanPoints(xy, rr, idx, (float(laser_pose[0]), float(laser_pose[1])), float(abs(angle_increment)),
                      theta_all, np.where(valid, r, np.inf))


# ------------------------------------------------------------------------------------------------ clusters


@dataclass(frozen=True)
class ClusterParams:
    link_base_m: float = 0.04
    link_per_gap: float = 2.2  # times r * angle_increment: a gap of two empty bins still links one face
    min_points: int = 2
    noise_sigma_m: float = 0.015  # the observer's lidar range noise (its body fact)


def clusters(points, ranges, angle_increment, params):
    """Index arrays of single-linkage clusters: two points link when closer than
    link_base_m + link_per_gap * max(r_i, r_j) * angle_increment."""
    pts = np.asarray(points, dtype=float).reshape(-1, 2)
    n = len(pts)
    if n == 0:
        return []
    r = np.asarray(ranges, dtype=float)
    d = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=2)
    link = params.link_base_m + params.link_per_gap * np.maximum(r[:, None], r[None, :]) * angle_increment
    adjacent = d <= link
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    rows, cols = np.nonzero(np.triu(adjacent, 1))
    for i, j in zip(rows.tolist(), cols.tolist()):
        a, b = find(i), find(j)
        if a != b:
            parent[b] = a
    groups = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    return [np.array(sorted(g)) for g in sorted(groups.values(), key=lambda g: g[0])]


def diameter(points):
    pts = np.asarray(points, dtype=float).reshape(-1, 2)
    if len(pts) < 2:
        return 0.0
    return float(np.max(np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=2)))


def size_class(points, box, params):
    """"car" when the cluster can be visible faces of the box: at least min_points points and a diameter of at most
    the box diagonal + 3 noise sigmas; "small" for fewer points; "oversize" for a bigger diameter."""
    pts = np.asarray(points, dtype=float).reshape(-1, 2)
    if len(pts) < params.min_points:
        return "small"
    if diameter(pts) > box.diagonal + 3.0 * params.noise_sigma_m:
        return "oversize"
    return "car"


# ------------------------------------------------------------------------------------------------ measurement


def _box_frame(yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, s], [-s, c]])  # map vectors (rows) @ this.T = box-frame vectors


def ray_boxes(origin, directions, box, centres, yaw):
    """Range (C, B) along each unit direction (B, 2) from origin to the box centred at each of centres (C, 2), all
    with one yaw; inf for a miss (slab method)."""
    rot = _box_frame(yaw)
    lo = (np.asarray(origin, dtype=float).reshape(1, 2) - np.asarray(centres, dtype=float).reshape(-1, 2)) @ rot.T
    ld = np.asarray(directions, dtype=float).reshape(-1, 2) @ rot.T
    half = np.array([box.length_m / 2.0, box.width_m / 2.0])
    with np.errstate(divide="ignore", invalid="ignore"):
        t1 = (-half - lo[:, None, :]) / ld[None, :, :]
        t2 = (half - lo[:, None, :]) / ld[None, :, :]
    tmin = np.nanmax(np.minimum(t1, t2), axis=2)
    tmax = np.nanmin(np.maximum(t1, t2), axis=2)
    hit = (tmax >= tmin) & (tmax > 0)
    return np.where(hit, np.maximum(tmin, 0.0), np.inf)


def _outline_distance(points, box, centres, yaw):
    """Distance (C, n) of each point (n, 2) to the outline of the box centred at each of centres (C, 2)."""
    rot = _box_frame(yaw)
    local = (np.asarray(points, dtype=float)[None, :, :] - np.asarray(centres, dtype=float)[:, None, :]) @ rot.T
    q = np.abs(local) - np.array([box.length_m / 2.0, box.width_m / 2.0])
    outside = np.linalg.norm(np.maximum(q, 0.0), axis=2)
    inside = -np.minimum(np.max(q, axis=2), 0.0)
    return outside + inside


@dataclass(frozen=True)
class Fit:
    centre: np.ndarray  # (2,) the likelihood-weighted mean centre
    cov: np.ndarray  # (2, 2) its spread: large along a direction the scan does not fix
    cost: float  # the best candidate's cost (sum of capped squared residuals in sigmas)
    support: float = 0.0  # the fraction of the cluster's own returns on the best candidate's faces
    on_box: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=int))  # those returns' beams
    centres: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))  # (C, 2) every candidate centre
    costs: np.ndarray = field(default_factory=lambda: np.zeros(0))  # (C,) their costs
    supports: np.ndarray = field(default_factory=lambda: np.zeros(0))  # (C,) their supports
    through: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=int))  # (C,) beams seen through each box


def fit_centre(scan, beams, box, yaw, params):
    """The centre of the box (given yaw) that explains the scan near the cluster whose returns are `beams`.

    Candidate centres on a grid (fit_step_m, within fit_half_m of the cluster's centroid pushed away from the laser
    by half the box's smaller side), each scored by the ranges it predicts: every beam that would hit the box
    costs ((r - t) / fit_sigma_m)^2, capped at fit_cap, where r is the beam's return and t the range to the box.
    That holds the cluster's own returns on the box's faces, and a beam that returned from beyond the box says the
    box is not there. A beam without a return (an empty bin, a dropout) or whose return is a closer object that is
    not the cluster (an occluder: the box may be hidden there) costs nothing; nor does a car return the static map
    subtracted (it lies on the box: a small residual). A return of the cluster that the box would not see costs
    its distance to the box's outline. The weights exp(-cost / 2) give the centre (mean) and its spread (cov):
    along a face whose ends are hidden the spread is wide and the EKF keeps its prediction there. The prediction
    gives only the yaw: the centre is the data's. support: the fraction of the cluster's own returns within
    support_sigmas x fit_sigma_m of the best candidate's faces (on_box, their beams). A cluster that is no car
    (a block beside one) fits to the car whose returns share its window: its own returns are off that box.
    through: per candidate, the beams not the cluster's that return from beyond its box by more than support_sigmas
    x fit_sigma_m (the box seen through: no car is there)."""
    own = np.unique(np.asarray(beams, dtype=int))
    o = np.asarray(scan.origin, dtype=float)
    dirs = np.stack([np.cos(scan.beam_theta), np.sin(scan.beam_theta)], axis=1)
    pts = o + dirs[own] * scan.beam_range[own][:, None]
    centroid = pts.mean(axis=0)
    rc = float(np.linalg.norm(centroid - o))
    radial = (centroid - o) / max(1e-9, rc)
    start = centroid + radial * min(box.length_m, box.width_m) / 2.0
    n = int(round(params.fit_half_m / params.fit_step_m))
    g = np.arange(-n, n + 1) * params.fit_step_m
    gx, gy = np.meshgrid(g, g)
    centres = start + np.stack([gx.ravel(), gy.ravel()], axis=1)
    reach = params.fit_half_m + box.diagonal
    half_angle = math.asin(min(1.0, reach / max(rc, 1e-9)))
    off = np.abs(np.arctan2(np.sin(scan.beam_theta - math.atan2(radial[1], radial[0])),
                            np.cos(scan.beam_theta - math.atan2(radial[1], radial[0]))))
    window = np.union1d(np.nonzero(off <= half_angle + scan.angle_increment)[0], own)
    t = ray_boxes(o, dirs[window], box, centres, yaw)
    r = scan.beam_range[window][None, :]
    is_own = np.isin(window, own)[None, :]
    occluded = (r < t - params.occlusion_tol_m) & ~is_own
    use = np.isfinite(t) & np.isfinite(r) & ~occluded
    with np.errstate(invalid="ignore"):
        res2 = ((r - t) / params.fit_sigma_m) ** 2
    cost = np.where(use, np.minimum(res2, params.fit_cap), 0.0).sum(axis=1)
    own_cols = np.isin(window, own)
    miss = ~np.isfinite(t[:, own_cols])
    if np.any(miss):
        d2 = (_outline_distance(o + dirs[window[own_cols]] * scan.beam_range[window[own_cols]][:, None], box, centres,
                                yaw) / params.fit_sigma_m) ** 2
        cost = cost + np.where(miss, np.minimum(d2, params.fit_cap), 0.0).sum(axis=1)
    k = int(np.argmin(cost))
    best = float(cost[k])
    w = np.exp(-0.5 * (cost - best))
    w = w / w.sum()
    mean = w @ centres
    dev = centres - mean
    cov = (dev * w[:, None]).T @ dev + np.eye(2) * params.fit_step_m ** 2 / 12.0
    t_own, r_own = t[:, own_cols], scan.beam_range[window[own_cols]][None, :]
    with np.errstate(invalid="ignore"):
        on = np.isfinite(t_own) & (np.abs(r_own - t_own) <= params.support_sigmas * params.fit_sigma_m)
    supports = on.mean(axis=1) if on.shape[1] else np.zeros(len(centres))
    with np.errstate(invalid="ignore"):
        seen = np.isfinite(t) & np.isfinite(r) & ~is_own & (r > t + params.support_sigmas * params.fit_sigma_m)
    return Fit(mean, 0.5 * (cov + cov.T), best, float(supports[k]), window[own_cols][on[k]], centres, cost, supports,
               seen.sum(axis=1))


def box_fit_yaw(points, step_rad=math.radians(1.0)):
    """(yaw mod pi/2 in [0, pi/2), residual m) of the L-shape fit (closeness criterion, Zhang et al. 2017) of the
    points: for each candidate yaw the points' distance to the nearer of the two bounding-rectangle edges per
    axis; the best candidate has the smallest mean distance."""
    pts = np.asarray(points, dtype=float).reshape(-1, 2)
    best = (None, math.inf)
    for theta in np.arange(0.0, math.pi / 2.0, step_rad):
        c, s = math.cos(theta), math.sin(theta)
        a = pts @ np.array([c, s])
        b = pts @ np.array([-s, c])
        da = np.minimum(a.max() - a, a - a.min())
        db = np.minimum(b.max() - b, b - b.min())
        residual = float(np.mean(np.minimum(da, db)))
        if residual < best[1]:
            best = (float(theta), residual)
    return best


def resolve_yaw(yaw_mod, predicted, period=math.pi / 2.0):
    """The candidate yaw_mod + k * period nearest the predicted yaw (wrapped), and its distance."""
    k = round((predicted - yaw_mod) / period)
    candidate = wrap(yaw_mod + k * period)
    return candidate, abs(wrap(candidate - predicted))


# ------------------------------------------------------------------------------------------------ EKF


@dataclass(frozen=True)
class TrackParams:
    box: Box
    cluster: ClusterParams = field(default_factory=ClusterParams)
    gate_chi2: float = CHI2_2DOF_997
    reacquire_m: float = 0.35  # a lost track re-acquires only within this of its last estimate
    coast_s: float = 0.7  # coast_scans / the observer's scan rate
    sigma_max_m: float = 0.08
    tau_s: float = 0.2  # v and w relax toward the commanded twist with this time constant (a filter constant)
    meas_sigma_m: float = 0.025  # the measurement's sigma floor, added to the fit's spread (fit_centre)
    meas_sigma_per_m: float = 0.005  # grows with range
    fit_sigma_m: float = 0.02  # a predicted range's sigma in fit_centre (range noise + the car not a box)
    fit_half_m: float = 0.20  # fit_centre's candidate grid: half width
    fit_step_m: float = 0.01
    fit_cap: float = 25.0  # a beam's cost cap, in sigmas squared (one stray return is 5 sigmas at most)
    support_sigmas: float = 3.0  # a return within this x fit_sigma_m of the fitted box is on it (Fit.support)
    min_support: float = 0.5  # a cluster is a body (a candidate, a second car) when its fit holds this fraction
    crowd_overlap_m: float = 0.02  # the crowded rule (observe): every box of the smaller body's overlaps every box
    # of the other's by more than this (overlap depth, m)
    max_through: int = 1  # a plausible box (observe) is seen through by at most this many beams (one stray return)
    yaw_sigma_rad: float = 0.04  # the box-fit yaw's sigma floor (yaw_sigma)
    yaw_sigma_scale: float = 2.0
    yaw_min_points: int = 6
    yaw_min_span_m: float = 0.12
    yaw_max_residual_m: float = 0.012
    yaw_window_rad: float = math.pi / 8.0
    q_xy: float = 0.01  # m^2/s position random walk
    q_yaw: float = 0.02  # rad^2/s
    q_v: float = 0.02  # (m/s)^2/s, plus q_v_cmd * |v_cmd|
    q_v_cmd: float = 0.05
    q_w: float = 0.1  # (rad/s)^2/s, plus q_w_cmd * |w_cmd|
    q_w_cmd: float = 0.5
    q_gain: float = 0.01  # 1/s: the speed gains' random walk
    gain_sigma: float = 0.4  # the gains' prior sigma around 1 (unknown speed model: the command is a direction)
    gain_bounds: tuple = (0.2, 2.0)
    occlusion_tol_m: float = 0.05


# the state: x, y, yaw, v, w (the motion) and gv, gw (achieved / commanded speed, estimated online)
NX = 7
IX, IY, IYAW, IV, IW, IGV, IGW = range(NX)


@dataclass(frozen=True)
class TrackState:
    x: np.ndarray  # (7,) x, y, yaw, v, w, gv, gw
    P: np.ndarray  # (7, 7)
    t: float  # the time of x
    last_update: float  # the time of the last measurement update
    ambiguous: bool = False
    lost: bool = False
    confirmed: bool = False
    updates: int = 0

    @property
    def pose(self):
        return float(self.x[0]), float(self.x[1]), float(self.x[2])

    @property
    def sigma_xy(self):
        """The square root of the largest eigenvalue of the position covariance."""
        return float(math.sqrt(max(0.0, float(np.max(np.linalg.eigvalsh(self.P[:2, :2]))))))


def initial_state(pose, t, sigma_xy=0.10, sigma_yaw=0.3, gain_sigma=0.4):
    """A new, unconfirmed track at an operator's pose (x, y, yaw), standing still, its speed gains 1."""
    x = np.array([pose[0], pose[1], wrap(pose[2]), 0.0, 0.0, 1.0, 1.0], dtype=float)
    P = np.diag([sigma_xy ** 2, sigma_xy ** 2, sigma_yaw ** 2, 0.02 ** 2, 0.05 ** 2, gain_sigma ** 2,
                 gain_sigma ** 2])
    return TrackState(x, P, float(t), float(t))


def predict(state, t, cmd, params):
    """The state predicted to time t with the commanded twist cmd = (v, w) (zero when unknown or stale): v and w
    relax toward gv * v_cmd and gw * w_cmd with the filter constant tau_s."""
    dt = float(t) - state.t
    if dt <= 0:
        return state
    x, y, yaw, v, w, gv, gw = state.x
    vc, wc = cmd
    a = math.exp(-dt / params.tau_s)
    tv, tw = gv * vc, gw * wc
    v1, w1 = tv + (v - tv) * a, tw + (w - tw) * a
    vm, wm = 0.5 * (v + v1), 0.5 * (w + w1)
    ym = yaw + 0.5 * wm * dt
    c, s = math.cos(ym), math.sin(ym)
    nx = np.array([x + vm * c * dt, y + vm * s * dt, wrap(yaw + wm * dt), v1, w1, gv, gw])
    dvm_dv, dvm_dgv = 0.5 * (1 + a), 0.5 * vc * (1 - a)
    dwm_dw, dwm_dgw = 0.5 * (1 + a), 0.5 * wc * (1 - a)
    F = np.eye(NX)
    F[IX, IYAW], F[IY, IYAW] = -vm * s * dt, vm * c * dt
    F[IX, IV], F[IY, IV] = c * dt * dvm_dv, s * dt * dvm_dv
    F[IX, IGV], F[IY, IGV] = c * dt * dvm_dgv, s * dt * dvm_dgv
    F[IX, IW], F[IY, IW] = -vm * s * dt * 0.5 * dt * dwm_dw, vm * c * dt * 0.5 * dt * dwm_dw
    F[IX, IGW], F[IY, IGW] = -vm * s * dt * 0.5 * dt * dwm_dgw, vm * c * dt * 0.5 * dt * dwm_dgw
    F[IYAW, IW], F[IYAW, IGW] = dt * dwm_dw, dt * dwm_dgw
    F[IV, IV], F[IV, IGV] = a, vc * (1 - a)
    F[IW, IW], F[IW, IGW] = a, wc * (1 - a)
    Q = np.diag([params.q_xy * dt, params.q_xy * dt, params.q_yaw * dt,
                 (params.q_v + params.q_v_cmd * abs(vc)) * dt, (params.q_w + params.q_w_cmd * abs(wc)) * dt,
                 params.q_gain * dt, params.q_gain * dt])
    P = F @ state.P @ F.T + Q
    return replace(state, x=nx, P=0.5 * (P + P.T), t=float(t))


def _update(state, H, z, R, angle_rows=(), gain_bounds=(0.2, 2.0)):
    nu = z - H @ state.x
    for i in angle_rows:
        nu[i] = wrap(nu[i])
    S = H @ state.P @ H.T + R
    K = state.P @ H.T @ np.linalg.inv(S)
    x = state.x + K @ nu
    x[IYAW] = wrap(x[IYAW])
    x[IGV:] = np.clip(x[IGV:], *gain_bounds)
    I_KH = np.eye(NX) - K @ H
    P = I_KH @ state.P @ I_KH.T + K @ R @ K.T  # Joseph form
    return replace(state, x=x, P=0.5 * (P + P.T))


_H_XY = np.eye(NX)[[IX, IY]]
_H_YAW = np.eye(NX)[[IYAW]]


def meas_sigma(params, rng_m):
    return params.meas_sigma_m + params.meas_sigma_per_m * rng_m


def yaw_sigma(params, n_points, span_m):
    """The box-fit yaw's sigma: a line through n points with the lidar's range noise over span_m, times
    yaw_sigma_scale, at least yaw_sigma_rad."""
    line = params.cluster.noise_sigma_m * math.sqrt(12.0 / max(1, n_points)) / max(1e-3, span_m)
    return max(params.yaw_sigma_rad, params.yaw_sigma_scale * line)


def mahalanobis2(state, z, R):
    nu = np.asarray(z, dtype=float) - state.x[:2]
    S = state.P[:2, :2] + R
    return float(nu @ np.linalg.solve(S, nu))


# ------------------------------------------------------------------------------------------------ one scan


@dataclass(frozen=True)
class Observation:
    """What one scan said about the track (for track_state, the confirm monitor and the tests)."""
    t: float
    candidates: int  # car-sized (after fragment merging) clusters inside the gate
    oversize_in_gate: bool
    ambiguous: bool
    z: Optional[tuple]  # the fitted centre used for the update, else None
    R: Optional[tuple]  # its covariance ((xx, xy), (xy, yy)) as used, else None
    yaw: Optional[float]  # the box-fit yaw used, else None
    points: int  # points of the associated cluster
    n_dynamic: int
    clusters: int


def _gate_radius_box(state, R, chi2):
    S = state.P[:2, :2] + R
    return math.sqrt(chi2 * float(np.max(np.linalg.eigvalsh(S))))


def pick_candidate(in_gate, car_sized, is_body, crowded=None):
    """(the update's indices or None, the candidate count) of the clusters in the gate (index arrays). One: it. Two
    or more: their union when car_sized(union) (fragments of one car, a post in front of it); else the one among
    them that is_body (a block beside the car is a candidate whose fit lands on the car), less each body that is
    crowded(body, other body) (a block ahead of the car holds its own fit, but no car fits there); no body or two
    bodies: None with the count, ambiguous."""
    if len(in_gate) == 1:
        return in_gate[0], 1
    if len(in_gate) >= 2:
        union = np.sort(np.concatenate(in_gate))
        if car_sized(union):
            return union, 1
        bodies = [g for g in in_gate if is_body(g)]
        if len(bodies) >= 2 and crowded is not None:
            bodies = [g for g in bodies if not any(crowded(g, o) for o in bodies if o is not g)]
        if len(bodies) == 1:
            return bodies[0], 1
    return None, len(in_gate)


def observe(state, scan, static_map, params, t):
    """(new state, Observation) of one scan at time t; state must already be predicted to t."""
    dyn = scan.subset(static_map.dynamic(scan.xy))
    pts = dyn.xy
    groups = clusters(pts, dyn.ranges, scan.angle_increment, params.cluster)
    centre = state.x[:2]
    yaw = float(state.x[IYAW])
    rng_est = float(np.linalg.norm(centre - np.array(scan.origin)))
    sig = meas_sigma(params, rng_est)
    R = np.eye(2) * sig ** 2
    gate_r = _gate_radius_box(state, R, params.gate_chi2)
    if state.lost:
        gate_r = min(gate_r, params.reacquire_m)

    fits = {}

    def fit_of(idx):
        key = np.asarray(idx).tobytes()
        if key not in fits:
            fits[key] = fit_centre(scan, dyn.beam[idx], params.box, yaw, params)
        return fits[key]

    def centre_of(idx):
        """(z, R): the fitted centre and its covariance plus the floor R."""
        fit = fit_of(idx)
        return fit.centre, fit.cov + R

    def is_body(idx):
        """A cluster is a body (a car) only when its own box fit holds its returns: a block beside the car fits to
        the car's returns in its window, its own off that box."""
        return len(idx) >= params.cluster.min_points and fit_of(idx).support >= params.min_support

    def car_part(idx):
        """An oversize cluster's returns on its fitted box when they are car sized and the rest is no body and
        smaller than the box's short side (a block the car touches); None otherwise (a second car, a wall, a long
        unmapped object: ambiguous)."""
        on = np.isin(dyn.beam[idx], fit_of(idx).on_box)
        part, rest = idx[on], idx[~on]
        if size_class(pts[part], params.box, params.cluster) != "car" or is_body(rest) or \
                diameter(pts[rest]) >= min(params.box.length_m, params.box.width_m):
            return None
        return part

    nearness = {}  # each in-gate cluster's gate distance (its key: the indices' bytes)

    def plausible(fit):
        """The centres of fit's boxes that hold its returns (min_support), fit nearly as well as its best (within
        fit_cap: one stray beam) and that beams do not see through (max_through: one stray return): where its car
        may be. A box with two or more returns from beyond it is no place a car is (a released block's boxes, the
        wall behind them seen through: gated run 12's L3)."""
        ok = (fit.supports >= params.min_support) & (fit.costs - fit.cost <= params.fit_cap) & \
            (fit.through <= params.max_through)
        return fit.centres[ok]

    def crowded(small, big):
        """small is no second car beside big: small spans less, big is nearest the prediction of all the clusters
        in the gate, and every plausible box of small's overlaps every plausible box of big's by more than
        crowd_overlap_m, at the gate's yaw. Two cars never overlap, so when both are cars each has a plausible box
        near its own place and those two clear each other: no car fits beside big. small with no plausible box is
        crowded (both are bodies, so its best box holds its returns: every such box is seen through, no car is
        there); big with none never crowds (the safe side: the scan stays ambiguous)."""
        if diameter(pts[small]) >= diameter(pts[big]) or \
                nearness[big.tobytes()] > min(nearness[g.tobytes()] for g in in_gate):
            return False
        cs, cb = plausible(fit_of(small)), plausible(fit_of(big))
        if not len(cb):
            return False
        if not len(cs):
            return True
        d =(cb[None, :, :] - cs[:, None, :]) @ _box_frame(yaw).T
        depth = np.minimum(params.box.length_m - np.abs(d[..., 0]), params.box.width_m - np.abs(d[..., 1]))
        return float(np.min(depth)) > params.crowd_overlap_m

    in_gate, oversize = [], False
    for g in groups:
        cp = pts[g]
        near = float(np.min(np.linalg.norm(cp - centre, axis=1)))
        cls = size_class(cp, params.box, params.cluster)
        if cls == "oversize":
            if near > gate_r + params.box.diagonal / 2.0:
                continue
            g = car_part(g)
            if g is None:
                oversize = True
                continue
        elif cls != "car":
            continue
        z, Rz = centre_of(g)
        if state.lost:
            dist = float(np.linalg.norm(z - centre))
            inside = dist <= gate_r
        else:
            dist = mahalanobis2(state, z, Rz)
            inside = dist <= params.gate_chi2
        if inside:
            in_gate.append(g)
            nearness[g.tobytes()] = dist
    merged, candidates = pick_candidate(in_gate, lambda idx: size_class(pts[idx], params.box, params.cluster) == "car",
                                        is_body, crowded)
    ambiguous = oversize or candidates >= 2
    base = dict(t=float(t), candidates=candidates, oversize_in_gate=oversize, ambiguous=ambiguous,
                n_dynamic=int(len(pts)), clusters=len(groups))
    if ambiguous or merged is None:
        lost = state.lost or (t - state.last_update) > params.coast_s
        new = replace(state, ambiguous=ambiguous, lost=lost,
                      confirmed=state.confirmed and not ambiguous and not lost)
        return new, Observation(z=None, R=None, yaw=None, points=0, **base)
    cp = pts[merged]
    z, Rz = centre_of(merged)
    new = _update(state, _H_XY, z, Rz, gain_bounds=params.gain_bounds)
    yaw_used = None
    if len(cp) >= params.yaw_min_points and diameter(cp) >= params.yaw_min_span_m:
        yaw_mod, residual = box_fit_yaw(cp)
        if yaw_mod is not None and residual <= params.yaw_max_residual_m:
            cand, dist = resolve_yaw(yaw_mod, float(new.x[IYAW]))
            if dist <= params.yaw_window_rad:
                sigma = yaw_sigma(params, len(cp), diameter(cp))
                new = _update(new, _H_YAW, np.array([cand]), np.array([[sigma ** 2]]), (0,),
                              gain_bounds=params.gain_bounds)
                yaw_used = cand
    if state.lost:
        # re-acquired: position from the cluster, the heading and the speeds kept, unconfirmed again
        new = replace(new, confirmed=False)
    new = replace(new, last_update=float(t), ambiguous=False, lost=False, updates=state.updates + 1)
    r_out = ((float(Rz[0, 0]), float(Rz[0, 1])), (float(Rz[1, 0]), float(Rz[1, 1])))
    return new, Observation(z=(float(z[0]), float(z[1])), R=r_out, yaw=yaw_used, points=int(len(cp)), **base)


def coast(state, t, params):
    """The state at time t without a scan: lost once the last update is older than coast_s."""
    lost = state.lost or (t - state.last_update) > params.coast_s
    return replace(state, lost=lost, confirmed=state.confirmed and not lost)


# ------------------------------------------------------------------------------------------------ confirmation


@dataclass(frozen=True)
class ConfirmParams:
    min_ratio: float = 0.5
    max_ratio: float = 1.5
    max_lateral: float = 0.5  # times |p|
    min_distance_m: float = 0.03
    settle_s: float = 0.5
    end_gap_s: float = 0.25  # a command older than this ends the episode
    samples: int = 3


@dataclass(frozen=True)
class ConfirmResult:
    passed: bool
    ratio: float
    lateral: float
    commanded_m: float
    measured_m: float
    reason: str


@dataclass(frozen=True)
class ConfirmMonitor:
    """Command episodes of the tracked car vs its measured centres. Feed it every command and every measurement;
    it returns a ConfirmResult when an episode's settle time has passed."""
    params: ConfirmParams = field(default_factory=ConfirmParams)
    before: tuple = ()  # the last measurement centres (t, x, y) before the current episode
    after: tuple = ()  # measurement centres after the episode's end + settle
    episode: Optional[tuple] = None  # (t_start, yaw0, px, py, heading, t_last_cmd, v, w, ambiguous)
    ended_at: Optional[float] = None
    result: Optional[ConfirmResult] = None

    def on_cmd(self, t, v, w, yaw_now):
        nonzero = abs(v) > 1e-6 or abs(w) > 1e-6
        ep = self.episode
        if ep is None:
            if not nonzero or self.ended_at is not None:
                return self
            return replace(self, episode=(t, yaw_now, 0.0, 0.0, yaw_now, t, v, w, False), result=None)
        t0, yaw0, px, py, heading, t_last, v_last, w_last, amb = ep
        dt = max(0.0, min(t - t_last, self.params.end_gap_s))
        hm = heading + 0.5 * w_last * dt
        px, py = px + v_last * math.cos(hm) * dt, py + v_last * math.sin(hm) * dt
        heading += w_last * dt
        if not nonzero:
            return replace(self, episode=(t0, yaw0, px, py, heading, t, 0.0, 0.0, amb), ended_at=t)
        return replace(self, episode=(t0, yaw0, px, py, heading, t, v, w, amb))

    def on_time(self, t):
        """End an episode whose last command is older than end_gap_s."""
        ep = self.episode
        if ep is not None and self.ended_at is None and t - ep[5] > self.params.end_gap_s:
            return self.on_cmd(ep[5] + self.params.end_gap_s, 0.0, 0.0, ep[4])
        return self

    def on_measurement(self, t, z, ambiguous=False):
        p = self.params
        if self.episode is None:
            if z is None:
                return self
            return replace(self, before=(self.before + ((t, z[0], z[1]),))[-p.samples:])
        ep = self.episode
        if ambiguous:
            ep = ep[:8] + (True,)
        if self.ended_at is None or t < self.ended_at + p.settle_s or z is None:
            return replace(self, episode=ep)
        after = self.after + ((t, z[0], z[1]),)
        if len(after) < p.samples:
            return replace(self, episode=ep, after=after)
        return self._judge(replace(self, episode=ep, after=after))

    @staticmethod
    def _judge(monitor):
        p = monitor.params
        ep = monitor.episode
        px, py, amb = ep[2], ep[3], ep[8]
        commanded = math.hypot(px, py)
        if len(monitor.before) < p.samples:
            res = ConfirmResult(False, 0.0, 0.0, commanded, 0.0, "no measurements before the move")
        else:
            b = np.median(np.array([s[1:] for s in monitor.before]), axis=0)
            a = np.median(np.array([s[1:] for s in monitor.after]), axis=0)
            d = a - b
            measured = float(np.linalg.norm(d))
            if commanded < p.min_distance_m:
                res = ConfirmResult(False, 0.0, 0.0, commanded, measured, "the command moved too little")
            else:
                u = np.array([px, py]) / commanded
                along = float(d @ u)
                lateral = abs(float(d[0] * u[1] - d[1] * u[0]))
                ratio = along / commanded
                ok = p.min_ratio <= ratio <= p.max_ratio and lateral <= p.max_lateral * commanded and not amb
                why = "passed" if ok else ("ambiguous during the move" if amb else "the track did not follow")
                res = ConfirmResult(ok, ratio, lateral / commanded, commanded, measured, why)
        last = monitor.after[-p.samples:]
        return ConfirmMonitor(p, before=last, after=(), episode=None, ended_at=None, result=res)


# ------------------------------------------------------------------------------------------------ the ok rule


@dataclass(frozen=True)
class ObserverView:
    """The observer's state as the localizer last read it."""
    localization_ok: Optional[bool]
    localization_epoch: Optional[int]
    localization_age_s: Optional[float]  # now - the arrival of its last /hive/localization_state
    guard_mode: Optional[str]
    guard_age_s: Optional[float]
    # while guard_mode is estop: the mode the guard left for this run of estops (None: unknown). An estop latched over
    # an idle guard (a run reset stops every car) is standing still; one that ended a motion mode is not.
    guard_before_estop: Optional[str] = None


def observer_still(observer, fresh_s):
    """The observer's guard is fresh and idle, or in an estop that interrupted an idle guard."""
    if observer.guard_age_s is None or observer.guard_age_s > fresh_s:
        return False
    return observer.guard_mode == "idle" or (observer.guard_mode == "estop" and observer.guard_before_estop == "idle")


def ok_rule(observer, lease_epoch, state, fresh_s, params):
    """(ok, reason): reason is None when ok, else the first failing entry of REASONS (docs/TRACKING.md)."""
    if (observer.localization_ok is not True or observer.localization_age_s is None
            or observer.localization_age_s > fresh_s):
        return False, "observer_lost"
    if lease_epoch is None or observer.localization_epoch != lease_epoch:
        return False, "observer_epoch"
    if not observer_still(observer, fresh_s):
        return False, "observer_moving"
    if state is None:
        return False, "lost"
    if state.ambiguous:
        return False, "ambiguous"
    if state.lost:
        return False, "lost"
    if state.sigma_xy > params.sigma_max_m:
        return False, "sigma"
    if not state.confirmed:
        return False, "unconfirmed"
    return True, None


def strip_free(static_map, box, pose, distance_m, margin_m=0.05):
    """True when the box swept straight ahead from pose over distance_m (+ margin_m) is free on the static map
    and inside the arena (sampled at a quarter of the box length)."""
    x, y, yaw = pose
    reach = distance_m + margin_m
    steps = max(1, int(math.ceil(reach / (box.length_m / 4.0))))
    for i in range(steps + 1):
        s = reach * i / steps
        if not static_map.free_box(box, (x + s * math.cos(yaw), y + s * math.sin(yaw), yaw), margin_m):
            return False
    return True
