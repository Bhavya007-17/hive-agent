"""A saved map (map_saver's trinary .pgm + .yaml) as an OccupancyGrid-ordered array, and what map_area measures on
it: coverage of an area, known cells near a point, unknown regions; and the area's own map file (save_area_map);
the line of sight across maps (sight_blocker, A10).

Pure: no ROS, no MCP. The agent reads the map it judges from a file save_map wrote (AgenticROS truncates a /map
message), so the file is also the evidence the result names (map_ref).
"""
from __future__ import annotations

import hashlib
import math
import os
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from hive_agent.body.strict_yaml import StrictYamlError, load_yaml_strict
from hive_agent.skills.mapping import frontiers as fr

UNKNOWN, FREE, OCCUPIED = -1, 0, 100
_EPS = 1e-9
_KEYS = ("image", "mode", "resolution", "origin", "negate", "occupied_thresh", "free_thresh")


class MapFileError(ValueError):
    """A saved map that is missing, malformed, or not in the one format this core reads."""


@dataclass(frozen=True)
class Area:
    """An axis-aligned area of the map frame, in metres."""
    x_min: float
    y_min: float
    x_max: float
    y_max: float

    def shrunk(self, margin):
        return Area(self.x_min + margin, self.y_min + margin, self.x_max - margin, self.y_max - margin)

    def contains(self, x, y):
        return self.x_min <= x <= self.x_max and self.y_min <= y <= self.y_max

    def as_dict(self):
        return {"x_min": self.x_min, "y_min": self.y_min, "x_max": self.x_max, "y_max": self.y_max}


@dataclass(frozen=True, eq=False)
class Grid:
    """data[my, mx] in OccupancyGrid order (row 0 = lowest y): UNKNOWN, FREE or OCCUPIED only. Read-only."""
    data: np.ndarray
    meta: fr.GridMeta

    def __post_init__(self):
        data = np.array(self.data, dtype=np.int8, copy=True)
        if data.ndim != 2 or data.shape != (self.meta.height, self.meta.width):
            raise ValueError(f"grid data shape {data.shape} is not (height, width) "
                             f"({self.meta.height}, {self.meta.width})")
        if not np.isin(data, (UNKNOWN, FREE, OCCUPIED)).all():
            raise ValueError("grid values must be -1 (unknown), 0 (free) or 100 (occupied)")
        if not (math.isfinite(self.meta.resolution) and self.meta.resolution > 0):
            raise ValueError(f"grid resolution {self.meta.resolution!r} must be a positive number")
        data.setflags(write=False)
        object.__setattr__(self, "data", data)

    def flat(self):
        """Row-major values, the layout the vendored frontiers helpers index (cell_index)."""
        return self.data.ravel().tolist()

    def cell_of(self, x, y):
        """(mx, my) of the cell holding (x, y): floor, so a point left of the origin is off the map."""
        res = self.meta.resolution
        return math.floor((x - self.meta.origin_x) / res), math.floor((y - self.meta.origin_y) / res)

    def value_at(self, x, y):
        mx, my = self.cell_of(x, y)
        if not fr.in_bounds(mx, my, self.meta.width, self.meta.height):
            return UNKNOWN
        return int(self.data[my, mx])


def _number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def load_map(name):
    """The Grid of the map save_map wrote at <name>.pgm / <name>.yaml. Raises MapFileError."""
    name = Path(name)
    pgm, meta_path = Path(f"{name}.pgm"), Path(f"{name}.yaml")
    for path in (pgm, meta_path):
        if not path.is_file():
            raise MapFileError(f"no map file {path.name} in {path.parent}: does slam_toolbox run on this machine?")
    try:
        meta = load_yaml_strict(meta_path)
    except StrictYamlError as exc:
        raise MapFileError(f"map yaml: {exc}") from None
    if not isinstance(meta, dict):
        raise MapFileError(f"{meta_path.name} is not a mapping")
    for key in _KEYS:
        if key not in meta:
            raise MapFileError(f"{meta_path.name}: missing {key}")
    image = Path(str(meta["image"]))
    image = image if image.is_absolute() else meta_path.parent / image
    if image.resolve() != pgm.resolve():
        raise MapFileError(f"{meta_path.name} names image {meta['image']!r}, not {pgm.name}")
    if meta["mode"] != "trinary":
        raise MapFileError(f"{meta_path.name}: mode {meta['mode']!r} is not trinary (the only mode read here)")
    negate = meta["negate"]
    if type(negate) is not int or negate not in (0, 1):
        raise MapFileError(f"{meta_path.name}: negate {negate!r} is not 0 or 1")
    res, origin = meta["resolution"], meta["origin"]
    numbers = [res, *origin] if isinstance(origin, list) and len(origin) == 3 else None
    if not numbers or not all(_number(v) for v in numbers) or not res > 0:
        raise MapFileError(f"{meta_path.name}: resolution {res!r} / origin {origin!r} are not a map's")
    if origin[2] != 0:
        raise MapFileError(f"{meta_path.name}: origin yaw {origin[2]} is not 0 (not handled)")
    free, occupied = meta["free_thresh"], meta["occupied_thresh"]
    if not (_number(free) and _number(occupied) and 0 < free < occupied < 1):
        raise MapFileError(f"{meta_path.name}: free_thresh {free!r} / occupied_thresh {occupied!r} are not "
                           f"0 < free < occupied < 1")
    gray = cv2.imread(str(pgm), cv2.IMREAD_UNCHANGED)
    if gray is None or gray.ndim != 2 or gray.dtype != np.uint8:
        raise MapFileError(f"{pgm.name} is not a grey map image")
    shade = gray.astype(np.float64) / 255.0
    occ = shade if negate else 1.0 - shade  # map_server's trinary rule (nav2_map_server map_io)
    values = np.full(gray.shape, UNKNOWN, dtype=np.int8)
    values[occ > occupied] = OCCUPIED
    values[occ < free] = FREE
    height, width = gray.shape
    return Grid(data=np.flipud(values),
                meta=fr.GridMeta(width=width, height=height, resolution=float(res),
                                 origin_x=float(origin[0]), origin_y=float(origin[1])))


def map_ref(name, root):
    """{id, path (relative to root when inside it), sha256} of the map image at <name>.pgm."""
    pgm = Path(f"{name}.pgm")
    try:
        path = os.path.relpath(pgm.resolve(), Path(root).resolve())
        path = str(pgm) if path.startswith("..") else path
    except ValueError:
        path = str(pgm)
    return {"id": Path(name).name, "path": path, "sha256": hashlib.sha256(pgm.read_bytes()).hexdigest()}


def area_lattice(grid, area):
    """(mx0, my0, nx, ny): the map-lattice cells whose centres lie in the area, also those off the map."""
    m, res = grid.meta, grid.meta.resolution
    mx0 = math.ceil((area.x_min - m.origin_x) / res - 0.5 - _EPS)
    mx1 = math.floor((area.x_max - m.origin_x) / res - 0.5 + _EPS)
    my0 = math.ceil((area.y_min - m.origin_y) / res - 0.5 - _EPS)
    my1 = math.floor((area.y_max - m.origin_y) / res - 0.5 + _EPS)
    return mx0, my0, max(0, mx1 - mx0 + 1), max(0, my1 - my0 + 1)


def area_view(grid, area):
    """(values[ny, nx], mx0, my0) over the area's cells; a cell off the map is UNKNOWN."""
    mx0, my0, nx, ny = area_lattice(grid, area)
    view = np.full((ny, nx), UNKNOWN, dtype=np.int8)
    w, h = grid.meta.width, grid.meta.height
    x_lo, x_hi, y_lo, y_hi = max(mx0, 0), min(mx0 + nx, w), max(my0, 0), min(my0 + ny, h)
    if x_lo < x_hi and y_lo < y_hi:
        view[y_lo - my0:y_hi - my0, x_lo - mx0:x_hi - mx0] = grid.data[y_lo:y_hi, x_lo:x_hi]
    return view, mx0, my0


def coverage(grid, area, mask=None):
    """Known cells (free or occupied) / cells inside the area; with mask (bool over area_view, reachable()) the
    area's cells in the mask only. Raises ValueError on an area (or mask) with no cells."""
    view, _, _ = area_view(grid, area)
    cells = view if mask is None else view[mask]
    if cells.size == 0:
        raise ValueError(f"area {area} has no cells at {grid.meta.resolution} m"
                         + ("" if mask is None else " in its reachable mask"))
    return float(np.count_nonzero(cells != UNKNOWN)) / cells.size


def reachable(grid, area, seed_xy, radius_m):
    """bool[ny, nx] over area_view(grid, area) (B5): the walls (occupied cells) closed over every gap narrower than
    about 2 radius_m (radius_m: half the car's width; a morphological closing with a disc of that radius), then the
    cells a 4-connected flood from seed_xy (the car's map pose) reaches through cells that are not walls (unknown is
    passable), and the walls within radius_m + one cell of them: the floor the car can reach and the walls that bound it. A car-wide
    opening lets the unknown beyond in. The disc at the seed is never a wall (the car stands there: a return of its
    own body is not one). The area of a field smaller than the policy's radius box: the unseen cells behind its
    walls are not area cells. Raises ValueError when the area has no cells or the seed lies outside it."""
    view, mx0, my0 = area_view(grid, area)
    if view.size == 0:
        raise ValueError(f"area {area} has no cells at {grid.meta.resolution} m")
    m, res = grid.meta, grid.meta.resolution
    sx = math.floor((seed_xy[0] - m.origin_x) / res) - mx0
    sy = math.floor((seed_xy[1] - m.origin_y) / res) - my0
    ny, nx = view.shape
    if not (0 <= sx < nx and 0 <= sy < ny):
        raise ValueError(f"the seed ({seed_xy[0]:.3f}, {seed_xy[1]:.3f}) lies outside area {area}")
    r = max(1, math.ceil(radius_m / res - _EPS))
    disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    pad = r + 1   # the closing must not grow walls out of the area's edge
    occupied = np.pad((view == OCCUPIED).astype(np.uint8), pad)
    walls = cv2.morphologyEx(occupied, cv2.MORPH_CLOSE, disc)[pad:-pad, pad:-pad]
    own = np.zeros((ny, nx), dtype=np.uint8)
    own[sy, sx] = 1
    walls[cv2.dilate(own, disc) == 1] = 0
    _, labels = cv2.connectedComponents((walls == 0).astype(np.uint8), connectivity=4)
    floor = (labels == labels[sy, sx]).astype(np.uint8)
    near = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 3, 2 * r + 3))
    bound = cv2.dilate(floor, near) & walls   # within r + 1: the closing fills inside corners up to r deep
    return (floor | bound).astype(bool)


def in_mask(grid, area, mask, x, y):
    """Whether (x, y) lies on a cell of the area that the mask (over area_view) holds."""
    mx0, my0, nx, ny = area_lattice(grid, area)
    m, res = grid.meta, grid.meta.resolution
    cx = math.floor((x - m.origin_x) / res) - mx0
    cy = math.floor((y - m.origin_y) / res) - my0
    return 0 <= cx < nx and 0 <= cy < ny and bool(mask[cy, cx])


def _write_replacing(path, data):
    """Write data beside path, then rename it into place: a reader never sees half a file."""
    tmp = path.with_name(path.name + ".tmp")
    try:
        tmp.write_bytes(data)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def save_area_map(grid, area, name, mask=None):
    """Write the area's cells (area_view: a cell off the map is UNKNOWN) as <dir of name>/area/<stem of name>.pgm and
    .yaml, and return that name. A map_saver trinary map (254 free, 0 occupied, 205 unknown; negate 0, free_thresh
    0.196, occupied_thresh 0.65) whose origin is the corner of the area's first cell: every cell of the file is one
    coverage() counts, so its known fraction over the whole file is the area's coverage (A9: the fraction the
    Executive serves). The map at <name> is not touched. Raises ValueError on an area with no cells. With mask (a
    reachable area, B5) the cells outside it are written occupied: the file's known fraction is then above the
    coverage, which counts the mask's cells only (DECISIONS)."""
    view, mx0, my0 = area_view(grid, area)
    if view.size == 0:
        raise ValueError(f"area {area} has no cells at {grid.meta.resolution} m")
    pixels = np.full(view.shape, 205, dtype=np.uint8)
    pixels[view == FREE] = 254
    pixels[view == OCCUPIED] = 0
    if mask is not None:
        pixels[~mask] = 0   # B5: a cell outside the reachable area is not floor of the area
    m, out = grid.meta, Path(name).parent / "area" / Path(name).name
    ox, oy, res = float(m.origin_x + mx0 * m.resolution), float(m.origin_y + my0 * m.resolution), float(m.resolution)
    height, width = view.shape
    out.parent.mkdir(parents=True, exist_ok=True)
    _write_replacing(Path(f"{out}.pgm"), b"P5\n%d %d\n255\n" % (width, height) + np.flipud(pixels).tobytes())
    _write_replacing(Path(f"{out}.yaml"), (
        f"image: {out.name}.pgm\nmode: trinary\nresolution: {res!r}\norigin: [{ox!r}, {oy!r}, 0]\nnegate: 0\n"
        f"occupied_thresh: 0.65\nfree_thresh: 0.196\n").encode("utf-8"))
    return out


def known_near(grid, x, y, radius):
    """The number of known cells whose centres are within radius of (x, y)."""
    view, mx0, my0 = area_view(grid, Area(x - radius, y - radius, x + radius, y + radius))
    if view.size == 0:
        return 0
    m = grid.meta
    xs = m.origin_x + (np.arange(view.shape[1]) + mx0 + 0.5) * m.resolution
    ys = m.origin_y + (np.arange(view.shape[0]) + my0 + 0.5) * m.resolution
    near = (xs[None, :] - x) ** 2 + (ys[:, None] - y) ** 2 <= radius ** 2 + _EPS
    return int(np.count_nonzero(near & (view != UNKNOWN)))


def unknown_regions(grid, area, min_cells, limit=8, mask=None):
    """8-connected unknown regions of the area (with mask: of its cells in the mask) with >= min_cells cells,
    largest first, as metre bboxes."""
    view, mx0, my0 = area_view(grid, area)
    if view.size == 0:
        return []
    unknown = (view == UNKNOWN) if mask is None else (view == UNKNOWN) & mask
    count, _, stats, _ = cv2.connectedComponentsWithStats(unknown.astype(np.uint8), connectivity=8)
    m, res = grid.meta, grid.meta.resolution
    out = []
    for label in range(1, count):
        left, top, width, height, cells = (int(v) for v in stats[label])
        if cells < min_cells:
            continue
        x0, y0 = m.origin_x + (mx0 + left) * res, m.origin_y + (my0 + top) * res
        out.append({"x_min": round(max(x0, area.x_min), 3), "y_min": round(max(y0, area.y_min), 3),
                    "x_max": round(min(x0 + width * res, area.x_max), 3),
                    "y_max": round(min(y0 + height * res, area.y_max), 3), "cells": cells})
    out.sort(key=lambda r: (-r["cells"], r["x_min"], r["y_min"]))
    return out[:limit]


def segment_cells(meta, start, end):
    """(mx, my) of every cell the segment start -> end (metres) passes through, start cell first, end cell last: a
    grid walk (Amanatides & Woo), so a segment that cuts a sliver off a cell's corner lists that cell. Cells off the
    map are listed too."""
    res = meta.resolution
    x0, y0 = (start[0] - meta.origin_x) / res, (start[1] - meta.origin_y) / res
    x1, y1 = (end[0] - meta.origin_x) / res, (end[1] - meta.origin_y) / res
    mx, my, ex, ey = math.floor(x0), math.floor(y0), math.floor(x1), math.floor(y1)
    dx, dy = x1 - x0, y1 - y0
    sx, sy = (1 if dx > 0 else -1), (1 if dy > 0 else -1)
    tx = ((mx + (sx > 0)) - x0) / dx if dx else math.inf  # segment fraction at the next vertical cell edge
    ty = ((my + (sy > 0)) - y0) / dy if dy else math.inf
    step_tx, step_ty = (abs(1 / dx) if dx else math.inf), (abs(1 / dy) if dy else math.inf)
    cells = [(mx, my)]
    while (mx, my) != (ex, ey):  # each step moves one cell toward the end cell: |ex - mx| + |ey - my| steps
        if mx != ex and (my == ey or tx < ty):
            mx, tx = mx + sx, tx + step_tx
        else:
            my, ty = my + sy, ty + step_ty
        cells.append((mx, my))
    return cells


def sight_blocker(grids, start, end):
    """The centre (x, y) of the first cell from start on the segment start -> end that EVERY grid marks occupied,
    or None when there is none: the line of sight of a scan from start to end on maps that each lack something the
    other has (A10: the observer's own map lacks the observer, the tracked map lacks the tracked car's start
    footprint). The grids share one geometry; cells off the map block nothing. Raises ValueError."""
    grids = tuple(grids)
    if not grids:
        raise ValueError("no grid to check the line of sight on")
    meta = grids[0].meta
    if any(g.meta != meta for g in grids[1:]):
        raise ValueError("the grids' geometry differs (size, resolution or origin)")
    for mx, my in segment_cells(meta, start, end):
        if fr.in_bounds(mx, my, meta.width, meta.height) and all(g.data[my, mx] == OCCUPIED for g in grids):
            return meta.origin_x + (mx + 0.5) * meta.resolution, meta.origin_y + (my + 0.5) * meta.resolution
    return None
