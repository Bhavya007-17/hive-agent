"""One query on one colour + depth pair, and the depth state (B2). Pure: the node feeds frames and publishes.

Query (color.parse_query): with a colour word ("red box") the detector runs on the noun phrase ("box") and each of
its boxes passes only when that colour is the inner part's dominant (most common) colour name; without one, every
box of the detector passes. Each box gets its inner part's
median depth, the bearing of its centre column and the optical-frame point at its centre at that depth
(range_m = |xyz_cam|); a box without valid depth has range_m, xyz_cam None (never a guessed range).

State: the floor plane (depth.fit_floor), the depth sanity check against it (depth.floor_depth_check) and free
space (freespace.free_space) when the floor fit; without a floor fit no free space is claimed.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .color import Query, box_colour, colour_passes
from .depth import Intrinsics, bearing_deg, box_depth, fit_floor, floor_depth_check, points, xyz_cam
from .freespace import free_space


@dataclass(frozen=True)
class Config:
    """Every number of the perception node: policy (arena/policy.yaml perception.*), and
    the robot's width (body.width_m, None when unknown on the profile: then no corridor)."""

    inner_frac: float
    stride_px: int
    floor_tol_m: float
    floor_iterations: int
    floor_max_tilt_deg: float
    floor_min_inlier_share: float
    floor_max_points: int
    sanity_rows_frac: float
    sanity_rel_tol: float
    sanity_min_row_valid: float
    sector_deg: float
    floor_clear_m: float
    head_clear_m: float
    width_m: float | None
    floor_expected_height_m: float | None = None   # the body's camera.mount_z_m (None: unknown, no constraint)
    floor_height_tol_m: float = 0.03


def run_query(query: Query, rgb: np.ndarray, depth_m: np.ndarray, k: Intrinsics, detector, cfg: Config,
              id_prefix: str) -> tuple:
    """(passed, rejected): detections of the query as dicts, best score first. Rejected ones say why."""
    if rgb.shape[:2] != depth_m.shape[:2] or rgb.shape[:2] != (k.height, k.width):
        raise ValueError(f"colour {rgb.shape[:2]}, depth {depth_m.shape[:2]} and intrinsics "
                         f"{(k.height, k.width)} must be one registered size")
    passed, rejected = [], []
    for i, box in enumerate(detector.detect(rgb, query.noun)):
        colour = box_colour(rgb, box.bbox, cfg.inner_frac)
        found = box_depth(depth_m, box.bbox, cfg.inner_frac)
        x0, y0, x1, y1 = box.bbox
        u, v = (x0 + x1) / 2, (y0 + y1) / 2
        xyz = None if found.z_m is None else tuple(round(c, 4) for c in xyz_cam(u, v, found.z_m, k))
        det = {"id": f"{id_prefix}-{i}", "label": box.label, "score": box.score,
               "bbox": [round(float(c), 1) for c in box.bbox],
               "colour": {"name": colour.name, "share": colour.share},
               "range_m": None if xyz is None else round(math.sqrt(sum(c * c for c in xyz)), 4),
               "bearing_deg": round(bearing_deg(u, k), 3), "xyz_cam": None if xyz is None else list(xyz),
               "depth_valid_share": found.valid_share}
        if query.colour is not None and not colour_passes(colour, query.colour):
            det["rejected"] = f"dominant colour {colour.name} at {colour.share:.2f}, not {query.colour}"
            rejected.append(det)
        else:
            passed.append(det)
    return passed, rejected


def depth_state(depth_m: np.ndarray, k: Intrinsics, cfg: Config, rng: np.random.Generator) -> dict:
    """{floor, sanity, free} of one depth frame (see the module doc)."""
    pts, _, _ = points(depth_m, k, cfg.stride_px)
    floor = fit_floor(pts, tol_m=cfg.floor_tol_m, iterations=cfg.floor_iterations,
                      max_tilt_deg=cfg.floor_max_tilt_deg, min_inlier_share=cfg.floor_min_inlier_share, rng=rng,
                      max_points=cfg.floor_max_points, expected_height_m=cfg.floor_expected_height_m,
                      height_tol_m=cfg.floor_height_tol_m)
    if floor is None:
        return {"floor": {"ok": False, "why": f"no plane within {cfg.floor_max_tilt_deg:g} deg of level below the "
                                              f"camera holds {cfg.floor_min_inlier_share:g} of the points below it ({len(pts)} points)"
                                              + ("" if cfg.floor_expected_height_m is None else
                                                 f" within {cfg.floor_height_tol_m:g} m of the camera's height "
                                                 f"{cfg.floor_expected_height_m:g} m")},
                "sanity": None, "free": None}
    sanity = floor_depth_check(depth_m, k, floor, rows_frac=cfg.sanity_rows_frac, rel_tol=cfg.sanity_rel_tol,
                               stride=cfg.stride_px, min_row_valid=cfg.sanity_min_row_valid)
    free = free_space(pts, floor, hfov_deg=k.hfov_deg, sector_deg=cfg.sector_deg, floor_clear_m=cfg.floor_clear_m,
                      head_clear_m=cfg.head_clear_m, floor_tol_m=cfg.floor_tol_m, width_m=cfg.width_m)
    return {"floor": {"ok": True, "normal": list(floor.normal), "camera_height_m": floor.camera_height_m,
                      "tilt_deg": floor.tilt_deg, "inlier_share": floor.inlier_share, "points": len(pts)},
            "sanity": sanity, "free": free.as_dict()}
