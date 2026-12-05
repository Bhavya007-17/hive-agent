"""Scan change (phase B5, FIRST CHECK): what is new in a standing observer's scans against a background window.
Pure numpy, no ROS.

    background(scans, range_min, range_max)     per beam the nearest typical return of the window (its 5th
                                                percentile; inf: the beam never returned), the per-beam spread
                                                and the window's range noise (median over beams of 1.4826 x MAD)
    foreground(bg, ranges, tol_m, ...)          the beams whose return is nearer than the background's nearest
                                                typical return of the beam and its two neighbours by tol_m; a
                                                return farther than the background (something left) is not new
    scan_objects(bg, ranges, ...)               the new returns of one scan as clusters (track_core.clusters):
                                                points, centroid, range, bearing, diameter, laser frame
    objects(per_scan, join_m)                   clusters of consecutive scans joined into objects by centroid
                                                distance: per object the points it showed in EVERY scan of the
                                                window (0 where it was not seen), its presence, range, bearing

The observer must stand still: everything is in its laser frame. Every function returns new values.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .track_core import ClusterParams, clusters, diameter

MAD_TO_SIGMA = 1.4826


@dataclass(frozen=True)
class Background:
    near: np.ndarray        # (beams,) the 5th percentile of the beam's valid ranges, min over the beam +- 1; inf: none
    median: np.ndarray      # (beams,) the median valid range of the beam; inf: none
    valid_share: np.ndarray  # (beams,) share of the window's scans with a valid return on the beam
    noise_m: float          # median over beams with >= 3 returns of 1.4826 x the beam's MAD
    scans: int
    wrap: bool              # the beams close a full turn (the first and last beam are neighbours)


def _valid(ranges, range_min, range_max):
    r = np.asarray(ranges, dtype=float)
    return r, np.isfinite(r) & (r >= range_min) & (r <= range_max)


def background(scans, range_min, range_max, wrap=True):
    """The background of a window of scans (each a ranges array of the same length) of a standing observer."""
    if not scans:
        raise ValueError("background needs at least one scan")
    lengths = {len(s) for s in scans}
    if len(lengths) != 1:
        raise ValueError(f"background needs scans of one length, got {sorted(lengths)}")
    stack = np.array([np.asarray(s, dtype=float) for s in scans])
    valid = np.isfinite(stack) & (stack >= range_min) & (stack <= range_max)
    masked = np.where(valid, stack, np.nan)
    count = valid.sum(axis=0)
    seen = count > 0
    q05 = np.full(stack.shape[1], np.inf)
    med = np.full(stack.shape[1], np.inf)
    if seen.any():
        q05[seen] = np.nanpercentile(masked[:, seen], 5, axis=0)
        med[seen] = np.nanmedian(masked[:, seen], axis=0)
    near = q05.copy()
    for shift in (-1, 1):
        rolled = np.roll(q05, shift)
        if not wrap:
            if shift == 1:
                rolled[0] = np.inf
            else:
                rolled[-1] = np.inf
        near = np.minimum(near, rolled)
    multi = count >= 3
    if multi.any():
        mad = np.nanmedian(np.abs(masked[:, multi] - med[multi]), axis=0)
        noise = float(np.median(mad) * MAD_TO_SIGMA)
    else:
        noise = 0.0
    return Background(near, med, count / len(scans), noise, len(scans), bool(wrap))


def tolerance(bg, tol_m, noise_factor):
    """The foreground margin: tol_m or noise_factor x the background's measured noise, the larger."""
    return max(float(tol_m), float(noise_factor) * bg.noise_m)


def foreground(bg, ranges, tol_m, range_min, range_max):
    """Mask of the beams of one scan with a valid return nearer than bg.near by more than tol_m."""
    r, valid = _valid(ranges, range_min, range_max)
    if len(r) != len(bg.near):
        raise ValueError(f"scan has {len(r)} beams, the background {len(bg.near)}")
    with np.errstate(invalid="ignore"):
        return valid & (r < bg.near - tol_m)


@dataclass(frozen=True)
class ScanObject:
    points: int
    centroid: tuple   # (x, y) laser frame
    range_m: float    # of the centroid
    bearing_deg: float
    diameter_m: float
    beams: tuple      # the beam indices


def scan_objects(bg, ranges, angle_min, angle_increment, range_min, range_max, tol_m, min_points=1):
    """The new returns of one scan as clusters in the laser frame (link distance as track_core.clusters with the
    background's noise)."""
    fg = foreground(bg, ranges, tol_m, range_min, range_max)
    idx = np.nonzero(fg)[0]
    if len(idx) == 0:
        return []
    r = np.asarray(ranges, dtype=float)[idx]
    theta = angle_min + idx * angle_increment
    xy = np.stack([r * np.cos(theta), r * np.sin(theta)], axis=1)
    params = ClusterParams(min_points=min_points, noise_sigma_m=max(bg.noise_m, 1e-3))
    out = []
    for group in clusters(xy, r, abs(angle_increment), params):
        if len(group) < min_points:
            continue
        pts = xy[group]
        c = pts.mean(axis=0)
        out.append(ScanObject(int(len(group)), (float(c[0]), float(c[1])), float(np.hypot(*c)),
                              float(np.degrees(np.arctan2(c[1], c[0]))), diameter(pts),
                              tuple(int(i) for i in idx[group])))
    return out


@dataclass(frozen=True)
class SeenObject:
    centroid: tuple          # median (x, y) of its clusters
    range_m: float
    bearing_deg: float
    per_scan: tuple          # points in each scan of the window (0 where not seen)
    presence: float          # share of the window's scans it was seen in
    diameter_m: float        # median cluster diameter

    @property
    def stats(self):
        pts = np.array(self.per_scan)
        seen = pts[pts > 0]
        return {"median": float(np.median(pts)), "min": int(pts.min()), "max": int(pts.max()),
                "median_when_seen": float(np.median(seen)) if len(seen) else 0.0,
                "scans": int(len(pts)), "scans_seen": int(len(seen)),
                "scans_ge2": int(np.sum(pts >= 2))}


def objects(per_scan, join_m):
    """per_scan: one list of ScanObject per scan. Each cluster joins the object whose running centroid (the
    median of its clusters so far) is nearest within join_m, else starts a new object. Objects sorted by presence,
    then points."""
    tracks = []   # dicts: xs, ys, scans {scan index: points}, diameters
    for i, found in enumerate(per_scan):
        taken = set()
        for ob in sorted(found, key=lambda o: -o.points):
            best, best_d = None, join_m
            for k, t in enumerate(tracks):
                if k in taken:
                    continue
                d = float(np.hypot(ob.centroid[0] - np.median(t["xs"]), ob.centroid[1] - np.median(t["ys"])))
                if d <= best_d:
                    best, best_d = k, d
            if best is None:
                tracks.append({"xs": [], "ys": [], "scans": {}, "diameters": []})
                best = len(tracks) - 1
            t = tracks[best]
            t["xs"].append(ob.centroid[0])
            t["ys"].append(ob.centroid[1])
            t["scans"][i] = t["scans"].get(i, 0) + ob.points
            t["diameters"].append(ob.diameter_m)
            taken.add(best)
    n = len(per_scan)
    out = []
    for t in tracks:
        cx, cy = float(np.median(t["xs"])), float(np.median(t["ys"]))
        per = tuple(int(t["scans"].get(i, 0)) for i in range(n))
        out.append(SeenObject((cx, cy), float(np.hypot(cx, cy)), float(np.degrees(np.arctan2(cy, cx))), per,
                              len(t["scans"]) / n if n else 0.0, float(np.median(t["diameters"]))))
    return sorted(out, key=lambda o: (-o.presence, -sum(o.per_scan)))
