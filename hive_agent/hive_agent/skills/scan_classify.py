"""scan_route's classifier: pure, no ROS, no car. A scan is a sensor_msgs/msg/LaserScan as AgenticROS returns it
(a JSON mapping; a missing return is null).

A route is taught (hive_agent.teach.model.RouteTeach) as the beams of a bearing range in the scan's own frame, a
distance range and the empty-route baseline of each beam. A return counts against the route when it lies inside
the distance range and is closer than its beam's baseline by more than margin_m (a beam whose baseline had no
return: any return inside the range counts). A scan votes blocked when at least min_points returns count; the
route is blocked when at least blocked_votes of the `scans` scans vote blocked, else clear.

Unknown, never clear: fewer scans than asked, a message that is not a scan of the taught geometry, two scans with
the same stamp (the same message again: stale data), or a scan that has fewer than half of the baseline's returns
in the region (the sensor sees nothing there)."""
import math
import statistics
from dataclasses import dataclass

ANGLE_TOL_RAD = 1e-4
BEARING_TOL_DEG = 1e-6


class ScanDataError(ValueError):
    """A message that is not a usable scan of the taught geometry."""


@dataclass(frozen=True)
class Verdict:
    status: str  # clear | blocked | unknown
    votes: int = 0
    counts: tuple = ()
    reason: str = ""


def _deg(angle_rad):
    deg = math.degrees(angle_rad)
    return (deg + 180.0) % 360.0 - 180.0


def _in_bearing(deg, lo, hi):
    if lo <= hi:
        return lo - BEARING_TOL_DEG <= deg <= hi + BEARING_TOL_DEG
    return deg >= lo - BEARING_TOL_DEG or deg <= hi + BEARING_TOL_DEG


def region_beams(geometry, bearing_deg):
    """Indices of the beams whose bearing lies in bearing_deg = (from, to), counter-clockwise from `from` to `to`
    (wrapping through +-180 when from > to)."""
    lo, hi = bearing_deg
    return tuple(i for i in range(geometry.beams)
                 if _in_bearing(_deg(geometry.angle_min_rad + i * geometry.angle_increment_rad), lo, hi))


def _number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def scan_values(message, geometry):
    """The ranges of one scan, None for no return (null, inf, nan, below range_min, not a number).
    ScanDataError when the message is not a scan of this geometry."""
    if not isinstance(message, dict):
        raise ScanDataError(f"not a scan message ({type(message).__name__})")
    ranges = message.get("ranges")
    if not isinstance(ranges, list):
        raise ScanDataError("the message has no ranges list")
    if len(ranges) != geometry.beams:
        raise ScanDataError(f"{len(ranges)} beams, the taught scan has {geometry.beams}")
    for key, taught in (("angle_min", geometry.angle_min_rad), ("angle_increment", geometry.angle_increment_rad)):
        value = message.get(key)
        if not _number(value) or abs(value - taught) > ANGLE_TOL_RAD:
            raise ScanDataError(f"scan geometry differs from the taught one: {key} {value!r} != {taught!r}")
    range_min = message.get("range_min") if _number(message.get("range_min")) else 0.0
    return [float(r) if _number(r) and math.isfinite(r) and r >= range_min else None for r in ranges]


def baseline_of(values_per_scan, beams):
    """Per beam the median of the finite ranges, None when no scan had a return there. A11: the driver's angle
    binning left wall beams empty in 8 of 15 scans, and a None beam counts every later return in the band; returns
    that disagree are teach's to refuse (its stability check)."""
    out = []
    for i in beams:
        finite = [values[i] for values in values_per_scan if values[i] is not None]
        out.append(statistics.median(finite) if finite else None)
    return tuple(out)


def closer_count(values, route, margin_m):
    lo, hi = route.distance_m
    count = 0
    for i, base in zip(route.beams, route.baseline_m):
        r = values[i]
        if r is None or not lo <= r <= hi:
            continue
        if base is None or r < base - margin_m:
            count += 1
    return count


def _stamp(message):
    stamp = (message.get("header") or {}).get("stamp") or {}
    sec, nsec = stamp.get("sec"), stamp.get("nanosec")
    return (sec, nsec) if _number(sec) and _number(nsec) else None


def classify(messages, route, params):
    """The Verdict of the route from scan messages (route: RouteTeach, params: ScanRouteParams)."""
    messages = list(messages)
    if len(messages) < params.scans:
        return Verdict("unknown", reason=f"only {len(messages)} of {params.scans} scans")
    messages = messages[:params.scans]
    values = []
    for k, message in enumerate(messages):
        try:
            values.append(scan_values(message, route.scan))
        except ScanDataError as exc:
            return Verdict("unknown", reason=f"scan {k + 1}: {exc}")
    stamps = [_stamp(m) for m in messages]
    if any(s is None for s in stamps):
        return Verdict("unknown", reason="a scan has no header stamp")
    if any(b <= a for a, b in zip(stamps, stamps[1:])):
        return Verdict("unknown", reason=f"stale data: scan stamps do not increase ({stamps})")
    base_valid = sum(1 for b in route.baseline_m if b is not None)
    need = math.ceil(base_valid / 2)
    for k, vals in enumerate(values):
        seen = sum(1 for i in route.beams if vals[i] is not None)
        if seen < need:
            return Verdict("unknown", reason=f"scan {k + 1}: only {seen} of {base_valid} baseline returns in the "
                                             f"region (no data there)")
    counts = tuple(closer_count(vals, route, params.margin_m) for vals in values)
    votes = sum(1 for c in counts if c >= params.min_points)
    status = "blocked" if votes >= params.blocked_votes else "clear"
    return Verdict(status, votes, counts, f"{votes} of {len(counts)} scans hold >= {params.min_points} closer returns")
