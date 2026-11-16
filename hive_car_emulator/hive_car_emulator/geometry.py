"""Planar geometry for the emulated world (pure functions, stdlib only).

Units are metres and radians in the arena frame (x east, y north, yaw counter-clockwise from +x).
A polygon is a tuple of (x, y) vertices of a convex polygon, counter-clockwise.

Contact policy: touching counts as overlapping. A shared edge or vertex is reported as an overlap,
and "inside a rectangle" means strictly inside. Coordinates of rotated shapes carry floating-point
rounding (about 1e-15 m at arena scale), so two shapes that touch in exact arithmetic may come out
either way; callers keep real gaps well above that (world.py leaves pushed blocks 1e-9 m clear).
"""
from __future__ import annotations

import math
from typing import Iterable, Optional, Tuple

from hive_car_emulator.scene import Point, Pose2D

Polygon = Tuple[Point, ...]


def wrap_angle(angle: float) -> float:
    """`angle` wrapped to (-pi, pi]."""
    wrapped = math.remainder(angle, math.tau)  # exact, in [-pi, pi]
    return math.pi if wrapped <= -math.pi else wrapped


def compose(parent: Pose2D, child: Pose2D) -> Pose2D:
    """The arena pose of `child`, which is given in the frame of `parent`."""
    c, s = math.cos(parent.yaw), math.sin(parent.yaw)
    return Pose2D(
        parent.x + c * child.x - s * child.y,
        parent.y + s * child.x + c * child.y,
        wrap_angle(parent.yaw + child.yaw),
    )


def relative(parent: Pose2D, child: Pose2D) -> Pose2D:
    """The pose of `child` (arena frame) in the frame of `parent`; the inverse of compose."""
    c, s = math.cos(parent.yaw), math.sin(parent.yaw)
    dx, dy = child.x - parent.x, child.y - parent.y
    return Pose2D(c * dx + s * dy, -s * dx + c * dy, wrap_angle(child.yaw - parent.yaw))


def transform_points(pose: Pose2D, points: Iterable[Point]) -> Polygon:
    """`points` given in the frame of `pose`, expressed in the arena frame."""
    c, s = math.cos(pose.yaw), math.sin(pose.yaw)
    return tuple((pose.x + c * x - s * y, pose.y + s * x + c * y) for x, y in points)


def rect_polygon(center: Pose2D, length: float, width: float) -> Polygon:
    """Oriented rectangle -> counter-clockwise polygon; `length` along the heading of `center`, `width` across."""
    if not (length > 0 and width > 0):
        raise ValueError(f"a rectangle needs length > 0 and width > 0, got {length!r} x {width!r}")
    hl, hw = length / 2, width / 2
    return transform_points(center, ((hl, -hw), (hl, hw), (-hl, hw), (-hl, -hw)))


def _edges(polygon: Polygon):
    return zip(polygon, polygon[1:] + polygon[:1])


def _axes(polygon: Polygon):
    """Edge normals (not normalised): the separating-axis candidates of a convex polygon."""
    return [(b[1] - a[1], a[0] - b[0]) for a, b in _edges(polygon)]


def _project(polygon: Polygon, axis: Point) -> Tuple[float, float]:
    dots = [x * axis[0] + y * axis[1] for x, y in polygon]
    return min(dots), max(dots)


def _bbox(polygon: Polygon) -> Tuple[float, float, float, float]:
    xs, ys = [p[0] for p in polygon], [p[1] for p in polygon]
    return min(xs), min(ys), max(xs), max(ys)


def polygons_overlap(a: Polygon, b: Polygon) -> bool:
    """Whether two convex polygons overlap (separating axis theorem); touching counts as overlapping."""
    ax0, ay0, ax1, ay1 = _bbox(a)
    bx0, by0, bx1, by1 = _bbox(b)
    if ax1 < bx0 or bx1 < ax0 or ay1 < by0 or by1 < ay0:
        return False
    for axis in _axes(a) + _axes(b):
        a_min, a_max = _project(a, axis)
        b_min, b_max = _project(b, axis)
        if a_max < b_min or b_max < a_min:
            return False
    return True


def point_in_convex_polygon(point: Point, polygon: Polygon) -> bool:
    """Whether `point` is inside a convex polygon of either orientation; the boundary counts as inside."""
    px, py = point
    sides = set()
    for (ax, ay), (bx, by) in _edges(polygon):
        cross = (bx - ax) * (py - ay) - (by - ay) * (px - ax)
        if cross != 0:
            sides.add(cross > 0)
    return len(sides) < 2


def _segment_distance_sq(point: Point, a: Point, b: Point) -> float:
    dx, dy = b[0] - a[0], b[1] - a[1]
    length_sq = dx * dx + dy * dy
    t = 0.0 if length_sq == 0 else ((point[0] - a[0]) * dx + (point[1] - a[1]) * dy) / length_sq
    t = min(1.0, max(0.0, t))
    cx, cy = a[0] + t * dx - point[0], a[1] + t * dy - point[1]
    return cx * cx + cy * cy


def polygon_circle_overlap(polygon: Polygon, center: Point, radius: float) -> bool:
    """Whether a convex polygon and a disc overlap; touching (distance == radius) counts as overlapping."""
    x0, y0, x1, y1 = _bbox(polygon)
    cx, cy = center
    if cx + radius < x0 or x1 < cx - radius or cy + radius < y0 or y1 < cy - radius:
        return False
    if point_in_convex_polygon(center, polygon):
        return True
    return min(_segment_distance_sq(center, a, b) for a, b in _edges(polygon)) <= radius * radius


def circles_overlap(center_a: Point, radius_a: float, center_b: Point, radius_b: float) -> bool:
    """Whether two discs overlap; touching counts as overlapping."""
    dx, dy = center_a[0] - center_b[0], center_a[1] - center_b[1]
    return dx * dx + dy * dy <= (radius_a + radius_b) ** 2


def polygon_inside_rect(polygon: Polygon, x_min: float, y_min: float, x_max: float, y_max: float) -> bool:
    """Whether a polygon lies strictly inside an axis-aligned rectangle (touching its edge is outside)."""
    return all(x_min < x < x_max and y_min < y < y_max for x, y in polygon)


def circle_inside_rect(center: Point, radius: float, x_min: float, y_min: float, x_max: float, y_max: float) -> bool:
    """Whether a disc lies strictly inside an axis-aligned rectangle (touching its edge is outside)."""
    cx, cy = center
    return x_min < cx - radius and cx + radius < x_max and y_min < cy - radius and cy + radius < y_max


def separation_vector(moving: Polygon, fixed: Polygon, margin: float) -> Optional[Point]:
    """The shortest translation of `moving` that leaves it `margin` clear of `fixed`; None when they do not overlap.

    The candidates are the edge normals of both polygons (the minimum translation vector of the
    separating axis theorem). With margin > 0 the moved polygon no longer overlaps; margin 0 leaves it
    touching, which still counts as overlapping.
    """
    best = None
    for nx, ny in _axes(moving) + _axes(fixed):
        norm = math.hypot(nx, ny)
        axis = (nx / norm, ny / norm)
        a_min, a_max = _project(moving, axis)
        b_min, b_max = _project(fixed, axis)
        if a_max < b_min or b_max < a_min:
            return None
        for push, sign in ((b_max - a_min + margin, 1.0), (a_max - b_min + margin, -1.0)):
            if best is None or push < best[0]:
                best = (push, sign * axis[0], sign * axis[1])
    push, ux, uy = best
    return (push * ux, push * uy)
