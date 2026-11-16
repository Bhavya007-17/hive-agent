"""Tests for hive_car_emulator/geometry.py: hand-checked cases first, then randomized properties.

Contact policy under test: touching counts as overlapping. Exact contacts use coordinates that are
exact in binary floating point; near misses sit GAP = 1e-9 m from contact, far above the ~1e-15 m
rounding of coordinates of a few metres.
"""
import math
import random

import pytest

from hive_car_emulator.geometry import (
    circle_inside_rect,
    circles_overlap,
    compose,
    point_in_convex_polygon,
    polygon_circle_overlap,
    polygon_inside_rect,
    polygons_overlap,
    rect_polygon,
    relative,
    separation_vector,
    transform_points,
    wrap_angle,
)
from hive_car_emulator.scene import Pose2D

GAP = 1e-9


def signed_area(polygon):
    n = len(polygon)
    return 0.5 * sum(
        polygon[i][0] * polygon[(i + 1) % n][1] - polygon[(i + 1) % n][0] * polygon[i][1] for i in range(n)
    )


def square(x0, y0, side):
    """Axis-aligned square with its lower-left corner at (x0, y0), counter-clockwise."""
    return ((x0, y0), (x0 + side, y0), (x0 + side, y0 + side), (x0, y0 + side))


def translated(polygon, dx, dy):
    return tuple((x + dx, y + dy) for x, y in polygon)


def same_angle(a, b, tol=1e-12):
    return abs(math.cos(a) - math.cos(b)) < tol and abs(math.sin(a) - math.sin(b)) < tol


def assert_pose(pose, x, y, yaw, tol=1e-12):
    assert pose.x == pytest.approx(x, abs=tol)
    assert pose.y == pytest.approx(y, abs=tol)
    assert same_angle(pose.yaw, yaw, tol)


# ------------------------------------------------------------------------------------- angles and poses


@pytest.mark.parametrize(
    "angle, expected",
    [
        (0.0, 0.0),
        (1.0, 1.0),
        (-1.0, -1.0),
        (math.pi, math.pi),
        (-math.pi, math.pi),  # the interval is (-pi, pi]: -pi maps to +pi
        (2 * math.pi, 0.0),
        (1.5 * math.pi, -0.5 * math.pi),
        (-1.5 * math.pi, 0.5 * math.pi),
        (7.0, 7.0 - 2 * math.pi),
        (-7.0, -7.0 + 2 * math.pi),
        (100.0, 100.0 - 32 * math.pi),  # 16 turns
    ],
)
def test_wrap_angle_table(angle, expected):
    assert wrap_angle(angle) == pytest.approx(expected, abs=1e-12)


def test_wrap_angle_range_and_equivalence_property():
    rng = random.Random(7)
    for _ in range(2000):
        angle = rng.uniform(-100.0, 100.0)
        wrapped = wrap_angle(angle)
        assert -math.pi < wrapped <= math.pi
        assert same_angle(wrapped, angle)


def test_compose_hand_cases():
    parent = Pose2D(1.0, 2.0, math.pi / 2)
    assert_pose(compose(parent, Pose2D(1.0, 0.0, 0.0)), 1.0, 3.0, math.pi / 2)
    assert_pose(compose(parent, Pose2D(0.0, 1.0, math.pi / 2)), 0.0, 2.0, math.pi)
    assert compose(parent, Pose2D(0.0, 0.0, math.pi)).yaw == pytest.approx(-math.pi / 2)  # wrapped


def test_relative_hand_case_and_round_trip_property():
    assert_pose(relative(Pose2D(1.0, 2.0, math.pi / 2), Pose2D(1.0, 3.0, math.pi / 2)), 1.0, 0.0, 0.0)
    rng = random.Random(11)
    for _ in range(500):
        parent = Pose2D(rng.uniform(-5, 5), rng.uniform(-5, 5), rng.uniform(-math.pi, math.pi))
        child = Pose2D(rng.uniform(-5, 5), rng.uniform(-5, 5), rng.uniform(-math.pi, math.pi))
        back = compose(parent, relative(parent, child))
        assert_pose(back, child.x, child.y, child.yaw, tol=1e-9)


def test_transform_points_hand_case():
    points = transform_points(Pose2D(1.0, 1.0, math.pi / 2), [(1.0, 0.0), (0.0, 1.0)])
    assert points[0] == pytest.approx((1.0, 2.0))
    assert points[1] == pytest.approx((0.0, 1.0))
    assert isinstance(points, tuple)


# --------------------------------------------------------------------------------------- rectangles


def test_rect_polygon_axis_aligned_exact_and_counter_clockwise():
    polygon = rect_polygon(Pose2D(1.0, 2.0, 0.0), 2.0, 1.0)
    assert polygon == ((2.0, 1.5), (2.0, 2.5), (0.0, 2.5), (0.0, 1.5))
    assert signed_area(polygon) == pytest.approx(2.0)


def test_rect_polygon_quarter_turn_puts_length_along_y():
    polygon = rect_polygon(Pose2D(0.0, 0.0, math.pi / 2), 2.0, 1.0)
    xs, ys = [p[0] for p in polygon], [p[1] for p in polygon]
    assert max(xs) == pytest.approx(0.5) and min(xs) == pytest.approx(-0.5)
    assert max(ys) == pytest.approx(1.0) and min(ys) == pytest.approx(-1.0)
    assert signed_area(polygon) > 0


def test_rect_polygon_properties_random():
    rng = random.Random(3)
    for _ in range(500):
        center = Pose2D(rng.uniform(-4, 4), rng.uniform(-4, 4), rng.uniform(-10, 10))
        length, width = rng.uniform(0.01, 2.0), rng.uniform(0.01, 2.0)
        polygon = rect_polygon(center, length, width)
        assert signed_area(polygon) == pytest.approx(length * width, rel=1e-9)  # counter-clockwise
        half_diagonal = math.hypot(length / 2, width / 2)
        for x, y in polygon:
            assert math.hypot(x - center.x, y - center.y) == pytest.approx(half_diagonal, rel=1e-9)
        assert sum(p[0] for p in polygon) / 4 == pytest.approx(center.x, abs=1e-12)
        assert sum(p[1] for p in polygon) / 4 == pytest.approx(center.y, abs=1e-12)


@pytest.mark.parametrize("length, width", [(0.0, 1.0), (1.0, 0.0), (-1.0, 1.0), (math.nan, 1.0)])
def test_rect_polygon_refuses_degenerate_sizes(length, width):
    with pytest.raises(ValueError, match="length > 0 and width > 0"):
        rect_polygon(Pose2D(0.0, 0.0, 0.0), length, width)


# ------------------------------------------------------------------------------ polygon / polygon


def test_polygons_separated_by_gap_do_not_overlap():
    assert not polygons_overlap(square(0.0, 0.0, 1.0), square(1.0 + GAP, 0.0, 1.0))
    assert not polygons_overlap(square(0.0, 0.0, 1.0), square(0.0, 1.0 + GAP, 1.0))


def test_polygons_touching_edge_or_corner_count_as_overlapping():
    assert polygons_overlap(square(0.0, 0.0, 1.0), square(1.0, 0.0, 1.0))
    assert polygons_overlap(square(0.0, 0.0, 1.0), square(1.0, 1.0, 1.0))


def test_polygons_overlapping_by_gap_overlap():
    assert polygons_overlap(square(0.0, 0.0, 1.0), square(1.0 - GAP, 0.0, 1.0))


def test_polygon_containment_overlaps_both_ways():
    assert polygons_overlap(square(0.0, 0.0, 4.0), square(1.0, 1.0, 1.0))
    assert polygons_overlap(square(1.0, 1.0, 1.0), square(0.0, 0.0, 4.0))


def test_bounding_boxes_overlap_but_diagonal_axis_separates():
    diamond = rect_polygon(Pose2D(0.0, 0.0, math.pi / 4), math.sqrt(2.0), math.sqrt(2.0))  # |x| + |y| <= 1
    near_corner = rect_polygon(Pose2D(0.75, 0.75, 0.0), 0.4, 0.4)  # nearest corner (0.55, 0.55): x + y = 1.1
    assert not polygons_overlap(diamond, near_corner)
    closer = rect_polygon(Pose2D(0.65, 0.65, 0.0), 0.4, 0.4)  # nearest corner (0.45, 0.45): x + y = 0.9
    assert polygons_overlap(diamond, closer)


@pytest.mark.parametrize("theta", [0.3, 1.0, 2.5, -0.7])
def test_rotated_rectangles_near_miss_and_near_overlap(theta):
    a = rect_polygon(Pose2D(0.0, 0.0, theta), 1.0, 0.5)
    normal = (-math.sin(theta), math.cos(theta))  # a's local +y axis; its +y face is 0.25 from the centre

    def neighbour(gap):
        offset = 0.5 + gap  # b's -y face sits `gap` beyond a's +y face
        return rect_polygon(Pose2D(normal[0] * offset, normal[1] * offset, theta), 1.0, 0.5)

    assert not polygons_overlap(a, neighbour(GAP))
    assert polygons_overlap(a, neighbour(-GAP))


def _orient(p, q, r):
    return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])


def _segments_cross(p1, p2, q1, q2):
    return _orient(q1, q2, p1) * _orient(q1, q2, p2) < 0 and _orient(p1, p2, q1) * _orient(p1, p2, q2) < 0


def _strictly_inside(point, polygon):
    return all(_orient(a, b, point) > 0 for a, b in zip(polygon, polygon[1:] + polygon[:1]))


def reference_overlap(a, b):
    """Generic-position reference: a vertex strictly inside the other polygon, or two edges crossing."""
    if any(_strictly_inside(p, b) for p in a) or any(_strictly_inside(p, a) for p in b):
        return True
    edges_a, edges_b = list(zip(a, a[1:] + a[:1])), list(zip(b, b[1:] + b[:1]))
    return any(_segments_cross(p1, p2, q1, q2) for p1, p2 in edges_a for q1, q2 in edges_b)


def random_rect(rng, spread=1.0):
    center = Pose2D(rng.uniform(-spread, spread), rng.uniform(-spread, spread), rng.uniform(-math.pi, math.pi))
    return rect_polygon(center, rng.uniform(0.05, 1.0), rng.uniform(0.05, 1.0))


def test_polygons_overlap_matches_reference_and_is_symmetric_random():
    rng = random.Random(1234)
    outcomes = {True: 0, False: 0}
    for _ in range(3000):
        a, b = random_rect(rng), random_rect(rng)
        expected = reference_overlap(a, b)
        assert polygons_overlap(a, b) == expected
        assert polygons_overlap(b, a) == expected
        outcomes[expected] += 1
    assert outcomes[True] > 300 and outcomes[False] > 300  # both branches really exercised


# ------------------------------------------------------------------------------- polygon / circle


def test_circle_centre_inside_polygon_overlaps():
    assert polygon_circle_overlap(square(0.0, 0.0, 1.0), (0.5, 0.5), 1e-6)


def test_circle_near_edge_touch_miss_overlap():
    unit = square(0.0, 0.0, 1.0)
    assert polygon_circle_overlap(unit, (1.5, 0.5), 0.5)  # touching
    assert not polygon_circle_overlap(unit, (1.5, 0.5), 0.5 - GAP)
    assert polygon_circle_overlap(unit, (1.5, 0.5), 0.5 + GAP)


def test_circle_near_corner_uses_the_vertex_distance():
    unit = square(0.0, 0.0, 1.0)
    # Distance from (1.3, 1.4) to the corner (1, 1) is 0.5, while the circle's box overlaps the square's.
    assert not polygon_circle_overlap(unit, (1.3, 1.4), 0.5 - GAP)
    assert polygon_circle_overlap(unit, (1.3, 1.4), 0.5 + GAP)


def test_circle_against_rotated_square_vertex_and_edge():
    diamond = rect_polygon(Pose2D(0.0, 0.0, math.pi / 4), 2.0, 2.0)  # vertices (+-sqrt2, 0), (0, +-sqrt2)
    vertex_gap = 2.0 - math.sqrt(2.0)
    assert not polygon_circle_overlap(diamond, (2.0, 0.0), vertex_gap - GAP)
    assert polygon_circle_overlap(diamond, (2.0, 0.0), vertex_gap + GAP)
    edge_gap = math.sqrt(2.0) - 1.0  # from (1, 1) to the edge x + y = sqrt2
    assert not polygon_circle_overlap(diamond, (1.0, 1.0), edge_gap - GAP)
    assert polygon_circle_overlap(diamond, (1.0, 1.0), edge_gap + GAP)


def test_circles_overlap_touch_and_miss():
    assert circles_overlap((0.0, 0.0), 1.0, (3.0, 0.0), 2.0)  # touching
    assert not circles_overlap((0.0, 0.0), 1.0, (3.0, 0.0), 2.0 - GAP)
    assert circles_overlap((0.0, 0.0), 1.0, (0.5, 0.0), 0.1)  # one inside the other


# ----------------------------------------------------------------------------- points and containment


def test_point_in_convex_polygon_inside_outside_edge_vertex():
    unit = square(0.0, 0.0, 1.0)
    assert point_in_convex_polygon((0.5, 0.5), unit)
    assert not point_in_convex_polygon((1.5, 0.5), unit)
    assert point_in_convex_polygon((1.0, 0.5), unit)  # on an edge
    assert point_in_convex_polygon((1.0, 1.0), unit)  # on a vertex
    assert not point_in_convex_polygon((1.0 + GAP, 0.5), unit)
    assert not point_in_convex_polygon((2.0, 0.0), unit)  # on the extension of an edge, outside


def test_point_in_convex_polygon_either_orientation():
    clockwise = tuple(reversed(square(0.0, 0.0, 1.0)))
    assert point_in_convex_polygon((0.5, 0.5), clockwise)
    assert not point_in_convex_polygon((1.5, 0.5), clockwise)


def test_polygon_inside_rect_is_strict():
    assert polygon_inside_rect(square(1.0, 1.0, 1.0), 0.0, 0.0, 4.0, 3.0)
    assert polygon_inside_rect(square(GAP, GAP, 1.0), 0.0, 0.0, 4.0, 3.0)
    assert not polygon_inside_rect(square(0.0, 1.0, 1.0), 0.0, 0.0, 4.0, 3.0)  # touching x_min
    assert not polygon_inside_rect(square(3.5, 1.0, 1.0), 0.0, 0.0, 4.0, 3.0)  # crossing x_max
    assert not polygon_inside_rect(square(1.0, 2.5, 1.0), 0.0, 0.0, 4.0, 3.0)  # crossing y_max


def test_circle_inside_rect_is_strict():
    assert circle_inside_rect((2.0, 1.5), 1.0, 0.0, 0.0, 4.0, 3.0)
    assert not circle_inside_rect((1.0, 1.5), 1.0, 0.0, 0.0, 4.0, 3.0)  # touching x_min
    assert circle_inside_rect((1.0, 1.5), 1.0 - GAP, 0.0, 0.0, 4.0, 3.0)
    assert not circle_inside_rect((2.0, 2.5), 1.0, 0.0, 0.0, 4.0, 3.0)  # crossing y_max


# ------------------------------------------------------------------------------ separation vector

MARGIN = 1e-9


def test_separation_vector_none_when_apart():
    assert separation_vector(square(2.0, 0.0, 1.0), square(0.0, 0.0, 1.0), MARGIN) is None


def test_separation_vector_pushes_along_the_shallow_axis():
    fixed = square(0.0, 0.0, 1.0)
    moving = square(0.9, 0.0, 1.0)  # overlaps by 0.1 along x
    vector = separation_vector(moving, fixed, MARGIN)
    assert vector == pytest.approx((0.1 + MARGIN, 0.0), abs=1e-12)
    assert not polygons_overlap(translated(moving, *vector), fixed)
    corner = square(0.8, 0.95, 1.0)  # 0.2 deep along x, 0.05 along y: y wins
    assert separation_vector(corner, fixed, MARGIN) == pytest.approx((0.0, 0.05 + MARGIN), abs=1e-12)


def test_separation_vector_moves_a_contained_polygon_out_the_near_side():
    fixed = square(0.0, 0.0, 4.0)
    moving = square(0.1, 1.0, 0.5)  # exits fastest through x = 0: 0.6
    vector = separation_vector(moving, fixed, MARGIN)
    assert vector == pytest.approx((-0.6 - MARGIN, 0.0), abs=1e-12)
    assert not polygons_overlap(translated(moving, *vector), fixed)


def test_separation_vector_touching_needs_only_the_margin():
    vector = separation_vector(square(1.0, 0.0, 1.0), square(0.0, 0.0, 1.0), MARGIN)
    assert math.hypot(*vector) == pytest.approx(MARGIN, abs=1e-15)


def _push_lengths_along_edges(moving, fixed):
    """Shortest push of `moving` out of `fixed` along each edge normal of `fixed` (a valid upper bound)."""
    lengths = []
    for a, b in zip(fixed, fixed[1:] + fixed[:1]):
        nx, ny = b[1] - a[1], a[0] - b[0]
        norm = math.hypot(nx, ny)
        m = [(x * nx + y * ny) / norm for x, y in moving]
        f = [(x * nx + y * ny) / norm for x, y in fixed]
        lengths.append(min(max(f) - min(m), max(m) - min(f)))
    return lengths


def test_separation_vector_separates_random_overlapping_rotated_pairs():
    rng = random.Random(99)
    checked = 0
    while checked < 500:
        moving, fixed = random_rect(rng, spread=0.4), random_rect(rng, spread=0.4)
        if not polygons_overlap(moving, fixed):
            continue
        vector = separation_vector(moving, fixed, MARGIN)
        assert not polygons_overlap(translated(moving, *vector), fixed)
        assert math.hypot(*vector) <= min(_push_lengths_along_edges(moving, fixed)) + MARGIN + 1e-12
        checked += 1
