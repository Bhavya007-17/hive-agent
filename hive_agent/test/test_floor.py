"""The floor homography of a fixed camera (A11): image pixel of a floor contact point -> arena x, y in metres.

Every refusal is shown first: too few marks, a degenerate (collinear or repeated) set, a mark on the far side of
the horizon. Then a fit on exact marks reprojects to zero, a wrong coordinate raises the RMS, and the sigma of a
point grows with the local metres per pixel and the fit's RMS."""
import math

import numpy as np
import pytest

from hive_agent.skills import floor

# a pinhole 0.12 m above the floor at (1.9, 2.5) looking +x, tilted 12 degrees down, f 466 px, 640x480 (the
# emulated camera_01's geometry): its true image -> floor map is a homography
F, CX, CY, HGT, PITCH, CAM = 466.0, 319.5, 239.5, 0.12, math.radians(12.0), (1.9, 2.5)
MARKS = [(2.6, 2.75), (2.9, 2.3), (3.2, 2.85), (3.5, 2.05), (3.7, 2.6), (3.1, 2.0), (3.8, 2.25)]


def project(x, y):
    """The pixel of floor point (x, y) through the test pinhole."""
    fwd, left = x - CAM[0], y - CAM[1]
    # camera axes: x right (= -left), y down, z along the tilted optical axis
    zc = fwd * math.cos(PITCH) + HGT * math.sin(PITCH)
    yc = -fwd * math.sin(PITCH) + HGT * math.cos(PITCH)
    return CX + F * (-left) / zc, CY + F * yc / zc


def pixels(points=MARKS):
    return [project(x, y) for x, y in points]


# ------------------------------------------------------------------ refusals


@pytest.mark.parametrize("px, xy, expect", [
    (pixels(MARKS[:3]), MARKS[:3], "at least 4"),
    (pixels(MARKS[:4]), MARKS[:3], "pairs"),
    ([(10.0 * k, 200.0) for k in range(5)], [(2.5 + 0.1 * k, 2.0) for k in range(5)], "collinear"),
    (pixels(MARKS[:4]) + [pixels(MARKS[:1])[0]], MARKS[:4] + [MARKS[0]], "twice"),
    ([(1.0, 2.0, 3.0)] * 5, MARKS[:5], "pairs"),
    (pixels(MARKS[:5]), [(float("nan"), 2.0)] + MARKS[1:5], "finite"),
])
def test_a_bad_mark_set_is_refused(px, xy, expect):
    with pytest.raises(floor.FloorError, match=expect):
        floor.fit(px, xy)


def test_a_mark_set_straddling_the_horizon_is_refused():
    # a convex image quadrilateral paired with a non-convex floor one: a homography through the four puts some
    # marks on the far side of its horizon (orient(Hp_i, Hp_j, Hp_k) = det H orient(p_i, p_j, p_k) / w_i w_j w_k)
    px = [(100.0, 300.0), (400.0, 300.0), (400.0, 400.0), (100.0, 400.0)]
    xy = [(3.0, 2.0), (3.5, 2.0), (3.1, 2.1), (3.0, 2.5)]
    with pytest.raises(floor.FloorError, match="horizon"):
        floor.fit(px, xy)


# ------------------------------------------------------------------ the fit


def test_exact_marks_reproject_to_zero_and_map_both_ways():
    fit = floor.fit(pixels(), MARKS)
    assert fit.rms_px < 1e-6 and max(fit.residuals_px) < 1e-6
    for x, y in [(3.4, 2.4), (3.0, 2.7), (3.75, 2.1)]:
        u, v = project(x, y)
        got = floor.to_floor(fit.h, (u, v))
        assert got == pytest.approx((x, y), abs=1e-6)
        assert floor.to_image(fit.h, (x, y)) == pytest.approx((u, v), abs=1e-4)


def test_a_pixel_above_the_horizon_has_no_floor_point():
    fit = floor.fit(pixels(), MARKS)
    horizon_v = CY - F * math.tan(PITCH)
    assert floor.to_floor(fit.h, (320.0, horizon_v - 5.0)) is None
    assert floor.to_floor(fit.h, (320.0, horizon_v + 5.0)) is not None
    assert floor.to_image(fit.h, (CAM[0] - 1.0, CAM[1])) is None  # behind the camera


def test_a_wrong_coordinate_raises_the_rms():
    px = [(u + 0.4 * math.sin(k), v + 0.4 * math.cos(k)) for k, (u, v) in enumerate(pixels())]
    good = floor.fit(px, MARKS)
    wrong = list(MARKS)
    wrong[2] = (wrong[2][0], wrong[2][1] + 0.3)
    bad = floor.fit(px, wrong)
    assert good.rms_px < 1.0 < 5.0 < bad.rms_px


def test_residuals_are_pixel_distances_of_the_typed_points():
    px = pixels()
    shifted = [(u, v + (2.0 if k == 0 else 0.0)) for k, (u, v) in enumerate(px)]
    fit = floor.fit(shifted, MARKS)
    assert fit.rms_px == pytest.approx(math.sqrt(sum(r * r for r in fit.residuals_px) / len(px)))
    assert len(fit.residuals_px) == len(MARKS)


def test_sigma_grows_with_range_and_with_the_rms():
    fit = floor.fit(pixels(), MARKS)
    near, far = project(2.6, 2.5), project(3.8, 2.5)
    s_near, s_far = floor.sigma_m(fit.h, near, 0.0), floor.sigma_m(fit.h, far, 0.0)
    assert 0 < s_near < s_far
    # one pixel down the image at range d moves the floor point about d^2 / (f h) metres
    d = 3.8 - CAM[0]
    assert s_far == pytest.approx(d * d / (F * HGT), rel=0.25)
    assert floor.sigma_m(fit.h, far, 2.0) == pytest.approx(s_far * math.sqrt(5.0))
    assert floor.sigma_m(fit.h, (320.0, 10.0), 0.0) is None  # sky


def test_h_round_trips_through_a_list():
    fit = floor.fit(pixels(), MARKS)
    rows = floor.as_rows(fit.h)
    assert len(rows) == 3 and all(len(r) == 3 for r in rows)
    assert floor.to_floor(rows, project(3.4, 2.4)) == pytest.approx((3.4, 2.4), abs=1e-6)
    assert floor.reprojection(rows, pixels(), MARKS)[0] < 1e-6
