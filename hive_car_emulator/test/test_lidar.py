"""Tests for hive_car_emulator/lidar.py: the emulated RPLIDAR scan (sllidar_node with angle_compensate on).

The driver being copied (sllidar_node.cpp:216-251, :372-392, the SDK's ascendScanData_): samples at clockwise
lidar angles a_j, each sample with a return written into bin int(a_j) in ascending angle order, message
index 359 - bin, ray direction theta = pi - a_j (counter-clockwise) in frame `laser`.

Most geometry tests use exact sampling: 3600 samples/s at 10 Hz with phase 0 put one sample at every whole
lidar degree (a_j = j), so message index k looks exactly along theta_k = (k - 179) degrees: index 179 ahead
(+x), 269 left (+y), 89 right (-y), 359 and 0 behind (-x). Scenes are built by hand. Refusals come first.
"""
import dataclasses
import math
import re
import time

import numpy as np
import pytest

from hive_car_emulator.lidar import LidarParams, simulate_scan
from hive_car_emulator.scene import Cylinder, Pose2D, Prism, Scene

# The lidar_01 facts of the sample config (COMMON contract 2) plus keys LidarParams must ignore.
SAMPLE_FACTS = {
    "lidar.topic": "/scan",
    "lidar.type": "sensor_msgs/msg/LaserScan",
    "lidar.frame_id": "laser",
    "lidar.beams": 360,
    "lidar.angle_min_rad": -math.pi,
    "lidar.angle_max_rad": math.pi,
    "lidar.range_min_m": 0.15,
    "lidar.range_max_m": 12.0,
    "lidar.rate_hz": 7.2,
    "lidar.sample_rate_hz": 2000.0,
    "lidar.min_detect_m": 0.15,
    "lidar.noise_sigma_m": 0.015,
    "lidar.dropout_prob": 0.01,
    "lidar.intensity_valid": 47.0,
    "lidar.invalid_is_inf": True,
    "lidar.mount_x_m": 0.0,
    "lidar.mount_y_m": 0.0,
    "lidar.mount_yaw_rad": math.pi,
    "drive.wheel_base_m": 0.2032,
}
REQUIRED_KEYS = (
    "lidar.beams",
    "lidar.angle_min_rad",
    "lidar.angle_max_rad",
    "lidar.range_min_m",
    "lidar.range_max_m",
    "lidar.rate_hz",
    "lidar.sample_rate_hz",
    "lidar.min_detect_m",
    "lidar.noise_sigma_m",
    "lidar.dropout_prob",
    "lidar.intensity_valid",
    "lidar.invalid_is_inf",
)
EXACT = {"rate_hz": 10.0, "sample_rate_hz": 3600.0, "noise_sigma_m": 0.0, "dropout_prob": 0.0}
FRONT, LEFT, RIGHT, BACK = 179, 269, 89, 359  # message indices under exact sampling
ORIGIN = Pose2D(0.0, 0.0, 0.0)
RGB = (150, 110, 70)


# ---------------------------------------------------------------- builders


def make_params(**changes):
    return dataclasses.replace(LidarParams.from_facts(SAMPLE_FACTS), **changes)


def exact_params(**changes):
    """One noiseless sample per whole lidar degree (with phase_deg=0.0), nothing dropped."""
    return make_params(**{**EXACT, **changes})


def make_scene(prisms=(), cylinders=()):
    return Scene(
        boundary=(-20.0, -20.0, 20.0, 20.0),
        prisms=tuple(prisms),
        cylinders=tuple(cylinders),
        floor_rgb=(120, 120, 118),
        background_rgb=(200, 205, 210),
    )


def scan(prisms=(), cylinders=(), pose=ORIGIN, params=None, seed=0, phase_deg=0.0):
    params = exact_params() if params is None else params
    return simulate_scan(make_scene(prisms, cylinders), pose, params, np.random.default_rng(seed), phase_deg)


def box(ident, x0, y0, x1, y1, kind="obstacle"):
    return Prism(kind, ident, ((x0, y0), (x1, y0), (x1, y1), (x0, y1)), 0.0, 0.3, RGB)


def post(ident, x, y, radius):
    return Cylinder("obstacle", ident, (x, y), radius, 0.0, 0.3, RGB)


def room(x0, y0, x1, y1, t=0.02):
    """Four walls just outside the rectangle, like the world's boundary walls."""
    return (
        box("wall_s", x0 - t, y0 - t, x1 + t, y0, "wall"),
        box("wall_n", x0 - t, y1, x1 + t, y1 + t, "wall"),
        box("wall_w", x0 - t, y0, x0, y1, "wall"),
        box("wall_e", x1, y0, x1 + t, y1, "wall"),
    )


def car(ident, x, y, height):
    corners = ((0.13, -0.11), (0.13, 0.11), (-0.13, 0.11), (-0.13, -0.11))
    return Prism("car", ident, tuple((x + cx, y + cy) for cx, cy in corners), 0.0, height, (60, 60, 65))


def reference_arena():
    """The COMMON contract 3 arena plus extra clutter: 19 prisms and 2 cylinders (18 + 2 seen by one car)."""
    prisms = room(0.0, 0.0, 4.0, 3.0) + (
        box("divider", 1.18, 2.1, 1.22, 3.0, "wall"),
        box("crate_1", 2.45, 1.95, 2.75, 2.15),
        box("crate_2", 3.0, 0.3, 3.3, 0.5),
        box("crate_3", 1.6, 0.9, 1.8, 1.2),
        box("crate_4", 0.2, 2.5, 0.5, 2.7),
        box("crate_5", 3.5, 1.4, 3.7, 1.7),
        box("crate_6", 0.9, 0.2, 1.1, 0.35),
        box("crate_7", 3.0, 2.6, 3.2, 2.8),
        box("red_block_1", 3.375, 2.375, 3.425, 2.425, "block"),
        box("green_block_1", 2.975, 1.175, 3.025, 1.225, "block"),
        box("blue_block_1", 3.575, 0.775, 3.625, 0.825, "block"),
        box("yellow_block_1", 1.975, 0.375, 2.025, 0.425, "block"),
        car("camera_01", 1.8, 2.5, 0.11),
        car("lidar_01", 0.55, 1.5, 0.14),
        car("gripper_01", 0.55, 0.55, 0.11),
    )
    return make_scene(prisms, (post("post_1", 2.4, 1.0, 0.06), post("post_2", 1.0, 0.9, 0.05)))


# ---------------------------------------------------------------- refusals (falsification first)


@pytest.mark.parametrize("key", REQUIRED_KEYS)
def test_from_facts_refuses_a_missing_key(key):
    values = {k: v for k, v in SAMPLE_FACTS.items() if k != key}
    with pytest.raises(ValueError, match=re.escape(key)):
        LidarParams.from_facts(values)


@pytest.mark.parametrize("key", REQUIRED_KEYS)
def test_from_facts_refuses_a_null_value(key):
    with pytest.raises(ValueError, match=re.escape(key)):
        LidarParams.from_facts({**SAMPLE_FACTS, key: None})


BAD_VALUES = [
    pytest.param("lidar.beams", 720, "360", id="beams_720"),
    pytest.param("lidar.beams", 359, "360", id="beams_359"),
    pytest.param("lidar.beams", 360.0, "lidar.beams", id="beams_float"),
    pytest.param("lidar.beams", True, "lidar.beams", id="beams_bool"),
    pytest.param("lidar.rate_hz", "7.2", "lidar.rate_hz", id="rate_string"),
    pytest.param("lidar.rate_hz", {"value": 7.2, "evidence": "emulated"}, "lidar.rate_hz", id="rate_whole_fact"),
    pytest.param("lidar.rate_hz", 0.0, "lidar.rate_hz", id="rate_zero"),
    pytest.param("lidar.rate_hz", -7.2, "lidar.rate_hz", id="rate_negative"),
    pytest.param("lidar.sample_rate_hz", -2000.0, "lidar.sample_rate_hz", id="sample_rate_negative"),
    pytest.param("lidar.sample_rate_hz", 1.0, "lidar.sample_rate_hz", id="sample_rate_rounds_to_0_samples"),
    pytest.param("lidar.noise_sigma_m", -0.01, "lidar.noise_sigma_m", id="noise_negative"),
    pytest.param("lidar.noise_sigma_m", float("nan"), "lidar.noise_sigma_m", id="noise_nan"),
    pytest.param("lidar.dropout_prob", 1.5, "lidar.dropout_prob", id="dropout_above_1"),
    pytest.param("lidar.dropout_prob", -0.1, "lidar.dropout_prob", id="dropout_negative"),
    pytest.param("lidar.min_detect_m", -0.1, "lidar.min_detect_m", id="min_detect_negative"),
    pytest.param("lidar.range_max_m", 0.1, "lidar.range_max_m", id="range_max_below_range_min"),
    pytest.param("lidar.range_max_m", float("inf"), "lidar.range_max_m", id="range_max_inf"),
    pytest.param("lidar.angle_max_rad", -math.pi, "lidar.angle_max_rad", id="angle_max_not_above_min"),
    pytest.param("lidar.intensity_valid", -1.0, "lidar.intensity_valid", id="intensity_negative"),
    pytest.param("lidar.invalid_is_inf", 1, "lidar.invalid_is_inf", id="invalid_is_inf_int"),
    pytest.param("lidar.invalid_is_inf", "true", "lidar.invalid_is_inf", id="invalid_is_inf_string"),
]


@pytest.mark.parametrize("key, value, expect", BAD_VALUES)
def test_from_facts_refuses_a_bad_value(key, value, expect):
    with pytest.raises(ValueError, match=re.escape(expect)):
        LidarParams.from_facts({**SAMPLE_FACTS, key: value})


def test_direct_construction_is_validated_too():
    with pytest.raises(ValueError, match="lidar.beams"):
        make_params(beams=720)


@pytest.mark.parametrize("phase", [float("nan"), float("inf")])
def test_simulate_scan_refuses_a_non_finite_phase(phase):
    with pytest.raises(ValueError, match="phase_deg"):
        scan(room(-1.0, -1.0, 1.0, 1.0), phase_deg=phase)


# ---------------------------------------------------------------- acceptance: parameters and message


def test_from_facts_reads_the_lidar_keys_and_ignores_the_rest():
    params = LidarParams.from_facts(SAMPLE_FACTS)
    assert params == LidarParams(
        beams=360,
        angle_min_rad=-math.pi,
        angle_max_rad=math.pi,
        range_min_m=0.15,
        range_max_m=12.0,
        rate_hz=7.2,
        sample_rate_hz=2000.0,
        min_detect_m=0.15,
        noise_sigma_m=0.015,
        dropout_prob=0.01,
        intensity_valid=47.0,
        invalid_is_inf=True,
    )
    assert params.samples_per_revolution == round(2000 / 7.2) == 278


def test_message_geometry_shapes_and_dtypes():
    result = simulate_scan(make_scene(room(-1.0, -1.0, 1.0, 1.0)), ORIGIN, make_params(), np.random.default_rng(0))
    assert result.ranges.shape == (360,) and result.ranges.dtype == np.float32
    assert result.intensities.shape == (360,) and result.intensities.dtype == np.float32
    assert result.angle_min == -math.pi and result.angle_max == math.pi
    assert result.angle_increment == pytest.approx(2 * math.pi / 359, rel=1e-12)
    assert result.scan_time == pytest.approx(1 / 7.2, rel=1e-12)
    assert result.time_increment == pytest.approx(1 / 7.2 / 359, rel=1e-12)
    assert (result.range_min, result.range_max) == (0.15, 12.0)
    scalars = (result.angle_min, result.angle_max, result.angle_increment, result.time_increment,
               result.scan_time, result.range_min, result.range_max)
    assert all(type(value) is float for value in scalars)  # rclpy float32 fields refuse ints and numpy scalars
    # index 0 and index 359 both look along -x of frame `laser`
    assert result.angle_min + 359 * result.angle_increment == pytest.approx(math.pi, rel=1e-12)


def test_scan_arrays_are_read_only():
    result = scan(room(-1.0, -1.0, 1.0, 1.0))
    with pytest.raises(ValueError):
        result.ranges[0] = 1.0
    with pytest.raises(ValueError):
        result.intensities[0] = 1.0


# ---------------------------------------------------------------- acceptance: angle convention


def test_square_room_cardinal_directions_and_a_left_object_at_positive_angles():
    left_marker = box("left_marker", -0.1, 0.5, 0.1, 0.6)  # on the +y (left) side, its near face 0.5 m away
    front_marker = box("front_marker", 0.7, -0.05, 0.8, 0.05)  # ahead (+x), 0.7 m away: tells front from back
    result = scan(room(-1.0, -1.0, 1.0, 1.0) + (left_marker, front_marker))
    ranges = result.ranges
    assert ranges[FRONT] == pytest.approx(0.7, abs=1e-5)  # theta 0: the front marker
    assert ranges[LEFT] == pytest.approx(0.5, abs=1e-5)  # theta +90: the left marker, not the wall
    assert ranges[RIGHT] == pytest.approx(1.0, abs=1e-5)  # theta -90: the right wall, no marker there
    assert ranges[BACK] == pytest.approx(1.0, abs=1e-5)  # theta +180: the wall behind
    assert ranges[0] == pytest.approx(1 / math.cos(math.radians(1)), abs=1e-5)  # theta -179: behind too
    # The left marker spans theta 78.69..101.31 degrees: whole degrees 79..101, indices 258..280, positive angles.
    left_indices = np.flatnonzero(ranges < 0.6)
    np.testing.assert_array_equal(left_indices, np.arange(258, 281))
    assert np.all(result.angle_min + left_indices * result.angle_increment > 0)


def test_each_direction_reads_its_own_wall_in_an_off_centre_room():
    ranges = scan(room(-1.0, -0.5, 2.0, 1.5)).ranges
    assert ranges[FRONT] == pytest.approx(2.0, abs=1e-5)
    assert ranges[LEFT] == pytest.approx(1.5, abs=1e-5)
    assert ranges[RIGHT] == pytest.approx(0.5, abs=1e-5)
    assert ranges[BACK] == pytest.approx(1.0, abs=1e-5)


def test_every_index_reads_the_analytic_distance_of_its_exact_direction():
    ranges = scan(room(-1.0, -1.0, 1.0, 1.0)).ranges
    theta = np.radians(np.arange(360) - 179)
    expected = 1.0 / np.maximum(np.abs(np.cos(theta)), np.abs(np.sin(theta)))
    np.testing.assert_allclose(ranges, expected, atol=1e-5)


def test_left_object_found_at_positive_angles_with_the_sample_config():
    marker = box("marker", -0.1, 0.5, 0.1, 0.6)
    params = make_params(dropout_prob=0.0)  # 278 samples, random phase, noise on
    result = simulate_scan(make_scene(room(-1.0, -1.0, 1.0, 1.0) + (marker,)), ORIGIN, params,
                           np.random.default_rng(3))
    marker_indices = np.flatnonzero(result.ranges < 0.7)
    assert marker_indices.size >= 15
    assert marker_indices.min() >= 257 and marker_indices.max() <= 281


def test_rotating_the_sensor_rotates_the_scan():
    solids = room(-1.0, -0.5, 2.0, 1.5) + (box("marker", -0.13, 0.5, 0.11, 0.6),)
    base = scan(solids).ranges
    turned_left = scan(solids, pose=Pose2D(0.0, 0.0, math.pi / 2)).ranges
    turned_right = scan(solids, pose=Pose2D(0.0, 0.0, -math.pi / 2)).ranges
    np.testing.assert_allclose(turned_left, np.roll(base, -90), atol=1e-5)
    np.testing.assert_allclose(turned_right, np.roll(base, 90), atol=1e-5)
    assert turned_left[FRONT] == pytest.approx(0.5, abs=1e-5)  # facing +y: the marker is ahead
    assert turned_left[RIGHT] == pytest.approx(2.0, abs=1e-5)  # and the +x wall is on the right


def test_translating_the_sensor_moves_the_readings():
    ranges = scan(room(-1.0, -1.0, 1.0, 1.0), pose=Pose2D(0.4, -0.2, 0.0)).ranges
    assert ranges[FRONT] == pytest.approx(0.6, abs=1e-5)
    assert ranges[LEFT] == pytest.approx(1.2, abs=1e-5)
    assert ranges[RIGHT] == pytest.approx(0.8, abs=1e-5)
    assert ranges[BACK] == pytest.approx(1.4, abs=1e-5)


# ---------------------------------------------------------------- acceptance: geometry


def test_cylinder_and_rotated_box_at_known_distances():
    half_diagonal = 0.1 * math.sqrt(2)  # a 0.2 m square turned 45 degrees, centred 1.5 m to the left
    tip = 1.5 - half_diagonal
    diamond = Prism("obstacle", "diamond",
                    ((0.0, tip), (half_diagonal, 1.5), (0.0, 1.5 + half_diagonal), (-half_diagonal, 1.5)),
                    0.0, 0.3, RGB)
    ranges = scan((diamond,), (post("post", 2.0, 0.0, 0.1),)).ranges

    def post_range(theta_deg):
        theta = math.radians(theta_deg)
        return 2.0 * math.cos(theta) - math.sqrt(0.1 ** 2 - (2.0 * math.sin(theta)) ** 2)

    for theta_deg in (-2, -1, 0, 1, 2):
        assert ranges[FRONT + theta_deg] == pytest.approx(post_range(theta_deg), abs=1e-5)
    assert ranges[FRONT] == pytest.approx(1.9, abs=1e-5)
    assert ranges[LEFT] == pytest.approx(tip, abs=1e-5)  # the corner points at the sensor
    s91, c91 = math.sin(math.radians(91)), math.cos(math.radians(91))
    s89, c89 = math.sin(math.radians(89)), math.cos(math.radians(89))
    assert ranges[LEFT + 1] == pytest.approx(tip / (s91 + c91), abs=1e-5)  # edge y = tip - x
    assert ranges[LEFT - 1] == pytest.approx(tip / (s89 - c89), abs=1e-5)  # edge y = tip + x
    assert np.isinf(ranges[FRONT + 3]) and np.isinf(ranges[BACK]) and np.isinf(ranges[RIGHT])  # open space


def test_range_is_measured_along_the_exact_sample_angle_not_the_bin_centre():
    # Phase 0.7: index k holds the sample at theta = k - 179.7 degrees (bin centre would be k - 179.5).
    ranges = scan((box("wall_left", -20.0, 1.0, 20.0, 1.1, "wall"),), phase_deg=0.7).ranges
    k = FRONT + 11
    assert ranges[k] == pytest.approx(1.0 / math.sin(math.radians(10.3)), abs=1e-4)  # 5.5915, not 5.4874


def test_nearest_hit_wins_and_scene_order_does_not_matter():
    wall = box("wall_x2", 2.0, -3.0, 2.1, 3.0, "wall")
    crate = box("crate", 1.0, -0.2, 1.2, 0.2)
    pole = post("pole", 0.8, 0.0, 0.05)
    assert scan((wall, crate), (pole,)).ranges[FRONT] == pytest.approx(0.75, abs=1e-5)
    assert scan((wall, crate)).ranges[FRONT] == pytest.approx(1.0, abs=1e-5)
    assert scan((wall,)).ranges[FRONT] == pytest.approx(2.0, abs=1e-5)
    assert scan((wall, crate)).ranges[FRONT + 20] == pytest.approx(2.0 / math.cos(math.radians(20)), abs=1e-5)
    np.testing.assert_array_equal(scan((wall, crate), (pole,)).ranges, scan((crate, wall), (pole,)).ranges)


def test_hits_closer_than_min_detect_or_beyond_range_max_give_no_return():
    far_wall = box("far_wall", 13.0, -20.0, 13.1, 20.0, "wall")  # 13 m ahead, beyond range_max 12
    too_close = box("too_close", 0.10, -0.3, 0.30, 0.3)  # 0.10 m ahead, closer than min_detect 0.15
    blocked = scan((too_close, far_wall))
    assert np.isinf(blocked.ranges[FRONT]) and blocked.intensities[FRONT] == 0.0  # no see-through either
    beyond = scan((far_wall,))
    assert np.isinf(beyond.ranges[FRONT]) and beyond.intensities[FRONT] == 0.0
    near_enough = scan((box("near_enough", 0.16, -0.3, 0.30, 0.3), far_wall))
    assert near_enough.ranges[FRONT] == pytest.approx(0.16, abs=1e-5) and near_enough.intensities[FRONT] == 47.0
    within = scan((box("within", 11.9, -20.0, 12.0, 20.0, "wall"),))
    assert within.ranges[FRONT] == pytest.approx(11.9, abs=1e-4) and within.intensities[FRONT] == 47.0


def test_a_beam_without_return_is_zero_when_invalid_is_inf_is_false():
    far_wall = box("far_wall", 13.0, -20.0, 13.1, 20.0, "wall")
    result = scan((far_wall,), params=exact_params(invalid_is_inf=False))
    assert result.ranges[FRONT] == 0.0 and result.intensities[FRONT] == 0.0


# ---------------------------------------------------------------- acceptance: sampling and binning


@pytest.mark.parametrize("phase_deg", [0.0, 0.37, 123.4, 359.99, None])
def test_sample_config_takes_round_2000_over_7_2_samples_and_leaves_82_bins_empty(phase_deg):
    params = make_params(noise_sigma_m=0.0, dropout_prob=0.0)
    n = round(2000 / 7.2)
    assert params.samples_per_revolution == n == 278
    result = simulate_scan(make_scene(room(-1.0, -1.0, 1.0, 1.0)), ORIGIN, params, np.random.default_rng(0),
                           phase_deg)
    valid = np.isfinite(result.ranges)
    assert valid.sum() == n  # 1.295 degrees apart: every sample lands in a bin of its own
    assert (~valid).sum() == 360 - n
    assert np.all(result.intensities[valid] == 47.0) and np.all(result.intensities[~valid] == 0.0)


def test_filled_bins_are_where_the_sample_angles_fall():
    params = make_params(noise_sigma_m=0.0, dropout_prob=0.0)
    result = simulate_scan(make_scene(room(-1.0, -1.0, 1.0, 1.0)), ORIGIN, params, np.random.default_rng(0), 0.1)
    bins = np.floor(0.1 + np.arange(278) * 360 / 278).astype(int)  # no sample lies on a bin edge at phase 0.1
    expected = np.zeros(360, dtype=bool)
    expected[359 - bins] = True
    np.testing.assert_array_equal(np.isfinite(result.ranges), expected)


def test_huge_sample_rate_fills_every_bin():
    params = make_params(sample_rate_hz=1.0e5, noise_sigma_m=0.0, dropout_prob=0.0)
    assert params.samples_per_revolution == round(1.0e5 / 7.2) == 13889  # about 39 samples per bin
    result = simulate_scan(make_scene(room(-1.0, -1.0, 1.0, 1.0)), ORIGIN, params, np.random.default_rng(0))
    assert np.isfinite(result.ranges).all() and np.all(result.intensities == 47.0)


def test_a_bin_keeps_its_largest_angle_sample_as_after_the_driver_sort():
    # 720 samples, phase 0.75: bin 0 holds a = 0.75 (j = 0) and a = 0.25 (j = 719, after the wrap). The driver
    # sorts by angle before binning, so a = 0.75 is written last and stays, although j = 719 came later.
    # Both rays leave backwards (theta = 180 - a) and hit the thin wall y = 0.02 at 0.02 / sin(a).
    sliver = box("sliver", -10.0, 0.02, 0.0, 0.04, "wall")
    ranges = scan((sliver,), params=exact_params(sample_rate_hz=7200.0), phase_deg=0.75).ranges
    assert ranges[BACK] == pytest.approx(0.02 / math.sin(math.radians(0.75)), abs=1e-4)  # 1.528, not 4.584


def test_a_sample_without_return_does_not_erase_its_bin():
    # Bin 0 again holds a = 0.75 and a = 0.25. Only the a = 0.25 ray hits this short, thin wall
    # (the a = 0.75 ray passes above it): the bin keeps that return, as the driver skips empty samples.
    sliver = box("sliver", -6.0, 0.02, -3.0, 0.021, "wall")
    ranges = scan((sliver,), params=exact_params(sample_rate_hz=7200.0), phase_deg=0.75).ranges
    assert ranges[BACK] == pytest.approx(0.02 / math.sin(math.radians(0.25)), abs=1e-3)  # 4.584


def test_phase_none_draws_a_new_start_angle_for_every_scan():
    params = make_params(noise_sigma_m=0.0, dropout_prob=0.0)
    rng = np.random.default_rng(5)
    scene = make_scene(room(-1.0, -1.0, 1.0, 1.0))
    patterns = {tuple(np.isfinite(simulate_scan(scene, ORIGIN, params, rng).ranges)) for _ in range(5)}
    assert len(patterns) > 1


# ---------------------------------------------------------------- acceptance: noise, dropout, seeds


def test_noise_has_zero_mean_and_the_configured_sigma():
    solids = room(-1.0, -1.0, 1.0, 1.0)
    clean = scan(solids).ranges.astype(float)
    params = exact_params(noise_sigma_m=0.015)
    rng = np.random.default_rng(7)
    scene = make_scene(solids)
    diffs = np.concatenate([simulate_scan(scene, ORIGIN, params, rng, 0.0).ranges - clean for _ in range(100)])
    assert diffs.size == 36000
    assert abs(diffs.mean()) < 4 * 0.015 / math.sqrt(diffs.size)
    assert diffs.std() == pytest.approx(0.015, rel=0.03)


def test_dropout_one_loses_every_return_and_zero_loses_none():
    solids = room(-1.0, -1.0, 1.0, 1.0)
    none_left = scan(solids, params=exact_params(dropout_prob=1.0))
    assert np.isinf(none_left.ranges).all() and np.all(none_left.intensities == 0.0)
    all_kept = scan(solids, params=exact_params(dropout_prob=0.0))
    assert np.isfinite(all_kept.ranges).all() and np.all(all_kept.intensities == 47.0)


def test_dropout_loses_about_the_configured_fraction():
    params = exact_params(dropout_prob=0.3)
    rng = np.random.default_rng(11)
    scene = make_scene(room(-1.0, -1.0, 1.0, 1.0))
    lost = [np.isinf(simulate_scan(scene, ORIGIN, params, rng, 0.0).ranges).mean() for _ in range(50)]
    assert np.mean(lost) == pytest.approx(0.3, abs=0.02)


def test_same_seed_gives_the_same_scan_and_another_seed_does_not():
    scene = make_scene(room(-1.0, -1.0, 1.0, 1.0), (post("pole", 0.5, 0.3, 0.05),))
    params = make_params()  # noise, dropout and a random phase all drawn from the rng

    def run(seed):
        return simulate_scan(scene, ORIGIN, params, np.random.default_rng(seed))

    first, again, other = run(42), run(42), run(43)
    np.testing.assert_array_equal(first.ranges, again.ranges)
    np.testing.assert_array_equal(first.intensities, again.intensities)
    assert not np.array_equal(first.ranges, other.ranges)


# ---------------------------------------------------------------- budget


def test_reference_arena_scan_is_fast_enough():
    scene = reference_arena().without("lidar_01")
    assert sum(len(p.polygon) for p in scene.prisms) == 72 and len(scene.cylinders) == 2
    params = make_params()
    rng = np.random.default_rng(0)
    pose = Pose2D(0.55, 1.5, math.pi)  # lidar_01 at its start pose, mount yaw pi
    simulate_scan(scene, pose, params, rng)
    times = []
    for _ in range(50):
        start = time.perf_counter()
        simulate_scan(scene, pose, params, rng)
        times.append(time.perf_counter() - start)
    median = float(np.median(times))
    print(f"\nlidar: reference arena scan median {median * 1e3:.3f} ms over {len(times)} runs")
    assert median < 0.050  # budget 5 ms; the generous bound only catches a broken vectorisation
