"""Tests for hive_car_emulator/camera.py: the emulated pinhole camera (rgb8, depth buffer, near-plane clipping).

Scenes are built by hand. Most tests render without noise, so pixel colours are exact. Expected pixel positions
come from project(), an independent pinhole written from the spec: principal point ((W - 1) / 2, (H - 1) / 2),
square pixels, camera x right, y down, z along the optical axis (heading `yaw` tilted down by the pitch).
HSV checks use cv2 the way an HSV + region-of-interest pipeline would. Refusals come first.
"""
import dataclasses
import math
import re
import time

import cv2
import numpy as np
import pytest

from hive_car_emulator.camera import CameraParams, CameraPose, black_frame, depth_mm, render, render_with_depth
from hive_car_emulator.scene import Cylinder, Prism, Scene

# The camera_01 facts of the sample config (COMMON contract 2) plus keys CameraParams must ignore.
CAMERA_FACTS = {
    "camera.topic": "/camera/raw",
    "camera.type": "sensor_msgs/msg/Image",
    "camera.width": 640,
    "camera.height": 480,
    "camera.encoding": "rgb8",
    "camera.rate_hz": 5.0,
    "camera.hfov_deg": 69.0,
    "camera.mount_x_m": 0.10,
    "camera.mount_z_m": 0.12,
    "camera.pitch_down_deg": 12.0,
    "camera.noise_sigma": 2.0,
    "drive.wheel_base_m": 0.2032,
}
REQUIRED_KEYS = ("camera.width", "camera.height", "camera.hfov_deg", "camera.noise_sigma", "camera.encoding")
F = 320 / math.tan(math.radians(69.0) / 2)  # focal length in pixels of the sample camera
CX, CY = (640 - 1) / 2, (480 - 1) / 2
FLOOR = (120, 120, 118)
BACKGROUND = (200, 205, 210)
WALL = (235, 235, 230)
CRATE = (150, 110, 70)
RED = (215, 30, 35)
GREEN = (40, 170, 70)
BLUE = (35, 70, 210)
YELLOW = (235, 205, 40)
GREEN_HUE, BLUE_HUE = 67, 114  # OpenCV hue (0..179) of GREEN and BLUE
EYE = CameraPose(0.0, 0.0, 0.12, 0.0, 0.0)  # at the origin, 12 cm up, looking along +x, level


# ---------------------------------------------------------------- builders and probes


def make_params(**changes):
    return dataclasses.replace(CameraParams.from_facts(CAMERA_FACTS), **changes)


def make_scene(prisms=(), cylinders=()):
    return Scene(
        boundary=(-10.0, -10.0, 10.0, 10.0),
        prisms=tuple(prisms),
        cylinders=tuple(cylinders),
        floor_rgb=FLOOR,
        background_rgb=BACKGROUND,
    )


def shot(prisms=(), cylinders=(), pose=EYE, noise=0.0, seed=0):
    return render(make_scene(prisms, cylinders), pose, make_params(noise_sigma=noise), np.random.default_rng(seed))


def box(ident, x0, y0, x1, y1, height, rgb, kind="obstacle"):
    return Prism(kind, ident, ((x0, y0), (x1, y0), (x1, y1), (x0, y1)), 0.0, height, rgb)


def cube(ident, x, y, size, rgb):
    half = size / 2
    return box(ident, x - half, y - half, x + half, y + half, size, rgb, "block")


def car(ident, x, y, height, rgb):
    corners = ((0.13, -0.11), (0.13, 0.11), (-0.13, 0.11), (-0.13, -0.11))
    return Prism("car", ident, tuple((x + cx, y + cy) for cx, cy in corners), 0.0, height, rgb)


def reference_arena():
    """The COMMON contract 3 arena plus extra clutter: 19 prisms and 2 cylinders (18 + 2 seen by one car)."""
    prisms = (
        box("wall_s", -0.02, -0.02, 4.02, 0.0, 0.30, WALL, "wall"),
        box("wall_n", -0.02, 3.0, 4.02, 3.02, 0.30, WALL, "wall"),
        box("wall_w", -0.02, 0.0, 0.0, 3.0, 0.30, WALL, "wall"),
        box("wall_e", 4.0, 0.0, 4.02, 3.0, 0.30, WALL, "wall"),
        box("divider", 1.18, 2.1, 1.22, 3.0, 0.30, WALL, "wall"),
        box("crate_1", 2.45, 1.95, 2.75, 2.15, 0.25, CRATE),
        box("crate_2", 3.0, 0.3, 3.3, 0.5, 0.20, CRATE),
        box("crate_3", 1.6, 0.9, 1.8, 1.2, 0.20, CRATE),
        box("crate_4", 0.2, 2.5, 0.5, 2.7, 0.15, CRATE),
        box("crate_5", 3.5, 1.4, 3.7, 1.7, 0.25, CRATE),
        box("crate_6", 0.9, 0.2, 1.1, 0.35, 0.10, CRATE),
        box("crate_7", 3.0, 2.6, 3.2, 2.8, 0.20, CRATE),
        cube("red_block_1", 3.4, 2.4, 0.05, RED),
        cube("green_block_1", 3.0, 1.2, 0.05, GREEN),
        cube("blue_block_1", 3.6, 0.8, 0.05, BLUE),
        cube("yellow_block_1", 2.0, 0.4, 0.05, YELLOW),
        car("camera_01", 1.8, 2.5, 0.11, (60, 60, 65)),
        car("lidar_01", 0.55, 1.5, 0.14, (50, 55, 90)),
        car("gripper_01", 0.55, 0.55, 0.11, (90, 50, 50)),
    )
    cylinders = (
        Cylinder("obstacle", "post_1", (2.4, 1.0), 0.06, 0.0, 0.30, CRATE),
        Cylinder("obstacle", "post_2", (1.0, 0.9), 0.05, 0.0, 0.30, CRATE),
    )
    return make_scene(prisms, cylinders)


def project(point, pose=EYE):
    """Pixel (u, v) of an arena point through the spec's pinhole, written independently of camera.py."""
    yaw, pitch = pose.yaw, pose.pitch_down_rad
    forward = np.array([math.cos(yaw) * math.cos(pitch), math.sin(yaw) * math.cos(pitch), -math.sin(pitch)])
    right = np.array([math.sin(yaw), -math.cos(yaw), 0.0])
    down = np.cross(forward, right)
    rel = np.asarray(point, dtype=float) - (pose.x, pose.y, pose.z)
    depth = rel @ forward
    return CX + F * (rel @ right) / depth, CY + F * (rel @ down) / depth


def pixel_at(image, point, pose):
    u, v = project(point, pose)
    return image[int(round(v)), int(round(u))].astype(float)


def hsv_planes(image):
    return np.moveaxis(cv2.cvtColor(image, cv2.COLOR_RGB2HSV).astype(int), 2, 0)


def red_mask(image):
    hue, sat, val = hsv_planes(image)
    return ((hue <= 10) | (hue >= 170)) & (sat >= 120) & (val >= 80)


def hue_mask(image, hue_target):
    hue, sat, val = hsv_planes(image)
    return (np.abs(hue - hue_target) <= 10) & (sat >= 100) & (val >= 60)


def floor_kind(image):
    """Per pixel: 1 for the floor colour, 2 for a grid line (floor darkened by 25 %), 0 for anything else."""
    pixels = image.astype(float)
    plain = np.all(pixels == FLOOR, axis=-1)
    line = np.all(np.abs(pixels - np.array(FLOOR) * 0.75) <= 0.5, axis=-1)
    return np.where(plain, 1, np.where(line, 2, 0))


# ---------------------------------------------------------------- refusals (falsification first)


@pytest.mark.parametrize("key", REQUIRED_KEYS)
def test_from_facts_refuses_a_missing_key(key):
    values = {k: v for k, v in CAMERA_FACTS.items() if k != key}
    with pytest.raises(ValueError, match=re.escape(key)):
        CameraParams.from_facts(values)


@pytest.mark.parametrize("key", REQUIRED_KEYS)
def test_from_facts_refuses_a_null_value(key):
    with pytest.raises(ValueError, match=re.escape(key)):
        CameraParams.from_facts({**CAMERA_FACTS, key: None})


BAD_VALUES = [
    pytest.param("camera.encoding", "bgr8", "rgb8", id="encoding_bgr8"),
    pytest.param("camera.encoding", "mono8", "rgb8", id="encoding_mono8"),
    pytest.param("camera.encoding", "RGB8", "rgb8", id="encoding_upper_case"),
    pytest.param("camera.width", 0, "camera.width", id="width_zero"),
    pytest.param("camera.width", -640, "camera.width", id="width_negative"),
    pytest.param("camera.width", 640.0, "camera.width", id="width_float"),
    pytest.param("camera.height", True, "camera.height", id="height_bool"),
    pytest.param("camera.hfov_deg", 0.0, "camera.hfov_deg", id="hfov_zero"),
    pytest.param("camera.hfov_deg", 180.0, "camera.hfov_deg", id="hfov_180"),
    pytest.param("camera.hfov_deg", float("nan"), "camera.hfov_deg", id="hfov_nan"),
    pytest.param("camera.hfov_deg", "69", "camera.hfov_deg", id="hfov_string"),
    pytest.param("camera.noise_sigma", -1.0, "camera.noise_sigma", id="noise_negative"),
    pytest.param("camera.noise_sigma", {"value": 2.0, "evidence": "emulated"}, "camera.noise_sigma",
                 id="noise_whole_fact"),
]


@pytest.mark.parametrize("key, value, expect", BAD_VALUES)
def test_from_facts_refuses_a_bad_value(key, value, expect):
    with pytest.raises(ValueError, match=re.escape(expect)):
        CameraParams.from_facts({**CAMERA_FACTS, key: value})


@pytest.mark.parametrize(
    "fields, expect",
    [
        pytest.param((0.0, 0.0, 0.0, 0.0, 0.0), "CameraPose.z", id="on_the_floor"),
        pytest.param((0.0, 0.0, -0.1, 0.0, 0.0), "CameraPose.z", id="below_the_floor"),
        pytest.param((float("nan"), 0.0, 0.12, 0.0, 0.0), "CameraPose.x", id="x_nan"),
        pytest.param((0.0, 0.0, 0.12, float("inf"), 0.0), "CameraPose.yaw", id="yaw_inf"),
    ],
)
def test_camera_pose_refuses_impossible_values(fields, expect):
    with pytest.raises(ValueError, match=expect):
        CameraPose(*fields)


@pytest.mark.parametrize(
    "polygon",
    [
        pytest.param(((1.0, 0.0), (1.0, 0.2), (1.2, 0.2), (1.2, 0.0)), id="clockwise"),
        pytest.param(((1.0, 0.0), (1.4, 0.0), (1.2, 0.1), (1.4, 0.2), (1.0, 0.2)), id="not_convex"),
        pytest.param(((1.0, 0.0), (1.2, 0.0), (1.4, 0.0)), id="no_area"),
    ],
)
def test_render_refuses_a_polygon_that_breaks_the_scene_contract(polygon):
    bad = Prism("obstacle", "bad_crate", polygon, 0.0, 0.2, CRATE)
    with pytest.raises(ValueError, match="bad_crate"):
        shot((bad,))


# ---------------------------------------------------------------- acceptance: parameters, frame shape


def test_from_facts_reads_the_camera_keys_and_ignores_the_rest():
    params = CameraParams.from_facts(CAMERA_FACTS)
    assert params == CameraParams(width=640, height=480, hfov_deg=69.0, noise_sigma=2.0, encoding="rgb8")
    assert params.focal_px == pytest.approx(F, rel=1e-12)
    assert params.focal_px == pytest.approx(465.60, abs=0.01)


def test_frame_shape_and_dtype():
    image = shot()
    assert image.shape == (480, 640, 3) and image.dtype == np.uint8
    small = render(make_scene(), EYE, make_params(width=320, height=240), np.random.default_rng(0))
    assert small.shape == (240, 320, 3) and small.dtype == np.uint8


def test_black_frame_is_all_zeros():
    frame = black_frame(make_params())
    assert frame.shape == (480, 640, 3) and frame.dtype == np.uint8
    assert not frame.any()
    assert black_frame(make_params(width=320, height=240)).shape == (240, 320, 3)


# ---------------------------------------------------------------- acceptance: floor, horizon, sky


def test_level_camera_puts_the_horizon_at_the_middle_row():
    image = shot(pose=CameraPose(0.25, 0.25, 0.12, 0.0, 0.0))
    assert np.all(image[:240] == BACKGROUND)  # rays at or above the horizon
    kinds = floor_kind(image[240:])
    assert np.all(kinds > 0)  # every ray below the horizon reaches the floor
    assert np.any(kinds == 2) and np.any(kinds == 1)  # grid lines and plain floor


def test_pitch_down_raises_the_horizon_to_the_row_the_pinhole_predicts():
    image = shot(pose=CameraPose(0.25, 0.25, 0.12, 0.0, math.radians(12)))
    horizon = CY - F * math.tan(math.radians(12))  # 140.53
    first_floor_row = math.floor(horizon) + 1
    assert np.all(image[:first_floor_row] == BACKGROUND)
    assert np.all(floor_kind(image[first_floor_row:]) > 0)


def test_floor_grid_line_lies_where_the_pinhole_puts_it():
    pose = CameraPose(0.1, 0.25, 0.12, 0.0, math.radians(12))
    image = shot(pose=pose)
    _, v_far = project((0.5075, 0.25, 0.0), pose)  # the 1.5 cm wide line x = 0.5, seen 0.4 m ahead
    _, v_near = project((0.4925, 0.25, 0.0), pose)
    window = range(math.floor(v_far) - 6, math.ceil(v_near) + 7)
    dark = [v for v in window if floor_kind(image[v:v + 1, 320])[0] == 2]
    assert dark == [v for v in window if v_far < v < v_near]
    assert len(dark) == 5


def test_moving_the_camera_moves_the_floor_grid_but_not_the_sky():
    here = shot(pose=CameraPose(0.25, 0.25, 0.12, 0.0, 0.0))
    there = shot(pose=CameraPose(0.35, 0.25, 0.12, 0.0, 0.0))
    assert not np.array_equal(here[240:], there[240:])
    np.testing.assert_array_equal(here[:240], there[:240])


# ---------------------------------------------------------------- acceptance: projection of solids


def test_red_block_at_1_5_m_projects_where_the_pinhole_says_and_is_red_in_hsv():
    params = make_params()  # the sample config: noise 2.0 on
    image = render(make_scene((cube("red_block", 1.5, 0.0, 0.05, RED),)), EYE, params, np.random.default_rng(1))
    rows, cols = np.nonzero(red_mask(image))
    assert cols.size > 150
    assert (cols.min() + cols.max()) / 2 == pytest.approx(CX, abs=1.0)  # the centre column
    assert cols.max() - cols.min() + 1 == pytest.approx(F * 0.05 / 1.5, abs=2.0)  # 15.5 px wide
    top = CY + F * (0.12 - 0.05) / 1.525  # far edge of the top face: camera 0.12 m up, block 0.05 m high
    bottom = CY + F * 0.12 / 1.475  # bottom edge of the near face
    assert rows.min() == pytest.approx(top, abs=1.5)
    assert rows.max() == pytest.approx(bottom, abs=1.5)
    hue, sat, _ = hsv_planes(image[math.ceil(top) + 1:math.floor(bottom), round(CX) - 5:round(CX) + 5])
    assert np.all((hue <= 8) | (hue >= 172)) and np.all(sat >= 150)  # every pixel inside the block is red


@pytest.mark.parametrize("y, side", [pytest.param(0.3, -1, id="left"), pytest.param(-0.3, 1, id="right")])
def test_block_off_the_axis_appears_on_its_side(y, side):
    cols = np.nonzero(red_mask(shot((cube("red_block", 1.5, y, 0.05, RED),))))[1]
    assert cols.size > 150
    assert np.sign(cols.mean() - CX) == side
    assert cols.mean() == pytest.approx(CX - F * y / 1.5, abs=4.0)


def test_yaw_turns_the_view():
    block = cube("red_block", 0.0, 1.5, 0.05, RED)  # 1.5 m north of the camera
    assert not red_mask(shot((block,))).any()  # heading east: the block is 90 degrees to the left, out of view
    cols = np.nonzero(red_mask(shot((block,), pose=CameraPose(0.0, 0.0, 0.12, math.pi / 2, 0.0))))[1]
    assert cols.size > 150
    assert (cols.min() + cols.max()) / 2 == pytest.approx(CX, abs=1.0)


def test_side_faces_are_shaded_by_their_normal_and_the_top_face_is_not():
    pose = CameraPose(0.0, 0.0, 0.5, 0.0, math.radians(15))  # high enough to see the top face
    image = shot((box("crate", 1.4, 0.3, 1.6, 0.5, 0.25, CRATE),), pose=pose)
    light_dot_minus_x, light_dot_minus_y = 0.6, 0.8  # |n . (0.6, 0.8)| for normals (-1, 0) and (0, -1)
    np.testing.assert_allclose(pixel_at(image, (1.4, 0.4, 0.125), pose),
                               np.array(CRATE) * (0.55 + 0.45 * light_dot_minus_x), atol=1.0)
    np.testing.assert_allclose(pixel_at(image, (1.5, 0.3, 0.125), pose),
                               np.array(CRATE) * (0.55 + 0.45 * light_dot_minus_y), atol=1.0)
    np.testing.assert_array_equal(pixel_at(image, (1.5, 0.4, 0.25), pose), CRATE)


def test_cylinder_is_drawn_as_a_shaded_16_sided_prism():
    image = shot(cylinders=(Cylinder("obstacle", "post", (1.0, 0.0), 0.06, 0.0, 0.3, GREEN),))
    rows, cols = np.nonzero(hue_mask(image, GREEN_HUE))
    assert cols.size > 2000
    assert (cols.min() + cols.max()) / 2 == pytest.approx(CX, abs=1.5)
    assert cols.max() - cols.min() + 1 == pytest.approx(2 * F * 0.06 / math.sqrt(1.0 - 0.06 ** 2), abs=2.5)
    assert rows.min() == pytest.approx(CY - F * (0.3 - 0.12) / 0.94, abs=2.0)  # top rim at the nearest vertex
    assert rows.max() == pytest.approx(CY + F * 0.12 / 0.94, abs=2.0)  # foot at the nearest vertex
    row = image[240, cols.min():cols.max() + 1]
    assert len({tuple(pixel) for pixel in row}) >= 4  # neighbouring faces are shaded differently


# ---------------------------------------------------------------- acceptance: occlusion and clipping


def test_wall_between_camera_and_block_hides_it_completely():
    wall = box("divider", 0.8, -0.5, 0.82, 0.5, 0.3, WALL, "wall")
    block = cube("red_block", 1.5, 0.0, 0.05, RED)
    with_block = shot((wall, block))
    np.testing.assert_array_equal(with_block, shot((wall,)))
    assert not red_mask(with_block).any()
    assert not np.array_equal(shot((wall,)), shot())  # the wall itself is drawn


@pytest.mark.parametrize(
    "x, y",
    [
        pytest.param(-1.5, 0.0, id="behind"),
        pytest.param(0.0, 0.05, id="beside_across_the_camera_plane"),
        pytest.param(1.0, 1.2, id="left_of_the_view"),
        pytest.param(1.0, -1.2, id="right_of_the_view"),
    ],
)
def test_block_behind_the_camera_or_outside_the_view_changes_nothing(x, y):
    far_wall = box("far_wall", 3.0, -2.0, 3.1, 2.0, 0.3, WALL, "wall")
    np.testing.assert_array_equal(shot((far_wall, cube("red_block", x, y, 0.05, RED))), shot((far_wall,)))


def test_wall_reaching_behind_the_camera_is_clipped_not_dropped():
    image = shot((box("side_wall", -2.0, 0.3, 2.0, 0.32, 0.3, WALL, "wall"),))
    shaded = np.array(WALL) * (0.55 + 0.45 * 0.8)  # the face seen has normal (0, -1)
    for column in (5, 100, 200):  # the wall face runs from beside the camera to its far end at u = 249.7
        np.testing.assert_allclose(image[239, column].astype(float), shaded, atol=1.0)
    np.testing.assert_array_equal(image[:, 260:], shot()[:, 260:])  # right of its far end nothing changed


def test_nearer_solid_covers_a_farther_one_in_any_scene_order():
    near = cube("red_block", 1.0, 0.0, 0.08, RED)
    far = box("blue_box", 2.0, -0.3, 2.2, 0.3, 0.3, BLUE)
    first, second = shot((near, far)), shot((far, near))
    np.testing.assert_array_equal(first, second)
    assert red_mask(first)[263, 320]  # rows 258..267 of this column show both solids: the nearer one wins
    assert red_mask(first)[278, 320]
    assert hue_mask(first, BLUE_HUE)[230, 320]  # above the block the far box shows


def test_occlusion_between_prisms_and_cylinders_works_both_ways():
    near_post = Cylinder("obstacle", "near_post", (1.0, 0.0), 0.04, 0.0, 0.3, GREEN)
    far_box = box("blue_box", 2.0, -0.3, 2.2, 0.3, 0.3, BLUE)
    assert hue_mask(shot((far_box,), (near_post,)), GREEN_HUE)[230, 320]
    near_block = cube("red_block", 1.0, 0.0, 0.08, RED)
    far_post = Cylinder("obstacle", "far_post", (2.1, 0.0), 0.3, 0.0, 0.3, BLUE)
    image = shot((near_block,), (far_post,))
    assert red_mask(image)[263, 320] and red_mask(image)[278, 320]
    assert hue_mask(image, BLUE_HUE)[230, 320]


def test_depth_is_per_pixel_so_a_long_wall_with_a_far_centroid_still_hides_a_near_block():
    # The wall runs from (1.7, -0.1) to (5.7, 3.9): its centroid is 4.2 m away, the block 2.0 m, but the wall
    # crosses the line of sight 1.8 m away. Sorting solids by distance would draw the block on top.
    start, end, offset = (1.7, -0.1), (5.7, 3.9), 0.02 / math.sqrt(2)
    wall = Prism("wall", "oblique_wall",
                 (start, (start[0] + offset, start[1] - offset), (end[0] + offset, end[1] - offset), end),
                 0.0, 0.3, WALL)
    block = cube("red_block", 2.0, 0.0, 0.05, RED)
    np.testing.assert_array_equal(shot((wall, block)), shot((wall,)))
    assert red_mask(shot((block,))).any()  # control: without the wall the block is in view


# ---------------------------------------------------------------- acceptance: depth (B2)


def test_depth_is_the_optical_z_of_the_pixel_registered_to_the_frame():
    scene, params = make_scene((cube("red_block", 1.5, 0.0, 0.05, RED),)), make_params(noise_sigma=0.0)
    image, depth = render_with_depth(scene, EYE, params, np.random.default_rng(0))
    assert depth.shape == image.shape[:2] and depth.dtype == np.float32
    np.testing.assert_array_equal(image, render(scene, EYE, params, np.random.default_rng(0)))
    row, col = round(CY + F * (0.12 - 0.025) / 1.475), round(CX)   # mid-height of the near face
    assert red_mask(image)[row, col] and depth[row, col] == pytest.approx(1.475, abs=1e-4)
    assert depth[400, 50] == pytest.approx(0.12 * F / (400 - CY), rel=1e-4)   # level floor: z = h f / (v - cy)
    assert np.all(depth[: int(CY) - 1] == 0)                                   # the sky has no return


def test_depth_is_noise_free_and_follows_the_pitch():
    scene = make_scene((cube("red_block", 1.5, 0.0, 0.05, RED),))
    _, clean = render_with_depth(scene, EYE, make_params(noise_sigma=0.0), np.random.default_rng(0))
    _, noisy = render_with_depth(scene, EYE, make_params(noise_sigma=5.0), np.random.default_rng(3))
    np.testing.assert_array_equal(clean, noisy)
    pitch = math.radians(12.0)
    _, tilted = render_with_depth(make_scene(), CameraPose(0.0, 0.0, 0.12, 0.0, pitch), make_params(noise_sigma=0.0),
                                  np.random.default_rng(0))
    for v in (300, 400, 470):   # floor point of a pitched pinhole: depth z = h / (sin p + (v - cy) / f * cos p)
        assert tilted[v, 320] == pytest.approx(0.12 / (math.sin(pitch) + (v - CY) / F * math.cos(pitch)), rel=1e-4)


def test_depth_mm_is_16uc1_millimetres_with_0_for_no_return():
    mm = depth_mm(np.array([0.0, 0.0004, 1.2346, 65.535, 65.6, np.nan, np.inf], np.float32))
    assert mm.dtype == np.uint16
    assert mm.tolist() == [0, 0, 1235, 65535, 0, 0, 0]


# ---------------------------------------------------------------- acceptance: noise


def test_zero_noise_is_exactly_deterministic():
    scene = reference_arena().without("camera_01")
    pose = CameraPose(1.9, 2.5, 0.12, 0.0, math.radians(12))
    params = make_params(noise_sigma=0.0)
    first = render(scene, pose, params, np.random.default_rng(1))
    np.testing.assert_array_equal(first, render(scene, pose, params, np.random.default_rng(2)))


@pytest.mark.parametrize("sigma", [2.0, 4.0])
def test_noise_has_about_the_requested_sigma_on_a_flat_region(sigma):
    pose = CameraPose(0.25, 0.25, 0.12, 0.0, 0.0)
    clean = shot(pose=pose)
    noisy = shot(pose=pose, noise=sigma, seed=5)
    assert np.all(clean[:200] == BACKGROUND)  # the sky: one flat colour, far from the 0 / 255 clip
    diff = noisy[:200].astype(float) - clean[:200]
    assert diff.mean() == pytest.approx(0.0, abs=0.05)
    assert diff.std() == pytest.approx(sigma, rel=0.03)  # rounding to integers adds variance 1/12


def test_noise_follows_the_seed():
    first, again, other = shot(noise=2.0, seed=3), shot(noise=2.0, seed=3), shot(noise=2.0, seed=4)
    np.testing.assert_array_equal(first, again)
    assert not np.array_equal(first, other)


# ---------------------------------------------------------------- budget


def test_reference_arena_frame_is_fast_enough():
    scene = reference_arena().without("camera_01")
    assert len(scene.prisms) + len(scene.cylinders) == 20
    params = make_params()  # 640 x 480, noise 2.0
    pose = CameraPose(1.9, 2.5, 0.12, 0.0, math.radians(12))  # camera_01 at its start pose
    rng = np.random.default_rng(0)
    render(scene, pose, params, rng)
    times = []
    for _ in range(10):
        start = time.perf_counter()
        render(scene, pose, params, rng)
        times.append(time.perf_counter() - start)
    median = float(np.median(times))
    print(f"\ncamera: reference arena frame median {median * 1e3:.2f} ms over {len(times)} runs")
    assert median < 0.600  # budget 60 ms; the generous bound only catches a broken vectorisation
