"""B2 perception, pure parts: colour names, queries, depth median and geometry, floor fit and its sanity check,
free space, the tracker, the emulated detector and the query pipeline (hive_agent/hive_agent/perception)."""
import math

import cv2
import numpy as np
import pytest

from hive_agent.perception import color, depth, detector, freespace, pipeline, track
from perception_scenes import colour_image, depth_image, intrinsics, project

RNG = np.random.default_rng(7)


def patch(rgb, size=8):
    return np.full((size, size, 3), rgb, np.uint8)


# --- colour names -------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("rgb, name", [
    ((215, 30, 35), "red"), ((118, 16, 19), "red"),           # the emulator's red, lit and at the darkest shade
    ((255, 128, 0), "orange"), ((235, 205, 40), "yellow"), ((40, 170, 70), "green"), ((0, 200, 200), "cyan"),
    ((35, 70, 210), "blue"), ((120, 40, 200), "purple"), ((230, 60, 160), "pink"),
    ((150, 110, 70), "brown"), ((180, 140, 100), "brown"),     # the emulator's obstacle, cardboard
    ((10, 10, 12), "black"), ((240, 240, 238), "white"), ((120, 120, 118), "grey"), ((200, 205, 210), "white"),
])
def test_colour_naming_of_synthetic_patches(rgb, name):
    found = color.name_region(patch(rgb))
    assert (found.name, found.share) == (name, 1.0)


def test_dominant_colour_and_share_of_a_mixed_patch():
    img = patch((215, 30, 35), 10)
    img[:3] = (35, 70, 210)                       # 30 % blue on top
    found = color.name_region(img)
    assert (found.name, found.share, found.shares["blue"]) == ("red", 0.7, 0.3)
    assert color.colour_passes(found, "red")
    assert not color.colour_passes(found, "blue")  # blue is not the dominant colour


def test_name_region_of_no_pixels():
    assert color.name_region(np.zeros((0, 3), np.uint8)).name is None


def test_name_pixels_refuses_non_rgb():
    with pytest.raises(ValueError, match="RGB uint8"):
        color.name_pixels(np.zeros((4, 4), np.float32))


@pytest.mark.parametrize("text, colour, noun", [
    ("red box", "red", "box"), ("box", None, "box"), ("the big Red box", "red", "big box"),
    ("gray toy car", "grey", "toy car"), ("a blue box", "blue", "box"),
])
def test_query_parsing(text, colour, noun):
    q = color.parse_query(text)
    assert (q.colour, q.noun) == (colour, noun)


@pytest.mark.parametrize("text, expect", [("", "non-empty"), ("red", "no noun phrase"),
                                          ("red and blue box", "more than one colour"), (None, "non-empty")])
def test_bad_queries_are_refused(text, expect):
    with pytest.raises(ValueError, match=expect):
        color.parse_query(text)


def test_inner_box_is_half_width_and_height_centred():
    assert color.inner_box((10, 20, 50, 60), 0.5, 100, 100) == (20, 30, 40, 50)
    assert color.inner_box((-10, -10, 10, 10), 0.5, 100, 100) == (0, 0, 5, 5)  # clipped to the image


# --- depth --------------------------------------------------------------------------------------------------------

def test_depth_median_ignores_holes():
    d = np.zeros((40, 40), np.float32)
    d[10:30, 10:30] = 1.25
    d[15:25, 15:20] = 0.0          # holes inside the inner box
    d[16, 16] = np.nan
    d[22, 22] = np.inf
    d[0:10, :] = 0.3               # a near surface outside the inner box does not count
    found = depth.box_depth(d, (10, 10, 30, 30), 0.5)
    assert found.z_m == pytest.approx(1.25)
    assert 0 < found.valid_share < 1


def test_depth_of_a_box_without_valid_pixels_is_none_not_a_guess():
    found = depth.box_depth(np.zeros((40, 40), np.float32), (10, 10, 30, 30), 0.5)
    assert (found.z_m, found.valid_share) == (None, 0.0)


def test_depth_units_from_16uc1_millimetres():
    raw = np.array([[0, 1250, 65535]], np.uint16)
    np.testing.assert_allclose(depth.depth_to_metres(raw, "16UC1"), [[0.0, 1.25, 65.535]], rtol=1e-6)
    with pytest.raises(ValueError, match="encoding"):
        depth.depth_to_metres(raw, "rgb8")


def test_bearing_is_positive_to_the_left_and_xyz_follows_the_optical_frame():
    k = intrinsics(width=101, height=81, hfov_deg=90.0)     # fx = 50.5, cx = 50
    assert depth.bearing_deg(k.cx, k) == 0.0
    assert depth.bearing_deg(k.cx - k.fx, k) == pytest.approx(45.0)   # left of centre
    assert depth.bearing_deg(k.cx + k.fx, k) == pytest.approx(-45.0)
    x, y, z = depth.xyz_cam(k.cx + k.fx, k.cy - k.fy, 2.0, k)
    assert (x, y, z) == pytest.approx((2.0, -2.0, 2.0))


def test_intrinsics_from_k_and_registration_check():
    k = depth.Intrinsics.from_k(424, 240, [302.8, 0, 212.3, 0, 302.6, 130.0, 0, 0, 1], "colour")
    assert k.hfov_deg == pytest.approx(2 * math.degrees(math.atan(212 / 302.8)))
    assert k.same_geometry(depth.Intrinsics.from_k(424, 240, [302.9, 0, 212.3, 0, 302.6, 130.0, 0, 0, 1], "colour"))
    assert not k.same_geometry(depth.Intrinsics.from_k(424, 240, k_list := [302.8, 0, 212.3, 0, 302.6, 130, 0, 0, 1],
                                                       "depth"))   # another frame: not registered
    assert not k.same_geometry(depth.Intrinsics.from_k(480, 270, k_list, "colour"))


@pytest.mark.parametrize("height_m, pitch_deg", [(0.12, 12.0), (0.20, 0.0), (0.15, 25.0)])
def test_floor_fit_recovers_camera_height_and_tilt(height_m, pitch_deg):
    k = intrinsics()
    d = depth_image(k, height_m=height_m, pitch_deg=pitch_deg,
                    boxes=[((1.0, 1.3), (-0.15, 0.15), (0.0, 0.3))])
    pts, _, _ = depth.points(d, k, 2)
    floor = depth.fit_floor(pts, tol_m=0.01, iterations=200, max_tilt_deg=30.0, min_inlier_share=0.2,
                            rng=np.random.default_rng(1), max_points=3000)
    assert floor.camera_height_m == pytest.approx(height_m, abs=0.003)
    assert floor.tilt_deg == pytest.approx(pitch_deg, abs=0.5)


def test_floor_fit_counts_its_share_among_the_points_below_the_camera():
    """B3, the real camera car facing an open room: most points are above the camera (a wall 2 m off filling the view
    above the floor) and the nearest floor gives no depth (under the sensor's minimum range, about 0.18 m on the real
    D4xx; 0.25 m here); the floor is still most of what lies below the camera, and is found."""
    k = intrinsics()
    d = depth_image(k, height_m=0.08, pitch_deg=3.0, boxes=[((2.0, 2.2), (-6.0, 6.0), (0.0, 4.0))])
    d[d < 0.25] = 0.0
    pts, _, _ = depth.points(d, k, 2)
    floor = depth.fit_floor(pts, tol_m=0.01, iterations=200, max_tilt_deg=30.0, min_inlier_share=0.5,
                            rng=np.random.default_rng(1), max_points=3000)
    assert floor is not None and floor.camera_height_m == pytest.approx(0.08, abs=0.003)
    on_floor = np.count_nonzero(np.abs(pts @ np.array(floor.normal) + floor.camera_height_m) < 0.01)
    assert on_floor / len(pts) < 0.5 <= floor.inlier_share   # under half of all points, over half of those below


def test_points_above_the_camera_change_nothing_in_the_floor_fit():
    """B3: drawn from all points, the real car's open room (78 % above the camera) left RANSAC without a pure floor
    triple in about 30 % of frames, and wrong planes hid toy cars 0.72 m ahead. The fit only reads the points below
    the optical centre: five more copies of everything above it give the very same floor."""
    k = intrinsics()
    d = depth_image(k, height_m=0.08, pitch_deg=3.0, boxes=[((2.0, 2.2), (-6.0, 6.0), (0.0, 4.0)),
                                                            ((0.7, 0.8), (-0.1, 0.1), (0.0, 0.05))])
    d[d < 0.25] = 0.0
    pts, _, _ = depth.points(d, k, 2)
    above = pts[pts[:, 1] <= 0]
    more = np.concatenate([pts] + [above + np.array([0.0, 0.0, 0.01 * i]) for i in range(1, 6)])
    kw = dict(tol_m=0.01, iterations=150, max_tilt_deg=30.0, min_inlier_share=0.15, max_points=3000)
    a = depth.fit_floor(pts, rng=np.random.default_rng(1), **kw)
    b = depth.fit_floor(more, rng=np.random.default_rng(1), **kw)
    assert a is not None and a == b and a.camera_height_m == pytest.approx(0.08, abs=0.003)


def test_floor_fit_keeps_to_the_cameras_known_height():
    """B3, the real camera car (camera 0.050 m up): far clutter below the optical centre formed a level 'floor' 0.23 m
    below the camera with as many inliers as the thin band of real floor; the floor ahead then read as an obstacle.
    With the body's camera height known, only candidates within height_tol_m of it are the floor."""
    k = intrinsics()
    d = depth_image(k, height_m=0.05, pitch_deg=2.0, boxes=[((2.0, 2.2), (-6.0, 6.0), (0.0, 4.0))])
    d[d < 0.25] = 0.0
    pts, _, _ = depth.points(d, k, 1)
    floor_pts = pts[pts[:, 1] > 0]                                                    # 3040 floor points
    xs, zs = np.meshgrid(np.linspace(-1.5, 1.5, 60), np.linspace(2.5, 4.0, 40))
    distractor = np.column_stack([xs.ravel(), np.full(xs.size, 0.23), zs.ravel()])   # level, 0.23 m below the camera
    scene = np.concatenate([floor_pts, distractor, distractor + [0.0, 0.004, 0.0]])  # 4800: more than the floor
    kw = dict(tol_m=0.02, iterations=300, max_tilt_deg=30.0, min_inlier_share=0.15, max_points=20000)
    near = floor_pts[floor_pts[:, 2] < 0.6]                    # the floor within the bumper's reach

    def near_floor_as_obstacle(fl):                             # higher than perception.freespace.floor_clear_m
        return int(np.count_nonzero(near @ np.array(fl.normal) + fl.camera_height_m > 0.03))
    unknown = depth.fit_floor(scene, rng=np.random.default_rng(1), **kw)
    assert unknown is not None and unknown.camera_height_m == pytest.approx(0.23, abs=0.01)   # the distractor wins
    assert near_floor_as_obstacle(unknown) == len(near) > 0      # every near floor point an obstacle: the car's case
    known = depth.fit_floor(scene, rng=np.random.default_rng(1), expected_height_m=0.05, height_tol_m=0.03, **kw)
    assert known is not None and abs(known.camera_height_m - 0.05) <= 0.03
    assert near_floor_as_obstacle(known) == 0


def test_floor_fit_refuses_a_wall_only_scene():
    k = intrinsics()
    v, u = np.mgrid[0:k.height, 0:k.width]
    pts, _, _ = depth.points(np.full((k.height, k.width), 1.5, np.float32), k, 2)   # a wall facing the camera
    assert depth.fit_floor(pts, tol_m=0.01, iterations=200, max_tilt_deg=30.0, min_inlier_share=0.2,
                           rng=np.random.default_rng(1), max_points=3000) is None


def test_depth_sanity_check_refuses_a_scaled_depth_then_passes_the_true_one():
    k = intrinsics()
    true = depth_image(k, height_m=0.15, pitch_deg=10.0)
    floor = depth.Floor(tuple(np.array([0, -math.cos(math.radians(10)), -math.sin(math.radians(10))])), 0.15,
                        1.0, 1, 10.0)
    bad = depth.floor_depth_check(true * 1.05, k, floor, rows_frac=0.1, rel_tol=0.02, stride=2, min_row_valid=0.5)
    assert not bad["ok"] and bad["median_rel_err"] == pytest.approx(0.05, abs=1e-3)
    good = depth.floor_depth_check(true, k, floor, rows_frac=0.1, rel_tol=0.02, stride=2, min_row_valid=0.5)
    assert good["ok"] and good["median_rel_err"] < 1e-3 and good["rows_skipped"] <= 1


def test_depth_sanity_check_skips_bottom_rows_nearer_than_the_sensor_reaches():
    """B2 on camera_01: the bottom quarter of the image is closer than the RealSense's minimum range (no depth)."""
    k = intrinsics()
    true = depth_image(k, height_m=0.15, pitch_deg=10.0)
    true[int(k.height * 0.75):] = 0.0
    floor = depth.Floor(tuple(np.array([0, -math.cos(math.radians(10)), -math.sin(math.radians(10))])), 0.15,
                        1.0, 1, 10.0)
    check = lambda d, **kw: depth.floor_depth_check(d, k, floor, rows_frac=0.1, rel_tol=0.02, stride=2,  # noqa: E731
                                                    **{"min_row_valid": 0.5, **kw})
    bad = check(true * 1.05)
    assert not bad["ok"] and bad["median_rel_err"] == pytest.approx(0.05, abs=1e-3)   # still judged, a band higher
    good = check(true)
    assert good["ok"] and good["rows_to"] < k.height * 0.75 and good["rows_skipped"] >= k.height * 0.25 - 2
    assert good["rows_to"] - good["rows_from"] + 1 <= k.height * 0.1
    none = check(np.zeros_like(true))
    assert not none["ok"] and none["pixels"] == 0 and "no row has depth" in none["why"]
    sparse = true.copy()
    sparse[:, ::3] = 0.0                                    # every row has depth on 2/3 of its pixels
    assert check(sparse, min_row_valid=0.7)["rows_from"] is None and check(sparse)["ok"]


# --- free space ---------------------------------------------------------------------------------------------------

def scene_floor(k, d):
    pts, _, _ = depth.points(d, k, 1)
    return pts, depth.fit_floor(pts, tol_m=0.01, iterations=200, max_tilt_deg=30.0, min_inlier_share=0.2,
                                rng=np.random.default_rng(3), max_points=4000)


def test_free_space_on_a_synthetic_floor_with_a_box_ahead():
    k = intrinsics(width=200, height=150)
    d = depth_image(k, height_m=0.15, pitch_deg=10.0, boxes=[((1.0, 1.3), (-0.1, 0.1), (0.0, 0.2))])
    pts, floor = scene_floor(k, d)
    free = freespace.free_space(pts, floor, hfov_deg=k.hfov_deg, sector_deg=5.0, floor_clear_m=0.03,
                                head_clear_m=0.05, floor_tol_m=0.01, width_m=0.22)
    by_bearing = {s["bearing_deg"]: s for s in free.sectors}
    assert by_bearing[2.5]["nearest_m"] == pytest.approx(1.0, abs=0.03)
    assert by_bearing[-2.5]["nearest_m"] == pytest.approx(1.0, abs=0.03)
    assert by_bearing[-32.5]["nearest_m"] is None and by_bearing[-32.5]["floor_seen_m"] > 1.0  # clear off to the side
    assert free.corridor["limited_by"] == "obstacle"
    assert free.corridor_clear_m == pytest.approx(1.0, abs=0.03)
    assert len(free.sectors) == 14   # +-35 deg in 5 deg sectors


def test_free_space_ignores_what_passes_over_the_robot_and_the_floor_itself():
    k = intrinsics(width=200, height=150)
    # a shelf 0.25 m up (above camera height 0.15 + 0.05): not an obstacle; nothing else stands on the floor
    d = depth_image(k, height_m=0.15, pitch_deg=0.0, boxes=[((1.0, 1.5), (-0.5, 0.5), (0.25, 0.27))])
    pts, floor = scene_floor(k, d)
    free = freespace.free_space(pts, floor, hfov_deg=k.hfov_deg, sector_deg=5.0, floor_clear_m=0.03,
                                head_clear_m=0.05, floor_tol_m=0.01, width_m=0.22)
    assert free.obstacle_points == 0
    assert free.corridor["limited_by"] == "floor_seen" and free.corridor_clear_m > 2.0


def test_free_space_claims_nothing_where_no_floor_was_seen_and_no_corridor_without_a_width():
    k = intrinsics(width=200, height=150)
    d = depth_image(k, height_m=0.15, pitch_deg=10.0)
    pts, floor = scene_floor(k, d)
    d[:, 80:120] = 0.0      # a hole straight ahead: no data
    pts2, _, _ = depth.points(d, k, 1)
    free = freespace.free_space(pts2, floor, hfov_deg=k.hfov_deg, sector_deg=5.0, floor_clear_m=0.03,
                                head_clear_m=0.05, floor_tol_m=0.01, width_m=0.05)
    assert free.corridor == {"width_m": 0.05, "clear_m": 0.0, "nearest_obstacle_m": None, "floor_seen_m": None,
                             "limited_by": "no_data"}
    assert freespace.free_space(pts, floor, hfov_deg=k.hfov_deg, sector_deg=5.0, floor_clear_m=0.03,
                                head_clear_m=0.05, floor_tol_m=0.01, width_m=None).corridor is None


# --- tracker ------------------------------------------------------------------------------------------------------

def textured(h=180, w=240, seed=5):
    rng = np.random.default_rng(seed)
    base = cv2.resize(rng.integers(60, 200, (h // 8, w // 8, 3), dtype=np.uint8), (w, h),
                      interpolation=cv2.INTER_NEAREST)
    return base


def frame_with_box(bg, x, y, size=30):
    img = bg.copy()
    img[y:y + size, x:x + size] = (215, 30, 35)
    img[y + 8:y + 22, x + 8:x + 22] = (240, 240, 60)       # a pattern on the object
    return img


@pytest.mark.parametrize("kind, px_per_frame", [("csrt", 3), ("kcf", 1)])
def test_tracker_follows_a_moving_synthetic_box(kind, px_per_frame):
    # KCF loses this box at 3 px per frame (lost on frame 4) and lags 3 px at 2: CSRT is the default (DECISIONS B2)
    bg = textured()
    t = track.Tracker(kind, reseed_s=10.0, min_iou=0.3)
    x, y = 40, 60
    t.start(frame_with_box(bg, x, y), (x, y, x + 30, y + 30), 0.0)
    for step in range(1, 40):
        x, y = 40 + px_per_frame * step, 60 + step
        status = t.update(frame_with_box(bg, x, y))
        assert status.state == "tracking"
        cx, cy = (status.bbox[0] + status.bbox[2]) / 2, (status.bbox[1] + status.bbox[3]) / 2
        assert abs(cx - (x + 15)) <= 4 and abs(cy - (y + 15)) <= 4, (step, status.bbox, x, y)
    assert status.updates == 39


def test_tracker_reseed_takes_the_overlapping_detection_and_refuses_another_object():
    bg = textured()
    t = track.Tracker("csrt", reseed_s=0.5, min_iou=0.3)
    t.start(frame_with_box(bg, 40, 60), (40, 60, 70, 90), 0.0)
    t.update(frame_with_box(bg, 43, 61))
    assert not t.reseed_due(0.4) and t.reseed_due(0.5)
    far = (180, 20, 210, 50)
    status = t.reseed(frame_with_box(bg, 43, 61), [far], 0.5)       # only another object: lost, not re-anchored
    assert status.state == "lost" and "iou" in status.why
    assert t.update(frame_with_box(bg, 46, 62)).state == "lost"      # stays lost until a new start
    t.start(frame_with_box(bg, 46, 62), (46, 62, 76, 92), 1.0)
    status = t.reseed(frame_with_box(bg, 47, 62), [far, (45, 61, 76, 93)], 1.6)
    assert status.state == "tracking" and status.seeded_at == 1.6 and status.bbox == (45.0, 61.0, 76.0, 93.0)


def test_tracker_kind_and_box_are_checked():
    with pytest.raises(ValueError, match="kind"):
        track.Tracker("median_flow", 1.0, 0.3)
    with pytest.raises(ValueError, match="2 px"):
        track.Tracker("kcf", 1.0, 0.3).start(textured(), (10, 10, 11, 30), 0.0)


# --- detector and pipeline ----------------------------------------------------------------------------------------

class _Head:
    nc = 80


class _WorldModule:
    """The parts of an Ultralytics WorldModel the noun switch touches."""

    def __init__(self, encodes):
        self.model, self.txt_feats, self.names, self.encodes = [_Head()], None, None, encodes

    def get_text_pe(self, texts, cache_clip_model=False):
        assert cache_clip_model, "the text model must be built once, not on every noun"
        self.encodes.append(texts[0])
        return f"pe({texts[0]})"


class _Predictor:
    def __init__(self, encodes):
        self.model = type("AutoBackend", (), {})()
        self.model.model, self.model.names = _WorldModule(encodes), None


def _world(with_predictor):
    det = detector.YoloWorldDetector.__new__(detector.YoloWorldDetector)
    encodes = []
    det._model = type("YOLOWorld", (), {})()
    det._model.model = _WorldModule(encodes)
    det._model.predictor = _Predictor(encodes) if with_predictor else None
    det._noun, det._embeddings = None, {}
    return det, encodes


def test_a_noun_switch_reaches_the_predictor_copy_and_encodes_each_noun_once():
    det, encodes = _world(with_predictor=True)
    stale = det._model.predictor.model.model
    det._classes("box")
    # the bad case Ultralytics' own copy would be: a predictor still on the old embedding gives the old noun's boxes
    assert stale.txt_feats == "pe(box)" and stale.model[-1].nc == 1 and det._model.predictor.model.names == ["box"]
    det._classes("chair")
    det._classes("box")
    det._classes("box")
    assert encodes == ["box", "chair"]                       # each noun's embedding computed once, then kept
    for module in (det._model.model, stale):
        assert (module.txt_feats, module.names, module.model[-1].nc) == ("pe(box)", ["box"], 1)


def test_a_noun_switch_before_the_first_predict_sets_the_model_only():
    det, encodes = _world(with_predictor=False)
    det._classes("cup")
    assert (det._model.model.txt_feats, det._model.model.names, encodes) == ("pe(cup)", ["cup"], ["cup"])


def test_the_emulated_detector_is_refused_off_the_laptop_then_made_on_it():
    with pytest.raises(detector.DetectorRefused, match="only on the laptop"):
        detector.make_detector("emulated_color", "desktop", min_area_px=30)
    with pytest.raises(detector.DetectorRefused, match="unknown detector backend"):
        detector.make_detector("hsv", "laptop")
    made = detector.make_detector("emulated_color", "laptop", min_area_px=30)
    assert (made.backend, made.emulated) == ("emulated_color", True)


def two_blocks_scene():
    k = intrinsics(width=200, height=150)
    blocks = {"red": ((1.0, 1.1), (0.05, 0.15), (0.0, 0.1)), "blue": ((1.4, 1.5), (-0.25, -0.15), (0.0, 0.1))}
    d = depth_image(k, height_m=0.12, pitch_deg=12.0, boxes=list(blocks.values()))
    rgb = colour_image(k, d)
    d_floor = depth_image(k, height_m=0.12, pitch_deg=12.0)
    shades = {"red": (215, 30, 35), "blue": (35, 70, 210)}
    for name, box in blocks.items():
        alone = depth_image(k, height_m=0.12, pitch_deg=12.0, boxes=[box])
        rgb[(alone != d_floor) & (alone == d)] = shades[name]
    return k, rgb, d, blocks


def config(width_m=0.22):
    return pipeline.Config(inner_frac=0.5, stride_px=2, floor_tol_m=0.01, floor_iterations=200,
                           floor_max_tilt_deg=30.0, floor_min_inlier_share=0.2, floor_max_points=3000,
                           sanity_rows_frac=0.1, sanity_rel_tol=0.02, sanity_min_row_valid=0.5, sector_deg=5.0, floor_clear_m=0.03,
                           head_clear_m=0.05, width_m=width_m)


def test_emulated_detector_and_colour_check_find_the_red_block_with_its_range():
    k, rgb, d, blocks = two_blocks_scene()
    det = detector.make_detector("emulated_color", "laptop", min_area_px=10)
    passed, rejected = pipeline.run_query(color.parse_query("red block"), rgb, d, k, det, config(), "q1")
    assert len(passed) == 1 and len(rejected) == 1
    red = passed[0]
    assert red["colour"]["name"] == "red" and red["label"] == "block" and red["id"] == "q1-" + red["id"][-1]
    assert "not red" in rejected[0]["rejected"]
    # range: from the camera (0, 0, 0.12) to the block's front face centre region (x 1.0, y 0.1, z ~0.05)
    assert red["range_m"] == pytest.approx(math.dist((0, 0, 0.12), (1.0, 0.1, 0.05)), rel=0.04)
    assert red["bearing_deg"] > 0           # the red block is left of centre (world +y)
    both, none = pipeline.run_query(color.parse_query("block"), rgb, d, k, det, config(), "q2")
    assert len(both) == 2 and none == []    # without a colour word every box passes


def test_query_on_unregistered_sizes_is_refused():
    k, rgb, d, _ = two_blocks_scene()
    det = detector.make_detector("emulated_color", "laptop", min_area_px=10)
    with pytest.raises(ValueError, match="registered"):
        pipeline.run_query(color.parse_query("red block"), rgb, d[:-1], k, det, config(), "q")


def test_depth_state_of_a_scene_carries_floor_sanity_and_free_space():
    k, _, d, _ = two_blocks_scene()
    state = pipeline.depth_state(d, k, config(), np.random.default_rng(2))
    assert state["floor"]["ok"] and state["floor"]["camera_height_m"] == pytest.approx(0.12, abs=0.003)
    assert state["floor"]["tilt_deg"] == pytest.approx(12.0, abs=0.5)
    assert state["sanity"]["ok"]
    assert state["free"]["corridor"]["limited_by"] in ("obstacle", "floor_seen")
    nothing = pipeline.depth_state(np.zeros_like(d), k, config(), np.random.default_rng(2))
    assert nothing["floor"]["ok"] is False and nothing["free"] is None


def _patches(*rgbs, size=40):
    """One row of flat square patches on a grey floor (RGB uint8)."""
    img = np.full((size + 20, (size + 20) * len(rgbs), 3), 128, dtype=np.uint8)
    for i, rgb in enumerate(rgbs):
        img[10:10 + size, i * (size + 20) + 10:i * (size + 20) + 10 + size] = rgb
    return img


def test_the_emulated_detector_boxes_only_regions_at_least_s_min_saturated():
    """B4's laptop gate: the gripper car's ASSUMED dull red body (90, 50, 50: S 113) was the only "red box" in view
    and the model approached it. The arena's object colours are vivid (S >= 195); car bodies and the crate are not."""
    red, red_shaded = (215, 30, 35), (161, 22, 26)            # the arena's red, and at the texture's 0.75 shade
    gripper, lidar, crate = (90, 50, 50), (50, 55, 90), (150, 110, 70)
    img = _patches(red, red_shaded, gripper, lidar, crate)
    every = detector.make_detector("emulated_color", "laptop", min_area_px=10).detect(img, "box")
    assert len(every) == 5                                      # no floor: every chromatic region is a candidate
    vivid = detector.make_detector("emulated_color", "laptop", min_area_px=10, s_min=150).detect(img, "box")
    assert sorted(b.bbox[0] for b in vivid) == [10.0, 70.0]     # the two red patches only
    with pytest.raises(ValueError, match="s_min"):
        detector.make_detector("emulated_color", "laptop", min_area_px=10, s_min=300)

