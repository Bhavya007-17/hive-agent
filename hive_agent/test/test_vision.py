"""HSV blob detection of inspect_area (hive_agent.skills.vision), on synthetic BGR images.

The four cases the phase names come first: a red square on noise is found; a blob below the floor area is
ignored; brown and grey are not red; hue 178 is still red (red is two hue bands OR'd). They run with a test
profile and again with the red profile of arena/arena.laptop.yaml, so the shipped thresholds pass them too."""
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from hive_agent.skills import vision

ROOT = Path(__file__).resolve().parents[2]
RED = vision.HsvProfile(hue=((0, 10), (170, 179)), s_min=120, v_min=70)
W, H = 320, 240
WHOLE = ((0, 0), (W - 1, 0), (W - 1, H - 1), (0, H - 1))


def laptop_red():
    data = yaml.safe_load((ROOT / "arena" / "arena.laptop.yaml").read_text(encoding="utf-8"))
    raw = data["perception"]["inspect_area"]["hsv_profiles"]["red"]
    return vision.HsvProfile(hue=tuple(tuple(b) for b in raw["hue"]), s_min=raw["s_min"], v_min=raw["v_min"])


PROFILES = [pytest.param(RED, id="test-profile"), pytest.param("laptop", id="arena-laptop")]


def profile_of(p):
    return laptop_red() if p == "laptop" else p


def noise(seed=1):
    rng = np.random.default_rng(seed)
    return rng.integers(90, 160, size=(H, W, 3), dtype=np.uint8)  # grey-ish noise: low saturation


def hsv_bgr(h, s, v):
    return tuple(int(c) for c in cv2.cvtColor(np.uint8([[[h, s, v]]]), cv2.COLOR_HSV2BGR)[0, 0])


def square(img, x, y, size, bgr):
    out = img.copy()
    out[y:y + size, x:x + size] = bgr
    return out


@pytest.mark.parametrize("p", PROFILES)
def test_red_square_on_noise_is_found(p):
    img = square(noise(), 100, 80, 20, (35, 30, 215))  # BGR of rgb [215, 30, 35]
    blobs = vision.find_blobs(img, WHOLE, profile_of(p), kernel_px=3, min_blob_px=50)
    assert len(blobs) == 1
    b = blobs[0]
    assert b.centroid_px == pytest.approx((109.5, 89.5), abs=0.6)
    assert b.area_px == pytest.approx(400, rel=0.1)
    assert b.contact_px[1] == pytest.approx(99, abs=1)
    assert 0.9 <= b.confidence <= 1.0


@pytest.mark.parametrize("p", PROFILES)
def test_blob_below_the_floor_is_ignored(p):
    img = square(noise(), 100, 80, 6, (35, 30, 215))  # 36 px
    assert vision.find_blobs(img, WHOLE, profile_of(p), kernel_px=3, min_blob_px=50) == []
    # the same blob counts once the floor is below its area: the floor, not the colour, removed it
    assert len(vision.find_blobs(img, WHOLE, profile_of(p), kernel_px=3, min_blob_px=20)) == 1


@pytest.mark.parametrize("p", PROFILES)
@pytest.mark.parametrize("bgr", [(70, 110, 150), (118, 120, 120), (60, 80, 110)], ids=["brown", "grey", "dark-brown"])
def test_brown_and_grey_are_not_red(p, bgr):
    img = square(noise(), 100, 80, 30, bgr)
    assert vision.find_blobs(img, WHOLE, profile_of(p), kernel_px=3, min_blob_px=50) == []


@pytest.mark.parametrize("p", PROFILES)
def test_hue_178_is_still_red(p):
    img = square(noise(), 100, 80, 20, hsv_bgr(178, 200, 200))
    assert len(vision.find_blobs(img, WHOLE, profile_of(p), kernel_px=3, min_blob_px=50)) == 1
    img = square(noise(), 100, 80, 20, hsv_bgr(2, 200, 200))
    assert len(vision.find_blobs(img, WHOLE, profile_of(p), kernel_px=3, min_blob_px=50)) == 1


def test_one_band_alone_misses_the_wrapped_red():
    low_only = vision.HsvProfile(hue=((0, 10),), s_min=120, v_min=70)
    img = square(noise(), 100, 80, 20, hsv_bgr(178, 200, 200))
    assert vision.find_blobs(img, WHOLE, low_only, kernel_px=3, min_blob_px=50) == []


def test_saturation_and_value_floors():
    pale = square(noise(), 100, 80, 20, hsv_bgr(0, 60, 220))
    dark = square(noise(), 100, 80, 20, hsv_bgr(0, 220, 40))
    for img in (pale, dark):
        assert vision.find_blobs(img, WHOLE, RED, kernel_px=3, min_blob_px=50) == []


def test_crop_to_the_area_polygon():
    img = square(square(noise(), 20, 20, 20, (35, 30, 215)), 200, 150, 20, (35, 30, 215))
    right = ((150, 100), (300, 100), (300, 230), (150, 230))
    blobs = vision.find_blobs(img, right, RED, kernel_px=3, min_blob_px=50)
    assert [round(b.centroid_px[0]) for b in blobs] == [210]


def test_blobs_are_ordered_left_to_right():
    img = noise()
    for x in (250, 30, 140):
        img = square(img, x, 100, 20, (35, 30, 215))
    xs = [b.centroid_px[0] for b in vision.find_blobs(img, WHOLE, RED, kernel_px=3, min_blob_px=50)]
    assert xs == sorted(xs) and len(xs) == 3


def test_opening_removes_speckle_and_closing_fills_holes():
    rng = np.random.default_rng(3)
    img = noise()
    ys, xs = rng.integers(0, H, 300), rng.integers(0, W, 300)
    img[ys, xs] = (35, 30, 215)  # single red pixels: speckle
    holed = square(img, 100, 80, 24, (35, 30, 215))
    holed[91, 111] = (120, 120, 120)
    blobs = vision.find_blobs(holed, WHOLE, RED, kernel_px=3, min_blob_px=50)
    assert len(blobs) == 1 and blobs[0].area_px == pytest.approx(576, rel=0.1)


def test_polygon_area_and_locate_picks_the_smallest_containing_polygon():
    big = ((0, 0), (100, 0), (100, 100), (0, 100))
    small = ((40, 40), (60, 40), (60, 60), (40, 60))
    assert vision.polygon_area_px(big) == pytest.approx(10000)
    polys = {"work_area": big, "pickup_zone": small}
    assert vision.locate((50, 50), polys) == "pickup_zone"
    assert vision.locate((10, 10), polys) == "work_area"
    assert vision.locate((150, 150), polys) is None


@pytest.mark.parametrize("bad", [
    dict(hue=(), s_min=1, v_min=1), dict(hue=((10, 5),), s_min=1, v_min=1), dict(hue=((0, 180),), s_min=1, v_min=1),
    dict(hue=((0, 10),), s_min=-1, v_min=1), dict(hue=((0, 10),), s_min=1, v_min=256),
])
def test_bad_profiles_are_refused(bad):
    with pytest.raises(ValueError):
        vision.HsvProfile(**bad)


def test_bad_inputs_are_refused():
    with pytest.raises(ValueError):
        vision.find_blobs(noise(), ((0, 0), (5, 5)), RED, kernel_px=3, min_blob_px=50)  # 2 vertices
    with pytest.raises(ValueError):
        vision.find_blobs(noise()[:, :, 0], WHOLE, RED, kernel_px=3, min_blob_px=50)  # not BGR
    with pytest.raises(ValueError):
        vision.find_blobs(noise(), WHOLE, RED, kernel_px=0, min_blob_px=50)
    with pytest.raises(ValueError):
        vision.find_blobs(noise(), WHOLE, RED, kernel_px=3, min_blob_px=0)
