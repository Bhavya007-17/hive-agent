"""B2 perception core (hive_agent/hive_agent/perception/core.py): frames in, state / detect / track out, no ROS."""
import json
from pathlib import Path

import numpy as np
import pytest

from hive_agent.perception import core, detector
from test_perception import two_blocks_scene


class Clock:
    def __init__(self, t=1000.0):
        self.t = t

    def __call__(self):
        return self.t


def params(tmp_path, k, **over):
    cfg = {"inner_frac": 0.5, "colour_share": 0.5, "stride_px": 2, "floor_tol_m": 0.01, "floor_iterations": 150,
           "floor_max_tilt_deg": 30.0, "floor_min_inlier_share": 0.15, "floor_max_points": 3000,
           "sanity_rows_frac": 0.1, "sanity_rel_tol": 0.02, "sanity_min_row_valid": 0.5, "sector_deg": 5.0, "floor_clear_m": 0.03,
           "head_clear_m": 0.05, "width_m": 0.22}
    p = {"robot_id": "cam", "profile": "laptop",
         "image": {"frame_id": "cam", "width": k.width, "height": k.height, "encoding": "rgb8", "rate_hz": 5.0,
                   "depth_encoding": "16UC1"},
         "backend": {"name": "emulated_color", "emulated": True, "weights": None, "min_area_px": 10},
         "tracker": {"kind": "csrt", "reseed_s": 1.0, "min_iou": 0.3}, "state_hz": 5, "config": cfg,
         "runs_dir": str(tmp_path / "runs")}
    p.update(over)
    return p


def k_list(k):
    return [k.fx, 0, k.cx, 0, k.fy, k.cy, 0, 0, 1]


def fed_core(tmp_path, info_frame="cam"):
    k, rgb, d, _ = two_blocks_scene()
    clock = Clock()
    c = core.PerceptionCore(params(tmp_path, k), detector.make_detector("emulated_color", "laptop", min_area_px=10),
                            clock=clock, rng=np.random.default_rng(1))
    c.on_info(k.width, k.height, k_list(k), info_frame)
    mm = np.rint(d * 1000).astype(np.uint16)
    for i in range(3):
        c.on_depth(999.0 + 0.2 * i, mm)
        clock.t = 999.05 + 0.2 * i
        assert c.on_color(999.0 + 0.2 * i, rgb)
    return c, clock, k, rgb, d


def test_decode_image_rgb_bgr_and_depth():
    rgb = np.arange(2 * 3 * 3, dtype=np.uint8).reshape(2, 3, 3)
    padded = np.zeros((2, 12), np.uint8)
    padded[:, :9] = rgb.reshape(2, 9)                       # step 12 > 9: row padding is dropped
    assert (core.decode_image(padded.tobytes(), "rgb8", 3, 2, 12, False) == rgb).all()
    assert (core.decode_image(rgb.tobytes(), "bgr8", 3, 2, 9, False) == rgb[..., ::-1]).all()
    depth = np.array([[1, 2], [3, 65535]], np.uint16)
    assert (core.decode_image(depth.tobytes(), "16UC1", 2, 2, 4, False) == depth).all()
    assert (core.decode_image(depth.byteswap().tobytes(), "16UC1", 2, 2, 4, True) == depth).all()
    with pytest.raises(ValueError, match="encoding"):
        core.decode_image(b"", "yuv422", 1, 1, 2, False)


def test_a_colour_frame_pairs_only_with_a_depth_within_one_frame_period(tmp_path):
    k, rgb, d, _ = two_blocks_scene()
    clock = Clock(20.0)
    c = core.PerceptionCore(params(tmp_path, k), detector.make_detector("emulated_color", "laptop", min_area_px=10),
                            clock=clock)
    zeros = np.zeros(d.shape, np.uint16)
    assert not c.on_color(10.0, rgb)                  # no depth yet
    assert c.on_depth(10.0, zeros)                    # its depth lands after it: paired now
    assert not c.on_color(10.5, rgb)                  # 0.5 s > 1 / 5 Hz from any depth
    clock.t = 20.2
    assert c.on_depth(10.3, zeros)                    # a depth 0.2 s away pairs it ...
    pair, _ = c.newest_pair()
    assert (pair[0], pair[3]) == (10.5, pytest.approx(0.2))
    assert c.on_depth(10.5, zeros)                    # ... its own depth re-pairs it ...
    pair, _ = c.newest_pair()
    assert (pair[0], pair[3]) == (10.5, 0.0)
    assert not c.on_depth(10.45, zeros)               # ... and a farther one does not
    assert c.state()["fps"] == pytest.approx(5.0)     # 2 frames 0.2 s apart: counted once each


def test_unregistered_depth_is_refused_before_a_registered_one_answers(tmp_path):
    bad, _, _, _, _ = fed_core(tmp_path / "a", info_frame="depth_optical")
    state = bad.state()
    assert "not registered" in state["error"] and state["floor"] is None
    with pytest.raises(RuntimeError, match="not registered"):
        bad.detect("red block")
    good, clock, k, _, _ = fed_core(tmp_path / "b")
    state = good.state()
    assert state["error"] is None and state["fps"] == pytest.approx(5.0)
    assert state["floor"]["camera_height_m"] == pytest.approx(0.12, abs=0.003)
    assert state["sanity"]["ok"] and state["corridor_clear_m"] is not None
    assert state["frame_age_s"] == pytest.approx(0.05) and state["emulated"] is True


def test_detect_answers_with_ranges_labels_and_saved_images(tmp_path):
    c, clock, k, rgb, d = fed_core(tmp_path)
    result = c.detect("red block")
    assert result["emulated"] is True and result["backend"] == "emulated_color"
    assert [det["colour"]["name"] for det in result["detections"]] == ["red"]
    det = result["detections"][0]
    assert set(det) >= {"id", "label", "score", "bbox", "colour", "range_m", "bearing_deg", "xyz_cam", "frame_stamp"}
    assert det["frame_stamp"] == 999.4 and det["range_m"] > 0
    stem = Path(result["image"])
    assert stem.exists() and stem.with_suffix(".json").exists()
    assert Path(str(stem)[:-4] + ".raw.png").exists() and Path(str(stem)[:-4] + ".depth.png").exists()
    assert json.loads(stem.with_suffix(".json").read_text())["detections"][0]["id"] == det["id"]
    with pytest.raises(ValueError, match="noun phrase"):
        c.detect("red")


def test_track_follows_a_detection_and_reports_range_and_bearing(tmp_path):
    c, clock, k, rgb, d = fed_core(tmp_path)
    with pytest.raises(KeyError, match="no detection"):
        c.track_start("d9-0")
    det = c.detect("red block")["detections"][0]
    c.track_start(det["id"])
    mm = np.rint(d * 1000).astype(np.uint16)
    for i in range(3):
        c.on_depth(1000.0 + 0.2 * i, mm)
        assert c.on_color(1000.0 + 0.2 * i, rgb)
        c.step_track()
        c.step_track()                                 # the same frame again: not a second update
    t = c.state()["track"]
    assert t["state"] == "tracking" and t["id"] == det["id"] and t["updates"] == 3
    assert t["range_m"] == pytest.approx(det["range_m"], rel=0.05)
    assert t["bearing_deg"] == pytest.approx(det["bearing_deg"], abs=1.0)
    assert c.track_stop() == {"state": "stopped"} and c.state()["track"] is None
