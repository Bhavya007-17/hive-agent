"""scripts/a6_probe.py (Phase A6): the pure parts of the probe (no ROS), judged on bad cases first."""
import struct
import sys
import zlib
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import a6_probe  # noqa: E402

LINE = ("emulated truth t=12.34 | gripper_01 x=1.0000 y=1.0000 yaw=+0.0000 vl=+0.000 vr=+0.000 pwm=0/0 blocked=0 | "
        "lidar_01 x=0.5512 y=1.4987 yaw=-0.0123 vl=+0.160 vr=-0.158 pwm=120/-118 blocked=1")


def test_truth_line_of_the_car_only():
    event = a6_probe.truth_event(LINE, "lidar_01", 1000.5)
    assert event == {"src": "truth", "ts": 1000.5, "t": 12.34, "x": 0.5512, "y": 1.4987, "yaw": -0.0123,
                     "vl": 0.16, "vr": -0.158, "blocked": True}


@pytest.mark.parametrize("line", ["", "emu_ctl.py: no reply", LINE.replace("lidar_01", "lidar_02"),
                                  "emulated truth t=1.00 | lidar_01 x=nan y=1 yaw=0 vl=0 vr=0 pwm=0/0 blocked=0"])
def test_truth_line_without_the_car_is_none(line):
    assert a6_probe.truth_event(line, "lidar_01", 1.0) is None


def test_grid_counts_split_unknown_free_occupied():
    assert a6_probe.grid_counts([-1, -1, 0, 10, 64, 65, 100]) == {"unknown": 2, "free": 3, "occupied": 2}


def _chunks(data):
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    out, i = [], 8
    while i < len(data):
        n, kind = struct.unpack(">I4s", data[i:i + 8])
        body = data[i + 8:i + 8 + n]
        assert struct.unpack(">I", data[i + 8 + n:i + 12 + n])[0] == zlib.crc32(kind + body)
        out.append((kind, body))
        i += 12 + n
    return out


def test_png_is_a_valid_rgb_image_of_the_size():
    rows = [[(255, 0, 0), (0, 255, 0), (0, 0, 255)], [(0, 0, 0), (9, 9, 9), (255, 255, 255)]]
    chunks = _chunks(a6_probe.png_bytes(rows))
    assert [k for k, _ in chunks] == [b"IHDR", b"IDAT", b"IEND"]
    w, h, depth, color = struct.unpack(">IIBB", chunks[0][1][:10])
    assert (w, h, depth, color) == (3, 2, 8, 2)
    raw = zlib.decompress(chunks[1][1])
    assert len(raw) == h * (1 + 3 * w) and raw[0] == 0 and raw[1:4] == bytes((255, 0, 0))


def test_png_refuses_ragged_rows():
    with pytest.raises(ValueError):
        a6_probe.png_bytes([[(0, 0, 0)], [(0, 0, 0), (1, 1, 1)]])


def test_map_image_is_flipped_so_north_is_up_and_scaled():
    # a 2 x 2 grid, row 0 = the bottom (y = origin): occupied at (0, 0) only
    rows = a6_probe.map_rows([100, 0, -1, 0], 2, 2, scale=2)
    assert len(rows) == 4 and len(rows[0]) == 4
    assert rows[3][0] == a6_probe.OCCUPIED_RGB and rows[0][0] == a6_probe.UNKNOWN_RGB
    assert rows[3][3] == a6_probe.FREE_RGB


def test_tf_summary_rates_static_and_two_parents():
    records = [("tf", "map", "odom", 100.0 + i * 0.02) for i in range(51)]
    records += [("tf", "odom", "base_footprint", 100.0 + i * 0.1) for i in range(11)]
    records += [("tf_static", "base_footprint", "base_link", 100.0), ("tf_static", "base_link", "laser", 100.0)]
    links = {(k["parent"], k["child"]): k for k in a6_probe.tf_links(records)}
    assert links[("map", "odom")] == {"parent": "map", "child": "odom", "static": False, "count": 51, "hz": 50.0}
    assert links[("odom", "base_footprint")]["hz"] == 10.0
    assert links[("base_link", "laser")] == {"parent": "base_link", "child": "laser", "static": True, "count": 1,
                                             "hz": None}


def test_a_link_on_tf_is_dynamic_even_if_also_static():
    records = [("tf_static", "base_footprint", "base_link", 1.0)] + \
              [("tf", "base_footprint", "base_link", 1.0 + i * 0.1) for i in range(3)]
    (link,) = a6_probe.tf_links(records)
    assert link["static"] is False and link["count"] == 3


def test_rate_of_one_message_is_zero():
    assert a6_probe.rate([5.0]) == 0.0 and a6_probe.rate([]) == 0.0 and a6_probe.rate([1.0, 1.5, 2.0]) == 2.0


def test_goal_id_is_hex():
    assert a6_probe.goal_id(bytes(range(16))) == "000102030405060708090a0b0c0d0e0f"
