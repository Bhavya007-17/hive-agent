"""B5: the lidar body's calibration math (hive_agent.calib.lidar) on synthetic steps with a known mount."""
import math

import numpy as np
import pytest

from hive_agent.calib import lidar as cl

B = 0.14


def rot(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s], [s, c]])


def laser_steps(p, yaw, v_sign=1, side=1, noise=0.0, rng=None):
    """Straight and pivot laser displacements of a body whose laser sits at p (base) with yaw."""
    rng = rng or np.random.default_rng(0)
    straight, pivots = [], []
    for cmd_sign, d in ((1, 0.08), (-1, 0.08), (1, 0.15), (-1, 0.15)):
        db = np.array([v_sign * cmd_sign * d, 0.0])
        dl = rot(-yaw) @ db + rng.normal(0, noise, 2)
        straight.append((cmd_sign, float(dl[0]), float(dl[1])))
    c = np.array([0.0, side * B / 2])
    for th in (0.3, -0.3, 0.5, -0.5):
        db = (rot(th) - np.eye(2)) @ (np.array(p) - c)
        dl = rot(-yaw) @ db + rng.normal(0, noise, 2)
        pivots.append((float(dl[0]), float(dl[1]), th))
    return straight, pivots


def test_displacement_in_the_reference_frame():
    dx, dy, da = cl.displacement((1.0, 1.0, math.pi / 2), (1.0, 2.0, math.pi / 2 + 0.1))
    assert dx == pytest.approx(1.0) and dy == pytest.approx(0.0, abs=1e-12) and da == pytest.approx(0.1)


@pytest.mark.parametrize("yaw", [0.0, 1.2, -2.8, math.pi])
@pytest.mark.parametrize("v_sign", [1, -1])
@pytest.mark.parametrize("side", [1, -1])
def test_mount_recovered(yaw, v_sign, side):
    p = (0.195, 0.007)
    straight, pivots = laser_steps(p, yaw, v_sign, side)
    m = cl.solve_mount(straight, pivots, B, ahead_sign=1)
    assert m.v_sign == v_sign and m.pivot_side == side
    assert m.x_m == pytest.approx(0.195, abs=1e-6) and m.y_m == pytest.approx(0.007, abs=1e-6)
    assert abs(cl.wrap(m.yaw_rad - yaw)) < 1e-6


def test_mount_with_noise():
    rng = np.random.default_rng(3)
    straight, pivots = laser_steps((0.195, 0.0), 0.7, noise=0.003, rng=rng)
    m = cl.solve_mount(straight, pivots, B, ahead_sign=1)
    assert m.x_m == pytest.approx(0.195, abs=0.02) and abs(m.y_m) < 0.02
    assert abs(cl.wrap(m.yaw_rad - 0.7)) < 0.06


def test_lidar_behind_the_axle():
    straight, pivots = laser_steps((-0.10, 0.0), 0.3)
    m = cl.solve_mount(straight, pivots, B, ahead_sign=-1)
    assert m.x_m == pytest.approx(-0.10, abs=1e-6) and m.v_sign == 1


def test_refusals():
    straight, pivots = laser_steps((0.195, 0.0), 0.0)
    with pytest.raises(cl.MountError, match="no straight step"):
        cl.solve_mount([], pivots, B, 1)
    with pytest.raises(cl.MountError, match="no pivot step"):
        cl.solve_mount(straight, [(0.01, 0.0, 0.05)], B, 1)
    with pytest.raises(cl.MountError, match="ahead_sign"):
        cl.solve_mount(straight, pivots, B, 0)
    # a turn about the axle midpoint (not one wheel): the lidar would sit b/2 off the centreline on both sides
    c = np.zeros(2)
    centre_pivots = [tuple((rot(-0.0) @ ((rot(th) - np.eye(2)) @ (np.array([0.195, 0.0]) - c))).tolist()) + (th,)
                     for th in (0.3, -0.3)]
    with pytest.raises(cl.MountError, match="not one wheel"):
        cl.solve_mount(straight, centre_pivots, B, 1)


def test_clearance():
    clear, nearest, n = cl.clearance([0.1, 0.5, float("inf"), 2.0], 0.15, 12.0, 0.31)
    assert nearest == 0.5 and n == 2 and clear == pytest.approx(0.19)
    assert cl.clearance([float("nan")] * 3, 0.15, 12.0, 0.31) == (None, None, 0)


@pytest.mark.parametrize("v_sign", [1, -1])
def test_mount_on_the_axle_by_known_yaw(v_sign):
    straight, pivots = laser_steps((0.0, 0.0), math.pi, v_sign=v_sign)
    m = cl.solve_mount(straight, pivots, B, yaw_hint=math.pi)
    assert m.v_sign == v_sign and abs(m.x_m) < 1e-6 and abs(m.y_m) < 1e-6
    assert abs(cl.wrap(m.yaw_rad - math.pi)) < 1e-6


def test_cad_lidar_of_the_real_urdf():
    from pathlib import Path
    urdf = Path(__file__).resolve().parents[2] / "hive_description" / "urdf" / "hive_lidar_car.urdf"
    link, (x, y), ahead, track = cl.cad_lidar(urdf.read_text())
    assert link == "lidar_mount_link" and ahead == 1 and track == pytest.approx(0.14)
    assert x == pytest.approx(0.195) and y == pytest.approx(0.007)


def test_cad_reach_of_the_real_urdf():
    from pathlib import Path
    urdf = Path(__file__).resolve().parents[2] / "hive_description" / "urdf" / "hive_lidar_car.urdf"
    # rear at -0.1575 (wheels -0.125 less 0.0325), front -0.1575 + 0.2635 = 0.106, y +-0.0835; lidar (0.07, 0.007)
    assert cl.cad_reach(urdf.read_text(), 0.2635, 0.167) == pytest.approx(math.hypot(0.2275, 0.0905), abs=1e-4)


def test_self_mask_and_moved():
    rng = np.random.default_rng(0)
    scans = []
    for _ in range(10):
        r = np.full(360, 1.0) + rng.normal(0, 0.003, 360)
        r[100:110] = 0.13 + rng.normal(0, 0.002, 10)   # the robot's own post
        r[200] = 0.20 if rng.random() < 0.3 else np.inf  # an intermittent near return: not persistent
        scans.append(r)
    mask, med = cl.self_mask(scans, 0.05, 12.0, 0.245)
    assert mask[100:110].all() and mask[99] and mask[110] and not mask[200] and mask.sum() == 12
    clear, nearest, _ = cl.clearance(scans[0], 0.05, 12.0, 0.245, mask)
    assert nearest > 0.9 and clear == pytest.approx(nearest - 0.245)
    still = scans[0].copy()
    assert cl.self_moved(mask, med, still, 0.05, 12.0, 0.03) == []
    moved = still.copy()
    moved[104] = 0.30            # that near return moved away: not the robot
    assert [b for b, _, _ in cl.self_moved(mask, med, moved, 0.05, 12.0, 0.03)] == [104]


def test_cad_lidar_refuses():
    two_roots = '<robot name="r"><link name="a"/><link name="b"/></robot>'
    with pytest.raises(cl.MountError, match="root links"):
        cl.cad_lidar(two_roots)
    no_wheels = ('<robot name="r"><link name="base"/><link name="lidar_link"/><joint name="j" type="fixed">'
                 '<parent link="base"/><child link="lidar_link"/><origin xyz="0.1 0 0"/></joint></robot>')
    with pytest.raises(cl.MountError, match="continuous"):
        cl.cad_lidar(no_wheels)


def test_cad_ahead_sign():
    assert cl.cad_ahead_sign(0.07, -0.125) == 1
    assert cl.cad_ahead_sign(-0.2, -0.125) == -1
    with pytest.raises(cl.MountError):
        cl.cad_ahead_sign(0.0, 0.0)


def test_cad_footprint_of_the_real_urdf_from_the_axle_midpoint():
    from pathlib import Path
    urdf = Path(__file__).resolve().parents[2] / "hive_description" / "urdf" / "hive_lidar_car.urdf"
    fp = cl.cad_footprint(urdf.read_text(), 0.2635, 0.167)
    # the wheels' rear is one wheel radius (0.0325) behind the axle; the body runs body.length_m forward from there
    assert fp == pytest.approx({"rear_m": -0.0325, "front_m": 0.231, "right_m": -0.0835, "left_m": 0.0835})


def test_cited_urdf(tmp_path):
    (tmp_path / "robots").mkdir()
    (tmp_path / "hive_description" / "urdf").mkdir(parents=True)
    (tmp_path / "hive_description" / "urdf" / "car.urdf").write_text("<robot/>")
    body = tmp_path / "robots" / "r.yaml"
    body.write_text("a: {source: hive_description/urdf/car.urdf}\n")
    assert cl.cited_urdf(tmp_path, "r") == tmp_path / "hive_description" / "urdf" / "car.urdf"
    body.write_text("a: {source: hive_description/urdf/car.urdf}\nb: {source: hive_description/urdf/other.urdf}\n")
    assert cl.cited_urdf(tmp_path, "r") is None          # two: not one CAD
    body.write_text("a: {source: hive_description/urdf/gone.urdf}\n")
    assert cl.cited_urdf(tmp_path, "r") is None          # cited but missing
