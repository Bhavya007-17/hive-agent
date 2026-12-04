"""B3: hive_agent.calib (frames, analysis, overlay, behavior config): pure logic, bad cases first."""
import datetime as dt
import math
import shutil
from pathlib import Path

import numpy as np
import pytest
import yaml

from hive_agent.body import loader
from hive_agent.calib import analysis, behavior, frames, overlay

ROOT = Path(__file__).resolve().parents[2]
ROBOT = "camera_01"  # isolation-ok: a test of the real camera robot's files


def rot_z(a):
    return np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])


def rot_about(axis, a):
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + math.sin(a) * k + (1 - math.cos(a)) * (k @ k)


# ----------------------------------------------------------------------------------------------- frames


def test_pitch_roll_round_trip():
    for pitch, roll in ((12.0, 0.0), (5.0, -3.0), (25.0, 4.5)):
        up = frames.up_from_pitch_roll(pitch, roll)
        assert np.isclose(np.linalg.norm(up), 1.0)
        p, r = frames.pitch_roll_deg(up)
        assert p == pytest.approx(pitch, abs=1e-9) and r == pytest.approx(roll, abs=1e-9)


def test_level_camera_up_is_minus_y():
    assert np.allclose(frames.up_from_pitch_roll(0.0, 0.0), [0, -1, 0])


def test_yaw_about_the_floor_up_of_a_pitched_camera():
    up = frames.up_from_pitch_roll(12.0, 0.0)
    r0 = np.eye(3)
    for yaw in (math.radians(30), math.radians(-90), math.radians(170)):
        r1 = rot_about(up, yaw)              # the camera turned about the floor's up (counter-clockwise > 0)
        assert frames.yaw_between(r0, r1, up) == pytest.approx(yaw, abs=1e-9)


def test_floor_motion_projects_on_the_floor_track():
    up = frames.up_from_pitch_roll(12.0, 0.0)
    fwd, left = frames.floor_axes(up)
    p1 = 0.5 * fwd + 0.1 * left + 0.02 * up
    f, l_, u = frames.floor_motion(np.eye(3), np.zeros(3), np.eye(3), p1, up)
    assert (f, l_, u) == pytest.approx((0.5, 0.1, 0.02), abs=1e-12)


def test_floor_axes_refuses_a_camera_looking_straight_down():
    with pytest.raises(ValueError, match="perpendicular"):
        frames.floor_axes([0.0, 0.0, -1.0])


def test_rotvec_near_pi():
    rv = frames.rotvec(rot_z(math.pi - 1e-7))
    assert np.linalg.norm(rv) == pytest.approx(math.pi, abs=1e-5)


# --------------------------------------------------------------------------------------------- analysis


def test_still_noise_refuses_frozen_odometry_and_too_few_readings():
    with pytest.raises(analysis.CalibrationError, match="not updating"):
        analysis.still_noise([0.1, 0.1, 0.1, 0.1])
    with pytest.raises(analysis.CalibrationError, match="at least 3"):
        analysis.still_noise([0.0, 0.001])
    assert analysis.still_noise([0.0, 0.001, -0.002, 0.0005]) == pytest.approx(0.0022, abs=1e-4)


def test_ramp_floor_needs_a_confirmed_move():
    noise, factor = 0.001, 3
    assert analysis.ramp_floor([(0.01, 0.0), (0.02, 0.0005), (0.03, 0.02)], noise, factor) is None  # unconfirmed
    got = analysis.ramp_floor([(0.01, 0.0), (0.02, 0.02), (0.03, 0.03)], noise, factor)
    assert (got.command, got.sign, got.index) == (0.02, 1, 1)
    neg = analysis.ramp_floor([(0.1, -0.02), (0.2, -0.04)], noise, factor)
    assert neg.sign == -1
    with pytest.raises(analysis.CalibrationError, match="opposite"):
        analysis.ramp_floor([(0.1, 0.02), (0.2, -0.04)], noise, factor)


def test_levels_and_gain():
    assert analysis.levels(0.13, 0.30, 0.33, 1.0) == (0.1861, 0.3)
    with pytest.raises(analysis.CalibrationError):
        analysis.levels(0.35, 0.30, 0.33, 1.0)
    assert analysis.gain(-0.06, 0.2, 0.5) == pytest.approx(0.6)
    with pytest.raises(analysis.CalibrationError):
        analysis.gain(0.1, 0.0, 0.5)


@pytest.mark.parametrize("tau", [0.0, 0.15, 0.35])
def test_fit_lag_recovers_a_first_order_lag(tau):
    rate, T, t_cmd, delay = 5.0, 0.5, 100.0, 0.07
    t = t_cmd - 0.4 + np.arange(16) / rate + 0.013
    v = 0.12
    s = analysis.pulse(t, t_cmd + delay, T, v, tau)
    fit = analysis.fit_lag(t, s, t_cmd, T, v * T, tau_max_s=1.0, t0_window_s=0.5)
    assert fit.tau_s == pytest.approx(tau, abs=0.01)
    assert fit.t0 == pytest.approx(t_cmd + delay, abs=0.01)


def test_fit_lag_refuses_no_motion_and_too_few_readings():
    with pytest.raises(analysis.CalibrationError, match="did not move"):
        analysis.fit_lag([0, 1, 2, 3], [0, 0, 0, 0], 0.0, 0.5, 0.0, tau_max_s=1.0, t0_window_s=0.5)
    with pytest.raises(analysis.CalibrationError, match="at least 4"):
        analysis.fit_lag([0, 1], [0, 0.1], 0.0, 0.5, 0.1, tau_max_s=1.0, t0_window_s=0.5)


def test_coast_is_seen_from_the_newest_reading_at_the_stop():
    received = [(0.0, 0.0), (0.2, 0.01), (0.4, 0.04), (0.6, 0.07), (0.8, 0.09)]
    assert analysis.coast(0.10, received, 0.5) == pytest.approx(0.06)
    with pytest.raises(analysis.CalibrationError):
        analysis.coast(0.1, [(1.0, 0.0)], 0.5)


def test_floor_plane_median_and_refusal():
    up = frames.up_from_pitch_roll(12.0, 1.0)
    fits = [{"ok": True, "normal": list(up), "camera_height_m": 0.12 + 0.001 * i} for i in range(5)]
    with pytest.raises(analysis.CalibrationError, match="needs 10"):
        analysis.floor_plane(fits + [{"ok": False}], 10)
    plane = analysis.floor_plane(fits, 5)
    assert plane.pitch_down_deg == pytest.approx(12.0, abs=1e-3) and plane.roll_deg == pytest.approx(1.0, abs=1e-3)
    assert plane.height_m == pytest.approx(0.122)


# ---------------------------------------------------------------------------------------------- overlay


@pytest.fixture
def repo(tmp_path):
    shutil.copytree(ROOT / "robots", tmp_path / "robots", ignore=shutil.ignore_patterns("*.self.yaml"))
    (tmp_path / "arena").mkdir()
    shutil.copy2(ROOT / "arena" / "policy.yaml", tmp_path / "arena" / "policy.yaml")
    return tmp_path


def good_facts(date=None, by=ROBOT):
    date = date or overlay.now_iso()
    values = {"deadband.v_start_mps": 0.13, "deadband.w_start_radps": 1.2, "deadband.wheel_start_mps": 0.13,
              "drive.motor_time_constant_s": 0.15, "camera.mount_x_m": 0.1, "camera.mount_z_m": 0.12,
              "camera.pitch_down_deg": 12.0, "camera.roll_deg": 0.0, "response.v_sign": 1, "response.w_sign": 1,
              "response.v_lo_cmd_mps": 0.19, "response.v_lo_gain": 0.6, "response.v_hi_cmd_mps": 0.3,
              "response.v_hi_gain": 0.8, "response.w_lo_cmd_radps": 1.46, "response.w_lo_gain": 0.5,
              "response.w_hi_cmd_radps": 2.0, "response.w_hi_gain": 0.67, "response.v_coast_s": 0.44,
              "response.w_coast_s": 0.46}
    return {k: overlay.self_fact(v, "test", "runs/calib/x/y.json", date, by) for k, v in values.items()}


def test_write_self_refuses_a_bad_overlay_then_writes_a_good_one(repo):
    base = loader.load_body(repo / "robots", ROBOT, "laptop", with_self=False)
    bad = good_facts()
    bad["response.v_sign"] = overlay.self_fact(2, "test", "runs/calib/x/y.json", overlay.now_iso(), ROBOT)
    with pytest.raises(overlay.OverlayError, match="v_sign"):
        overlay.write_self(repo, ROBOT, overlay.build(ROBOT, "laptop", base.digest, bad))
    topic = good_facts()
    topic["camera.topic"] = overlay.self_fact("/x", "test", "runs/calib/x/y.json", overlay.now_iso(), ROBOT)
    with pytest.raises(overlay.OverlayError, match="not a physical response value"):
        overlay.write_self(repo, ROBOT, overlay.build(ROBOT, "laptop", base.digest, topic))
    assert not (repo / "robots" / f"{ROBOT}.self.yaml").exists()
    path = overlay.write_self(repo, ROBOT, overlay.build(ROBOT, "laptop", base.digest, good_facts()))
    loaded = loader.load_body(repo / "robots", ROBOT, "laptop")
    assert loaded.facts["response.w_hi_gain"].value == 0.67
    assert loaded.facts["camera.mount_z_m"].evidence_class == "self_measured"
    assert yaml.safe_load(path.read_text())["body_digest"] == base.digest


def test_calibration_due_reasons(repo):
    base = loader.load_body(repo / "robots", ROBOT, "laptop", with_self=False).digest
    now = dt.datetime.now(dt.timezone.utc)
    doc = overlay.build(ROBOT, "laptop", base, good_facts())
    assert overlay.calibration_due(None, base, "laptop", 12) .startswith("no calibration")
    assert "profile" in overlay.calibration_due(doc, base, "desktop", 12)
    assert "another body" in overlay.calibration_due(doc, "0" * 64, "laptop", 12)
    old = overlay.build(ROBOT, "laptop", base, good_facts(date=(now - dt.timedelta(hours=13)).isoformat()))
    assert "older than calibration.max_age_h" in overlay.calibration_due(old, base, "laptop", 12)
    lacking = overlay.build(ROBOT, "laptop", base, {k: v for k, v in good_facts().items() if k != "camera.roll_deg"})
    assert "lacks camera.roll_deg" in overlay.calibration_due(lacking, base, "laptop", 12)
    assert overlay.calibration_due(doc, base, "laptop", 12) is None


def test_the_self_digest_excludes_the_overlay(repo):
    base = loader.load_body(repo / "robots", ROBOT, "laptop", with_self=False)
    overlay.write_self(repo, ROBOT, overlay.build(ROBOT, "laptop", base.digest, good_facts()))
    again = loader.load_body(repo / "robots", ROBOT, "laptop", with_self=False)
    with_self = loader.load_body(repo / "robots", ROBOT, "laptop")
    assert again.digest == base.digest != with_self.digest


# --------------------------------------------------------------------------------------------- behavior


def test_behavior_config_due_then_calibrated(repo):
    cfg = behavior.behavior_config(repo, ROBOT, "laptop")
    assert cfg["calibrated"] is False and cfg["self"] is None and "no calibration" in cfg["due"]
    base = loader.load_body(repo / "robots", ROBOT, "laptop", with_self=False)
    overlay.write_self(repo, ROBOT, overlay.build(ROBOT, "laptop", base.digest, good_facts()))
    cfg = behavior.behavior_config(repo, ROBOT, "laptop")
    assert cfg["calibrated"] and cfg["self"]["floor"]["w_radps"] == 1.2
    assert cfg["self"]["cruise"]["v_mps"] == 0.19 and cfg["self"]["cruise"]["w_radps"] == 1.46   # the low levels
    assert cfg["bumper"]["basis"] == "corridor"          # the emulated footprint is known on the laptop
    assert cfg["bumper"]["front_offset_m"] == pytest.approx(0.2104 / 2 - 0.10)   # the URDF's length, emulated mount


def test_behavior_config_refuses_a_body_without_depth():
    with pytest.raises(behavior.BehaviorConfigError, match="depth"):
        behavior.behavior_config(ROOT, "lidar_01", "laptop")  # isolation-ok: a body without camera + depth


def test_achieved_is_the_line_through_both_levels():
    assert behavior.achieved(0.19, 0.19, 0.6, 0.3, 0.8) == pytest.approx(0.114)
    assert behavior.achieved(0.3, 0.19, 0.6, 0.3, 0.8) == pytest.approx(0.24)
    assert behavior.achieved(0.13, 0.19, 0.6, 0.3, 0.8) == pytest.approx(0.114 - 0.06 * (0.24 - 0.114) / 0.11)



def test_next_level_never_predicts_past_the_speed_cap():
    # a steep car (the real camera car: 0.01 m/s moved it at 0.136 m/s): levels stay under the 0.3 m/s cap
    levels = [{"cmd": 0.01, "achieved": 0.136}]
    nxt = analysis.next_level(levels, 0.3, 0.3, 2.0)
    assert nxt == pytest.approx(0.02)                          # doubled; the slope through zero allows 0.022
    levels.append({"cmd": 0.02, "achieved": 0.21})
    nxt = analysis.next_level(levels, 0.3, 0.3, 2.0)
    assert nxt == pytest.approx(0.02 + 0.09 / 7.4, abs=1e-3)  # the slope through the last two levels
    levels.append({"cmd": nxt, "achieved": 0.301})
    assert analysis.next_level(levels, 0.3, 0.3, 2.0) is None  # reached the cap's speed
    # a lid-bot-like car (the emulator): doubles, then stops at the command cap
    emu = [{"cmd": 0.13, "achieved": 0.067}]
    assert analysis.next_level(emu, 0.3, 0.3, 2.0) == pytest.approx(0.26)
    emu.append({"cmd": 0.26, "achieved": 0.134})
    assert analysis.next_level(emu, 0.3, 0.3, 2.0) == pytest.approx(0.3)
    emu.append({"cmd": 0.3, "achieved": 0.155})
    assert analysis.next_level(emu, 0.3, 0.3, 2.0) is None


def test_pick_levels():
    levels = [{"cmd": 0.01, "achieved": 0.136}, {"cmd": 0.02, "achieved": 0.21}, {"cmd": 0.032, "achieved": 0.29}]
    lo, hi = analysis.pick_levels(levels, 0.3, 0.33)
    assert lo["cmd"] == 0.02 and hi["cmd"] == 0.032



def test_the_motor_lag_is_optional_for_a_calibration():
    """B3: with no step fitting a first-order lag (the real camera car's VO) the lag is not written, and the
    calibration is still good for the behaviours."""
    assert "drive.motor_time_constant_s" not in overlay.REQUIRED_KEYS



def test_settled_ignores_a_spike_but_not_drift():
    still = [0.050, 0.051, 0.049, 0.099, 0.050, 0.052]            # one 5 cm VO spike, then back
    assert analysis.settled(still, 0.005)
    drifting = [0.050, 0.055, 0.060, 0.065, 0.070, 0.075]         # still creeping 5 mm a reading
    assert not analysis.settled(drifting, 0.005)
    assert not analysis.settled([0.05], 0.005)                    # too few readings
    assert analysis.settled([0.050, 0.053], 0.005)                # two (the emulated 5 Hz): their difference
    assert not analysis.settled([0.050, 0.060], 0.005)
