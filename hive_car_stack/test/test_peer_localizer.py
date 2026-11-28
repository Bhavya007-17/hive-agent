"""The peer localizer's own rules beside localizer_core (hive_car_stack.peer_localizer, phase A10): the scan time
gate, the nav gate (Nav2's velocity passes only while ok, one zero on a loss), the operator's initial pose and the
observer's documents. Bad cases first: each rule is shown refusing before it accepts."""
import json
import math

import pytest

from hive_car_stack import peer_localizer as pl


# ---------------------------------------------------------------- scan time


@pytest.mark.parametrize("stamp,arrival", [
    (100.0, 100.0 + 0.139 + 0.25),   # arrived 0.25 s after its tick: stale, the EKF is already past it
    (100.0, 100.0 + 0.139 - 0.25),   # a tick 0.25 s in the future of its arrival: another clock
    (float("nan"), 100.0),
])
def test_a_scan_outside_the_clock_slack_is_dropped(stamp, arrival):
    assert pl.scan_time(stamp, 0.139, arrival) is None


def test_a_scan_is_timed_at_its_tick():
    # the emulator stamps a scan scan_time before its tick (A10 recorder): t = stamp + scan_time
    assert pl.scan_time(100.0, 0.139, 100.15) == pytest.approx(100.139)


# ---------------------------------------------------------------- nav gate


def test_nav_twists_never_pass_while_not_ok():
    g = pl.NavGate()
    for t in (0.0, 0.1, 0.2):
        g, out = pl.nav_gate(g, False, t, (0.2, 0.1))
        assert out is None


def test_a_loss_after_motion_sends_exactly_one_zero():
    g, out = pl.nav_gate(pl.NavGate(), True, 0.0, (0.2, 0.0))
    assert out == (0.2, 0.0)
    g, out = pl.nav_gate(g, False, 0.05)          # the 20 Hz tick sees the loss
    assert out == (0.0, 0.0)
    g, out = pl.nav_gate(g, False, 0.10)
    assert out is None
    g, out = pl.nav_gate(g, False, 0.15, (0.2, 0.0))  # Nav2 keeps steering on its last TF: dropped
    assert out is None


def test_no_zero_after_a_stop_or_long_after_the_last_twist():
    g, _ = pl.nav_gate(pl.NavGate(), True, 0.0, (0.0, 0.0))
    assert pl.nav_gate(g, False, 0.05)[1] is None    # the last twist was a zero already
    g, _ = pl.nav_gate(pl.NavGate(), True, 0.0, (0.2, 0.0))
    assert pl.nav_gate(g, False, 1.0)[1] is None     # past the guard's deadman: the guard stopped already


def test_ok_ticks_pass_nothing_and_the_exit_zero_follows_motion():
    g, out = pl.nav_gate(pl.NavGate(), True, 0.0)
    assert out is None and not pl.exit_zero_needed(g, 0.0)
    g, _ = pl.nav_gate(g, True, 0.1, (0.1, 0.3))
    assert pl.exit_zero_needed(g, 0.2) and not pl.exit_zero_needed(g, 1.0)


# ---------------------------------------------------------------- inputs


@pytest.mark.parametrize("text", ["1,2", "1,2,3,4", "1,x,0", "nan,0,0", "1,2,inf", ""])
def test_a_bad_initial_pose_is_refused(text):
    with pytest.raises(ValueError):
        pl.parse_initial(text)


def test_an_initial_pose_parses():
    assert pl.parse_initial("0.55,0.55,0") == (0.55, 0.55, 0.0)
    assert pl.parse_initial(" 1, -2.5 ,3.1") == (1.0, -2.5, 3.1)


@pytest.mark.parametrize("text", ["not json", "[]", json.dumps({"ok": "true", "epoch": 3, "age_s": 0.1}),
                                  json.dumps({"ok": True, "epoch": "3", "age_s": 0.1}),
                                  json.dumps({"ok": True, "epoch": True, "age_s": 0.1}),
                                  json.dumps({"ok": True, "age_s": 0.1})])
def test_a_malformed_observer_state_is_never_ok(text):
    ok, epoch = pl.observer_state(text)
    assert ok is not True or epoch is None


def test_an_observer_state_parses():
    assert pl.observer_state(json.dumps({"ok": True, "epoch": 4, "age_s": 0.05})) == (True, 4)
    assert pl.observer_state(json.dumps({"ok": False, "epoch": 4, "age_s": None})) == (False, 4)


def test_the_guard_mode_of_its_state():
    assert pl.guard_mode("garbage") is None and pl.guard_mode(json.dumps({"mode": 3})) is None
    assert pl.guard_mode(json.dumps({"mode": "idle", "ts": 1.0})) == "idle"


def test_yaw_of_a_quaternion():
    assert pl.yaw_of(0.0, 0.0, math.sin(0.4), math.cos(0.4)) == pytest.approx(0.8)
