"""The user, at the real camera car, 2026-12-05 (B4 desktop gate): a turn that sees the floor is never stopped by the
depth gap: the field and the rover are small, and a car standing 2 cm from a toy could not turn away from it. A turn
is still refused or stopped when the bumper is blind (no floor fit, a stale state), and a forward drive still stops
at behavior.margin_m."""
import pytest

from hive_car_stack import behavior_core as core
from test_behavior_core import CLEAR, Robot, cfg, clear_ahead, run


def test_a_drive_into_a_wall_is_still_stopped_by_the_bumper():
    beh, robot = run("drive", 2.0, Robot(), percept_fn=clear_ahead(0.8))
    assert beh.status == core.STOPPED and beh.reason == "bumper"


def test_a_turn_a_few_cm_from_a_wall_is_not_stopped_by_the_depth_gap():
    beh, robot = run("turn", 90, Robot(), percept_fn=clear_ahead(0.12))
    assert beh.reason != "bumper", (beh.status, beh.reason, beh.bumper)
    assert beh.status == core.SUCCEEDED, (beh.status, beh.reason)
    assert beh.bumper["stop_m"] is None and beh.bumper["blind"] is None


def test_a_turn_with_a_blind_bumper_is_still_refused():
    vo = core.Vo(1.0, 1.0, tuple(float(x) for x in (1, 0, 0, 0, 1, 0, 0, 0, 1)), (0, 0, 0), False)
    with pytest.raises(core.Refused, match="bumper_blind"):
        core.start("turn", 90, cfg(), 1.0, vo, None, "idle", "b")
    assert core.start("turn", 90, cfg(), 1.0, vo, CLEAR(1.0), "idle", "b").mode == core.CLOSED
