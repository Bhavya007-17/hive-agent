"""The user, 2026-12-05 (B4 desktop gate): a robot that turned into a wall turns back the way it came, and facing a wall
it backs away. These escape moves (blind_ok: a turn, or a reverse drive) need no seeing bumper, and they always run
open loop, timed at the self-measured rate: at the real car the odometry was lost and jumped next to the white wall,
so a closed-loop turn back reported success at -2.98 of -17.7 deg and a reverse stopped after 0.2 mm (vo_lost). Any
other move still needs a seeing bumper where it did, and a forward drive is never blind_ok."""
import numpy as np
import pytest

from hive_car_stack import behavior_core as core
from test_behavior_core import CLEAR, cfg

VO = core.Vo(1.0, 1.0, tuple(np.eye(3).ravel()), (0, 0, 0), False)
BLIND = core.Percept(1.0, 0.9, 0.1, None, "corridor", False, "no floor fit")


def test_a_turn_back_starts_and_runs_blind_and_open_loop():
    with pytest.raises(core.Refused, match="bumper_blind"):
        core.start("turn", -45, cfg(), 1.0, VO, None, "idle", "b")
    beh = core.start("turn", -45, cfg(), 1.0, VO, None, "idle", "b", blind_ok=True)
    assert beh.blind_ok and beh.mode == core.OPEN and beh._bumper_check(1.0, BLIND, 0.1) is None
    plain = core.start("turn", -45, cfg(), 1.0, VO, CLEAR(1.0), "idle", "b")
    assert plain.mode == core.CLOSED and plain._bumper_check(1.5, BLIND, 0.1) == "bumper_blind"


def test_a_reverse_away_from_a_wall_runs_open_loop():
    beh = core.start("drive", -0.2, cfg(), 1.0, VO, None, "idle", "b", blind_ok=True)
    assert beh.blind_ok and beh.mode == core.OPEN
    assert core.start("drive", -0.2, cfg(), 1.0, VO, None, "idle", "b").mode == core.CLOSED


def test_a_forward_drive_is_never_blind_ok():
    with pytest.raises(core.Refused, match="bad_target"):
        core.start("drive", 0.3, cfg(), 1.0, VO, CLEAR(1.0), "idle", "b", blind_ok=True)
