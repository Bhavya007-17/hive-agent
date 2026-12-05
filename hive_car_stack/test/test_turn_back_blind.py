"""The user, 2026-12-05 (B4 desktop gate): a robot that turned into a wall turns back the way it came. That turn back
(blind_ok) runs without a seeing bumper: no floor fit at its start or on the way. Any other turn and every drive still
need one, and only a turn may be blind_ok."""
import numpy as np
import pytest

from hive_car_stack import behavior_core as core
from test_behavior_core import CLEAR, cfg

VO = core.Vo(1.0, 1.0, tuple(np.eye(3).ravel()), (0, 0, 0), False)
BLIND = core.Percept(1.0, 0.9, 0.1, None, "corridor", False, "no floor fit")


def test_a_turn_back_starts_and_runs_blind():
    with pytest.raises(core.Refused, match="bumper_blind"):
        core.start("turn", -45, cfg(), 1.0, VO, None, "idle", "b")
    beh = core.start("turn", -45, cfg(), 1.0, VO, None, "idle", "b", blind_ok=True)
    assert beh.blind_ok and beh._bumper_check(1.0, BLIND, 0.1) is None
    plain = core.start("turn", -45, cfg(), 1.0, VO, CLEAR(1.0), "idle", "b")
    assert plain._bumper_check(1.5, BLIND, 0.1) == "bumper_blind"


def test_only_a_turn_may_be_blind():
    with pytest.raises(core.Refused, match="bad_target"):
        core.start("drive", 0.3, cfg(), 1.0, VO, CLEAR(1.0), "idle", "b", blind_ok=True)
