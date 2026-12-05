"""The user at the real camera car, B4 desktop gate 2026-12-05: placed facing the white foam wall, the camera "sees
all white" (no floor fit: nothing ahead measured; a featureless view: visual odometry lost), and every move was
refused until the model gave up. Facing such a wall the robot may back up a little: a reverse of at most
agent.escape_back_m (policy) since its last forward leg, with or without a leg to retrace, open loop when the
odometry is lost. Every other move stays refused, and an open view gives no blind reverse."""
import math

from agent_fakes import limits, perception_doc, snapshot, tool_list
from hive_agent.agent import fallback, safety
from hive_agent.agent.world import Pose, Snapshot, World

LIM = limits()
TOOLS = tool_list(LIM)
NO_FLOOR = "no plane within 30 deg of level below the camera holds 0.15 of the points below it"


def wall(vo_ok=True, error=None):
    """The newest state facing the wall: no floor fit, so nothing ahead is measured."""
    doc = perception_doc(2.0, error=error)
    doc["floor"], doc["free"] = {"ok": False, "why": NO_FLOOR}, {"measured": False, "why": NO_FLOOR}
    return Snapshot(0.0, doc, 0.1, {"behavior": None}, Pose(0.0, 0.0, 0.0) if vo_ok else None, vo_ok, "idle")


def start_world(escape_used_m=0.0):
    w = World(cell_m=LIM.cell_m)
    w.at(Pose(0.0, 0.0, 0.0), 0)
    w.escape_used_m = escape_used_m
    return w


def check(name, args, snap, world=None):
    return safety.check(name, args, TOOLS, snap, world or start_world(), LIM, 0.0)


def code(r):
    return None if r is None else r.code


def test_an_open_view_gives_no_blind_reverse_at_the_start():
    assert code(check("drive", {"m": -0.1}, snapshot(clear_m=2.0))) == "blind_reverse"


def test_facing_the_wall_at_the_start_a_short_reverse_runs():
    assert LIM.escape_back_m >= 0.1
    assert check("drive", {"m": -0.1}, wall()) is None
    r = check("drive", {"m": -round(LIM.escape_back_m + 0.05, 2)}, wall())
    assert code(r) == "blind_reverse" and "agent.escape_back_m" in r.message, r


def test_with_the_odometry_lost_only_that_reverse_runs():
    lost = wall(vo_ok=False)
    assert check("drive", {"m": -0.1}, lost) is None
    for name, args in (("turn", {"deg": 45}), ("drive", {"m": 0.1}), ("scan", {"step_deg": 45}),
                       ("drive", {"m": -round(LIM.escape_back_m + 0.05, 2)})):
        r = check(name, args, lost)
        assert code(r) == "vo_not_ok" and "back up first" in r.message, (name, r)


def test_the_back_up_is_counted_and_ends():
    w = start_world(escape_used_m=LIM.escape_back_m)
    assert code(check("drive", {"m": -0.1}, wall(), w)) == "blind_reverse"
    assert code(check("drive", {"m": -0.1}, wall(vo_ok=False), w)) == "vo_not_ok"


def test_a_perception_error_is_no_wall():
    r = check("drive", {"m": -0.1}, wall(error="no depth"))
    assert code(r) == "perception_stale", r


def test_a_turn_facing_the_wall_is_sent_back_first():
    r = check("turn", {"deg": 45}, wall())
    assert code(r) == "front_blind" and "drive m=-" in r.message, r
    w = start_world(escape_used_m=LIM.escape_back_m)          # nothing left to back up: the behaviour decides
    assert check("turn", {"deg": 45}, wall(), w) is None


def test_the_fallback_backs_away_from_the_wall_first():
    name, args = fallback.next_call(start_world(), wall(vo_ok=False), LIM)
    assert name == "drive" and -LIM.escape_back_m - 1e-9 <= args["m"] <= -LIM.min_drive_m, (name, args)
    assert check(name, args, wall(vo_ok=False)) is None


def test_the_drive_tool_says_it_may_back_away_from_a_wall():
    drive = next(t for t in TOOLS if t["name"] == "drive")
    assert "wall" in drive["description"] and f"{LIM.escape_back_m:g} m" in drive["description"]


def test_an_open_loop_reverse_counts_what_was_asked():
    w = start_world()
    w.reversed(None, 0.0, asked_m=-0.15)
    assert math.isclose(w.escape_used_m, 0.15)
