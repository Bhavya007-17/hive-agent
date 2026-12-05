"""B4: agent/safety.py check(...) refuses each bad call before it runs (and approves the good one next to it)."""
import math

import pytest

from hive_agent.agent import safety, tools
from hive_agent.agent.world import Pose, World

from agent_fakes import CFG, limits, policy, snapshot, tool_list

LIM = limits()
TOOLS = tool_list(LIM)


def world_at(pose=Pose(0.0, 0.0, 0.0), dets=(), path_m=0.0, last_forward_m=0.0, leg_yaw_deg=None):
    w = World(cell_m=LIM.cell_m)
    w.at(Pose(0.0, 0.0, 0.0), 0)
    w.at(pose, 0)
    w.path_m, w.last_forward_m, w.leg_yaw_deg = path_m, last_forward_m, leg_yaw_deg
    if dets:
        w.saw(list(dets), 1)
    return w


def check(name, args, snap=None, world=None, elapsed=0.0, **kw):
    return safety.check(name, args, kw.pop("tools", TOOLS), snap or snapshot(), world or world_at(), LIM, elapsed,
                        **kw)


def code(refusal):
    return None if refusal is None else refusal.code


def test_limits_come_labelled_from_policy_self_measured_and_declared():
    assert LIM.radius_m == policy().value("mission.radius_m") and LIM.max_steps == policy().value("agent.max_steps")
    assert LIM.coast_m == pytest.approx(0.12 * 0.40) and LIM.stop_m_min == pytest.approx(0.15 + 0.048)
    assert LIM.scan_step_max_deg == 69.0 and LIM.scan_step_deg == 45
    assert {s[0] for s in LIM.sources} == {"policy", "self_measured", "declared/observed"}
    with pytest.raises(ValueError, match="calibration_due"):
        safety.limits_of({**CFG, "calibrated": False, "due": "no calibration", "self": None}, policy(), 69.0)


def test_tool_and_schema():
    assert code(check("teleport", {})) == "unknown_tool"
    assert code(check("turn", {"deg": 500})) == "bad_args"
    assert code(check("turn", {"deg": 90, "speed": 1})) == "bad_args"
    assert code(check("turn", {"deg": 90})) is None


def test_time_budget_refuses_moves_but_not_give_up():
    assert code(check("look", {}, elapsed=LIM.time_budget_s)) == "budget_time"
    assert check("give_up", {"reason": "out of time"}, elapsed=LIM.time_budget_s) is None


def test_moves_need_fresh_perception_ok_odometry_and_no_running_behaviour():
    assert code(check("turn", {"deg": 90}, snapshot(age=LIM.perception_stale_s + 0.1))) == "perception_stale"
    assert code(check("turn", {"deg": 90}, snapshot(error="no frames"))) == "perception_stale"
    assert code(check("turn", {"deg": 90}, snapshot(vo_ok=False))) == "vo_not_ok"
    assert code(check("turn", {"deg": 90}, snapshot(running=True))) == "busy"
    assert check("look", {}, snapshot(vo_ok=False)) is None          # looking moves nothing
    assert code(check("turn", {"deg": LIM.turn_tol_deg / 2})) == "too_small"


def test_a_forward_drive_must_fit_the_depth_clearance_less_margin_and_coast():
    room = 1.0 - LIM.front_offset_m - LIM.margin_m - LIM.coast_m
    assert code(check("drive", {"m": round(room + 0.02, 3)}, snapshot(clear_m=1.0))) == "blocked"
    assert check("drive", {"m": round(room - 0.02, 3)}, snapshot(clear_m=1.0)) is None
    assert code(check("drive", {"m": 0.5}, snapshot(clear_m=None))) in ("blocked", "bad_args")


def test_a_reverse_only_retraces_the_leg_just_driven_forward():
    assert code(check("drive", {"m": -0.3})) == "blind_reverse"
    assert check("drive", {"m": -0.3}, world=world_at(pose=Pose(0.5, 0.0, 0.0), last_forward_m=0.5,
                                                      leg_yaw_deg=0.0)) is None


def test_radius_and_path_budget():
    far = world_at(pose=Pose(LIM.radius_m - 0.2, 0.0, 0.0))
    assert code(check("drive", {"m": 0.5}, snapshot(pose=far.pose), world=far)) == "radius"
    spent = world_at(path_m=LIM.path_budget_m - 0.1)
    assert code(check("drive", {"m": 0.5}, world=spent)) == "path_budget"
    assert code(check("explore", {"heading_deg": 0.0, "max_m": 0.5}, world=spent)) == "path_budget"


def test_explore_toward_an_obstacle_inside_the_view_is_blocked_and_outside_it_is_left_to_the_explore():
    from agent_fakes import limits
    lim = limits()
    tight = lim.front_offset_m + lim.margin_m + lim.coast_m + lim.min_drive_m / 2   # less room than a judged drive
    assert code(check("explore", {"heading_deg": 0.0, "max_m": 1.0}, snapshot(clear_m=tight))) == "blocked"
    assert check("explore", {"heading_deg": 180.0, "max_m": 1.0}, snapshot(clear_m=tight)) is None
    assert check("explore", {"heading_deg": 0.0, "max_m": 1.0}, snapshot(clear_m=2.0)) is None


RED = {"id": "d1-0", "label": "box", "bearing_deg": 5.0, "range_m": 1.2, "colour": {"name": "red"}, "passes": True}


def test_approach_needs_a_current_passing_detection_with_room_to_drive():
    w = world_at(dets=[RED])
    assert check("approach", {"detection_id": "d1-0", "stop_m": 0.35}, world=w) is None
    assert code(check("approach", {"detection_id": "d9-9", "stop_m": 0.35}, world=w)) == "unknown_detection"
    w.moved()
    assert code(check("approach", {"detection_id": "d1-0", "stop_m": 0.35}, world=w)) == "stale_detection"
    grey = world_at(dets=[{**RED, "passes": False}])
    assert code(check("approach", {"detection_id": "d1-0", "stop_m": 0.35}, world=grey)) == "unknown_detection"
    close = world_at(dets=[{**RED, "range_m": 0.37}])
    assert code(check("approach", {"detection_id": "d1-0", "stop_m": 0.35}, world=close)) == "already_close"
    assert code(check("approach", {"detection_id": "d1-0", "stop_m": 0.1}, world=w)) == "bad_args"   # < bumper stop


def test_finish_needs_a_detection_it_saw():
    assert code(check("finish", {"detection_id": "d1-0"})) == "unknown_detection"
    assert check("finish", {"detection_id": "d1-0"}, world=world_at(dets=[RED])) is None


def test_a_goal_query_is_the_goals_own_words():
    goal_tools = tool_list(LIM, tools.GOAL)
    kw = {"tools": goal_tools, "goal": "is the red box behind the sofa?"}
    assert code(check("look", {"query": "blue ball"}, **kw)) == "query_not_in_goal"
    assert check("look", {"query": "red box"}, **kw) is None


def test_moves_plan_with_the_skills_margin_and_stop_m_starts_above_the_behaviours():
    from hive_agent.agent import safety
    from hive_agent.policy import load_policy, policy_path

    from agent_fakes import CFG, ROOT
    pol = load_policy(policy_path(ROOT))
    coast = CFG["self"]["cruise"]["v_achieved_mps"] * CFG["self"]["response"]["v_coast_s"]
    for behaviour_margin in (0.01, 0.30):        # below and above the skills' margin
        cfg = {**CFG, "bumper": {**CFG["bumper"], "margin_m": behaviour_margin}}
        lim = safety.limits_of(cfg, pol, 69.0)
        assert lim.margin_m == pol.value("depth_bumper.margin_m")
        assert lim.stop_m_min == round(max(pol.value("depth_bumper.margin_m"), behaviour_margin) + coast, 3)


def test_a_reverse_after_a_turn_is_blind():
    """The leg is behind the robot only while it faces the leg's heading; after a turn a reverse backs into what no
    sensor saw (before, a turn kept the leg: a 90 deg turn then allowed a blind reverse of the whole leg)."""
    leg = world_at(pose=Pose(0.5, 0.0, 0.0), last_forward_m=0.5, leg_yaw_deg=0.0)
    turned = snapshot(pose=Pose(0.5, 0.0, math.radians(30.0)))
    assert code(check("drive", {"m": -0.3}, turned, leg)) == "blind_reverse"
    within = snapshot(pose=Pose(0.5, 0.0, math.radians(LIM.turn_tol_deg / 2)))
    assert check("drive", {"m": -0.3}, within, leg) is None
    assert code(check("drive", {"m": -0.3}, snapshot(pose=Pose(0.5, 0.0, 0.0)),
                      world_at(pose=Pose(0.5, 0.0, 0.0), last_forward_m=0.5))) == "blind_reverse"   # no leg heading


def test_a_turn_without_room_to_pivot_is_refused_while_a_back_up_retraces_the_leg():
    """B4 laptop gate run 7: the model and the fallback each drove up to a wall (0.10-0.20 m from the front); every
    pivot after it stopped on the bumper (a pivot on one wheel swings the front forward) and neither backed out. A
    turn, a scan or an explore that turns, with less than agent.turn_room_m ahead of the front, is refused while a
    reverse can retrace the leg just driven, and the refusal says how far to back up; that back-up passes."""
    gap = round(LIM.turn_room_m - 0.1, 3)
    near = snapshot(clear_m=round(gap + LIM.front_offset_m, 3), pose=Pose(0.8, 0.0, 0.0))
    leg = world_at(pose=Pose(0.8, 0.0, 0.0), last_forward_m=0.8, leg_yaw_deg=0.0)
    back = max(LIM.min_drive_m, round(LIM.turn_room_m - gap, 2))
    for name, args in (("turn", {"deg": 90}), ("scan", {"step_deg": 45}),
                       ("explore", {"heading_deg": 90, "max_m": 0.5})):
        r = check(name, args, near, leg)
        assert code(r) == "no_turn_room", (name, r)
        assert f"m={-back:.2f}" in r.message, r.message
    assert check("drive", {"m": -back}, near, leg) is None
    assert code(check("explore", {"heading_deg": 0, "max_m": 0.5}, near, leg)) != "no_turn_room"   # no turn in it
    roomy = snapshot(clear_m=round(LIM.turn_room_m + 0.05 + LIM.front_offset_m, 3), pose=Pose(0.8, 0.0, 0.0))
    assert check("turn", {"deg": 90}, roomy, leg) is None
    no_leg = world_at(pose=Pose(0.8, 0.0, 0.0))
    assert check("turn", {"deg": 90}, near, no_leg) is None      # nothing to retrace: the behaviour's bumper decides


def test_the_turn_room_is_policy_and_an_explore_leaves_it_ahead():
    assert LIM.turn_room_m == policy().value("agent.turn_room_m") and LIM.turn_room_m > LIM.margin_m
    clear = 1.5
    assert LIM.explore_room(clear) == pytest.approx(clear - LIM.front_offset_m - LIM.coast_m - LIM.turn_room_m)
    assert LIM.explore_room(clear) < LIM.forward_room(clear) and LIM.explore_room(None) == 0.0


def test_the_agent_has_its_own_time_budget_and_a_model_call_timeout():
    """The user, 2026-12-04: no fixed time limit of ours for the agent, model latency is expected. The loop's budget
    is policy agent.time_budget_s (as long as one goal envelope allows), longer than mission.time_budget_s, which
    the other missions keep; each model call may take agent.llm_timeout_s."""
    assert LIM.time_budget_s == policy().value("agent.time_budget_s") > policy().value("mission.time_budget_s")
    assert LIM.llm_timeout_s == policy().value("agent.llm_timeout_s") > 30.0


def test_a_robot_that_turned_near_an_obstacle_may_back_out_of_the_corner_once():
    """B4 laptop gate run 12, b: an explore's turn pivoted the front to 0.20 m from a crate corner; the robot had
    turned since its leg, so no reverse was allowed and turns were no longer held back; a scan's pivot took the front
    to 0.10 m, every turn then stopped on the bumper and every reverse was refused: trapped. With less than
    agent.turn_room_m ahead and no leg to retrace, a reverse may back out blind, at most agent.escape_back_m (policy)
    in all since the last forward leg and no more than that leg; a turn is refused until it has."""
    gap = 0.2
    near = snapshot(clear_m=round(gap + LIM.front_offset_m, 3), pose=Pose(0.8, 0.0, math.radians(20.0)))
    turned = world_at(pose=Pose(0.8, 0.0, math.radians(20.0)), last_forward_m=0.4, leg_yaw_deg=0.0)
    back = max(LIM.min_drive_m, round(LIM.turn_room_m - gap, 2))
    r = check("turn", {"deg": 45}, near, turned)
    assert code(r) == "no_turn_room" and f"m={-back:.2f}" in r.message and "agent.escape_back_m" in r.message, r
    assert check("drive", {"m": -back}, near, turned) is None
    assert code(check("drive", {"m": -(LIM.escape_back_m + 0.05)}, near, turned)) == "blind_reverse"
    turned.escape_used_m = LIM.escape_back_m                     # spent: the behaviour's bumper decides again
    assert check("turn", {"deg": 45}, near, turned) is None
    assert code(check("drive", {"m": -back}, near, turned)) == "blind_reverse"
    start = world_at(pose=Pose(0.0, 0.0, math.radians(20.0)))  # no leg driven: nothing says behind is free
    assert code(check("drive", {"m": -back}, near, start)) == "blind_reverse"
    roomy = snapshot(clear_m=round(LIM.turn_room_m + 0.1 + LIM.front_offset_m, 3), pose=Pose(0.8, 0.0, 0.35))
    assert code(check("drive", {"m": -back}, roomy, world_at(pose=Pose(0.8, 0.0, 0.35), last_forward_m=0.4,
                                                              leg_yaw_deg=0.0))) == "blind_reverse"
    assert LIM.escape_back_m == policy().value("agent.escape_back_m")
